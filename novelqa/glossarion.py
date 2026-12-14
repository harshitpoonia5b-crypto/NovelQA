"""Glossarion integration - both parts are optional and off unless asked for.

1. Read a Glossarion output folder (--glossarion FOLDER). Read only: nothing in the folder is changed.
   translation_progress.json says which translated file (output_file, e.g. response_0012.html) belongs to
   which raw chapter (original_basename / actual_num); chapters_full.json holds the raw chapters' text. Chapters
   Glossarion merged into one request are read as one chapter (the parent's raw plus its merged children).
   The model that translated each chapter (model_name) is kept for the report.

2. Mark chapters for retranslation (--glossarion-mark). Chapters with serious problems (missing passages,
   untranslated text, a chunk translated twice, AI refusals or leftovers ...) get status "qa_failed" in
   translation_progress.json - exactly what Glossarion's own QA scanner does - so Glossarion retranslates them
   on its next run; its Retranslation window lists them with NovelQA's reasons. Safety:
   * a list of what would be marked is always written first (glossarion_marks.txt in the report folder);
   * the progress file is backed up before it is changed (translation_progress.json.novelqa-<time>.bak);
   * only chapters Glossarion has as "completed" are changed - pending, in progress, failed or already
     qa_failed chapters are left alone. Chapters Glossarion merged into a marked chapter (status "merged",
     same output file) are marked too, or Glossarion would retranslate the parent alone and lose them; where
     Glossarion's own scanner deletes their entries, NovelQA keeps them and remembers their old status;
   * every changed entry carries "novelqa_marked" and "novelqa_previous_status", so --glossarion-unmark puts
     exactly those back (and the backup restores everything).
   Close Glossarion (or stop its translation) first: it rewrites the progress file while it runs.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from . import buckets
from .loaders import html_blocks
from .model import Chapter

PROGRESS = "translation_progress.json"
RAW_CHAPTERS = "chapters_full.json"
DONE = "completed"
# findings worth a retranslation: the chapter's content is not all there, or not a clean translation. Only real
# findings count (certain, or kept by the AI filter): a candidate nobody confirmed and a diagnostic (a condensed or
# merged line, a length ratio) never mark a chapter - a retranslation is a destructive, opt-in action.
RETRANSLATE = {
    "omitted-passage", "omitted-line", "untranslated", "chapter-copy-translation",
    "duplicate-translation", "duplicate-passage", "duplicate-paragraph", "duplicate-chunk", "ai-refusal",
    "assistant-chatter", "prompt-leak", "pipeline-marker", "translation-failed", "chunk-cutoff",
    "repetition-loop", "ai-omission", "low-coverage", "duplicate-chapter",
}
SEV = {"high": 0, "medium": 1, "low": 2, "info": 3}


def is_glossarion_folder(path) -> bool:
    p = Path(path)
    return p.is_dir() and (p / PROGRESS).is_file()


def progress_path(folder) -> Path:
    p = Path(folder)
    return p if p.name == PROGRESS else p / PROGRESS


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _stem(name: str) -> str:
    base = os.path.basename(str(name or ""))
    if base.startswith("response_"):
        base = base[len("response_"):]
    while True:
        new, ext = os.path.splitext(base)
        if not ext:
            return base
        base = new


def _num(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _merged_children(key: str, entry: dict, entries: dict) -> list[dict]:
    """Entries Glossarion merged into this chapter's request: their translation is in its output file."""
    parent = _num(entry.get("actual_num"))
    listed = {_num(n) for n in entry.get("merged_chapters") or []}
    out = []
    for k, e in entries.items():
        if k == key or not isinstance(e, dict) or e.get("status") != "merged":
            continue
        if (parent is not None and _num(e.get("merged_parent_chapter")) == parent) or \
                (_num(e.get("actual_num")) in listed and e.get("output_file") in (None, "", entry.get("output_file"))):
            out.append(e)
    return sorted(out, key=lambda e: _num(e.get("actual_num")) or 0)


def load_folder(folder, log=None) -> tuple[list[Chapter], dict]:
    """Chapters (raw from chapters_full.json, translation from the output files) and information about the
    folder: {"glossary": path or None, "models": {chapter name: model}, "skipped": [...]}."""
    folder = Path(folder)
    prog = _read_json(folder / PROGRESS)
    entries = prog.get("chapters", {}) if isinstance(prog, dict) else {}
    raws = []
    if (folder / RAW_CHAPTERS).is_file():
        data = _read_json(folder / RAW_CHAPTERS)
        raws = [c for c in data if isinstance(c, dict) and isinstance(c.get("body"), str)] if isinstance(data, list) else []
    by_base, by_num = {}, {}
    for c in raws:
        for name in (c.get("original_basename"), c.get("filename")):
            if name:
                by_base.setdefault(_stem(name), c)
        n = _num(c.get("num"))
        if n is not None:
            by_num.setdefault(n, c)

    def raw_of(entry):
        c = by_base.get(_stem(entry.get("original_basename") or ""))
        if c is None:
            for key in ("actual_num", "raw_chapter_num"):
                n = _num(entry.get(key))
                if n is not None and n in by_num:
                    return by_num[n]
        return c

    rows, skipped, seen = [], [], set()
    for key, e in entries.items():
        if not isinstance(e, dict) or e.get("is_special"):
            continue
        status = str(e.get("status") or "")
        out = e.get("output_file") or ""
        if status == "merged" or not out or out in seen:
            continue                         # merged into another chapter, or a second entry for the same file
        seen.add(out)
        path = folder / out
        if not path.is_file():
            skipped.append(f"{key}: {out} (file missing)")
            continue
        raw = raw_of(e)
        if raw is None:
            skipped.append(f"{key}: {out} (raw chapter not found in {RAW_CHAPTERS})")
            continue
        bodies = [raw["body"]]
        for child in _merged_children(key, e, entries):
            c = raw_of(child)
            if c is not None and c is not raw:
                bodies.append(c["body"])
        rows.append((_num(e.get("actual_num")) or 0, key, e, bodies, path))
    rows.sort(key=lambda r: (r[0], r[1]))
    chapters, models = [], {}
    for num, key, e, bodies, path in rows:
        source = [s for b in bodies for s in html_blocks(b)]
        target = html_blocks(path.read_text(encoding="utf-8", errors="replace"))
        for i, s in enumerate(source):
            s.idx = i
        if not any(x.kind != "hr" for x in source + target):
            continue                         # image-only pages
        name = path.stem
        ch = Chapter(name, source, target)
        ch.meta = {"glossarion_key": key, "output_file": e.get("output_file"), "model": e.get("model_name") or "",
                   "status": e.get("status")}
        chapters.append(ch)
        if e.get("model_name"):
            models[name] = e["model_name"]
    glossary = next((p for p in (folder / "glossary.csv", folder / "glossary.json", folder / "glossary.txt",
                                 *sorted(folder.glob("*_glossary.csv"))) if p.is_file()), None)
    if log:
        log(f"Glossarion folder: {len(chapters)} chapters (raw from {RAW_CHAPTERS}, translation from the output "
            f"files)" + (f"; {len(skipped)} skipped" if skipped else "") +
            (f"; glossary found: {glossary.name}" if glossary else ""))
        for s in skipped[:5]:
            log(f"  skipped {s}")
    return chapters, {"glossary": glossary, "models": models, "skipped": skipped}


def book(folder, chapters, title: str = ""):
    """The translated book for the fixed EPUB: the chapters' output files, with formatting and images."""
    from .epub_out import IMAGE_TYPES, Book, BookChapter, blocks_from_html
    folder = Path(folder)
    out = Book(title=title)
    used: dict[Path, str] = {}
    for ch in chapters:
        name = (ch.meta or {}).get("output_file")
        path = folder / name if name else None
        if path is None or not path.is_file():
            continue

        def image_src(src, base=path.parent):
            img = (base / src.split("#")[0].split("?")[0]).resolve()
            ext = img.suffix.lower()
            if ext not in IMAGE_TYPES or not img.is_file() or folder.resolve() not in img.parents:
                return None
            if img not in used:
                key, n = f"images/{img.stem}{ext}", 1
                while key in out.images:
                    n += 1
                    key = f"images/{img.stem}_{n}{ext}"
                out.images[key] = (img.read_bytes(), IMAGE_TYPES[ext])
                used[img] = key
            return f"../{used[img]}"

        doc = path.read_text(encoding="utf-8", errors="replace")
        out.chapters.append(BookChapter(ch.name, blocks_from_html(doc, image_src)))
    return out


# ---------------------------------------------------------------------------------------------
# Marking chapters for retranslation

def _occurrences(issue):
    yield issue.chapter, issue.loc, issue.target or issue.source
    for e in issue.examples or []:
        yield e.get("chapter", ""), e.get("loc", ""), e.get("target", "") or e.get("source", "")


def problems_by_chapter(issues, level: str = "high") -> dict[str, list[tuple[str, str]]]:
    """{chapter name: [(code, preview)]} for findings worth a retranslation at or above `level`."""
    worst = SEV.get(level, 0)
    out: dict[str, list[tuple[str, str]]] = {}
    for i in issues:
        bucket = buckets.resolve(i)
        if bucket == buckets.DIAGNOSTIC or (bucket == buckets.CANDIDATE and i.verdict not in buckets.KEPT):
            continue
        codes = [i.code] + [a["code"] for a in getattr(i, "also", []) or []]
        if not any(c in RETRANSLATE for c in codes) or SEV.get(i.severity, 9) > worst:
            continue
        code = next(c for c in codes if c in RETRANSLATE)
        for chapter, loc, text in _occurrences(i):
            if chapter:
                where = loc if re.match(r"\s*(?:¶|EN\b|target\b)", loc or "") else ""   # not "3× in 2 chapters"
                preview = (f"{where}: " if where else "") + i.message + (f" | {text}" if text else "")
                out.setdefault(chapter, []).append((code, re.sub(r"\s+", " ", preview)[:300]))
    return out


def _key_for(ch: Chapter, entries: dict) -> str | None:
    """The progress entry of a NovelQA chapter: exact when it was read from the folder, else by chapter number
    (only when exactly one entry has that number) or by output file name."""
    meta = getattr(ch, "meta", None) or {}
    if meta.get("glossarion_key") in entries:
        return meta["glossarion_key"]
    stem = _stem(ch.name)
    for field in ("output_file", "original_basename"):
        hits = [k for k, e in entries.items() if isinstance(e, dict) and e.get("status") != "merged"
                and e.get(field) and _stem(e[field]) == stem]
        if len(hits) == 1:
            return hits[0]
    nums = re.findall(r"\d+", ch.name)
    if nums:
        n = float(nums[-1])
        hits = [k for k, e in entries.items() if isinstance(e, dict) and _num(e.get("actual_num")) == n
                and e.get("status") != "merged"]
        if len(hits) == 1:
            return hits[0]
    return None


def plan(folder, chapters, issues, level: str = "high") -> list[dict]:
    """What marking would do: one row per chapter with problems."""
    entries = _read_json(progress_path(folder)).get("chapters", {})
    by_name = {ch.name: ch for ch in chapters}
    rows = []
    for name, problems in problems_by_chapter(issues, level).items():
        ch = by_name.get(name)
        key = _key_for(ch, entries) if ch else None
        status = entries.get(key, {}).get("status") if key else None
        if key is None:
            action = "skip: no matching chapter in translation_progress.json"
        elif status != DONE:
            action = f"skip: Glossarion status is “{status}” (only completed chapters are marked)"
        else:
            action = "mark"
        rows.append({"chapter": name, "key": key, "status": status, "action": action, "problems": problems})
    rows.sort(key=lambda r: (r["action"] != "mark", r["chapter"]))
    return rows


def write_preview(rows: list[dict], out_dir: Path, folder, applied: bool) -> Path:
    path = Path(out_dir) / "glossarion_marks.txt"
    marked = [r for r in rows if r["action"] == "mark"]
    lines = [f"NovelQA → Glossarion ({progress_path(folder)})",
             f"Written {datetime.now():%Y-%m-%d %H:%M}",
             (f"{len(marked)} chapter(s) MARKED qa_failed - Glossarion retranslates them on its next run."
              if applied else
              f"{len(marked)} chapter(s) WOULD be marked qa_failed (nothing was changed - tick “Mark chapters "
              f"for retranslation in Glossarion” / use --glossarion-mark to do it)."), ""]
    for r in rows:
        lines.append(f"{r['chapter']}  [{r['key'] or '?'}]  {r['action']}")
        for code, preview in r["problems"][:6]:
            lines.append(f"    - {code}: {preview}")
        if len(r["problems"]) > 6:
            lines.append(f"    … and {len(r['problems']) - 6} more")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _backup(path: Path) -> Path:
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    backup, n = path.with_name(f"{path.name}.novelqa-{stamp}.bak"), 1
    while backup.exists():                   # never overwrite an earlier backup
        n += 1
        backup = path.with_name(f"{path.name}.novelqa-{stamp}-{n}.bak")
    shutil.copy2(path, backup)
    return backup


def _save(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".novelqa-tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)                   # all or nothing: never a half-written progress file


def apply(folder, rows: list[dict], log=None) -> tuple[int, Path | None]:
    """Mark the rows' chapters qa_failed (re-reading the progress file first). Returns (count, backup)."""
    todo = [r for r in rows if r["action"] == "mark"]
    if not todo:
        return 0, None
    path = progress_path(folder)
    if time.time() - path.stat().st_mtime < 30 and log:
        log("Glossarion: translation_progress.json changed less than 30 s ago - if Glossarion is translating, "
            "stop it first, or it may overwrite these marks.")
    prog = _read_json(path)
    entries = prog.get("chapters", {})
    backup = _backup(path)
    now = time.time()
    marked = 0
    for r in todo:
        e = entries.get(r["key"])
        if not isinstance(e, dict) or e.get("status") != DONE:
            continue                         # changed since the plan was made: leave it
        codes = [f"NovelQA_{code}" for code in dict.fromkeys(c for c, _ in r["problems"])]
        previews = {}
        for code, preview in r["problems"]:
            previews.setdefault(f"NovelQA_{code}", preview)
        targets = [e] + [s for k, s in entries.items() if k != r["key"] and isinstance(s, dict)
                         and s.get("output_file") == e.get("output_file") and s.get("status") == DONE]
        targets += [c for c in _merged_children(r["key"], e, entries) if all(c is not t for t in targets)]
        for t in targets:
            t["novelqa_previous_status"] = t.get("status")
            t["status"] = "qa_failed"
            t["qa_issues"] = True
            t["qa_timestamp"] = now
            t["qa_issues_found"] = codes
            t["qa_issue_previews"] = previews
            t.setdefault("duplicate_confidence", 0)
            t["novelqa_marked"] = now
        marked += 1
    _save(path, prog)
    if log:
        log(f"Glossarion: marked {marked} chapter(s) qa_failed in {path.name} (backup: {backup.name}). Glossarion "
            f"retranslates them on its next run; --glossarion-unmark (or “Undo NovelQA marks”) puts them back.")
    return marked, backup


def unmark(folder, log=None) -> tuple[int, Path | None]:
    """Put chapters NovelQA marked (and that are still qa_failed) back the way they were."""
    path = progress_path(folder)
    prog = _read_json(path)
    entries = prog.get("chapters", {})
    hits = [e for e in entries.values() if isinstance(e, dict) and e.get("novelqa_marked")
            and e.get("status") == "qa_failed"]
    stale = [e for e in entries.values() if isinstance(e, dict) and e.get("novelqa_marked")
             and e.get("status") != "qa_failed"]
    if not hits and not stale:
        if log:
            log("Glossarion: no chapters marked by NovelQA.")
        return 0, None
    backup = _backup(path)
    restored = 0
    for e in hits:
        before = e.get("novelqa_previous_status") or DONE
        if e.get("output_file") and (path.parent / e["output_file"]).is_file():
            e["status"] = before             # completed, or merged for a chapter merged into a marked one
            restored += before == DONE
        e["qa_issues"] = False
        e["qa_issues_found"] = []
        e["qa_issue_previews"] = {}
        e.pop("novelqa_marked", None)
        e.pop("novelqa_previous_status", None)
    for e in stale:                          # already retranslated by Glossarion: only drop the tags
        e.pop("novelqa_marked", None)
        e.pop("novelqa_previous_status", None)
    _save(path, prog)
    if log:
        log(f"Glossarion: {restored} chapter(s) put back to completed"
            + (f", {len(hits) - restored} merged chapter(s) back to merged" if len(hits) > restored else "")
            + (f"; {len(stale)} already retranslated by Glossarion were left as they are" if stale else "")
            + f" (backup: {backup.name}).")
    return restored, backup
