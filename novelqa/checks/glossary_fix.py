"""Fix romanized glossary translations with the AI, keeping names; write a corrected glossary in the
original format, a change list, and findings for every place the old romanization is used.

Candidates come from the romanization check: TERMS entries whose translation romanizes the source
(마기 = "Demonic Qi") and romanized honorifics attached to names ("Ban-nim"). Character names are never
sent. The model sees each entry's description and decides per entry: keep (a proper name - person,
place, school, family, currency ... - or the established English term) or fix (translate the
romanized words only, in the glossary's own style).
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path

from ..glossary import LINE_RE, RAW_KEYS, TR_KEYS
from ..model import GlossaryEntry, Issue, Project
from ..text import CJK_RE, snippet
from .ai_refine import AIConfig, _Client, _parse, require_key
from .common import Occurrences, pair_label
from .. import pinyin, prompts
from .romanization import knowledge_of, romanized_glossary

CHECK = "romanization"
BATCH = 25


def candidates(project: Project) -> list[dict]:
    """[{entry, words, why}] - romanized TERMS entries and romanized honorifics; names are left alone."""
    by_entry: dict[int, dict] = {}
    for f in romanized_glossary(project):
        e = f["entry"]
        if e.is_character and f["code"] != "glossary-honorific":
            continue
        c = by_entry.setdefault(id(e), {"entry": e, "words": [], "why": []})
        if f["word"] not in c["words"]:
            c["words"].append(f["word"])
            c["why"].append(f["why"])
    return list(by_entry.values())


GLOSSARY_FORMAT = """Reply with JSON only:
{"entries": [{"id": "<id>", "action": "keep" or "fix", "translation": "<the full English entry>",
  "reason": "<short>"}]}
Return one entry for every id."""


def _system(lang: str, style: str, prompts_dir=None) -> str:
    return prompts.render("glossary_fix", lang, style, prompts_dir) + "\n\n" + GLOSSARY_FORMAT


def _user(lang: str, items: list[dict], examples: list[GlossaryEntry]) -> str:
    parts = []
    if examples:
        parts.append("Example entries that are already fine:\n" +
                     "\n".join(f"- {e.raw} = {e.target}" for e in examples))
    lines = []
    for it in items:
        e = it["entry"]
        kind = "character" if e.is_character else (e.section or "term")
        line = f"[{it['id']}] {e.raw} = {e.target}  ({kind}; romanized: {', '.join(it['words'])})"
        if e.description:
            line += f"\n    description: {e.description[:400]}"
        lines.append(line)
    parts.append("Entries to check:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def run(project: Project, cfg: AIConfig) -> tuple[list[dict], list[Issue]]:
    """Returns (changes, issues). changes: [{entry, old, new, reason}]."""
    cfg.resolve()
    cands = candidates(project)
    for n, c in enumerate(cands, 1):
        c["id"] = str(n)
    batches = [cands[i:i + BATCH] for i in range(0, len(cands), BATCH)]
    print(f"Glossary fix: {len(cands)} romanized entr{'y' if len(cands) == 1 else 'ies'} to check "
          f"(names are skipped) in {len(batches)} request(s), model {cfg.model}.", file=sys.stderr)
    if cfg.dry_run or not cands:
        return [], []
    require_key(cfg)
    flagged = {id(c["entry"]) for c in cands}
    examples = [e for e in project.glossary if not e.is_character and id(e) not in flagged
                and e.target and not CJK_RE.search(e.target)][:20]
    client = _Client(cfg)
    system = _system(project.lang, cfg.style_guide, cfg.prompts_dir)
    answers: dict[str, dict] = {}
    from .. import progress

    def work(batch) -> dict[str, dict]:
        got: dict[str, dict] = {}
        todo = batch
        for _attempt in range(3):
            content, _ = client.chat(system, _user(project.lang, todo, examples), "glossary fix")
            wanted = {it["id"] for it in todo}
            for r in _parse(content):
                rid = str(r.get("id", "")).strip("[] ")
                if rid in wanted:
                    got[rid] = r
            todo = [it for it in batch if it["id"] not in got]
            if not todo:
                break
        return got

    stopped = ""
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:   # AI settings: Parallel calls
        futures = [pool.submit(work, batch) for batch in batches]
        progress.report("Glossary fix", 0, len(batches))
        for done, fut in enumerate(as_completed(futures), 1):
            if progress.stop_requested():
                for other in futures:
                    other.cancel()
            try:
                answers.update(fut.result())
            except (RuntimeError, CancelledError) as e:
                stopped = stopped or str(e) or "stopped"
            progress.report("Glossary fix", done, len(batches))
    if stopped:
        print(f"  Glossary fix stopped ({stopped}): using the {len(answers)} answer(s) received", file=sys.stderr)

    changes = []
    kb = knowledge_of(project)
    for c in cands:
        r = answers.get(c["id"])
        if r and str(r.get("action", "")).lower() == "keep":
            for w in c["words"]:                      # a name or an accepted term: stop flagging it
                if " " not in w and "-" not in w:
                    kb.accept(w, reason=str(r.get("reason", "")))
        if not r or str(r.get("action", "")).lower() != "fix":
            continue
        new = re.sub(r"\s+", " ", str(r.get("translation", ""))).strip()
        e = c["entry"]
        if not new or new == e.target or CJK_RE.search(new):
            continue
        changes.append({"entry": e, "old": e.target, "new": new, "words": c["words"],
                        "reason": str(r.get("reason", "")).strip()})
        for w in c["words"]:
            # remember multi-syllable romanizations (shixiong, naegong); a lone pinyin syllable is too ambiguous
            if w.lower() not in new.lower() and (project.lang == "ko" or len(pinyin.parse(w) or ()) != 1):
                kb.learn(w, meaning=f"{new} (in “{e.target}”)", example=e.raw)
    cfg.stats["glossary_checked"] = len(cands)
    cfg.stats["glossary_fixed"] = len(changes)
    return changes, _usage_issues(project, changes)


def _usage_issues(project: Project, changes: list[dict]) -> list[Issue]:
    """One finding per fixed entry, with every line of the translation that still uses the old form."""
    issues = []
    for ch in changes:
        e = ch["entry"]
        forms = sorted({ch["old"], *ch["words"]}, key=len, reverse=True)
        rx = re.compile(r"(?<![A-Za-z])(?:" + "|".join(re.escape(f) for f in forms) + r")(?![A-Za-z])", re.I)
        occ = Occurrences()
        for chap in project.chapters:
            pair_of = {j: k for k, (_, ti) in enumerate(chap.pairs) for j in ti}
            for j, seg in enumerate(chap.target):
                m = rx.search(seg.text)
                if not m:
                    continue
                k = pair_of.get(j)
                src = " ".join(chap.source[i].text for i in chap.pairs[k][0]) if k is not None else ""
                loc = pair_label(chap, k) if k is not None else f"target ¶{j + 1}"
                occ.add(chap.name, loc, snippet(src), snippet(seg.text, m.group(0)), [m.group(0)])
        msg = (f"Glossary fixed: {e.raw} = “{ch['old']}” → “{ch['new']}”"
               + (f" ({ch['reason']})" if ch["reason"] else "") + ". ")
        if occ.count:
            issues.append(occ.to_issue(CHECK, "glossary-fix", "medium",
                                       msg + f"The old form is used {occ.count}× in the translation.",
                                       suggestion=f"Replace “{ch['old']}” with “{ch['new']}”."))
        else:
            issues.append(Issue(CHECK, "glossary-fix", "info", msg + "The old form is not used in these chapters.",
                                chapter="(glossary)", loc=f"glossary line {e.line}", source=e.raw,
                                target=ch["new"]))
    return issues


# ---------------------------------------------------------------------------------------------
# Writing the corrected glossary in the same format as the original

def write_fixed(src_path: str | Path, changes: list[dict], out_dir: Path, out_path: Path | None = None,
                log: bool = True) -> tuple[Path, Path | None]:
    src_path = Path(src_path)
    raw_bytes = src_path.read_bytes()
    bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    by_line = {c["entry"].line: c for c in changes}
    suffix = src_path.suffix or ".txt"
    out = Path(out_path) if out_path else out_dir / f"{src_path.stem}_fixed{suffix}"

    if suffix.lower() == ".json":
        data = json.loads(text)
        new_by_raw = {c["entry"].raw: (c["old"], c["new"]) for c in changes}
        _fix_json(data, new_by_raw)
        fixed = json.dumps(data, ensure_ascii=False, indent=2)
    elif any(LINE_RE.match(l) for l in text.splitlines()[:50]):
        lines = text.splitlines(keepends=True)
        for n, c in by_line.items():
            if 1 <= n <= len(lines):
                line = lines[n - 1]
                i = line.find(" = ")
                if i >= 0 and c["old"] in line[i:]:
                    lines[n - 1] = line[:i] + line[i:].replace(c["old"], c["new"], 1)
        fixed = "".join(lines)
    else:
        fixed = _fix_csv(text, by_line)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((b"\xef\xbb\xbf" if bom else b"") + fixed.encode("utf-8"))
    if not log:
        return out, None
    log = out_dir / "glossary_changes.csv"
    with log.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["line", "raw", "old translation", "new translation", "reason"])
        for c in sorted(changes, key=lambda c: c["entry"].line):
            w.writerow([c["entry"].line, c["entry"].raw, c["old"], c["new"], c["reason"]])
    return out, log


def _fix_csv(text: str, by_line: dict[int, dict]) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",\t;|")
    except csv.Error:
        dialect = csv.excel_tab if text[:4096].count("\t") > text[:4096].count(",") else csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    header = [h.strip().lower() for h in rows[0]] if rows else []
    col = next((header.index(k) for k in TR_KEYS if k in header), None) \
        if any(h in RAW_KEYS for h in header) else 1
    for n, c in by_line.items():
        if col is not None and 1 <= n <= len(rows) and col < len(rows[n - 1]) \
                and rows[n - 1][col].strip() == c["old"]:
            rows[n - 1][col] = c["new"]
    buf = io.StringIO()
    csv.writer(buf, delimiter=dialect.delimiter, lineterminator="\r\n" if "\r\n" in text else "\n").writerows(rows)
    return buf.getvalue()


def _fix_json(data, new_by_raw: dict[str, tuple[str, str]]) -> None:
    if isinstance(data, dict):
        for k, v in list(data.items()):
            if isinstance(v, str) and k in new_by_raw and v == new_by_raw[k][0]:
                data[k] = new_by_raw[k][1]
            elif isinstance(v, (list, dict)):
                _fix_json(v, new_by_raw)
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                raw = next((str(item[k]) for k in item if k.lower() in RAW_KEYS), None)
                if raw in new_by_raw:
                    for k in item:
                        if k.lower() in TR_KEYS and item[k] == new_by_raw[raw][0]:
                            item[k] = new_by_raw[raw][1]
                else:
                    _fix_json(item, new_by_raw)
