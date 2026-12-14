"""Second system: apply the AI review's fixes to the translation - after the AI thinks again about each one.

1. The fixes come from this run's AI review, or from an earlier run's ai_review.jsonl (report folder).
2. Think again (default on): every proposed change goes back to the AI with the source, the line, the lines
   around it and the glossary. For each change it decides keep, drop (not needed or wrong) or revise. Only
   kept and revised changes are applied; fixes that would remove a glossary term are never applied.
3. Only "safe" changes are made by default: glossary, romanization, omissions, spelling, punctuation, grammar,
   serious mistranslations and pronoun changes the source backs up (glossary gender of the line's subject).
   Style, fluency, tense, consistency, removed additions, minor mistranslations and unsupported pronoun changes
   are "review" changes: listed in the changes file, made only with apply_review (--apply-review-fixes).
4. The fixes are put into the translated EPUB (formatting and illustrations kept) and a clean EPUB is written
   (see epub_out.py), together with <name>_changes.txt listing every applied change, every fix that was
   dropped and anything that could not be placed.
"""
from __future__ import annotations

import difflib
import html
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import prompts
from .checks.ai_refine import (AIConfig, GLOSSARY_RULE, LANG_NAMES, _Client, apply_changes, ask_ids, find_span,
                               require_key, _code)
from .align import UNCERTAIN
from .copies import _heading_number
from .entities import character_index, gender_conflict, gender_supported
from .epub_out import Book, BookChapter, Block, chapter_number_of, clean_inline_html
from .loaders import _clean_inline
from .model import Segment

RECHECK_FORMAT = """Reply with JSON only:
{"lines": [{"id": "<id>", "decisions": [{"n": <change number>, "verdict": "keep" or "drop" or "revise",
    "replacement": "<the new words - only for revise>", "reason": "<short>"}],
  "final": "<the final English line with only the kept and revised changes; for an addition: the English to add,
            or empty if it is dropped>"}]}
Return one entry for every id. For an addition there is one change, number 1."""
RECHECK_FORMAT_COMPACT = """Reply with JSON only - short, to keep the answer cheap:
{"lines": [{"id": "<id>", "decisions": [{"n": <change number>, "verdict": "keep" or "drop" or "revise",
    "replacement": "<the new words - only for revise>", "reason": "<a few words>"}],
  "final": "<only for an addition: the English to add>"}]}
Return one entry for every id; do not write out the line (the program applies the kept and revised changes).
For an addition there is one change, number 1."""


@dataclass
class Fix:
    id: str
    chapter: str
    loc: str
    source: str
    original: str                     # the English line as reviewed ("" for an addition)
    proposed: str                     # the corrected line, or the English to add
    changes: list[dict]
    targets: list[int]                # paragraph numbers (0-based) of the line in the chapter
    insert_after: int | None = None   # additions: the paragraph they follow (-1 = start of the chapter)
    after_text: str = ""
    kind: str = "edit"                # edit | insert
    # filled in while applying
    status: str = ""                  # applied | dropped | not-applied
    final: str = ""
    notes: list[str] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    held: list[dict] = field(default_factory=list)      # review changes not made (apply_review is off)
    block: int | None = None          # where it goes in the book chapter
    book_chapter: int | None = None
    pair_conf: float = 1.0            # how sure the line pairing was (align.pair_confidence)
    program: list[dict] = field(default_factory=list)   # glossary spellings fixed by the program: never asked again


def load_records(source) -> list[dict]:
    """Records from a list (this run) or an ai_review.jsonl file / the report folder holding it."""
    if isinstance(source, list):
        return source
    p = Path(source)
    if p.is_dir():
        p = p / "ai_review.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"No AI review found at {p} - run the AI review first (it writes ai_review.jsonl).")
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def fixes_from_records(records: list[dict]) -> list[Fix]:
    fixes = []
    for r in records:
        if r.get("verdict") == "fix" and not r.get("corrected") and _removes_line(r):
            fixes.append(Fix(f"F{len(fixes) + 1}", r["chapter"], r.get("loc", ""), r.get("source", ""),
                             r.get("translation", ""), "", list(r.get("changes", [])), list(r.get("targets", []))))
        elif r.get("verdict") == "fix" and r.get("corrected"):
            fixes.append(Fix(f"F{len(fixes) + 1}", r["chapter"], r.get("loc", ""), r.get("source", ""),
                             r.get("translation", ""), r["corrected"], list(r.get("changes", [])),
                             list(r.get("targets", []))))
        elif r.get("verdict") == "missing" and r.get("corrected"):
            fixes.append(Fix(f"F{len(fixes) + 1}", r["chapter"], r.get("loc", ""), r.get("source", ""), "",
                             r["corrected"], list(r.get("changes", [])), [], r.get("insert_after"),
                             r.get("after_text", ""), kind="insert"))
        else:
            continue
        conf = r.get("pair_conf")
        fixes[-1].pair_conf = 1.0 if conf is None else float(conf)
    return fixes


def _removes_line(r: dict) -> bool:
    """The review removes the whole English line (a paragraph the source does not have)."""
    line = _norm(r.get("translation", ""))
    return bool(line) and any(c.get("type") == "addition" and not c.get("replacement") and
                              _norm(c.get("original", "")) == line for c in r.get("changes", []))


# ---------------------------------------------------------------------------------------------
# Safe and review changes

SAFE_TYPES = {"glossary", "romanization", "omission", "spelling", "punctuation", "grammar"}
# changes that rely on knowing which source line an English line translates
PAIRING_TYPES = {"mistranslation", "omission", "compression", "addition", "pronoun", "glossary", "romanization",
                 "consistency"}
SAFE_IF_SERIOUS = {"mistranslation", "compression"}


def change_tier(c: dict, source: str, people, auto_medium: bool = True) -> str:
    """'safe' (made by default) or 'review' (listed; made only when asked). auto_medium off: only
    high-severity mistranslations and compressions are made on their own."""
    typ, sev = c.get("type", "style"), c.get("severity", "low")
    old, new = c.get("original", ""), c.get("replacement", "")
    if c.get("unsure") and c.get("origin") != "program":
        return "review"                 # kept without the reviewer being sure (high recall, second check "plausible")
    if old != new and _heading_number(source) is not None and re.sub(r"\d+", "#", old) == re.sub(r"\d+", "#", new):
        return "review"                 # renumbering a chapter title: your numbering may differ from the raw's
    if typ == "pronoun":
        return "safe" if gender_supported(source, c.get("original", ""), c.get("replacement", ""), people) \
            else "review"
    if typ == "duplicate":
        return "safe" if c.get("exact") else "review"       # word-for-word repeat / a second wording
    if typ in SAFE_TYPES:
        return "safe"
    if typ in SAFE_IF_SERIOUS and (sev == "high" or (sev == "medium" and auto_medium)):
        return "safe"
    return "review"


def repeat_fixes(qa_chapters, first_id: int = 1) -> list[Fix]:
    """Removal fixes for paragraphs translated twice (copies.find_repeats): word-for-word repeats are safe,
    a second wording of the same content is a review change."""
    from .copies import find_copy, find_repeats
    if not qa_chapters:
        return []
    copies = {}
    for ch in qa_chapters:
        a = find_copy(ch.source) if ch.source else None
        b = find_copy(ch.target) if ch.target else None
        if a is not None or b is not None:
            copies[ch.name] = (a, b)
    by_name = {ch.name: ch for ch in qa_chapters}
    out = []
    for r in find_repeats(qa_chapters, copies):
        ch = by_name[r["chapter"]]
        for j, i, sim, same in r["paragraphs"]:
            text = ch.target[j].text
            where = f"the previous chapter's end" if i < 0 else f"¶{i + 1}"
            if same:
                reason = f"word-for-word repeat of {where}"
            elif sim:
                reason = f"second translation of {where} ({sim:.0%} alike) - the source says it once"
            else:
                reason = f"inside a passage translated twice (its first version is around {where})"
            out.append(Fix(f"D{first_id + len(out)}", ch.name, f"target ¶{j + 1}", "", text, "",
                           [{"type": "duplicate", "severity": "high" if same else "medium", "original": text,
                             "replacement": "", "reason": reason, "exact": same}], [j]))
    return out


def artifact_fixes(qa_chapters, first_id: int = 1) -> list[Fix]:
    """Removal fixes for paragraphs that are nothing but an AI note or a website ad (safe)."""
    from .checks.artifacts import PATTERNS
    rules = [(code, rx) for code, _sev, rx, _m, _s in PATTERNS if code in ("ai-note", "site-ad")]
    out = []
    for ch in qa_chapters or []:
        src_of = {j: si for si, ti in ch.pairs for j in ti}
        for j, seg in enumerate(ch.target):
            text = seg.text.strip()
            if not text or len(text) > 240:
                continue
            src = " ".join(ch.source[i].text for i in src_of.get(j, []))
            for code, rx in rules:
                m = rx.search(text)
                if not m or rx.search(src):
                    continue
                whole = code == "site-ad" or (text[:1] in "[(（【" and text[-1:] in "])）】")
                if whole:
                    out.append(Fix(f"A{first_id + len(out)}", ch.name, f"target ¶{j + 1}", src, text, "",
                                   [{"type": "duplicate", "severity": "high", "original": text, "replacement": "",
                                     "reason": "an AI note, not part of the story" if code == "ai-note" else
                                     "a website advertisement", "exact": True}], [j]))
                    break
    return out


def _kept_patterns(keep_words) -> list[tuple[str, str, re.Pattern]]:
    return [(w, w.lower(), re.compile(rf"(?<![\w'-]){re.escape(w)}(?![\w'-])", re.I)) for w in keep_words or ()]


def _drops_kept_word(c: dict, keep) -> str:
    """The word from your romanization list (policy skip) this change would translate away, or ''.
    keep: _kept_patterns(...)."""
    old, new = c.get("original", ""), c.get("replacement", "")
    low = old.lower()
    for w, wl, rx in keep:
        if wl in low and rx.search(old) and not rx.search(new):
            return w
    return ""


def hold_review_changes(fixes: list[Fix], entries=None, apply_review: bool = False, keep_words=None,
                        pairing_safety: bool = True, auto_medium: bool = True) -> None:
    """Keep only the safe changes of every fix that is going in, unless apply_review is on. Your lists come
    first: a change that translates a word your romanization list keeps (policy skip) is never made on its
    own, whatever the AI said. Removing a paragraph only because it looks like a second wording of another one
    is never made on its own either (apply_review included): only word-for-word repeats are."""
    people = character_index(entries)
    keep = _kept_patterns(keep_words)
    for f in fixes:
        if f.status != "applied":
            continue
        tiers = [change_tier(c, f.source, people, auto_medium) for c in f.changes] or ["safe"]
        forced = [_drops_kept_word(c, keep) for c in f.changes]
        for n, kept in enumerate(forced):
            if kept:
                tiers[n] = "review"
                f.notes.append(f"your romanization list keeps “{kept}”: change {n + 1} left for your review")
        for n, c in enumerate(f.changes):                   # a second wording may be the better translation
            if c.get("type") == "duplicate" and not c.get("exact") and not forced[n]:
                forced[n] = "a second wording"
                tiers[n] = "review"
                f.notes.append(f"a second wording of a paragraph is never removed on its own: change {n + 1} left "
                               f"for your review")
        if pairing_safety and not apply_review and f.pair_conf < UNCERTAIN and f.kind == "edit":
            unsure = [t == "safe" and c.get("type") in PAIRING_TYPES and c.get("origin") != "program"
                      for c, t in zip(f.changes, tiers)]
            if any(unsure):
                tiers = ["review" if u else t for u, t in zip(unsure, tiers)]
                f.notes.append(f"line pairing uncertain here ({f.pair_conf:.2f}): source-based changes left for "
                               f"your review")
        if f.kind == "edit" and not f.final and not all(c.get("type") == "duplicate" for c in f.changes):
            tiers = ["review"] * len(tiers)                     # removing a whole paragraph
        if all(t == "safe" for t in tiers) or (apply_review and not any(forced)):
            continue
        if apply_review:                                    # only your list's words and second wordings are held back
            tiers = ["review" if x else "safe" for x in forced]
        safe = [c for c, t in zip(f.changes, tiers) if t == "safe"]
        held = [c for c, t in zip(f.changes, tiers) if t == "review"]
        rebuilt = apply_changes(f.original, [dict(c, span=find_span(c.get("original", ""), f.original))
                                             for c in safe]) if safe and f.kind == "edit" else f.original
        if f.kind != "edit" or rebuilt == f.original:
            f.status, f.held = "review", list(f.changes)
            continue
        f.final, f.changes, f.held = rebuilt, safe, held


# ---------------------------------------------------------------------------------------------
# Finding the place in the book

def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip().lower()


def _number_of_name(name: str) -> int | None:
    nums = re.findall(r"\d+", name)
    return int(nums[-1]) if nums else None


def match_chapters(book: Book, names: list[str], qa_chapters=None) -> dict[str, int]:
    """Review chapter name -> index in book.chapters: same name, else the same chapter number."""
    out = {}
    by_name = {c.name: i for i, c in enumerate(book.chapters)}
    for n in names:
        if n in by_name:
            out[n] = by_name[n]
        stem = re.sub(r"(\.x?html?)?(\.sdlxliff|\.xliff|\.xlf)?$", "", n, flags=re.I)
        if n not in out and stem in by_name:
            out[n] = by_name[stem]
    rest = [n for n in names if n not in out]
    if rest:
        qa = {c.name: c for c in qa_chapters or []}

        def number_qa(n):
            ch = qa.get(n)
            num = chapter_number_of(ch.target) if ch is not None and ch.target else None
            return num if num is not None else _number_of_name(n)

        def number_book(c: BookChapter):
            segs = [Segment(i, b.text, b.kind) for i, b in enumerate(c.blocks) if b.kind != "img"]
            num = chapter_number_of(segs)
            return num if num is not None else _number_of_name(c.name)

        book_numbers = {}
        for i, c in enumerate(book.chapters):
            num = number_book(c)
            if num is not None:
                book_numbers.setdefault(num, i)
        for n in rest:
            num = number_qa(n)
            if num is not None and num in book_numbers:
                out[n] = book_numbers[num]
    return out


def locate(ch: BookChapter, fix: Fix, used: set[int]) -> int | None:
    """Block index for an edit (the line with the reviewed text) or the anchor block of an addition."""
    text_idx = ch.text_blocks()
    want = _norm(fix.original if fix.kind == "edit" else fix.after_text)
    pos = fix.targets[0] if fix.kind == "edit" and fix.targets else (fix.insert_after if fix.kind == "insert"
                                                                       else None)
    if fix.kind == "insert" and not want:
        if pos is not None and pos < 0:
            return -1
        return text_idx[pos] if pos is not None and 0 <= pos < len(text_idx) else None
    if pos is not None and 0 <= pos < len(text_idx) and _norm(ch.blocks[text_idx[pos]].text) == want:
        return text_idx[pos]
    exact = [b for b in text_idx if _norm(ch.blocks[b].text) == want and b not in used]
    if exact:
        if pos is not None and 0 <= pos < len(text_idx):
            return min(exact, key=lambda b: abs(b - text_idx[pos]))
        return exact[0]
    best, score = None, 0.0
    lo, hi = (0, len(text_idx)) if pos is None else (max(0, pos - 15), min(len(text_idx), pos + 16))
    for t in text_idx[lo:hi]:
        r = difflib.SequenceMatcher(None, _norm(ch.blocks[t].text), want, autojunk=False).ratio()
        if r > score:
            best, score = t, r
    return best if score >= 0.92 else None


# ---------------------------------------------------------------------------------------------
# Thinking again

def _neighbours(ch: BookChapter, block: int) -> tuple[str, str]:
    text_idx = ch.text_blocks()
    if block < 0:
        return "", ch.blocks[text_idx[0]].text if text_idx else ""
    i = text_idx.index(block) if block in text_idx else -1
    before = ch.blocks[text_idx[i - 1]].text if i > 0 else ""
    after = ch.blocks[text_idx[i + 1]].text if 0 <= i < len(text_idx) - 1 else ""
    return before, after


def recheck_user(lang: str, glossary_lines: list[str], items: list[dict]) -> str:
    code = _code(lang)
    parts = []
    if glossary_lines:
        parts.append(GLOSSARY_RULE + ":\n" + "\n".join(glossary_lines))
    blocks = []
    for it in items:
        fx: Fix = it["fix"]
        lines = [f"[{it['id']}] {fx.chapter} {fx.loc}", f"{code}: {fx.source or '(not available)'}"]
        if it["before"]:
            lines.append(f"English before: {it['before']}")
        if fx.kind == "insert":
            lines.append(f"Proposed addition (after the line before): {fx.proposed}")
            reason = fx.changes[0].get("reason", "") if fx.changes else ""
            lines.append(f"1. (omission) add “{fx.proposed}” - {reason or 'not translated anywhere'}")
        else:
            lines.append(f"English line: {fx.original}")
            lines.append("Proposed changes:")
            lines += [f"{n}. ({c.get('type', 'style')}) “{c.get('original', '')}” → “{c.get('replacement', '')}” - "
                      f"{c.get('reason', '')}" for n, c in enumerate(fx.changes, 1)]
            lines.append(f"Proposed line: {fx.proposed}")
        if it["after"]:
            lines.append(f"English after: {it['after']}")
        if it.get("reference"):
            lines.append(f"Reference translation by another translator (for meaning only): {it['reference']}")
        blocks.append("\n".join(lines))
    parts.append("Fixes to think about again:\n" + "\n\n".join(blocks))
    return "\n\n".join(parts)


def recheck(fixes: list[Fix], book: Book, lang: str, cfg: AIConfig, index=None, entries=None,
            reference=None, batch: int = 8) -> None:
    """Ask the AI to keep, drop or revise every change of the fixes that were placed in the book."""
    cfg.resolve()
    for f in fixes:
        if f.block is None or f.status or f.kind != "edit":
            continue
        f.program = [c for c in f.changes if c.get("origin") == "program"]
        if f.program and len(f.program) == len(f.changes):
            # only glossary spellings the program proved wrong: nothing for the AI to think about
            f.final, f.status = f.proposed, "applied"
            _glossary_guard(f, index, entries)
        elif f.program:
            f.changes = [c for c in f.changes if c.get("origin") != "program"]
    todo = [f for f in fixes if f.block is not None and not f.status]
    system = prompts.render("recheck", lang, cfg.style_guide, cfg.prompts_dir) + "\n\n" + (
        RECHECK_FORMAT if getattr(cfg, "answers", "compact") == "full" else RECHECK_FORMAT_COMPACT)
    cfg.stats.update(recheck_fixes=len(todo), recheck_requests=(len(todo) + batch - 1) // batch)
    print(f"Thinking again about {len(todo)} fix(es) in {cfg.stats['recheck_requests']} request(s) "
          f"(model {cfg.model}).", file=sys.stderr)
    if cfg.dry_run or not todo:
        return
    require_key(cfg)
    client = _Client(cfg)
    groups: list[list[Fix]] = []
    for f in todo:
        if groups and groups[-1][0].chapter == f.chapter and len(groups[-1]) < batch:
            groups[-1].append(f)
        else:
            groups.append([f])
    from concurrent.futures import ThreadPoolExecutor
    errors = []

    from . import progress
    done = [0]

    def work(group: list[Fix]):
        progress.set_label(group[0].chapter if group else "")
        items = []
        for f in group:
            ch = book.chapters[f.book_chapter]
            before, after = _neighbours(ch, f.block)
            if f.kind == "insert":
                before, after = (ch.blocks[f.block].text if f.block >= 0 else ""), _neighbours(ch, f.block)[1]
            ref = reference(f) if reference else ""
            items.append({"id": f.id, "fix": f, "before": before, "after": after, "reference": ref})
        gl = []
        if index is not None and entries:
            ids = set()
            people = character_index(entries)
            for f in group:
                ids |= set(index.source_ids(f.source)) | set(people.find(f.source) if people else ())
            gl = [f"- {entries[i].raw} = {entries[i].target}" + (f" ({entries[i].gender})" if entries[i].gender else "")
                  for i in sorted(ids, key=lambda i: (-len(entries[i].raw), i))]
        answers, _ = ask_ids(client, system, lambda todo_: recheck_user(lang, gl, todo_), items, what="think again")
        for it in items:
            decide(it["fix"], answers.get(it["id"]), index, entries)
            _add_program(it["fix"])

    progress.report("Thinking again about the fixes", 0, len(groups))
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers or 1)) as pool:
        for fut in [pool.submit(work, g) for g in groups]:
            try:
                fut.result()
            except RuntimeError as e:
                errors.append(str(e))
            done[0] += 1
            progress.report("Thinking again about the fixes", done[0], len(groups))
    if errors:
        cfg.stats["recheck_errors"] = len(errors)
        print(f"Thinking again: {len(errors)} request(s) failed, first error: {errors[0]}", file=sys.stderr)
        for f in todo:
            if not f.status and not f.decisions:
                f.status, f.notes = "not-applied", f.notes + ["the AI could not be asked to think again (error)"]


def decide(f: Fix, answer: dict | None, index=None, entries=None) -> None:
    if answer is None:
        f.status = "not-applied"
        f.notes.append("no answer when thinking again - run again (answers are cached)")
        return
    raw = answer.get("decisions") if isinstance(answer.get("decisions"), list) else []
    verdicts = {}
    for d in raw:
        if not isinstance(d, dict):
            continue
        try:
            n = int(d.get("n"))
        except (TypeError, ValueError):
            continue
        v = str(d.get("verdict", "")).lower().strip()
        verdicts[n] = (v if v in ("keep", "drop", "revise") else "drop", str(d.get("replacement", "")).strip(),
                       str(d.get("reason", "")).strip())
    f.decisions = [{"n": n, "verdict": v, "replacement": rep, "reason": why} for n, (v, rep, why) in
                   sorted(verdicts.items())]
    final = str(answer.get("final", "")).strip()
    if f.kind == "insert":
        v, rep, why = verdicts.get(1, ("drop", "", "no decision"))
        if v == "drop" or not (final or rep or f.proposed):
            f.status, f.notes = "dropped", f.notes + [why or "not needed"]
            return
        f.final = final or rep or f.proposed
        f.status = "applied"
        return
    kept = []
    people = character_index(entries)
    for n, c in enumerate(f.changes, 1):
        v, rep, why = verdicts.get(n, ("drop", "", "no decision"))
        if v == "keep":
            c = dict(c)
        elif v == "revise" and rep:
            c = dict(c, replacement=rep, reason=(why or c.get("reason", "")) + " (revised)")
        else:
            continue
        conflict = gender_conflict(f.source, c.get("original", ""), c.get("replacement", ""), people)
        if conflict:
            f.notes.append(f"change {n} not made: it {conflict}")
            verdicts[n] = ("drop", "", f"it {conflict}")
            continue
        kept.append(c)
    if not kept:
        f.status = "dropped"
        f.notes.append("; ".join(why for _, (v, _, why) in sorted(verdicts.items()) if why) or "not needed")
        return
    for c in kept:
        c["span"] = find_span(c.get("original", ""), f.original)
    built = apply_changes(f.original, kept)
    if not f.proposed and not built.strip():
        f.final = ""                                # the paragraph is removed
    elif not final or final == f.original:
        f.final = built
    elif built == f.original:                       # the changes' words were not found: trust the AI's line
        f.final = final
    else:                                           # the AI's line should only hold the kept changes
        close = difflib.SequenceMatcher(None, final, built, autojunk=False).ratio() >= 0.8
        f.final = final if close else built
    if f.final == f.original:
        f.status = "dropped"
        f.notes.append("the changes could not be placed in the line")
        return
    f.changes = [{k: v for k, v in c.items() if k != "span"} for c in kept]
    f.status = "applied"
    _glossary_guard(f, index, entries)


def _add_program(f: Fix) -> None:
    """Put the program's glossary spellings back after the AI thought again about its own changes."""
    if not f.program:
        return
    was_applied = f.status == "applied"
    base = f.final if was_applied else f.original
    final = apply_changes(base, [dict(c, span=find_span(c.get("original", ""), base)) for c in f.program])
    if final == base:
        return
    f.final, f.status = final, "applied"
    f.changes = (list(f.changes) if was_applied else []) + f.program
    f.notes.append("glossary spelling fixed by the program")


def _glossary_guard(f: Fix, index, entries) -> None:
    """Never apply a fix that removes a glossary term the line had."""
    if index is None or not entries or f.kind != "edit" or not f.final:
        return
    for i in index.source_ids(f.source):
        if index.presence(i, f.original) == "full" and index.presence(i, f.final) != "full":
            f.status = "dropped"
            f.notes.append(f"would remove the glossary term “{entries[i].target}”")
            return


# ---------------------------------------------------------------------------------------------
# Applying

def fixed_html(block_html: str, original: str, final: str, changes: list[dict]) -> tuple[str, bool]:
    """(new inner HTML, formatting kept). Changes are made inside the text so italics etc. survive; when that
    is not possible the line becomes plain text."""
    if "<" not in block_html:
        return html.escape(final, quote=False), True
    tokens = re.split(r"(<[^>]*>)", block_html)
    for c in changes:
        old, new = c.get("original", ""), c.get("replacement", "")
        if not old:
            continue
        for n, t in enumerate(tokens):
            if t.startswith("<"):
                continue
            plain = html.unescape(t)
            if old in plain:
                tokens[n] = html.escape(plain.replace(old, new, 1), quote=False)
                break
    candidate = "".join(tokens)
    if _norm(_clean_inline(candidate)) == _norm(final):
        return clean_inline_html(candidate, lambda src: src), True     # images are already the book's own
    return html.escape(final, quote=False), False


def apply(fixes: list[Fix], book: Book) -> None:
    """Put the applied fixes into the book (edits in place, additions after their anchor line)."""
    per_chapter: dict[int, list[Fix]] = {}
    for f in fixes:
        if f.status == "applied":
            per_chapter.setdefault(f.book_chapter, []).append(f)
    for ci, items in per_chapter.items():
        ch = book.chapters[ci]
        for f in items:
            if f.kind != "edit":
                continue
            b = ch.blocks[f.block]
            if not f.final.strip():
                ch.blocks[f.block] = Block("removed", "", "", b.tag)
                continue
            new_html, kept = fixed_html(b.html, f.original, f.final, f.changes)
            if not kept:
                f.notes.append("inline formatting of this line (italics/bold) was simplified")
            ch.blocks[f.block] = Block(b.kind, new_html, f.final, b.tag)
        for f in sorted((x for x in items if x.kind == "insert"), key=lambda x: x.block, reverse=True):
            at = f.block + 1
            if f.block < 0:                         # start of the chapter: after its title
                at = 0
                while at < len(ch.blocks) and ch.blocks[at].kind in ("h", "img"):
                    at += 1
            ch.blocks.insert(at, Block("p", html.escape(f.final, quote=False), f.final, "p"))
        ch.blocks = [b for b in ch.blocks if b.kind != "removed"]


def prepare(fixes: list[Fix], book: Book, qa_chapters=None) -> None:
    """Find where every fix goes; unplaceable ones are marked not-applied."""
    cmap = match_chapters(book, sorted({f.chapter for f in fixes}), qa_chapters)
    used: dict[int, set[int]] = {}
    for f in fixes:
        ci = cmap.get(f.chapter)
        if ci is None:
            f.status = "not-applied"
            f.notes.append("chapter not found in the book")
            continue
        if f.kind == "edit" and len(f.targets) > 1:
            f.status = "not-applied"
            f.notes.append(f"the reviewed line spans {len(f.targets)} paragraphs - apply it by hand")
            continue
        block = locate(book.chapters[ci], f, used.setdefault(ci, set()))
        if block is None:
            f.status = "not-applied"
            f.notes.append("line not found in the book (its text differs from the reviewed text)")
            continue
        f.book_chapter, f.block = ci, block
        if f.kind == "edit":
            used[ci].add(block)


def accept_all(fixes: list[Fix], index=None, entries=None) -> None:
    """Without thinking again: every placed fix is applied as proposed (glossary and gender guards still apply)."""
    people = character_index(entries)
    for f in fixes:
        if f.status or f.block is None:
            continue
        f.final, f.status = f.proposed, "applied"
        if f.kind == "edit":
            bad = [c for c in f.changes if gender_conflict(f.source, c.get("original", ""), c.get("replacement", ""),
                                                           people)]
            if bad:
                for c in bad:
                    f.notes.append("not made: it " + gender_conflict(f.source, c.get("original", ""),
                                                                     c.get("replacement", ""), people))
                f.changes = [c for c in f.changes if c not in bad]
                f.final = apply_changes(f.original, [dict(c, span=find_span(c.get("original", ""), f.original))
                                                     for c in f.changes])
                if not f.changes or f.final == f.original:
                    f.status = "dropped"
                    continue
        _glossary_guard(f, index, entries)


# ---------------------------------------------------------------------------------------------
# Changes file

def remove_copies(book: Book) -> list[dict]:
    """Cut the second copy out of chapters that contain the chapter twice (see copies.py) - only the copy:
    paragraphs after it that are not part of it stay."""
    from .copies import copy_span
    removed = []
    for ch in book.chapters:
        text_idx = ch.text_blocks()
        segs = [Segment(n, ch.blocks[b].text, ch.blocks[b].kind) for n, b in enumerate(text_idx)]
        span = copy_span(segs)
        if span is None:
            continue
        start, end = span
        cut = text_idx[start]
        stop = text_idx[end] if end < len(text_idx) else len(ch.blocks)
        removed.append({"chapter": ch.name, "from": start + 1, "paragraphs": end - start,
                        "first": ch.blocks[cut].text, "kept_after": len(text_idx) - end})
        del ch.blocks[cut:stop]
    return removed


def write_changes(fixes: list[Fix], path: Path, title: str, rechecked: bool, model: str = "",
                  removed: list[dict] | None = None) -> Path:
    applied = [f for f in fixes if f.status == "applied"]
    dropped = [f for f in fixes if f.status == "dropped"]
    missing = [f for f in fixes if f.status == "not-applied"]
    review = [f for f in fixes if f.status == "review" or (f.status == "applied" and f.held)]
    out = [f"NovelQA - changes made to {title}", f"Written {datetime.now():%Y-%m-%d %H:%M}",
           f"Fixes (AI review and paragraphs translated twice): {len(fixes)}; applied {len(applied)}, waiting for your review "
           f"{sum(f.status == 'review' for f in fixes)}, dropped after thinking again {len(dropped)}, could not be "
           f"applied {len(missing)}",
           f"Thought again before applying: {'yes (' + model + ')' if rechecked else 'no - applied as proposed'}",
           "Made automatically: glossary, romanization, omissions, spelling, punctuation, grammar, serious "
           "mistranslations, pronouns the source backs up. Style, fluency, tense and the like are listed under "
           "NEEDS YOUR REVIEW unless 'also apply review fixes' was on.", ""]

    def entry(f: Fix, final=True):
        kinds = sorted({"removal" if c.get("type") == "duplicate" else c.get("type", "style") for c in f.changes})
        lines = [f"[{f.loc}]  " + ", ".join(kinds) if f.changes else f"[{f.loc}]"]
        if f.kind == "insert":
            lines.append(f"  added:  {f.final or f.proposed}")
            if f.after_text:
                lines.append(f"  after:  {f.after_text}")
        elif not (f.final if final and f.status == "applied" else f.proposed):
            why = f.changes[0].get("reason", "") if f.changes and f.changes[0].get("type") == "duplicate" else \
                "the source has no such paragraph"
            lines.append(f"  removed ({why}): {f.original}")
        else:
            lines.append(f"  before: {f.original}")
            lines.append(f"  after:  {f.final if final and f.final else f.proposed}")
        for c in f.changes:
            if c.get("type") == "duplicate":
                continue                                # said on the "removed" line
            lines.append(f"  - “{c.get('original', '')}” → “{c.get('replacement', '')}”: {c.get('reason', '')}")
        for c in (f.held if f.status == "applied" else []):
            lines.append(f"  - not made (review): “{c.get('original', '')}” → “{c.get('replacement', '')}”: "
                         f"{c.get('reason', '')}")
        for d in f.decisions:
            if d.get("reason"):
                lines.append(f"  thinking again, change {d['n']}: {d['verdict']} - {d['reason']}")
        for n in f.notes:
            lines.append(f"  note: {n}")
        return lines

    def section(title_, items, final=True):
        if not items:
            return
        items = sorted(items, key=lambda f: (f.book_chapter if f.book_chapter is not None else 10 ** 6,
                                             f.block if f.block is not None else -1))
        out.append("=" * 78)
        out.append(title_)
        out.append("=" * 78)
        chapter = None
        for f in items:
            if f.chapter != chapter:
                chapter = f.chapter
                out.append(f"\n--- {chapter} ---")
            out.extend(entry(f, final))
        out.append("")

    if removed:
        out.append("=" * 78)
        out.append("SECOND COPIES REMOVED (the chapter was in the file twice)")
        out.append("=" * 78)
        for r in removed:
            out.append(f"{r['chapter']}: removed from ¶{r['from']} on ({r['paragraphs']} paragraphs, starting with "
                       f"“{r['first'][:60]}”)" + (f"; the {r['kept_after']} paragraph(s) after the copy were kept"
                                                 if r.get("kept_after") else ""))
        out.append("")
    section("APPLIED", applied)
    section("NEEDS YOUR REVIEW (not applied: style, fluency, tense, removals, unsupported pronoun changes ... - "
            "use 'also apply review fixes' to include them)", [f for f in review if f.status == "review"],
            final=False)
    section("DROPPED (after thinking again, or by the program's glossary and gender checks)", dropped, final=False)
    section("COULD NOT BE APPLIED (check by hand)", missing, final=False)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def summary(fixes: list[Fix]) -> dict:
    return {"fixes": len(fixes), "applied": sum(f.status == "applied" for f in fixes),
            "dropped": sum(f.status == "dropped" for f in fixes),
            "not_applied": sum(f.status == "not-applied" for f in fixes),
            "review": sum(f.status == "review" for f in fixes),
            "held_changes": sum(len(f.held) for f in fixes if f.status == "applied"),
            "inserted": sum(f.status == "applied" and f.kind == "insert" for f in fixes)}


def lang_name(lang: str) -> str:
    return LANG_NAMES.get(lang, "source")


def run_export(book: Book, records, out_dir: Path, name: str, lang: str, cfg: AIConfig | None = None,
               rethink: bool = True, index=None, entries=None, qa_chapters=None, reference=None,
               css_text: str | None = None, embed_lexend: bool = True, credit: str = "",
               keep_cover_image: bool = True, drop_copies: bool = True, apply_review: bool = False,
               log=None, emoticons=None, keep_words=None, pairing_safety: bool = True,
               auto_medium: bool = True, check_epub: bool = True) -> dict:
    """Apply the review's fixes (after thinking again) and write <name>_fixed.epub and <name>_changes.txt."""
    from .epub_out import write_epub
    from .paths import safe_name
    log = log or (lambda m: print(m, file=sys.stderr))
    fixes = fixes_from_records(load_records(records)) if records is not None else []
    prepare(fixes, book, qa_chapters)
    placed = sum(1 for f in fixes if f.block is not None)
    if fixes:
        log(f"Fixes from the AI review: {len(fixes)} ({placed} found in the book).")
    rechecked = bool(fixes) and rethink and cfg is not None
    if rechecked:
        recheck(fixes, book, lang, cfg, index, entries, reference)
        if cfg.dry_run:
            return {"dry_run": True, **summary(fixes)}
    else:
        accept_all(fixes, index, entries)
    if drop_copies:
        repeats = repeat_fixes(qa_chapters) + artifact_fixes(qa_chapters)
        if repeats:
            prepare(repeats, book, qa_chapters)
            for f in repeats:
                if not f.status:
                    f.status, f.final = "applied", ""
            log(f"Paragraphs translated twice, AI notes and site ads: {len(repeats)} (repeats word for word, "
                f"notes and ads are removed; second wordings are listed for review).")
            fixes += repeats
    hold_review_changes(fixes, entries, apply_review, keep_words, pairing_safety, auto_medium)
    from . import regression
    before = regression.snapshot(book)
    apply(fixes, book)
    removed = remove_copies(book) if drop_copies else []
    if removed:
        log(f"Removed the second copy from {len(removed)} chapter(s) that contained the chapter twice.")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_name(name) or "novel"
    epub_path = write_epub(book, out_dir / f"{stem}_fixed.epub", css_text, embed_lexend, credit, keep_cover_image,
                           title=book.title or name)
    changes = write_changes(fixes, out_dir / f"{stem}_changes.txt", book.title or name, rechecked,
                            cfg.model if cfg else "", removed)
    ledger = write_ledger(fixes, out_dir / f"{stem}_fix_ledger.jsonl", index, entries)
    reg_path = out_dir / f"{stem}_regression.txt"
    if check_epub:
        check = regression.run(before, Path(epub_path), fixes, emoticons, [c.name for c in book.chapters])
        reg_path.write_text("\n".join(check["lines"]) + "\n", encoding="utf-8")
    else:
        check = {"errors": [], "new": [], "missing_fixes": [], "lines": []}
    result = {"epub": epub_path, "changes": changes, "ledger": ledger, "regression": reg_path,
              "copies_removed": len(removed), "regression_errors": len(check["errors"]),
              "regression_new": len(check["new"]), **summary(fixes)}
    log(f"Fixed EPUB: {epub_path}\nChanges:    {changes}  (applied {result['applied']}, waiting for your review "
        f"{result['review']}, dropped after thinking again {result['dropped']}, could not be applied "
        f"{result['not_applied']})")
    if check_epub and (check["errors"] or check["new"] or check["missing_fixes"]):
        log(f"Checked the fixed EPUB: {len(check['errors'])} package problem(s), {len(check['new'])} new problem(s) "
            f"caused by fixes, {len(check['missing_fixes'])} applied fix(es) not found - see {reg_path.name}")
        for e in (check["errors"] + [f"{x['chapter']}: {x['problem']}" for x in check["new"]])[:5]:
            log(f"  - {e}")
    elif check_epub:
        log(f"Checked the fixed EPUB: package OK, no new problems from the fixes ({reg_path.name}); why each "
            f"fix was made: {Path(ledger).name}")
    return result


def write_ledger(fixes: list[Fix], path: Path, index=None, entries=None) -> Path:
    """One JSON line per fix: what changed, the evidence for it, how sure it is and whether it was made."""
    people = character_index(entries)
    with path.open("w", encoding="utf-8") as out:
        for f in fixes:
            evidence = []
            for c in f.changes + f.held:
                evidence.append(f"{'AI review' if c.get('type') != 'duplicate' else 'repeat check'}: "
                                f"{c.get('type', '')} - {c.get('reason', '')}".strip(" -"))
                if c.get("verdict_reason"):
                    evidence.append(f"second check: {c['verdict_reason']}")
                if c.get("type") == "pronoun" and gender_supported(f.source, c.get("original", ""),
                                                                   c.get("replacement", ""), people):
                    evidence.append("the source names the subject, and the glossary gender agrees")
            for d in f.decisions:
                evidence.append(f"thinking again, change {d.get('n')}: {d.get('verdict')} - {d.get('reason', '')}")
            if index is not None and entries and f.source:
                for i in sorted(index.source_ids(f.source))[:6]:
                    e = entries[i]
                    evidence.append(f"glossary: {e.raw} = {e.target}" + (f" ({e.gender})" if e.gender else ""))
            evidence.append(f"line pairing confidence {f.pair_conf:.2f}")
            evidence += f.notes
            kinds = sorted({c.get("type", "") for c in f.changes + f.held})
            sure = 0.5
            if any(c.get("verdict_reason") for c in f.changes):
                sure += 0.2
            if any(d.get("verdict") in ("keep", "revise") for d in f.decisions):
                sure += 0.15
            if set(kinds) & {"glossary", "romanization", "duplicate"} or any(
                    "the program" in (c.get("reason", "") + c.get("verdict_reason", "")) for c in f.changes):
                sure += 0.1
            if f.pair_conf < UNCERTAIN:
                sure *= 0.6
            out.write(json.dumps({
                "id": f.id, "chapter": f.chapter, "loc": f.loc, "kind": f.kind, "category": kinds,
                "source": f.source, "old": f.original, "new": f.final if f.status == "applied" else f.proposed,
                "status": f.status, "autofixed": f.status == "applied" and not (f.held and not f.changes),
                "held_for_review": [{k: c.get(k, "") for k in ("type", "original", "replacement", "reason")}
                                    for c in f.held],
                "confidence": round(min(0.99, sure), 2), "pair_confidence": round(f.pair_conf, 2),
                "evidence": evidence}, ensure_ascii=False) + "\n")
    return path
