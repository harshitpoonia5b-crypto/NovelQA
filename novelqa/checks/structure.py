"""Whole-chapter problems: what is wrong with a chapter as a whole, not with one line.

* low-coverage       much of the chapter's source has no English (the line pairing left it unpaired)
* duplicate-chapter  a chapter's translation is mostly the same text as another chapter's (a chapter put in
                     twice, or the wrong chapter's translation) - while their raws differ
* chapter-gap        the chapter numbers in the headings skip a number (12 is followed by 14) or repeat one,
                     in the translation but not in the raw
* foreign-chapter    hardly any of the novel's names and terms appear in a long chapter that should have them
                     (text from another novel, a wrong raw, a placeholder)

The thresholds are strict on purpose: a chapter-level warning should be rare and worth opening.
"""
from __future__ import annotations

import re
import zlib
from collections import Counter, defaultdict

from ..authornotes import note_lines
from ..loaders import chapter_number_of
from ..model import Issue, Project
from ..text import letters
from .common import build_index

CHECK = "structure"
WORD_RE = re.compile(r"[A-Za-z']+|[ㄱ-힣]+|[一-鿿]")


def _shingles(texts: list[str], n: int = 6, keep: int = 4) -> set[int]:
    """Hashes of word n-grams (1 in `keep` of them), for comparing chapters quickly."""
    words = [w.lower() for t in texts for w in WORD_RE.findall(t)]
    out = set()
    for i in range(len(words) - n + 1):
        h = zlib.crc32(" ".join(words[i:i + n]).encode("utf-8"))
        if h % keep == 0:
            out.add(h)
    return out


def _coverage(ch) -> tuple[float, int, int]:
    """(share of the source's letters that have English, unpaired source lines, source lines)."""
    if not ch.source or not ch.pairs:
        return 1.0, 0, 0
    notes = note_lines(ch)
    paired = {i for si, ti in ch.pairs if ti for i in si}
    total = missing = 0
    lines = unpaired = 0
    for i, s in enumerate(ch.source):
        if s.kind == "hr" or i in notes:
            continue
        n = letters(s.text)
        if not n:
            continue
        lines += 1
        total += n
        if i not in paired:
            missing += n
            unpaired += 1
    return (1 - missing / total) if total else 1.0, unpaired, lines


def run(project: Project) -> list[Issue]:
    issues: list[Issue] = []
    chapters = project.chapters
    with_source = [ch for ch in chapters if ch.source and ch.pairs]

    # --- low coverage
    for ch in with_source:
        cov, unpaired, lines = _coverage(ch)
        if lines >= 12 and unpaired >= 6 and cov < 0.8:
            sev = "high" if cov < 0.6 else "medium"
            issues.append(Issue(CHECK, "low-coverage", sev,
                                f"Only {cov:.0%} of this chapter's source has English: {unpaired} of {lines} "
                                f"source lines are not translated anywhere in the chapter.",
                                chapter=ch.name, loc="whole chapter",
                                suggestion="Translate the chapter again, or check that the raw and translated "
                                           "chapters belong together.", key=f"coverage:{ch.name}"))

    # --- duplicate chapters: the translations share most of their text, the raws do not
    tg = [_shingles([s.text for s in ch.target if s.kind != "hr"]) for ch in chapters]
    sg = [_shingles([s.text for s in ch.source if s.kind != "hr"]) if ch.source else set() for ch in chapters]
    owners = defaultdict(list)
    for n, sh in enumerate(tg):
        for h in sh:
            owners[h].append(n)
    shared = Counter()
    for h, ns in owners.items():
        if len(ns) <= 8:                                   # common phrases are in many chapters: ignore them
            for a in range(len(ns)):
                for b in range(a + 1, len(ns)):
                    shared[(ns[a], ns[b])] += 1
    distinct = [sum(1 for h in sh if len(owners[h]) <= 8) for sh in tg]
    for (a, b), k in shared.items():
        small = min(distinct[a], distinct[b])
        if small < 60 or k < 0.6 * small:
            continue
        src_same = sg[a] and sg[b] and len(sg[a] & sg[b]) >= 0.6 * min(len(sg[a]), len(sg[b]))
        if src_same:
            continue                                       # the raw repeats too: not a translation problem
        issues.append(Issue(CHECK, "duplicate-chapter", "high",
                            f"Most of this chapter's translation ({k / small:.0%}) is the same text as "
                            f"{chapters[a].name}, although their raws are different chapters.",
                            chapter=chapters[b].name, loc="whole chapter",
                            suggestion="The wrong chapter's translation was put here - translate it again.",
                            key=f"dupchapter:{chapters[a].name}:{chapters[b].name}"))

    # --- chapter numbers in the headings: gaps and repeats in the translation that the raw does not have
    def numbers(side):
        return [chapter_number_of(getattr(ch, side)) if getattr(ch, side) else None for ch in chapters]

    tnum, snum = numbers("target"), numbers("source")
    known = [x for x in tnum if x is not None]
    if len(known) >= max(5, 0.8 * len(chapters)):
        flagged = set()
        for n in range(1, len(chapters)):
            a, b = tnum[n - 1], tnum[n]
            if a is None or b is None or b == a + 1 or n in flagged:
                continue
            if snum[n] is not None and snum[n - 1] is not None:
                continue                  # the raw has numbers: the title check compares each chapter with it
            nxt = tnum[n + 1] if n + 1 < len(chapters) else None
            if nxt == a + 2 and b != a + 1:
                issues.append(Issue(CHECK, "chapter-gap", "medium",
                                    f"{chapters[n].name} is numbered {b} in its heading, but it sits between chapter "
                                    f"{a} and chapter {nxt} - it should be chapter {a + 1}.",
                                    chapter=chapters[n].name, loc="heading", target=chapters[n].target[0].text,
                                    suggestion=f"Correct the heading to chapter {a + 1}.",
                                    key=f"misnumbered:{chapters[n].name}"))
                flagged.add(n + 1)
            elif b == a:
                issues.append(Issue(CHECK, "chapter-gap", "medium",
                                    f"Chapter {b} comes twice: {chapters[n - 1].name} and {chapters[n].name} have "
                                    f"the same chapter number in their headings.",
                                    chapter=chapters[n].name, loc="heading", target=chapters[n].target[0].text,
                                    suggestion="Check the chapter heading (or whether a chapter is in twice).",
                                    key=f"repeat:{chapters[n].name}"))
            elif a + 1 < b <= a + 20:
                missing = f"{a + 1}" if b == a + 2 else f"{a + 1}–{b - 1}"
                issues.append(Issue(CHECK, "chapter-gap", "medium",
                                    f"Chapter {missing} seems to be missing: {chapters[n - 1].name} is chapter {a} "
                                    f"and the next one, {chapters[n].name}, is chapter {b}.",
                                    chapter=chapters[n].name, loc="heading", target=chapters[n].target[0].text,
                                    suggestion="Check for a missing chapter or a wrong number in the heading.",
                                    key=f"gap:{chapters[n].name}"))

    # --- chapters without the novel's names and terms
    if project.glossary and len(with_source) >= 10:
        index = build_index(project)
        rates = {}
        for ch in with_source:
            chars = sum(len(s.text) for s in ch.source)
            hits = sum(len(index.source_ids(s.text)) for s in ch.source)
            rates[ch.name] = (hits * 1000 / chars if chars else 0.0, chars)
        values = sorted(r for r, c in rates.values() if c >= 1500)
        median = values[len(values) // 2] if values else 0.0
        if median >= 3:
            for ch in with_source:
                rate, chars = rates[ch.name]
                if chars >= 2000 and rate < 0.1 * median:
                    issues.append(Issue(CHECK, "foreign-chapter", "medium",
                                        f"Hardly any of the novel's names or glossary terms appear in this chapter's "
                                        f"raw ({rate:.1f} per 1,000 characters, usually {median:.1f}) - is it from "
                                        f"another novel, or a notice instead of a chapter?",
                                        chapter=ch.name, loc="whole chapter",
                                        suggestion="Open the raw chapter and check it belongs to this novel.",
                                        key=f"foreign:{ch.name}"))
    project.stats["structure"] = {"chapters": len(chapters), "findings": len(issues)}
    return issues
