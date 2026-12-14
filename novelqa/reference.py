"""Comparison with a better translation of the same novel (an official release or another translator's).

* Chapters are paired like raw and translated books (file names, chapter numbers in the headings, ...).
* Word counts per chapter: yours against the better translation, with the ratio. Chapters that are clearly
  shorter are reported (possible compression or skipped text).
* Both English texts are lined up paragraph by paragraph (by length and shared words such as names and
  numbers), so the places where the better translation has text that yours lacks are pointed out.
* Optionally the AI review sees the matching part of the better translation for every passage, to check
  meaning and catch omissions - the source and the glossary still decide, and its wording is never copied.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .loaders import load_monolingual, pair_docs
from .model import Issue, Project

CHECK = "reference"
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
STOP = set("""the a an and or but of to in on at for with from by as is are was were be been being it its this that
these those he she they them his her their you your i me my we our us not no so if then than there here what
which who whom when where why how all any some can could would should will shall may might must do does did
have has had just into out up down over under again very too also only even still yet said says""".split())


def words(text: str) -> int:
    return len(WORD_RE.findall(text))


def _content(text: str) -> frozenset:
    return frozenset(w for w in (x.lower() for x in WORD_RE.findall(text)) if len(w) > 2 and w not in STOP)


# ---------------------------------------------------------------------------------------------
# Lining up two English versions of a chapter

MOVES = ((1, 1), (1, 0), (0, 1), (2, 1), (1, 2), (3, 1), (1, 3), (2, 2))


def align_english(a: list[str], b: list[str]) -> list[tuple[list[int], list[int]]]:
    """Monotonic paragraph alignment of two translations: [(indexes in a, indexes in b)]."""
    n, m = len(a), len(b)
    if not n or not m:
        return [([i], []) for i in range(n)] + [([], [j]) for j in range(m)]
    wa, wb = [words(x) for x in a], [words(x) for x in b]
    ca, cb = [_content(x) for x in a], [_content(x) for x in b]
    band = max(25, abs(n - m) + 20)
    INF = float("inf")
    cost: dict[tuple[int, int], tuple[float, tuple[int, int] | None]] = {(0, 0): (0.0, None)}

    def group_cost(i0, i1, j0, j1) -> float:
        if i1 == i0 or j1 == j0:                                  # paragraph only in one version
            w = sum(wa[i0:i1]) + sum(wb[j0:j1])
            return 1.8 + min(2.0, w / 80)
        sa, sb = sum(wa[i0:i1]), sum(wb[j0:j1])
        length = abs(math.log((sa + 3) / (sb + 3))) * 1.3
        ua = frozenset().union(*ca[i0:i1])
        ub = frozenset().union(*cb[j0:j1])
        small, union = min(len(ua), len(ub)), len(ua | ub)
        # shared words: a compressed line still shares most of its words with the full one
        overlap = len(ua & ub) / small if small else 0.4
        jaccard = len(ua & ub) / union if union else 0.4
        sim = 0.5 * overlap + 0.5 * jaccard
        return length + (1 - sim) * 2.0 + 0.9 * (i1 - i0 + j1 - j0 - 2)

    for i in range(n + 1):
        centre = i * m / n
        for j in range(max(0, int(centre - band)), min(m, int(centre + band)) + 1):
            if (i, j) == (0, 0):
                continue
            best, back = INF, None
            for di, dj in MOVES:
                pi, pj = i - di, j - dj
                prev = cost.get((pi, pj))
                if prev is None:
                    continue
                c = prev[0] + group_cost(pi, i, pj, j)
                if c < best:
                    best, back = c, (pi, pj)
            if back is not None:
                cost[(i, j)] = (best, back)
    if (n, m) not in cost:                                        # band too narrow: proportional fallback
        out, j = [], 0
        for i in range(n):
            j1 = round((i + 1) * m / n)
            out.append(([i], list(range(j, j1))))
            j = j1
        return out
    out = []
    i, j = n, m
    while (i, j) != (0, 0):
        pi, pj = cost[(i, j)][1]
        out.append((list(range(pi, i)), list(range(pj, j))))
        i, j = pi, pj
    return out[::-1]


# ---------------------------------------------------------------------------------------------

@dataclass
class Reference:
    """The better translation, paired with the checked chapters and lined up paragraph by paragraph."""
    texts: dict[str, list[str]] = field(default_factory=dict)              # chapter -> reference paragraphs
    groups: dict[str, list[tuple[list[int], list[int]]]] = field(default_factory=dict)
    how: str = ""

    def lines_for(self, chapter: str, targets, margin: int = 1) -> list[str]:
        """Reference paragraphs matching these paragraphs of the checked translation (plus a little around)."""
        ref = self.texts.get(chapter)
        groups = self.groups.get(chapter)
        if not ref or not groups or not targets:
            return []
        want = set(targets)
        hits = [gi for gi, (ai, _bi) in enumerate(groups) if want & set(ai)]
        if not hits:
            return []
        lo, hi = max(0, hits[0] - margin), min(len(groups) - 1, hits[-1] + margin)
        idx = sorted({j for gi in range(lo, hi + 1) for j in groups[gi][1]})
        return [ref[j] for j in idx]


def build(project: Project, path, log=None, cache=None) -> Reference:
    """Pair the better translation's chapters with the checked ones and line them up (cached)."""
    from .cache import text_key
    docs = load_monolingual(path)
    mine = [(ch.name, ch.target) for ch in project.chapters if ch.target]
    pairs, how = pair_docs(docs, mine)
    ref = Reference(how=how)
    for _rn, rsegs, name, tsegs in pairs:
        r_texts = [s.text for s in rsegs if s.kind != "hr"]
        r_idx = [i for i, s in enumerate(rsegs) if s.kind != "hr"]
        t_idx = [j for j, s in enumerate(tsegs) if s.kind != "hr"]
        t_texts = [tsegs[j].text for j in t_idx]
        key = text_key("refalign1", "\x01".join(t_texts), "\x01".join(r_texts))
        groups = cache.get("reference", key) if cache else None
        if groups is None:
            groups = align_english(t_texts, r_texts)
            if cache:
                cache.put("reference", key, groups)
        ref.texts[name] = [rsegs[i].text for i in r_idx]
        ref.groups[name] = [([t_idx[i] for i in ai], list(bi)) for ai, bi in groups]
    if log:
        log(f"Better translation: {len(pairs)} chapters paired by {how} ({len(docs)} in the better translation, "
            f"{len(mine)} in yours).")
    return ref


def compare(project: Project, ref: Reference, tolerance: float = 15.0) -> tuple[list[dict], list[Issue]]:
    """Per-chapter word counts and the places where the better translation has text yours lacks."""
    rows, issues = [], []
    for ch in project.chapters:
        if ch.name not in ref.texts:
            continue
        ours = sum(words(s.text) for s in ch.target if s.kind != "hr")
        theirs = sum(words(t) for t in ref.texts[ch.name])
        ratio = 100.0 * ours / theirs if theirs else 0.0
        gaps = _gaps(ch, ref)
        rows.append({"chapter": ch.name, "words": ours, "reference_words": theirs, "ratio": round(ratio, 1),
                     "difference": ours - theirs, "gaps": len(gaps)})
        if theirs >= 50 and ratio < 100 - tolerance:
            sev = "high" if ratio < 100 - 2 * tolerance else "medium"
            where = "; ".join(g["where"] for g in gaps[:3])
            issues.append(Issue(CHECK, "reference-shorter", sev,
                                f"{ours:,} words against {theirs:,} in the better translation ({ratio:.0f}%)"
                                + (f" - biggest gaps: {where}" if where else ""), chapter=ch.name, loc="",
                                suggestion="Compare these places with the better translation for skipped or "
                                           "compressed text."))
        for g in gaps[:3]:
            issues.append(Issue(CHECK, "reference-gap", "medium" if g["missing"] >= 60 else "low",
                                f"The better translation has {g['theirs']} words here, yours {g['ours']}",
                                chapter=ch.name, loc=g["where"], source=g["reference_text"][:600],
                                target=g["text"][:600],
                                suggestion="Check whether something was skipped or compressed here."))
    return rows, issues


def _gaps(ch, ref: Reference) -> list[dict]:
    """Stretches where the better translation is much longer than yours (merged neighbouring groups)."""
    groups = ref.groups.get(ch.name, [])
    texts = ref.texts.get(ch.name, [])
    found, cur = [], None
    for ai, bi in groups:
        ours = sum(words(ch.target[j].text) for j in ai)
        theirs = sum(words(texts[j]) for j in bi)
        heavy = theirs >= 12 and ours < 0.45 * theirs
        if heavy:
            if cur is None:
                cur = {"ai": [], "bi": [], "ours": 0, "theirs": 0}
            cur["ai"] += ai
            cur["bi"] += bi
            cur["ours"] += ours
            cur["theirs"] += theirs
        elif cur is not None:
            found.append(cur)
            cur = None
    if cur is not None:
        found.append(cur)
    out = []
    for g in found:
        missing = g["theirs"] - g["ours"]
        if missing < 30:
            continue
        near = g["ai"] or _nearest(groups, g["bi"])
        where = (f"EN ¶{near[0] + 1}" + (f"–{near[-1] + 1}" if len(near) > 1 else "")) if near else "?"
        out.append({"where": where + f" (better TL ¶{g['bi'][0] + 1}–{g['bi'][-1] + 1})", "ours": g["ours"],
                    "theirs": g["theirs"], "missing": missing,
                    "text": " ".join(ch.target[j].text for j in g["ai"]) or "(nothing)",
                    "reference_text": " ".join(texts[j] for j in g["bi"])})
    return sorted(out, key=lambda g: -g["missing"])


def _nearest(groups, bi) -> list[int]:
    """Our paragraph just before a stretch that exists only in the better translation."""
    last = []
    for ai, b in groups:
        if b and b[0] >= bi[0]:
            break
        if ai:
            last = ai[-1:]
    return last
