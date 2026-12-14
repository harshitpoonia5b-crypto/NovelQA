"""Chapters that contain the chapter twice.

Scraped raws sometimes hold every chapter twice (the whole text again, starting with another 제94화), and the
translation then translates both copies - usually in different wording, starting again at "## Chapter 94".
A copy is found by:

1. a heading line with the chapter's own number appearing again after the chapter has started, where the
   text before and after it covers the same content (same length, mostly the same words or characters), or
2. a long run of identical paragraphs repeated later in the chapter (copies without a heading).

The result is cached in project.stats so every step (checks, AI review, EPUB export) uses the same answer.
"""
from __future__ import annotations

import re

from .loaders import CHAPTER_RE, _cn_number
from .text import CJK_RE

HEADING_MARKS = re.compile(r"^\s*#{1,6}\s*")
EN_WORD = re.compile(r"[A-Za-z][A-Za-z'’]+|\d[\d,]*")
EN_STOP = set("""the a an and or but of to in on at for with from by as is are was were be been it its this that he
she they them his her their you your i me my we our not no so if then than there what which who when where how
all some can could would should will had has have did do does just into out up down over said""".split())


def _heading_number(text: str) -> int | None:
    """The chapter number when the line is a chapter heading (제94화, ## Chapter 94, Episode 94: ...)."""
    t = HEADING_MARKS.sub("", text).strip()
    if not t or len(t) > 60:
        return None
    m = CHAPTER_RE.match(t)
    if not m:
        return None
    return _cn_number(next(g for g in m.groups() if g))


def _content(texts: list[str]) -> tuple[set, int]:
    """Comparable units (character pairs for CJK text, content words for English) and the character count."""
    joined = " ".join(texts)
    chars = len(joined)
    if len(CJK_RE.findall(joined)) > 0.3 * max(1, len(re.sub(r"\s", "", joined))):
        compact = re.sub(r"\s+", "", joined)
        return {compact[i:i + 2] for i in range(len(compact) - 1)}, chars
    return {w.lower() for w in EN_WORD.findall(joined) if w.lower() not in EN_STOP and len(w) > 2}, chars


def _same_content(a: list[str], b: list[str]) -> float:
    """0..1: how much two stretches look like the same chapter text."""
    (ua, ca), (ub, cb) = _content(a), _content(b)
    if not ua or not ub or not ca or not cb:
        return 0.0
    if not 0.55 <= cb / ca <= 1.8:
        return 0.0
    return len(ua & ub) / len(ua | ub)


def find_copy(segs) -> int | None:
    """Index where a second copy of the chapter starts, or None."""
    span = copy_span(segs)
    return span[0] if span else None


def copy_span(segs) -> tuple[int, int] | None:
    """(start, end) of the second copy of the chapter (end exclusive), or None. Paragraphs after the copy that are
    not part of it (an afterword, a closing line only the second half has) are outside the span."""
    texts = [s.text for s in segs]
    n = len(texts)
    if n < 12:
        return None
    heads = [(i, _heading_number(t)) for i, t in enumerate(texts[:4])]
    number = next((num for _, num in heads if num is not None), None)
    start = 0                                       # first line of the chapter's text (after its title lines)
    while start < min(4, n) and _heading_number(texts[start]) is not None:
        start += 1
    if number is not None:
        for i in range(max(start + 5, n // 6), n - 5):
            if _heading_number(texts[i]) == number:
                j = i
                while j < n and _heading_number(texts[j]) is not None:
                    j += 1
                if _same_content(texts[start:i], texts[j:]) >= 0.3:
                    return i, _copy_end(texts, start, i, j)
    # identical paragraphs repeated as a long run (a copy without a heading)
    first: dict[str, int] = {}
    norm = [re.sub(r"\s+", " ", t).strip() for t in texts]
    need = max(8, n // 5)
    for i, t in enumerate(norm):
        if len(t) < 8:
            continue
        if t in first:
            a, b, run = first[t], i, 0
            while b + run < n and a + run < b and norm[a + run] == norm[b + run]:
                run += 1
            if run >= need:
                return b, b + run
        else:
            first[t] = i
    return None


def _copy_end(texts: list[str], start: int, i: int, j: int) -> int:
    """End of a copy that starts with a heading at i: trailing paragraphs whose content is not in the first copy
    (texts[start:i]) are not part of it. The copy may be worded differently, so this compares content, not text."""
    first, _ = _content(texts[start:i])
    end = len(texts)
    while end > j + 1:
        units, _ = _content([texts[end - 1]])
        if units and len(units & first) / len(units) >= 0.35:
            break                                   # this paragraph belongs to the copy
        end -= 1
    return end


def chapter_copies(project) -> dict[str, tuple[int | None, int | None]]:
    """{chapter name: (raw copy start, translation copy start)} for chapters with a copy (cached)."""
    cached = project.stats.get("_copies")
    if cached is not None:
        return cached
    out = {}
    for ch in project.chapters:
        src = find_copy(ch.source) if ch.source else None
        tgt = find_copy(ch.target) if ch.target else None
        if src is not None or tgt is not None:
            out[ch.name] = (src, tgt)
    project.stats["_copies"] = out
    return out


# ---------------------------------------------------------------------------------------------
# Paragraphs translated twice (chunk overlap, a retranslated chunk, a paragraph pasted twice)

def _stem(w: str) -> str:
    w = re.sub(r"['’]s$", "", w.lower().replace("’", "'"))
    for suf in ("ingly", "edly", "ing", "ed", "ly", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z'’\-]+|\d[\d,]*", text) if w.lower() not in EN_STOP and
            len(w) > 2}


def _overlap(a: set, b: set) -> float:
    """Share of the shorter line's content words that the other line has - only for two lines of a similar size.
    A short line whose few words all occur in a long neighbour is not a second wording of it."""
    small, big = min(len(a), len(b)), max(len(a), len(b))
    if small < 6 or small / big < 0.6:
        return 0.0
    return len(a & b) / small


# "1. ...", "2) ...", "- ...", "(a) ...", "iv. ...": two different list items share their topic words, not their content
LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-•*]|\([a-z0-9]\)|[ivx]+\.)\s", re.I)


def _pairs_text(texts: list[str]) -> set[str]:
    compact = re.sub(r"\s+", "", " ".join(texts))
    return {compact[i:i + 2] for i in range(len(compact) - 1)}


def _source_alike(a: list[str], b: list[str]) -> bool:
    """The two source passages say (nearly) the same thing - a repeat that is in the raw too."""
    pa, pb = _pairs_text(a), _pairs_text(b)
    return bool(pa and pb) and len(pa & pb) / min(len(pa), len(pb)) >= 0.6


def _plain(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", t).strip().lower()


def find_repeats(chapters, copies: dict | None = None, window: int = 12, min_sim: float = 0.45) -> list[dict]:
    """English paragraphs that repeat one shortly before them - or the end of the previous chapter - when the
    source does not repeat. Found by source coverage: the repeat is only reported when the source has no
    matching repetition and (unless the wording is identical) the extra text is what makes that part of the
    translation longer than the source warrants.

    Returns [{"chapter", "kind": "exact" | "passage" | "paraphrase", "paragraphs": [(j, i, similarity,
    identical)], "previous_chapter": bool}] with 0-based target paragraph numbers (i < 0: the previous chapter's
    last paragraphs, -1 = its last)."""
    import math
    import statistics
    copies = copies or {}
    out = []
    prev = None
    for ch in chapters:
        tg = [s.text for s in ch.target]
        if copies.get(ch.name, (None, None)) != (None, None) or not ch.pairs or not ch.source:
            prev = ch
            continue
        group = {j: k for k, (_, ti) in enumerate(ch.pairs) for j in ti}
        src_len = [sum(len(ch.source[i].text) for i in si) for si, _ in ch.pairs]
        tgt_len = [sum(len(tg[j]) for j in ti) for _, ti in ch.pairs]
        ratios = [e / s for s, e in zip(src_len, tgt_len) if s >= 10 and e]
        med = statistics.median(ratios) if ratios else 2.5

        def explains(js):
            """Taking these paragraphs out brings each part of the translation they sit in closer to the
            chapter's usual length for its source."""
            for k in {group[j] for j in js}:
                s, e = src_len[k], tgt_len[k]
                e2 = e - sum(len(tg[j]) for j in js if group[j] == k)
                if s < 5:
                    continue                            # English with no source of its own
                if e2 <= 0 or e / s < 1.3 * med or abs(math.log(e2 / s / med)) >= abs(math.log(e / s / med)):
                    return False
            return True

        words = [_words(t) for t in tg]
        prev_t = [s.text for s in prev.target][-6:] if prev is not None else []
        prev_w = [_words(t) for t in prev_t]
        best = {}
        for j in range(len(tg)):
            if j not in group or _heading_number(tg[j]) is not None or ch.target[j].kind == "h":
                continue
            cands = [(i, tg[i], words[i]) for i in range(max(0, j - window), j) if _heading_number(tg[i]) is None]
            if j < 6:
                cands += [(i - len(prev_t), t, w) for i, (t, w) in enumerate(zip(prev_t, prev_w))]
            b = None
            for i, t, w in cands:
                same = len(tg[j]) >= 25 and _plain(t) == _plain(tg[j])
                if not same and LIST_ITEM.match(t) and LIST_ITEM.match(tg[j]):
                    continue                            # two items of a list are not two versions of one
                s = 1.0 if same else _overlap(w, words[j])
                if s >= min_sim and (b is None or s > b[1]):
                    b = (i, s, same)
            if b is None:
                continue
            i = b[0]
            here = [ch.source[x].text for x in ch.pairs[group[j]][0]]
            if i >= 0:
                there = [ch.source[x].text for x in ch.pairs[group[i]][0]] if group.get(i, group[j]) != group[j] else []
            else:
                there = [s.text for s in prev.source[-3:]] if prev is not None else []
            if there and _source_alike(there, here):
                continue
            best[j] = b
        used = set()
        order = sorted(best)
        for j in order:
            if j in used:
                continue
            i, s, same = best[j]
            run = [j]
            for k in order:
                if k > run[-1] and k - run[-1] <= 2 and abs((k - best[k][0]) - (j - i)) <= 2:
                    run.append(k)
            rows = [(k, best[k][0], round(best[k][1], 2), best[k][2]) for k in run]
            if len(run) >= 2 and (any(best[k][2] for k in run) or explains(run)):
                kind = "passage"
                offset = run[-1] - best[run[-1]][0]
                filled = []                             # the paragraphs in between belong to the copy too
                for k in range(run[0], run[-1] + 1):
                    filled.append(next((r for r in rows if r[0] == k), (k, k - offset, 0.0, False)))
                k = run[-1] + 1                         # and a last paragraph that still follows the copy
                while k < len(tg) and k in group and k - offset < k and k - offset > (filled[-1][1]):
                    i2 = k - offset
                    w2 = words[i2] if i2 >= 0 else (prev_w[i2] if -len(prev_w) <= i2 else set())
                    if _overlap(w2, words[k]) < 0.3:
                        break
                    filled.append((k, i2, round(_overlap(w2, words[k]), 2), False))
                    k += 1
                k = run[0] - 1                          # and a first one
                while k - offset >= 0 and k > filled[0][1] and k in group and k not in used:
                    if _overlap(words[k - offset], words[k]) < 0.3:
                        break
                    filled.insert(0, (k, k - offset, round(_overlap(words[k - offset], words[k]), 2), False))
                    k -= 1
                rows = filled
            elif same:
                kind, rows = "exact", rows[:1]
            elif s >= 0.55 and 0 < j - i <= 2 and explains([j]):
                kind, rows = "paraphrase", rows[:1]
            else:
                continue
            used |= {r[0] for r in rows}
            out.append({"chapter": ch.name, "kind": kind, "paragraphs": rows,
                        "previous_chapter": any(r[1] < 0 for r in rows)})
        prev = ch
    return out
