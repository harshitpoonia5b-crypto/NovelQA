"""Paragraph alignment between source and translation (dynamic programming over the two chapters).

Two ways to pair lines (--align):

* content (default) - what the lines say. Moves: 1-1, 1-0 (omitted in the translation), 0-1 (added),
  2-1 / 1-2 (merged / split), 3-1 / 1-3. Each pairing is scored by
  - lengths, on a log scale against the chapter's own length ratio;
  - anchors: glossary terms (also characters named by their given name), numbers, quotes, brackets, and
    names or romanized words that sound the same on both sides (진서한 ~ Jin Seo-han, 경공 ~ Gyeonggong);
  - a Korean/Chinese -> English word list learned from the novel itself: a first pass pairs the lines by
    lengths and anchors, the words that keep turning up together in those pairs become the word list, and
    a second pass pairs again. How much a match (or a miss) counts is measured on the same novel - a line
    with several known words and none of them in the English is very likely paired wrongly.
  Because every pairing is scored by content, one missing or added paragraph costs a single gap and the
  rest of the chapter stays in step, instead of everything after it sliding one line.
* length (legacy) - lengths and simple anchors only (the method used before).
"""
from __future__ import annotations

import math
import re

from collections import Counter, defaultdict

from . import progress
from .model import Chapter, Segment
from .text import KO_WORD_RE, ZH_RUN_RE, ko_stems, letters

DIGITS_RE = re.compile(r"\d+")
BRACKET_RE = re.compile(r"[<\[【『「《〈]")


class _Feat:
    __slots__ = ("n", "kind", "quote", "thought", "bracket", "digits", "end", "terms")

    def __init__(self, seg: Segment, terms: frozenset):
        t = seg.text
        self.n = letters(t)
        self.kind = seg.kind
        first = t[:1]
        self.quote = first in "“\"「『"
        self.thought = first in "‘'"
        self.bracket = bool(BRACKET_RE.search(t))
        self.digits = frozenset(DIGITS_RE.findall(t))
        self.end = t.rstrip("”’\"' )]>」』")[-1:] if t else ""
        self.terms = terms


def _merge(fs: list[_Feat]) -> _Feat:
    if len(fs) == 1:
        return fs[0]
    m = object.__new__(_Feat)
    m.n = sum(f.n for f in fs)
    m.kind, m.quote, m.thought = fs[0].kind, fs[0].quote, fs[0].thought
    m.bracket = any(f.bracket for f in fs)
    m.digits = frozenset().union(*(f.digits for f in fs))
    m.end = fs[-1].end
    m.terms = frozenset().union(*(f.terms for f in fs))
    return m


def _pair_cost(s: _Feat, t: _Feat, ratio: float) -> float:
    d = math.log((t.n + 4.0) / (ratio * s.n + 4.0))
    cost = d * d / 0.18
    if (s.kind == "hr") != (t.kind == "hr"):
        cost += 6.0
    elif s.kind == "hr":
        cost -= 2.0
    if s.kind == "h" and t.kind == "h":
        cost -= 1.5
    if s.quote and t.quote:
        cost -= 0.6
    elif s.quote != t.quote:
        cost += 0.8
    if s.thought and t.thought:
        cost -= 0.4
    if s.bracket and t.bracket:
        cost -= 0.5
    if s.digits and s.digits & t.digits:
        cost -= 0.8
    if s.end and s.end == t.end and s.end in "?!":
        cost -= 0.3
    if s.terms:
        shared = len(s.terms & t.terms)
        cost -= 0.9 * min(shared, 3)
        if not shared:
            cost += 0.4 * min(len(s.terms - t.terms), 2)
    return cost


ALIGN_VERSION = 4          # bump whenever the alignment changes, so cached alignments are redone
UNCERTAIN = 0.5            # pairs with less confidence than this: fixes there are review-only
ALIGN_MODES = ("content", "length")

MOVES = ((1, 1, 0.0), (1, 0, 4.5), (0, 1, 4.5), (2, 1, 2.2), (1, 2, 2.2), (3, 1, 4.0), (1, 3, 4.0))


def align_chapter(ch: Chapter, src_terms=None, tgt_terms=None) -> None:
    """Fill ch.pairs. src_terms/tgt_terms: per-segment frozensets of glossary entry ids."""
    if ch.prealigned:
        return
    S, T = ch.source, ch.target
    n, m = len(S), len(T)
    if not n or not m:
        ch.pairs = [([i], []) for i in range(n)] + [([], [j]) for j in range(m)]
        return
    empty = frozenset()
    sf = [_Feat(s, src_terms[i] if src_terms else empty) for i, s in enumerate(S)]
    tf = [_Feat(t, tgt_terms[j] if tgt_terms else empty) for j, t in enumerate(T)]
    ls = sum(f.n for f in sf if f.kind != "hr") or 1
    lt = sum(f.n for f in tf if f.kind != "hr") or 1
    ratio = lt / ls
    band = max(20, abs(n - m) + 15)
    INF = float("inf")
    cost = [dict() for _ in range(n + 1)]
    back = [dict() for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        centre = i * m / n
        lo, hi = max(0, int(centre - band)), min(m, int(centre + band) + 1)
        row = cost[i]
        for j in range(lo, hi + 1):
            if i == 0 and j == 0:
                continue
            best, arg = INF, None
            for di, dj, base in MOVES:
                pi, pj = i - di, j - dj
                if pi < 0 or pj < 0:
                    continue
                prev = cost[pi].get(pj)
                if prev is None:
                    continue
                if di and dj:
                    c = base + _pair_cost(sf[pi] if di == 1 else _merge(sf[pi:i]),
                                          tf[pj] if dj == 1 else _merge(tf[pj:j]), ratio)
                elif di:
                    c = 1.0 if sf[pi].kind == "hr" or sf[pi].n == 0 else base + min(sf[pi].n, 60) * 0.01
                else:
                    c = 1.0 if tf[pj].kind == "hr" or tf[pj].n == 0 else base + min(tf[pj].n, 60) * 0.01
                total = prev + c
                if total < best:
                    best, arg = total, (di, dj)
            if arg is not None:
                row[j] = best
                back[i][j] = arg
    if m not in cost[n]:                                   # band too narrow: fall back to 1-1 + tail
        k = min(n, m)
        ch.pairs = [([i], [i]) for i in range(k)] + [([i], []) for i in range(k, n)] + \
                   [([], [j]) for j in range(k, m)]
        return
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        di, dj = back[i][j]
        pairs.append((list(range(i - di, i)), list(range(j - dj, j))))
        i, j = i - di, j - dj
    pairs.reverse()
    ch.pairs = pairs



# ---------------------------------------------------------------------------------------------
# Content-based alignment

GAP, GAP_MORE, MERGE, MERGE3 = 3.5, 1.2, 3.2, 4.0
SHORT_GAP, NEAR_GAP, NEAR_SHARE = 1.5, 1.5, 0.5
NOTE_GAP = 0.3            # leaving an author's note without English costs almost nothing
W_KEY, W_LEX = 1.0, 1.0
EN_TOKEN = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
EN_STOP = set("""the a an and or but of to in on at for with from by as is are was were be been being it its this that
these those he she they them his her their hers him you your yours i me my mine we our us not no so if then than there
what which who whom when where how all some any can could would should will shall may might must had has have having
did do does done just into out up down over said say says about again very too only also even still yet now here
one ones each every both either neither such own same other others more most much many few""".split())


def _en_stem(w: str) -> str:
    w = re.sub(r"['’]s$", "", w.lower().replace("’", "'"))
    for suf in ("ingly", "edly", "ing", "ied", "ies", "ed", "ly", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def source_words(text: str) -> frozenset:
    """Comparable pieces of a source line: Korean words without particles (and their first two syllables,
    a rough stem for verbs), or pairs of Chinese characters."""
    out = set()
    for tok in KO_WORD_RE.findall(text):
        stem = ko_stems(tok)[-1]
        if len(stem) >= 2:
            out.add(stem)
            if len(stem) >= 3:
                out.add(stem[:2] + "~")
    for run in ZH_RUN_RE.findall(text):
        out.update(run[i:i + 2] for i in range(len(run) - 1))
    return frozenset(out)


def target_words(text: str) -> frozenset:
    return frozenset(_en_stem(w) for w in EN_TOKEN.findall(text) if w.lower() not in EN_STOP and len(w) > 2)


def source_tokens(text: str, wl: "WordList | None") -> dict[str, frozenset]:
    """The known words of a source line, one entry per word: {stem: the English words it usually becomes}.
    Unlike source_words, a Korean word and its first-two-syllables stem (리카르트 / 리카~) are one word here, so
    one name is not counted twice; Chinese counts each pair of characters. Words the word list does not know are
    left out."""
    out: dict[str, frozenset] = {}
    if not wl or not text:
        return out
    for tok in KO_WORD_RE.findall(text):
        stem = ko_stems(tok)[-1]
        if len(stem) < 2 or stem in out:
            continue
        tr = wl.fwd.get(stem, frozenset())
        if len(stem) >= 3:
            tr = tr | wl.fwd.get(stem[:2] + "~", frozenset())
        if tr:
            out[stem] = tr
    for run in ZH_RUN_RE.findall(text):
        for i in range(len(run) - 1):
            pair = run[i:i + 2]
            if pair not in out and pair in wl.fwd:
                out[pair] = wl.fwd[pair]
    return out


def source_keys(text: str) -> frozenset:
    """Sound keys of the source words (names and romanized terms keep their consonants in English): Korean
    words, and for Chinese every 2-3 character stretch read as pinyin (林凡 -> lin fan ~ Lin Fan)."""
    from .hangul import hangul_key, latin_key
    out = set()
    for tok in KO_WORD_RE.findall(text):
        for stem in ko_stems(tok):
            if len(stem) >= 2:
                k = hangul_key(stem)
                if len(k) >= 3:
                    out.add(k)
    runs = ZH_RUN_RE.findall(text)
    if runs:
        from .pinyin import HAVE_PYPINYIN
        if HAVE_PYPINYIN:
            from pypinyin import lazy_pinyin
            for run in runs:
                syl = lazy_pinyin(run)
                if len(syl) != len(run):
                    continue
                for size in (2, 3):
                    for a in range(len(syl) - size + 1):
                        k = latin_key("".join(syl[a:a + size]))
                        if len(k) >= 3:
                            out.add(k)
    return frozenset(out)


def target_keys(text: str) -> frozenset:
    """Sound keys of English words that can be names or romanizations (capitalised, hyphenated or not
    ordinary English), single and joined (Jin + Seo-han)."""
    from .english import is_english
    from .hangul import latin_key
    words = EN_TOKEN.findall(text)
    out, caps = set(), []

    def add(k: str) -> None:
        if len(k) >= 3:
            out.add(k)
        if k[:1] == "R" and len(k) >= 4:
            out.add(k[1:])              # Lim / Lee / Rhee for 임 / 이: the Korean has no first consonant
    for w in words:
        if w[0].isupper() or "-" in w or not is_english(w.lower(), 2.5):
            add(latin_key(w))
        caps.append(w if w[0].isupper() else None)
    for i, w in enumerate(caps):
        if w is None:
            continue
        joined = w
        for n in (1, 2):
            if i + n >= len(caps) or caps[i + n] is None:
                break
            joined += caps[i + n]
            add(latin_key(joined))
    return frozenset(out)


def _bucket(known: int, hits: int) -> tuple[int, int]:
    if not known:
        return (0, 0)
    share = hits / known
    return (min(known, 6), 0 if hits == 0 else 1 if share < 0.34 else 2 if share < 0.67 else 3)


class WordList:
    """Source word -> English words that keep appearing in the same pairs (Dice), learned from the novel."""

    def __init__(self):
        self.fwd: dict[str, frozenset] = {}
        self.rev: dict[str, frozenset] = {}
        self.fwd_llr: dict = {}
        self.rev_llr: dict = {}
        self.pairs_used = 0

    @classmethod
    def learn(cls, chapters, min_count: int = 2, dice: float = 0.25) -> "WordList":
        cs, ct, cst = Counter(), Counter(), Counter()
        wl = cls()
        for ch in chapters:
            for si, ti in ch.pairs:
                if len(si) != 1 or len(ti) != 1:
                    continue
                a, b = source_words(ch.source[si[0]].text), target_words(ch.target[ti[0]].text)
                if not a or not b or len(a) > 25:
                    continue
                wl.pairs_used += 1
                cs.update(a)
                ct.update(b)
                for x in a:
                    for y in b:
                        cst[(x, y)] += 1
        fwd, rev = defaultdict(list), defaultdict(list)
        for (x, y), c in cst.items():
            if c >= min_count:
                d = 2 * c / (cs[x] + ct[y])
                if d >= dice:
                    fwd[x].append((d, y))
                    rev[y].append((d, x))
        wl.fwd = {x: frozenset(y for _, y in sorted(v, reverse=True)[:3]) for x, v in fwd.items()}
        wl.rev = {y: frozenset(x for _, x in sorted(v, reverse=True)[:3]) for y, v in rev.items()}
        wl._calibrate(chapters)
        return wl

    def to_dict(self) -> dict:
        """Plain JSON data (for the line-pairing cache): the checks reuse the word list without learning it again."""
        def table(t):
            return {f"{k},{b}": v for (k, b), v in sorted(t.items())}
        return {"fwd": {x: sorted(v) for x, v in sorted(self.fwd.items())},
                "rev": {y: sorted(v) for y, v in sorted(self.rev.items())},
                "fwd_llr": table(self.fwd_llr), "rev_llr": table(self.rev_llr), "pairs_used": self.pairs_used}

    @classmethod
    def from_dict(cls, data: dict) -> "WordList":
        def table(t):
            out = {}
            for key, v in (t or {}).items():
                k, b = key.split(",")
                out[(int(k), int(b))] = float(v)
            return out
        wl = cls()
        wl.fwd = {x: frozenset(v) for x, v in (data.get("fwd") or {}).items()}
        wl.rev = {y: frozenset(v) for y, v in (data.get("rev") or {}).items()}
        wl.fwd_llr, wl.rev_llr = table(data.get("fwd_llr")), table(data.get("rev_llr"))
        wl.pairs_used = int(data.get("pairs_used") or 0)
        return wl

    def _calibrate(self, chapters) -> None:
        """How much finding (or not finding) known words says, measured on this novel: lines the first pass
        paired against the same lines one or two lines off."""
        good_f, bad_f, good_r, bad_r = Counter(), Counter(), Counter(), Counter()
        for ch in chapters:
            one = [(si[0], ti[0]) for si, ti in ch.pairs if len(si) == 1 and len(ti) == 1]
            if not one:
                continue
            tw = [target_words(t.text) for t in ch.target]
            for i, j in one:
                sw = source_words(ch.source[i].text)
                known = [self.fwd[x] for x in sw if x in self.fwd]
                for jj in range(max(0, j - 2), min(len(tw), j + 3)):
                    hits = sum(1 for tr in known if tr & tw[jj])
                    back = [self.rev[y] for y in tw[jj] if y in self.rev]
                    rhits = sum(1 for tr in back if tr & sw)
                    (good_f if jj == j else bad_f)[_bucket(len(known), hits)] += 1
                    (good_r if jj == j else bad_r)[_bucket(len(back), rhits)] += 1

        def table(good, bad):
            g, b = sum(good.values()) or 1, sum(bad.values()) or 1
            return {k: max(-6.0, min(5.0, math.log(((good[k] + 1) / g) / ((bad[k] + 1) / b))))
                    for k in set(good) | set(bad) if k != (0, 0)}
        self.fwd_llr, self.rev_llr = table(good_f, bad_f), table(good_r, bad_r)


class _CFeat(_Feat):
    __slots__ = ("keys", "known", "words", "note")


def _cfeat(seg: Segment, terms, keys, known, words, note: bool = False) -> _CFeat:
    f = object.__new__(_CFeat)
    base = _Feat(seg, terms)
    for k in _Feat.__slots__:
        setattr(f, k, getattr(base, k))
    f.keys, f.known, f.words, f.note = keys, known, words, note
    return f


def _cmerge(fs: list[_CFeat]) -> _CFeat:
    if len(fs) == 1:
        return fs[0]
    base = _merge(fs)
    m = object.__new__(_CFeat)
    for k in _Feat.__slots__:
        setattr(m, k, getattr(base, k))
    m.keys = frozenset().union(*(f.keys for f in fs))
    known = {}
    for f in fs:
        known.update(f.known)
    m.known = known
    m.words = frozenset().union(*(f.words for f in fs))
    m.note = all(f.note for f in fs)
    return m


def _word_score(sparts, tparts, S, T, wl: WordList) -> float:
    """Log-likelihood ratio: each source part against the English block, each English part against the source
    block. A part with known words of which none is there scores negative."""
    total = 0.0
    for f in sparts:
        if f.known:
            total += wl.fwd_llr.get(_bucket(len(f.known), sum(1 for tr in f.known.values() if tr & T.words)), 0.0)
    for f in tparts:
        if f.known:
            total += wl.rev_llr.get(_bucket(len(f.known), sum(1 for tr in f.known.values() if tr & S.words)), 0.0)
    return total / 2


def _content_features(ch: Chapter, src_terms, tgt_terms, wl: WordList | None):
    from .authornotes import note_lines
    empty = frozenset()
    notes = note_lines(ch)
    sf, tf = [], []
    for i, s in enumerate(ch.source):
        words = source_words(s.text) if wl else empty
        sf.append(_cfeat(s, src_terms[i] if src_terms else empty, source_keys(s.text),
                         {x: wl.fwd[x] for x in words if x in wl.fwd} if wl else {}, words, i in notes))
    for j, t in enumerate(ch.target):
        words = target_words(t.text) if wl else empty
        tf.append(_cfeat(t, tgt_terms[j] if tgt_terms else empty, target_keys(t.text),
                         {y: wl.rev[y] for y in words if y in wl.rev} if wl else {}, words))
    return sf, tf


def _path(pairs, n: int) -> list[tuple[int, int]]:
    """For every source position, the target positions the first pass went through there."""
    lo, hi = [None] * (n + 1), [None] * (n + 1)
    lo[0] = hi[0] = 0
    i = j = 0
    for si, ti in pairs:
        i += len(si)
        j += len(ti)
        lo[i] = j if lo[i] is None else min(lo[i], j)
        hi[i] = j if hi[i] is None else max(hi[i], j)
    for k in range(1, n + 1):
        if lo[k] is None:
            lo[k], hi[k] = lo[k - 1], hi[k - 1]
    return list(zip(lo, hi))


def _gap_extra(f: _CFeat, near_words: frozenset) -> float:
    """Extra cost of calling a line missing (or added): very short lines are usually folded into the line next
    to them rather than dropped, and so is a line whose known words appear in the line next to it."""
    extra = SHORT_GAP if f.n < 8 else SHORT_GAP / 2 if f.n < 15 else 0.0
    if f.known:
        hits = sum(1 for tr in f.known.values() if tr & near_words)
        if hits and hits >= NEAR_SHARE * len(f.known):
            extra += NEAR_GAP
    return extra


def _gap_cost(f: _CFeat, near_words: frozenset) -> float:
    """What leaving one line without a partner costs on top of the GAP / GAP_MORE base of its block."""
    return min(f.n, 60) * 0.01 + _gap_extra(f, near_words)


def _content_dp(sf, tf, wl: WordList | None = None, path=None, width: int = 10):
    n, m = len(sf), len(tf)
    if not n or not m:
        return [([i], []) for i in range(n)] + [([], [j]) for j in range(m)]
    ls = sum(f.n for f in sf if f.kind != "hr" and not f.note) or 1      # author's notes have no English
    lt = sum(f.n for f in tf if f.kind != "hr") or 1
    ratio = lt / ls
    if path is None:
        band = max(15, abs(n - m) + 10)
        rng = [(max(0, int(i * m / n - band)), min(m, int(i * m / n + band) + 1)) for i in range(n + 1)]
    else:
        rng = [(max(0, lo - width), min(m, hi + width)) for lo, hi in path]
    # a block of missing or added lines (a lost passage, a chunk translated twice) is one event: the first line
    # costs GAP, each further line GAP_MORE
    # gaps are tried first, so that of two identical copies the later one is the extra one
    moves = tuple((0, k, GAP + GAP_MORE * (k - 1)) for k in range(1, 6)) + \
        tuple((k, 0, GAP + GAP_MORE * (k - 1)) for k in range(1, 6)) + \
        ((1, 1, 0.0), (2, 1, MERGE), (1, 2, MERGE), (3, 1, MERGE3), (1, 3, MERGE3))
    INF = float("inf")
    cost = [dict() for _ in range(n + 1)]
    back = [dict() for _ in range(n + 1)]
    cost[0][0] = 0.0
    smerged: dict[tuple[int, int], _CFeat] = {}
    tmerged: dict[tuple[int, int], _CFeat] = {}
    sgap: dict[tuple[int, int], float] = {}
    tgap: dict[tuple[int, int], float] = {}
    sblank = [f.kind == "hr" or f.n == 0 for f in sf]
    tblank = [f.kind == "hr" or f.n == 0 for f in tf]
    empty = frozenset()
    for i in range(n + 1):
        lo, hi = rng[i]
        row = cost[i]
        for j in range(lo, hi + 1):
            if i == 0 and j == 0:
                continue
            best, arg = INF, None
            for di, dj, base in moves:
                pi, pj = i - di, j - dj
                if pi < 0 or pj < 0:
                    continue
                prev = cost[pi].get(pj)
                if prev is None:
                    continue
                if di and dj:
                    if di == 1:
                        S = sf[pi]
                    else:
                        S = smerged.get((pi, i))
                        if S is None:
                            S = smerged[(pi, i)] = _cmerge(sf[pi:i])
                    if dj == 1:
                        T = tf[pj]
                    else:
                        T = tmerged.get((pj, j))
                        if T is None:
                            T = tmerged[(pj, j)] = _cmerge(tf[pj:j])
                    c = base + _pair_cost(S, T, ratio)
                    if S.keys:
                        c -= W_KEY * min(len(S.keys & T.keys), 3)
                    if wl is not None:
                        c -= W_LEX * _word_score(sf[pi:i], tf[pj:j], S, T, wl)
                elif di:
                    if di == 1 and sblank[pi]:
                        c = 1.0
                    elif any(sblank[pi:i]):
                        continue
                    else:
                        c = base
                        for x in range(pi, i):
                            if sf[x].note:                  # an author's note: translators leave these out
                                c += NOTE_GAP - base / di
                                continue
                            g = sgap.get((x, pj))
                            if g is None:
                                near = (tf[pj - 1].words if pj > 0 else empty) | (tf[pj].words if pj < m else empty)
                                g = sgap[(x, pj)] = _gap_cost(sf[x], near)
                            c += g
                else:
                    if dj == 1 and tblank[pj]:
                        c = 1.0
                    elif any(tblank[pj:j]):
                        continue
                    else:
                        c = base
                        for y in range(pj, j):
                            g = tgap.get((y, pi))
                            if g is None:
                                near = (sf[pi - 1].words if pi > 0 else empty) | (sf[pi].words if pi < n else empty)
                                g = tgap[(y, pi)] = _gap_cost(tf[y], near)
                            c += g
                total = prev + c
                if total < best:
                    best, arg = total, (di, dj)
            if arg is not None:
                row[j] = best
                back[i][j] = arg
    if m not in cost[n]:
        return None
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        di, dj = back[i][j]
        if di and dj:
            pairs.append((list(range(i - di, i)), list(range(j - dj, j))))
        else:                                   # a block gap: one pair per line, as callers expect
            pairs.extend(([x], []) for x in reversed(range(i - di, i)))
            pairs.extend(([], [x]) for x in reversed(range(j - dj, j)))
        i, j = i - di, j - dj
    pairs.reverse()
    return pairs


def _match_cost(S, T, sparts, tparts, ratio: float, wl) -> float:
    c = _pair_cost(S, T, ratio)
    if S.keys:
        c -= W_KEY * min(len(S.keys & T.keys), 3)
    if wl is not None:
        c -= W_LEX * _word_score(sparts, tparts, S, T, wl)
    return c


def content_features(ch: Chapter, src_terms, tgt_terms, wl: WordList | None):
    """Per-line features of a chapter as the content pairing sees them, and its length ratio (for absorb_cost)."""
    sf, tf = _content_features(ch, src_terms, tgt_terms, wl)
    ls = sum(f.n for f in sf if f.kind != "hr" and not f.note) or 1
    lt = sum(f.n for f in tf if f.kind != "hr") or 1
    return sf, tf, lt / ls


def _block_cost(sf, tf, si: list[int], ti: list[int], ratio: float, wl) -> float:
    """What pairing source lines si with English lines ti (both runs of neighbouring lines) costs."""
    ns, nt = len(si), len(ti)
    if ns == 1 and nt == 1:
        base = 0.0
    elif min(ns, nt) == 1 and max(ns, nt) == 2:
        base = MERGE
    else:                                   # 3-1 / 1-3; larger shapes only occur in prealigned files
        base = MERGE3 + 1.0 * (max(ns, nt) - 3) + (2.0 if min(ns, nt) > 1 else 0.0)
    a, b, c, d = si[0], si[-1] + 1, ti[0], ti[-1] + 1
    return base + _match_cost(_cmerge(sf[a:b]), _cmerge(tf[c:d]), sf[a:b], tf[c:d], ratio, wl)


def absorb_cost(pairs, sf, tf, a: int, b: int, ratio: float, wl: WordList | None = None) -> float | None:
    """How much more the pairing costs if the unpaired source lines a..b (a run with no English) were instead
    translated inside the pair just before or just after them - every split between the two, only shapes the
    pairing allows (up to three lines for one). Small: the English next to them probably holds them (the
    pairing chose a gap over a merge by a hair, which it does when the translator condenses); large: taking
    them in makes those pairs clearly worse. None when no neighbouring pair can take them.

    The pairing itself is not changed (loosening it was measured to swallow real omissions); the checks use
    this per candidate instead."""
    k0 = next((k for k, (si, ti) in enumerate(pairs) if a in si), None)
    k1 = next((k for k, (si, ti) in enumerate(pairs) if b in si), None)
    if k0 is None or k1 is None:
        return None
    prev = pairs[k0 - 1] if k0 > 0 and pairs[k0 - 1][0] and pairs[k0 - 1][1] else None
    nxt = pairs[k1 + 1] if k1 + 1 < len(pairs) and pairs[k1 + 1][0] and pairs[k1 + 1][1] else None
    if prev is None and nxt is None:
        return None
    m = len(tf)
    pj = prev[1][-1] + 1 if prev else nxt[1][0]
    near = (tf[pj - 1].words if pj > 0 else frozenset()) | (tf[pj].words if pj < m else frozenset())
    old = GAP + GAP_MORE * (b - a) + sum(_gap_cost(sf[x], near) for x in range(a, b + 1))
    if prev:
        old += _block_cost(sf, tf, prev[0], prev[1], ratio, wl)
    if nxt:
        old += _block_cost(sf, tf, nxt[0], nxt[1], ratio, wl)

    def allowed(si, ti):
        return (len(si) == 1 and len(ti) <= 3) or (len(ti) == 1 and len(si) <= 3)
    best = None
    for split in range(a, b + 2):           # a..split-1 join the pair before, split..b the pair after
        if (split > a and not prev) or (split <= b and not nxt):
            continue
        before = (list(prev[0]) + list(range(a, split)), prev[1]) if prev else None
        after = (list(range(split, b + 1)) + list(nxt[0]), nxt[1]) if nxt else None
        if (before and not allowed(*before)) or (after and not allowed(*after)):
            continue
        c = (_block_cost(sf, tf, *before, ratio, wl) if before else 0.0) + \
            (_block_cost(sf, tf, *after, ratio, wl) if after else 0.0)
        best = c if best is None or c < best else best
    return None if best is None else best - old


def _unsupported(parts, other_words, min_known: int = 2) -> bool:
    """A line of a merged pair whose usual translations (the word list) are all missing from the other side:
    it is probably not translated there at all."""
    for f in parts:
        known = getattr(f, "known", None) or {}
        if len(known) >= min_known and not any(tr & other_words for tr in known.values()):
            return True
    return False


def pair_confidence(ch: Chapter, sf, tf, wl=None) -> list[float]:
    """How sure the pairing of each pair is, 0-1.
    * a 1-1 pair is sure when it fits clearly better than the same lines shifted by one either way;
    * a merged pair (two source lines for one English line, or the other way round) is unsure when one of
      its lines has words whose usual translations are all missing from the other side - measured on the real
      novel, almost every wrong pair was such a merge hiding a missing line.
    Headings, scene breaks and lines without a partner count as sure."""
    pairs = ch.pairs
    if not pairs:
        return []
    if ch.prealigned:
        return [1.0] * len(pairs)
    ls = sum(f.n for f in sf if f.kind != "hr" and not getattr(f, "note", False)) or 1
    lt = sum(f.n for f in tf if f.kind != "hr") or 1
    ratio = lt / ls
    n, m = len(sf), len(tf)
    out = []
    for si, ti in pairs:
        if not (si and ti) or all(sf[i].kind in ("hr", "h") for i in si):
            out.append(1.0)
            continue
        a, b, c, d = si[0], si[-1] + 1, ti[0], ti[-1] + 1
        S, T = _cmerge(sf[a:b]), _cmerge(tf[c:d])
        own = _match_cost(S, T, sf[a:b], tf[c:d], ratio, wl)
        alts = []
        for shift in (-1, 1):
            if 0 <= c + shift and d + shift <= m:
                T2 = _cmerge(tf[c + shift:d + shift])
                alts.append(_match_cost(S, T2, sf[a:b], tf[c + shift:d + shift], ratio, wl))
            if 0 <= a + shift and b + shift <= n:
                S2 = _cmerge(sf[a + shift:b + shift])
                alts.append(_match_cost(S2, T, sf[a + shift:b + shift], tf[c:d], ratio, wl))
        margin = (min(alts) - own) if alts else 4.0
        conf = max(0.0, min(1.0, 0.5 + margin / 4))
        if len(si) > 1 or len(ti) > 1:
            short = math.log((T.n + 4.0) / (ratio * S.n + 4.0))   # < 0: the English is shorter than expected
            if (len(si) > 1 and short < -0.45) or (len(ti) > 1 and short > 0.45):
                conf = min(conf, 0.35)                             # one of the merged lines is not translated
            if wl is not None and ((len(si) > 1 and _unsupported(sf[a:b], T.words)) or
                                   (len(ti) > 1 and _unsupported(tf[c:d], S.words))):
                conf = min(conf, 0.3)
        out.append(round(conf, 2))
    return out


MIN_PAIRS_FOR_WORDS = 50          # too few paired lines and the word list would be noise


def align_chapters(chapters: list[Chapter], src_terms_of, tgt_terms_of, mode: str = "content", log=None,
                   word_list: WordList | None = None) -> dict:
    """Align every chapter (fills ch.pairs). src_terms_of / tgt_terms_of: chapter -> per-line frozensets of
    glossary entry ids. word_list: use this one instead of learning it from these chapters. Returns
    statistics."""
    todo = [ch for ch in chapters if not ch.prealigned]
    # "_word_list": the word list the pairing used (None when there is none); the caller takes it out of the
    # statistics and keeps it on the project, so the checks reuse it (it is not plain data)
    stats = {"mode": mode, "chapters": len(todo), "_word_list": None}
    if mode == "length":
        for n, ch in enumerate(todo):
            progress.check()
            progress.report("Pairing lines", n, len(todo))
            terms = (src_terms_of(ch), tgt_terms_of(ch))
            align_chapter(ch, *terms)
            ch.pair_conf = pair_confidence(ch, *_content_features(ch, *terms, None))
        return stats
    terms = {}
    steps = 2 * len(todo)                                   # the progress bar covers both passes
    for n, ch in enumerate(todo):                           # pass 1: lengths, anchors, sound keys
        progress.check()
        progress.report("Pairing lines", n, steps)
        terms[id(ch)] = (src_terms_of(ch), tgt_terms_of(ch))
        sf, tf = _content_features(ch, *terms[id(ch)], None)
        pairs = _content_dp(sf, tf)
        if pairs is None:
            align_chapter(ch, *terms[id(ch)])
        else:
            ch.pairs = pairs
    wl = word_list or WordList.learn(todo)
    stats.update(words=len(wl.fwd), pairs_learned_from=wl.pairs_used)
    if wl.pairs_used < MIN_PAIRS_FOR_WORDS or not wl.fwd:
        stats["second_pass"] = False
        for ch in todo:
            ch.pair_conf = pair_confidence(ch, *_content_features(ch, *terms[id(ch)], None))
        return stats
    if log:
        log(f"  pairing lines again with a word list learned from this novel ({len(wl.fwd):,} words)")
    for n, ch in enumerate(todo, len(todo)):                # pass 2: also what the lines say
        progress.check()
        progress.report("Pairing lines", n, steps)
        sf, tf = _content_features(ch, *terms[id(ch)], wl)
        pairs = _content_dp(sf, tf, wl, path=_path(ch.pairs, len(sf)))
        if pairs is not None:
            ch.pairs = pairs
        ch.pair_conf = pair_confidence(ch, sf, tf, wl)
    stats["second_pass"] = True
    stats["_word_list"] = wl
    return stats


# ---------------------------------------------------------------------------------------------
# What the chapter's own structure vouches for

STRUCTURAL = 0.9           # confidence of a pairing the chapter's structure vouches for


def _same_chapter(ch: Chapter) -> bool:
    """The raw and the translation were paired as the same chapter by their file names or their chapter numbers
    (not by reading order alone), and their headings do not give two different chapter numbers."""
    if ch.meta.get("paired_by") == "reading order":
        return False
    from .loaders import chapter_number_of
    a, b = chapter_number_of(ch.source), chapter_number_of(ch.target)
    return a is None or b is None or a == b


def structural_repair(ch: Chapter) -> int:
    """A raw and a translation with the same number of paragraphs, paired as the same chapter, correspond line for
    line unless the content says otherwise. Line pairing judges by what the lines say, and a faulty translation says
    little that matches - which is no reason to doubt that paragraph 12 is paragraph 12.

    1. A stretch of uncertain or irregular pairs (a merge, a gap) that covers the same paragraph numbers on both sides
       is paired line for line.
    2. When the whole chapter is then paired line for line, every pair is as sure as the structure makes it
       (STRUCTURAL): a low similarity inside such a chapter is a reason to look at the line, not to doubt the pairing.
    Returns the number of pairs changed. Chapters with a different number of paragraphs are left as they are."""
    if ch.prealigned or not ch.source or len(ch.source) != len(ch.target) or not ch.pairs or not _same_chapter(ch):
        return 0
    n = len(ch.source)
    conf = list(ch.pair_conf) if len(ch.pair_conf) == len(ch.pairs) else [1.0] * len(ch.pairs)
    changed = 0
    k = 0
    out_pairs: list = []
    out_conf: list = []
    def weak(i: int) -> bool:               # unsure, or not one line for one line (a merge, a gap)
        return conf[i] < UNCERTAIN or len(ch.pairs[i][0]) != 1 or len(ch.pairs[i][1]) != 1

    while k < len(ch.pairs):
        if not weak(k):
            out_pairs.append(ch.pairs[k])
            out_conf.append(conf[k])
            k += 1
            continue
        end = k
        while end + 1 < len(ch.pairs) and weak(end + 1):
            end += 1
        window = ch.pairs[k:end + 1]
        src = sorted(i for p in window for i in p[0])
        tgt = sorted(j for p in window for j in p[1])
        if src == tgt and src and src == list(range(src[0], src[-1] + 1)) and \
                window != [([i], [i]) for i in src]:
            out_pairs += [([i], [i]) for i in src]
            out_conf += [UNCERTAIN] * len(src)               # plausible, not proven
            changed += len(window)
        else:
            out_pairs += window
            out_conf += conf[k:end + 1]
        k = end + 1
    ch.pairs, ch.pair_conf = out_pairs, out_conf
    if ch.pairs == [([i], [i]) for i in range(n)]:
        ch.pair_conf = [max(c, STRUCTURAL) for c in ch.pair_conf]
        changed += sum(1 for c in conf if c < STRUCTURAL)
    return changed


def apply_structure(chapters: list[Chapter]) -> int:
    """structural_repair for every chapter; returns the number of chapters it changed."""
    return sum(1 for ch in chapters if structural_repair(ch))
