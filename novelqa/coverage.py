"""Is a source line's content really missing from the English, or only paired badly?

Line pairing (align.py) leaves a source line without an English partner, or pairs it together with its neighbour,
for two very different reasons: the translator left it out (a real omission), or the translator merged, condensed
or moved it and the English next to it holds it. Measured on a real novel, the second is far more common (about 4
in 5 "omitted lines" were in the English), so a gap in the pairing is never reported on its own. This module
measures, per candidate line, what the pairing cannot:

* exclusive evidence (Evidence.of): the line's known words (the novel's own word list, learned while pairing
  lines), glossary terms, character names and numbers whose English shows up in the English around it AND is not
  explained by the other source lines paired there. Without that second condition a common name or word that the
  neighbouring lines also contain would "cover" every line. A rare English word counts more than a common one
  (weighted by how few English lines of the novel contain it).
  Calibrated on ~2,000 confidently paired lines (an omission simulated by taking the line's own English away):
  77 % of present lines are covered, 4 % of absent ones.
* absorption cost (Evidence.absorb): how much worse the pairing gets if an unpaired line is put into the pair
  next to it (align.absorb_cost). The pairing picks a gap over a merge by a small margin when the translator
  condenses two lines into one; a real omission makes the merge clearly worse.

Without a word list (too few paired lines, or an old cache) only glossary terms, names and numbers count.
"""
from __future__ import annotations

import math
from collections import Counter

from . import align
from .text import letters, number_present, source_numbers

# a line is covered when the English around it shows, beyond what the other source lines there explain:
EXCLUSIVE_MIN = 2          # two of its known words, or
SHARE_MIN = 0.34           # one known word that is at least a third of its known words, or
RARE_WEIGHT = 7.0          # words rare enough in this novel's English (summed log inverse line frequency), or
                           # a glossary term or character, or a number (2 or more), that only it has
ABSORB_MIN = 3.0           # absorbing a single unpaired line into a neighbouring pair costs less: merged there


class Evidence:
    """Coverage measurements for one project (word list, glossary and English word frequencies are shared)."""

    def __init__(self, project, word_list=None):
        from .checks.common import build_index
        from .entities import character_index
        self.project = project
        self.wl = word_list
        self.index = build_index(project) if project.glossary else None
        self.people = character_index(project.glossary) if project.glossary else None
        self._tokens: dict[str, dict] = {}
        self._twords: dict[tuple[str, int], frozenset] = {}
        self._feats: dict[str, tuple] = {}
        self._idf: dict | None = None
        self._lines = 0

    # --- pieces -------------------------------------------------------------------------------------------
    def tokens(self, text: str) -> dict:
        t = self._tokens.get(text)
        if t is None:
            t = self._tokens[text] = align.source_tokens(text, self.wl)
        return t

    def twords(self, ch, j: int) -> frozenset:
        key = (ch.name, j)
        w = self._twords.get(key)
        if w is None:
            w = self._twords[key] = align.target_words(ch.target[j].text)
        return w

    def idf(self, word: str) -> float:
        """log(English lines in the novel / lines containing the word): 'said' ~1, a rare noun ~8."""
        if self._idf is None:
            df = Counter()
            for ch in self.project.chapters:
                for j in range(len(ch.target)):
                    self._lines += 1
                    df.update(self.twords(ch, j))
            self._idf = df
        return math.log(max(self._lines, 1) / (1 + self._idf.get(word, 0)))

    def _ids(self, src: str) -> frozenset:
        if not src or self.index is None:
            return frozenset()
        return self.index.source_ids(src) | frozenset(self.people.find(src) if self.people else ())

    # --- evidence -----------------------------------------------------------------------------------------
    def of(self, ch, lines: list[int], js: list[int], others: list[int]) -> dict:
        """How much of source lines `lines` the English lines js carry beyond what source lines `others`
        (the other lines paired into js) explain."""
        src = " ".join(ch.source[i].text for i in lines)
        text = " ".join(ch.target[j].text for j in js)
        words = frozenset().union(*(self.twords(ch, j) for j in js)) if js else frozenset()
        known = self.tokens(src)
        otext = " ".join(ch.source[x].text for x in others)
        otoks = self.tokens(otext) if otext else {}
        explained = frozenset().union(*otoks.values()) if otoks else frozenset()
        hits = [k for k in sorted(known) if known[k] & words]
        exclusive = [k for k in hits if k not in otoks and (known[k] & words) - explained]
        weight = 0.0
        matched = []
        for k in exclusive:
            ys = sorted((known[k] & words) - explained)
            weight += max(self.idf(y) for y in ys)
            matched.append(ys[0])
        glossary = 0
        if self.index is not None and text:
            glossary = len((self._ids(src) - self._ids(otext)) & self.index.target_ids(text))
        numbers = []
        for raw, values in source_numbers(src):
            big = [v for v in values if v and v >= 2]
            if big and text and number_present(big, text) and not (otext and number_present(big, otext)):
                numbers.append(raw)
        return {"known": len(known), "hits": len(hits), "exclusive": len(exclusive), "words": matched[:6],
                "glossary": glossary, "numbers": len(numbers), "weight": round(weight, 2)}

    @staticmethod
    def covered(e: dict) -> bool:
        """Does the evidence show the content is in the English (so the line is not missing)?"""
        excl, known = e["exclusive"], e["known"]
        return (excl >= EXCLUSIVE_MIN or (excl >= 1 and known and excl / known >= SHARE_MIN)
                or e["glossary"] >= 1 or e["numbers"] >= 1 or e["weight"] >= RARE_WEIGHT)

    def absorb(self, ch, a: int, b: int) -> float | None:
        """align.absorb_cost for source lines a..b of the chapter (None: nothing next to them can take them)."""
        if ch.prealigned:
            return None                       # a file's own segment pairs: an empty segment is simply empty
        f = self._feats.get(ch.name)
        if f is None:
            src_terms = [self._ids(s.text) for s in ch.source]
            tgt_terms = [self.index.target_ids(t.text) if self.index else frozenset() for t in ch.target]
            f = self._feats[ch.name] = align.content_features(ch, src_terms, tgt_terms, self.wl)
        sf, tf, ratio = f
        return align.absorb_cost(ch.pairs, sf, tf, a, b, ratio, self.wl)


def learn_word_list(chapters):
    """The novel's word list when the pairing did not leave one (an old cache, a prealigned file): learned from
    the 1-1 pairs, or None when there are too few of them to be more than noise."""
    ones = sum(1 for ch in chapters for si, ti in ch.pairs if len(si) == 1 and len(ti) == 1)
    if ones < align.MIN_PAIRS_FOR_WORDS:
        return None
    wl = align.WordList.learn(chapters)
    return wl if wl.pairs_used >= align.MIN_PAIRS_FOR_WORDS and wl.fwd else None


def letters_of(ch, lines) -> int:
    return sum(letters(ch.source[i].text) for i in lines)
