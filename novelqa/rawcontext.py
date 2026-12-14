"""The raw novel as context for the glossary tools: where a glossary entry is used, in the author's own words.

A glossary line such as `무희 = Muhee` says little (is it a dancer, a name, a place?). The raw text shows it in
use: "무희가 칼을 뽑았다". The glossary tools show the AI up to two short pieces of the raw around each entry, plus how
often the entry appears. Nothing is changed in the raw; it is only read.
"""
from __future__ import annotations

import re
from pathlib import Path

HANGUL = re.compile(r"[가-힣]")
HANGUL_RUN = re.compile(r"[가-힣]{2,}")
PAREN = re.compile(r"[(（\[【].*?[)）\]】]")


class RawContext:
    """The raw chapters as one text, searched for each glossary entry's source word."""

    def __init__(self, text: str, chapters: int = 0, source: str = ""):
        self.text = text
        self.chapters = chapters
        self.source = source
        self._cache: dict[str, tuple[int, list[str]]] = {}

    @classmethod
    def load(cls, path: str | Path) -> "RawContext":
        from .loaders import load_monolingual
        docs = load_monolingual(path)
        text = "\n".join(s.text for _name, segs in docs for s in segs if s.kind != "hr" and s.text.strip())
        return cls(text, len(docs), str(path))

    def __bool__(self) -> bool:
        return bool(self.text)

    @staticmethod
    def keys(raw: str) -> list[str]:
        """What to look for: the whole source word, then its words (longest first). One syllable is too common to
        say anything, so single-syllable words are not searched."""
        bare = PAREN.sub("", raw).strip()
        out = []
        for k in [bare, *sorted(bare.split(), key=len, reverse=True)]:
            k = k.strip()
            if k and k not in out and (len(k) >= 2 or (len(k) == 1 and not HANGUL.match(k))):
                out.append(k)
        return out

    def _find(self, key: str, limit: int = 400) -> list[int]:
        """Where the key stands in the text: for Korean only at the start of a word (검마가 yes, 은검마 no)."""
        found, at = [], self.text.find(key)
        korean = bool(HANGUL.match(key[0]))
        while at != -1 and len(found) < limit:
            if not (korean and at and HANGUL.match(self.text[at - 1])):
                found.append(at)
            at = self.text.find(key, at + len(key))
        return found

    def look(self, raw: str, n: int = 2, width: int = 45) -> tuple[int, list[str]]:
        """(how many times the entry's source word is in the raw, up to n short pieces around it)."""
        cached = self._cache.get(raw)
        if cached is not None:
            return cached
        count, pieces = 0, []
        for key in self.keys(raw):
            hits = self._find(key)
            if not hits:
                continue
            count = len(hits) if len(hits) < 400 else self.text.count(key)
            picks = [hits[0]] if n <= 1 or len(hits) == 1 else [hits[0], hits[len(hits) * 3 // 5]]
            for at in picks[:n]:
                lo = max(self.text.rfind("\n", 0, at) + 1, at - width)
                hi_nl = self.text.find("\n", at)
                hi = min(len(self.text) if hi_nl == -1 else hi_nl, at + len(key) + width)
                piece = self.text[lo:at] + "«" + key + "»" + self.text[at + len(key):hi]
                pieces.append(("…" if lo > 0 and self.text[lo - 1] != "\n" else "") + piece.strip() +
                              ("…" if hi < len(self.text) and self.text[hi:hi + 1] != "\n" else ""))
            break
        self._cache[raw] = (count, pieces)
        return count, pieces

    def lines(self, raw: str, n: int = 2) -> str:
        """The text added under an entry in the AI request ('' when the raw does not have the word)."""
        count, pieces = self.look(raw, n)
        if not count:
            return "\n    raw: the source word is not in the raw text you gave"
        text = "\n    raw: appears " + (f"{count}×" if count > 1 else "once")
        for p in pieces:
            text += f"\n      「{p}」"
        return text


GUIDE = ("Raw context: under an entry, lines from the raw novel show how its source word is used in the story (marked "
         "«like this») and how often it appears. Use them to tell a person's name from a title, an item, a place or an "
         "ordinary word, and to judge the meaning; they never change the rules above.\n\n")
