"""Sound effects: kwaaang, thwip, haah, kkh, plip-plop, AAAAAGH - recognised by their shape and by how they stand,
never reported as unknown words.

Korean novels are full of onomatopoeia, and a translation writes them as drawn-out Latin spellings. They are not
romanized words and not errors, so the scan for unknown words (checks/unknown_words.py) sorts them out first - and
lists them once, in a note, so nothing is hidden. A spelling is a sound effect when it

* has a letter three or more times in a row (kwaaang, raaaah, grooooaaaarrrr) and is not simply a stretched English
  word (daaad = dad, advaaaance = advance: english.stretched_english);
* has no vowel at all (kkh, ssss, ghk, pfft);
* is one short unit said again (taktak) or hyphenated pieces none of which is English (thwip-thwip-thwip,
  plip-plop, hruruk-kak-kak, g-gyeeee);
* or, mostly, stands on its own the way a sound effect does: a paragraph of one to four words that are not English,
  ending in ! — … or a full stop (Thwip! / Haah... / Skritch. Skritch. Skritch, skritch...).
"""
from __future__ import annotations

import re

from .english import stretched_english

VOWELS = re.compile(r"[aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýÿœ]")     # accented vowels count (Skönbjörn)
RUN = re.compile(r"(.)\1\1")
UNIT_REPEAT = re.compile(r"^(.{2,4})\1+$")
WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-’'][A-Za-zÀ-ÖØ-öø-ÿ]+)*")
ENDING = re.compile(r"[!—…\-.?~]\s*[\"”’']?\s*$")


def shape(word: str) -> str:
    """Why a single spelling (no hyphen) looks like a sound effect: "drawn-out", "no vowels", "repeated" or ""."""
    w = word.lower().replace("-", "")
    if len(w) < 2:
        return ""
    if RUN.search(w):
        return "" if stretched_english(w) else "drawn-out"
    if not VOWELS.search(w):
        return "no vowels"
    if len(w) >= 6 and UNIT_REPEAT.match(w):
        return "repeated"
    return ""


def standalone(text: str, start: int, end: int, is_known) -> bool:
    """The word at text[start:end] stands on its own like a sound effect: the paragraph has at most four
    words, ends in ! — … or a full stop, and every word in it is a sound-effect shape or not known English
    (is_known(word) -> True for English / glossary words)."""
    line = text.strip()
    if len(line) > 48 or not ENDING.search(line):
        return False
    words = WORD.findall(line)
    return 1 <= len(words) <= 4 and not any(is_known(w.lower()) for w in words)


def hyphen_effect(parts: list[str], is_english) -> str:
    """Hyphenated spelling made of sound-effect pieces (thwip-thwip-thwip, plip-plop, hruruk-kak-kak, g-gyeeee):
    no piece is English, and the pieces repeat or are short. Returns why, or ""."""
    if len(parts) < 2 or any(not p for p in parts):
        return ""
    low = [p.lower() for p in parts]
    if len(low) == 2 and len(low[0]) == len(low[1]) >= 3:        # plip-plop, clip-clop, tick-tock, ding-dong
        diff = [(a, b) for a, b in zip(*low) if a != b]
        if len(diff) == 1 and all(VOWELS.match(c) for c in diff[0]):
            return "pieces"
    if any(is_english(p) for p in parts):
        return ""
    if len(set(low)) == 1:
        return "repeated"
    if all(len(p) <= 10 for p in parts):
        return "pieces"
    return ""
