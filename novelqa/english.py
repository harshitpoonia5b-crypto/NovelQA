"""Is a word ordinary English? Uses the optional `wordfreq` package when installed
(``pip install wordfreq``), otherwise falls back to the small built-in look-alike list.

Korean loanwords (텐트 -> tent, 데몬 -> demon) romanize to real English words; this is what keeps
them from being reported as romanizations.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .lexicon import CHINESE_ROMANIZED, ENGLISH_LOOKALIKES, KOREAN_ROMANIZED

try:  # pragma: no cover - depends on the environment
    from wordfreq import zipf_frequency as _zipf
    HAVE_WORDFREQ = True
except Exception:  # pragma: no cover
    _zipf = None
    HAVE_WORDFREQ = False


@lru_cache(maxsize=200_000)
def zipf(word: str) -> float | None:
    """Zipf frequency (0 = unknown, 3 = ~1 per million words, 5+ = very common) or None."""
    if _zipf is None:
        return None
    return _zipf(word.lower(), "en")


def is_english(word: str, threshold: float = 3.0) -> bool:
    w = word.lower().replace("’", "'")
    if w in ENGLISH_LOOKALIKES:
        return True
    z = zipf(w)
    return z is not None and z >= threshold


def is_common_english(word: str) -> bool:
    """Everyday English (light, cold, miracle): capitalisation differences are usually deliberate."""
    z = zipf(word)
    return z is not None and z >= 4.0


# ---------------------------------------------------------------------------------------------
# Real English by its form (the word-frequency list lacks most inflections and compounds)

_INFLECTIONS = ("ly", "ily", "ed", "ing", "es", "s", "er", "ers", "est")
_DERIVATIONS = ("ness", "less", "ful", "ment", "ments", "ish", "y", "able", "ous", "ion", "ions", "al")   # stricter
_SUFFIXES = _INFLECTIONS + _DERIVATIONS
_PREFIXES = ("un", "re", "over", "under", "out", "mis", "dis", "non", "semi", "pre", "inter", "sub", "super", "anti",
             "counter", "after", "fore")


_ROMANIZED = set(KOREAN_ROMANIZED) | set(CHINESE_ROMANIZED)     # jang, gong ... are not English halves


def _stems(word: str) -> set[str]:
    out = set()
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= (3 if suf in _INFLECTIONS else 5):
            stem = word[:-len(suf)]
            out |= {stem, stem + "e"}                          # billowed -> billow, ladled -> ladle
            if len(stem) >= 4 and stem[-1] == stem[-2]:
                out.add(stem[:-1])                              # thudded -> thud
            if stem.endswith("i"):
                out.add(stem[:-1] + "y")                        # happily -> happy
    return out


def _zip(word: str) -> float:
    z = zipf(word) if len(word) >= 3 else None
    return z or 0.0


def _common(word: str, threshold: float) -> bool:
    z = zipf(word)
    return len(word) >= 3 and z is not None and z >= threshold


def english_by_form(word: str) -> bool:
    """True for a word that is English by its form: a common word with a regular ending or prefix (impassively,
    fidgeted, unsheathed) or two common words joined (longsword, waterwheel). A romanization that merely
    resembles English is not caught: the parts must be real, common English."""
    w = word.lower().replace("’", "'")
    if not w.isalpha() or len(w) < 5 or zipf(w) is None or w in _ROMANIZED:
        return False                                           # a word the lexicon lists as a romanization is not
    bases = {w} | {w[len(p):] for p in _PREFIXES if w.startswith(p) and len(w) - len(p) >= 4}
    for base in bases:
        if any(_common(s, 2.2) for s in _stems(base)):
            return True
        if base != w and _common(base, 2.2):
            return True
    for i in range(4, len(w) - 3):                              # a compound: both halves everyday English, 4+ letters
        left, right = w[:i], w[i:]
        halves = [_zip(left), max([_zip(right)] + [_zip(s) for s in _stems(right)])]
        if min(halves) >= 3.0 and max(halves) >= 4.0 and not {left, right} & _ROMANIZED:
            return True
    return False


def stretched_english(word: str) -> str | None:
    """The English word behind a drawn-out spelling (daaad -> dad, advaaaance -> advance), else None."""
    w = word.lower()
    if not re.search(r"(.)\1\1", w):
        return None
    for keep in (1, 2):
        collapsed = re.sub(r"(.)\1{2,}", lambda m: m.group(1) * keep, w)
        if _common(collapsed, 3.5):                              # dad, advance - not rah, agh (those are sounds)
            return collapsed
    return None
