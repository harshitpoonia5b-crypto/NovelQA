"""Pinyin syllable parsing (no dependencies) and optional Hanzi -> pinyin via `pypinyin`."""
from __future__ import annotations

import re
from functools import lru_cache

_INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
             "r", "z", "c", "s", "y", "w", ""]
_FINALS = ["iang", "iong", "uang", "ueng", "ang", "eng", "ing", "ong", "ian", "iao", "uai", "uan", "van",
           "ai", "ei", "ao", "ou", "an", "en", "in", "un", "vn", "er", "ia", "ie", "iu", "ua", "uo", "ui",
           "ue", "ve", "a", "o", "e", "i", "u", "v"]
# Combinations that do not exist in Mandarin (keeps the set close to the real ~410 syllables).
_BAD = re.compile(r"^(?:[bpmf](?:ong|ua|uo|ui|uai|uan|un|ue|ve|v|ia|iang|iong|vn|van)|"
                  r"[dtnl]?(?:ve|van|vn)$|[jqxy](?:a|o|e|ai|ei|ao|ou|an|en|ang|eng|ong|ua|uo|ui|uai|uang)$|"
                  r"[gkh](?:i|ia|ie|iu|iao|ian|in|ing|iang|iong|v|ve)$|"
                  r"(?:zh|ch|sh|r|z|c|s)(?:i[a-z]+|v|ve|van|vn|iong)$|w(?:i|u[a-z]|v|ia|ie|in)|y(?:ia|ie|iu|v|ua))")

SYLLABLES: set[str] = set()
for _i in _INITIALS:
    for _f in _FINALS:
        s = _i + _f
        if not _BAD.match(s):
            SYLLABLES.add(s)
SYLLABLES |= {"yi", "ya", "yo", "ye", "yao", "you", "yan", "yin", "yang", "ying", "yong", "yu", "yue", "yuan",
              "yun", "wu", "wa", "wo", "wai", "wei", "wan", "wen", "wang", "weng", "zi", "ci", "si", "zhi",
              "chi", "shi", "ri", "ju", "qu", "xu", "jue", "que", "xue", "juan", "quan", "xuan", "jun", "qun",
              "xun", "nv", "lv", "nve", "lve", "er", "ng", "hm", "m", "n"}
SYLLABLES -= {"v", "ve", "van", "vn", "ue", "ui", "un", "iu", "ia", "ie", "ian", "iao", "iang", "iong", "ing",
              "in", "i", "u", "ua", "uo", "uai", "uan", "uang", "ueng"}

# Letters/clusters that real pinyin uses but English words rarely do in the same way.
_DISTINCT = re.compile(r"x[iu]|q[iu]|zh|^c[aeiou]|iao|ian(?!t)|iang|uang|ong$|uo|ui|iu|^ji|^yu|^xu|ei$|ao")


@lru_cache(maxsize=100_000)
def parse(token: str) -> tuple[str, ...] | None:
    """Split a token into pinyin syllables (fewest syllables wins), or None if impossible."""
    t = re.sub(r"[’'\-]", "", token.lower())
    if not t.isalpha() or not t.isascii():
        return None
    n = len(t)
    best: list[tuple[str, ...] | None] = [None] * (n + 1)
    best[0] = ()
    for i in range(n):
        if best[i] is None:
            continue
        for L in range(1, 7):
            syl = t[i:i + L]
            if len(syl) == L and syl in SYLLABLES:
                cand = best[i] + (syl,)
                if best[i + L] is None or len(cand) < len(best[i + L]):
                    best[i + L] = cand
    return best[n]


def looks_like_pinyin(token: str) -> bool:
    """Shape-only guess, used when the source characters cannot be checked. Words split with one-letter
    syllables (co-m-mo-ner) are English, not pinyin."""
    syl = parse(token)
    if not syl or (len(syl) > 1 and any(len(x) == 1 for x in syl)):
        return False
    t = token.lower()
    if len(syl) == 1:
        return bool(re.fullmatch(r"(?:x|q|zh)[a-z]+", t))
    return bool(_DISTINCT.search(t))


try:  # optional, enables Hanzi -> pinyin checks for Chinese novels
    from pypinyin import lazy_pinyin  # type: ignore

    def hanzi_to_pinyin(word: str) -> str:
        return "".join(lazy_pinyin(word))
    HAVE_PYPINYIN = True
except Exception:  # pragma: no cover - depends on the environment
    def hanzi_to_pinyin(word: str) -> str:
        return ""
    HAVE_PYPINYIN = False
