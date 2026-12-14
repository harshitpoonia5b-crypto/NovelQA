"""Hangul decomposition, Revised Romanization and romanization matching.

`romanize()` produces textbook Revised Romanization (RR). `RomanMatcher` answers the question
"is this English token a romanization of that Korean word?" at two levels:

* strict   - the token is (almost) exactly the RR spelling, e.g. 기스 -> "Giseu", 다비트 -> "Dabit".
* lenient  - the token is any common informal romanization (g/k, eo/o/u, dropped 으 ...).
             Adapted spellings of foreign names usually only match leniently (리벨 -> "Libel").
"""
from __future__ import annotations

import re
from functools import lru_cache

S_BASE, S_END = 0xAC00, 0xD7A3

# Revised Romanization tables.
CHO = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
JUNG = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we",
        "wi", "yu", "eu", "ui", "i"]
# Final consonant as pronounced at the end of a syllable.
JONG = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p", "p",
        "t", "t", "ng", "t", "t", "k", "t", "p", "t"]
# Final consonant before a vowel (liaison): (what stays, what moves to the next syllable).
JONG_LIAISON = [("", ""), ("", "g"), ("", "kk"), ("k", "s"), ("", "n"), ("n", "j"), ("", "n"), ("", "d"),
                ("", "r"), ("l", "g"), ("l", "m"), ("l", "b"), ("l", "s"), ("l", "t"), ("l", "p"), ("", "r"),
                ("", "m"), ("", "b"), ("p", "s"), ("", "s"), ("", "ss"), ("ng", ""), ("", "j"), ("", "ch"),
                ("", "k"), ("", "t"), ("", "p"), ("", "")]

# Informal alternatives, used for lenient matching (already collapsed: no doubled letters).
CHO_ALT = [("g", "k"), ("k", "g"), ("n",), ("d", "t"), ("t", "d"), ("r", "l"), ("m",), ("b", "p", "v"),
           ("p", "b"), ("s", "sh", "z"), ("s", "z"), ("",), ("j", "ch", "z"), ("j", "ch", "z"),
           ("ch", "c", "j"), ("k", "c", "kh", "q"), ("t", "th"), ("p", "ph", "f"), ("h", "")]
JUNG_ALT = [("a",), ("ae", "e", "ai", "a"), ("ya", "ia"), ("yae", "ye"), ("eo", "o", "u", "e", "a"),
            ("e", "ae"), ("yeo", "yo", "you", "ye", "eo"), ("ye", "e"), ("o",), ("wa", "oa", "ua"),
            ("wae", "we"), ("oe", "we", "oi"), ("yo", "io"), ("u", "oo", "w", "ou"), ("wo", "weo", "uo"),
            ("we", "ue"), ("wi", "ui"), ("yu", "yoo", "iu"), ("eu", "u", "e", ""),
            ("ui", "eui", "ee", "i"), ("i", "ee", "y", "e")]
JONG_ALT = {"": ("",), "k": ("k", "g", "c"), "n": ("n",), "t": ("t", "d", "s", "th"), "l": ("l", "r"),
            "m": ("m",), "p": ("p", "b", "f"), "ng": ("ng", "n")}

# Vowels whose RR spelling is a digraph that is very unusual in English words.
KOREAN_ONLY_VOWELS = {1, 3, 4, 6, 10, 11, 18, 19}  # ㅐ ㅒ ㅓ ㅕ ㅙ ㅚ ㅡ ㅢ


def is_hangul(ch: str) -> bool:
    return S_BASE <= ord(ch) <= S_END


def decompose(syl: str) -> tuple[int, int, int] | None:
    code = ord(syl) - S_BASE
    if not 0 <= code <= S_END - S_BASE:
        return None
    return code // 588, (code % 588) // 28, code % 28


def _collapse(s: str) -> str:
    return re.sub(r"(.)\1+", r"\1", s)


@lru_cache(maxsize=200_000)
def romanize(word: str, l_initial: bool = False, drop_final_eu: bool = False) -> str:
    """Revised Romanization of a Hangul word (non-Hangul characters are kept as-is, lowercased).

    l_initial      - write a word-initial ㄹ as "l" (informal but very common for names).
    drop_final_eu  - drop the epenthetic 으 of a final syllable (다비트 -> "dabit" instead of "dabiteu").
    """
    parts = [decompose(c) if is_hangul(c) else c for c in word]
    out: list[str] = []
    carry = None   # consonant carried over to the next syllable by liaison
    for i, p in enumerate(parts):
        if isinstance(p, str):
            out.append(p.lower())
            carry = None
            continue
        cho, jung, jong = p
        nxt = parts[i + 1] if i + 1 < len(parts) else None
        if carry is not None:
            init = carry
        elif cho == 5 and out and out[-1].endswith("l"):
            init = "l"                      # ㄹㄹ -> ll
        elif cho == 5 and l_initial and i == 0:
            init = "l"
        else:
            init = CHO[cho]
        vowel = JUNG[jung]
        if drop_final_eu and jung == 18 and jong == 0 and i == len(parts) - 1 and init:
            vowel = ""
        carry = None
        if jong and isinstance(nxt, tuple) and nxt[0] == 11:      # next syllable starts with ㅇ
            stay, move = JONG_LIAISON[jong]
            final = stay
            carry = move if move else None
            if move == "" and stay == "ng":
                carry = None
        else:
            final = JONG[jong]
        out.append(init + vowel + final)
    return "".join(out)


def rr_strict_forms(word: str) -> set[str]:
    """The handful of near-textbook romanizations of a word, collapsed (no doubled letters)."""
    forms = {romanize(word), romanize(word, l_initial=True), romanize(word, drop_final_eu=True),
             romanize(word, l_initial=True, drop_final_eu=True)}
    return {_collapse(f) for f in forms}


@lru_cache(maxsize=100_000)
def _lenient_regex(word: str) -> re.Pattern | None:
    pieces = []
    for ch in word:
        p = decompose(ch)
        if p is None:
            if ch.isalnum():
                pieces.append(re.escape(ch.lower()))
            continue
        cho, jung, jong = p
        pieces.append("(?:" + "|".join(sorted(CHO_ALT[cho], key=len, reverse=True)) + ")")
        pieces.append("(?:" + "|".join(sorted(JUNG_ALT[jung], key=len, reverse=True)) + ")")
        alts = JONG_ALT[JONG[jong]]
        pieces.append("(?:" + "|".join(sorted(alts, key=len, reverse=True)) + ")")
    if not pieces:
        return None
    return re.compile("".join(pieces))


def korean_only_features(word: str) -> bool:
    """True if the RR spelling of `word` contains digraphs (eo, eu, ae, oe, ...) rare in English."""
    for i, ch in enumerate(word):
        p = decompose(ch)
        if p and p[1] in KOREAN_ONLY_VOWELS:
            # A dropped final 으 (다비트 -> Dabit) does not count.
            if p[1] == 18 and p[2] == 0 and i == len(word) - 1:
                continue
            return True
    return False


def match_level(token: str, word: str) -> str | None:
    """'strict', 'lenient' or None: how well an English token romanizes a Korean word."""
    t = _collapse(re.sub(r"[^a-z]", "", token.lower()))
    if len(t) < 2:
        return None
    if t in rr_strict_forms(word):
        return "strict"
    rx = _lenient_regex(word)
    if rx and rx.fullmatch(t):
        return "lenient"
    return None


def strict_uses_korean_digraph(token: str, word: str) -> bool:
    """For a strict match: does the token actually spell out a Korean-only vowel (Gis*eu*)?"""
    t = _collapse(token.lower())
    if t == _collapse(romanize(word, drop_final_eu=True)) and t != _collapse(romanize(word)):
        # the token dropped the final 으; only other syllables can carry Korean-only digraphs
        return korean_only_features(word)
    return korean_only_features(word) or (word[-1:] and decompose(word[-1]) is not None
                                          and decompose(word[-1])[1] == 18 and t.endswith("eu"))


# ---------------------------------------------------------------------------------------------
# Phonetic keys: a coarse consonant skeleton used to link an English spelling to a Hangul word
# even when the romanization is adapted (에클레시아 ~ Ecclesia, 베르너 ~ Werner).

_CHO_KEY = ["K", "K", "N", "T", "T", "R", "M", "P", "P", "S", "S", "", "J", "J", "J", "K", "T", "P", "H"]
_JONG_KEY = {"": "", "k": "K", "n": "N", "t": "T", "l": "R", "m": "M", "p": "P", "ng": "N"}


@lru_cache(maxsize=200_000)
def hangul_key(word: str) -> str:
    out = []
    for ch in word:
        p = decompose(ch)
        if p is None:
            continue
        cho, _, jong = p
        out.append(_CHO_KEY[cho])
        out.append(_JONG_KEY[JONG[jong]])
    key = "".join(out).replace("H", "")
    return re.sub(r"(.)\1+", r"\1", key)


@lru_cache(maxsize=200_000)
def latin_key(token: str) -> str:
    s = token.lower()
    s = re.sub(r"[^a-z]", "", s)
    for a, b in (("sch", "S"), ("tch", "J"), ("ph", "P"), ("th", "T"), ("ch", "J"), ("sh", "S"),
                 ("ck", "K"), ("gh", ""), ("qu", "KW"), ("x", "KS"), ("ng", "N")):
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "S", s)
    table = str.maketrans({"c": "K", "g": "K", "k": "K", "q": "K", "d": "T", "t": "T", "b": "P",
                           "p": "P", "v": "P", "f": "P", "w": "", "s": "S", "z": "J", "j": "J",
                           "l": "R", "r": "R", "m": "M", "n": "N", "h": ""})
    s = s.translate(table)
    s = re.sub(r"[aeiouy]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


# ---------------------------------------------------------------------------------------------
# Does an English-looking token parse as Revised Romanization syllables?

_RR_INIT = ["kk", "tt", "pp", "ss", "jj", "ch", "g", "n", "d", "r", "m", "b", "s", "j", "k", "t", "p", "h", ""]
_RR_VOWEL = sorted(set(JUNG), key=len, reverse=True)
_RR_FINAL = ["ng", "k", "n", "t", "l", "m", "p", ""]
_RR_SYL = {i + v + f for i in _RR_INIT for v in _RR_VOWEL for f in _RR_FINAL}
_RR_DIGRAPH = re.compile(r"eo|eu|ae|oe|yeo|ui|wae")


@lru_cache(maxsize=100_000)
def parse_rr(token: str) -> tuple[str, ...] | None:
    t = re.sub(r"[\-’']", "", token.lower())
    if not t.isascii() or not t.isalpha():
        return None
    n = len(t)
    best: list[tuple[str, ...] | None] = [None] * (n + 1)
    best[0] = ()
    for i in range(n):
        if best[i] is None:
            continue
        for L in range(1, 8):
            s = t[i:i + L]
            if len(s) == L and s in _RR_SYL:
                cand = best[i] + (s,)
                if best[i + L] is None or len(cand) < len(best[i + L]):
                    best[i + L] = cand
    return best[n]


def looks_like_rr(token: str) -> bool:
    """Parses as RR syllables and uses a digraph (eo, eu, ae ...) that English rarely does."""
    syl = parse_rr(token)
    return bool(syl) and any(_RR_DIGRAPH.search(s) for s in syl)
