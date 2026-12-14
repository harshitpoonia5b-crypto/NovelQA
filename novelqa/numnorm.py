"""Reading numbers the way the English says them.

Korean digits are rarely a plain count: 100년 is "a century", 30대 is "thirties", 4분의 1 is "a quarter", 3월 is
"March", 5인조 is "the Quintet", 2층 침대 is "a bunk bed", 마르텔루스 2세 is "Martellus II". Looking for the digits
or the number word ("100", "one hundred") in the English calls all of those missing, so the check read the word
right after the digits first (digit_facts) and lists what the English may say instead (alternatives). A number
is only "missing" (fact_status) when neither the number nor any of its normal wordings is near the line.

Some kinds are names, titles and sizes where a dropped number is a style choice, not an error (a group name, a
title such as 2황자, a regnal number, a rough size such as 170센티 후반대): they are never reported.

The other direction - the English says a different count - is read with target_cards(): a number of 2 or more
and the noun after it ("five men").
"""
from __future__ import annotations

import re
from typing import NamedTuple

from .text import english_numbers, is_sentence_start, num_words, number_present, ordinal_words, source_numbers

MONTHS = "january february march april may june july august september october november december".split()
FRACTION = {2: r"half|halves", 3: r"thirds?", 4: r"quarters?|fourths?", 5: r"fifths?", 10: r"tenths?",
            100: r"hundredths?|percent|%"}
GROUP = {2: r"duo|pair|couple|both", 3: r"trio|triad|three", 4: r"quartet|foursome", 5: r"quintet",
         6: r"sextet", 7: r"septet", 8: r"octet", 9: r"nonet"}
NEVER = r"(?!x)x"                       # a pattern that matches nothing
KIN = r"cousin|uncle|aunt|relative|kin|nephew|niece|sibling"
APPROX = r"few|couple|several|handful|some|dozens?|scores?"
# kinds where the number is part of a name, a title or a rough size: never reported as missing
SKIP_KINDS = {"title", "regnal", "group", "approx", "team"}
# words before a 세 that show it is an age (열두 세 is rare, 나이 12세, 약 12세), not a king's number
AGE_WORDS = ("나이", "만", "약", "고작", "겨우", "불과", "갓", "올해", "당시", "이제", "벌써")
# 1 -> top, best ... : the English for first place without the number
FIRST_PLACE = (r"top|first|best|number one|no\. ?1|champion|win|won|victor|head|lead|highest|leading|ace|premier|chief|"
               r"#1")


class DigitFact(NamedTuple):
    raw: str             # the digits as written, units included (1만, 3,000만)
    values: list         # the numbers they may stand for
    kind: str            # years, agedecade, rank, month, fraction, group, title ... ("" = a plain count)
    alts: list           # regular expressions for other ways the English may say it (century, quintet ...)
    start: int           # where the digits start in the source line


def _year_alts(v: int) -> list[str]:
    alts = []
    if v % 1000 == 0:
        alts.append(r"(?:a |one )?millenni(?:um|a)" if v == 1000 else num_words(v // 1000) + r" millennia")
    if v % 100 == 0:
        alts.append(r"(?:a |one )?century" if v == 100 else num_words(v // 100) + r" centuries")
        alts.append(r"centur(?:y|ies)")
    if v % 10 == 0:
        alts.append(r"(?:a |one )?decade" if v == 10 else num_words(v // 10) + r" decades")
    return alts


def _age_decade(v: int) -> list[str]:
    if v == 10:
        return [r"teen", r"adolescen"]
    if v % 10 == 0 and v < 100:
        return [num_words(v)[:-1] + "ies"]
    return []


def _rank(v: int) -> list[str]:
    return [ordinal_words(v)] + ([FIRST_PLACE] if v == 1 else [])


def _day_alts(v: int) -> list[str]:
    return {7: [r"(?:a|one) week"], 14: [r"two weeks|(?:a )?fortnight"], 15: [r"two weeks|(?:a )?fortnight|half (?:a )?month"],
            30: [r"(?:a|one) month"]}.get(v, [])


_END = r"(?=[^가-힣]|$|[이가은는을를의에도과와때께])"
# Each rule: (regex on the Korean right after the digits, kind, function(value) -> English alternatives).
# The first rule that matches decides; the order matters (2인 1조 before 인조, 층 침대 before 층 ...).
SUFFIX_RULES = [
    (r"\s?세" + _END, "regnal-or-age", lambda v: []),         # decided in digit_facts: 마르텔루스 2세 / 12세
    (r"\s?등분", "fraction", lambda v: [FRACTION.get(v, NEVER), r"quarter(?:ed|s)" if v == 4 else NEVER,
                                       r"split|divided|halve"]),
    (r"\s?할" + _END, "tenths", lambda v: [num_words(v * 10) + r" percent", rf"{v * 10}\s?%",
                                          r"half" if v == 5 else NEVER]),
    (r"인\s?1\s?조", "group", lambda v: [GROUP.get(v, NEVER), r"pairs?" if v == 2 else NEVER, r"teams?|groups?|squads?|units?"]),
    (r"\s?(?:남매|형제|자매|형제자매)", "siblings", lambda v: [r"siblings?|brothers?|sisters?|family|children|kids"]),
    (r"\s?촌", "kin", lambda v: [KIN]),
    (r"\s?교대", "shifts", lambda v: [r"shifts?|rotation|turns|in turn"]),
    (r"\s?층\s?침대", "bunk", lambda v: [r"bunk"]),
    (r"\s?층", "floor", lambda v: [r"upstairs|downstairs|upper|stairs|bunk|storey|story|stories|storeys|floors?|level"]
                               + ([r"second floor"] if v == 2 else [])),
    (r"\s?살", "age", _year_alts),                              # 700살 = seven centuries old
    (r"대(?:조|손)", "generation", lambda v: [r"great-", r"grand(?:father|mother|son|daughter|parent|child)",
                                             r"ancestor", r"generation"]),
    (r"\s?(?:센티|미터|cm|m|킬로|키로|kg)\s?(?:초반|중반|후반)?\s?대", "approx", lambda v: []),
    (r"\s?(?:초반|중반|후반)\s?대", "approx", lambda v: []),
    (r"\s?(?:황자|황녀|왕자|왕녀|공주|황태자|왕비|후궁|군단|기사단|사단|대대|부대)", "title",
     lambda v: [ordinal_words(v), r"prince(?:ss)?", r"legion", r"corps", r"order", r"division", r"battalion"]),
    (r"인(?:조|회|방|위원회|평의회|단)", "group", lambda v: [GROUP.get(v, NEVER), r"council", r"committee", r"circle", r"group",
                                                   r"band", r"gang", r"squad", r"party", r"crew"]),
    (r"인\s?(?:체제|체계)", "group", lambda v: []),
    (r"검(?=[^가-힣]|$|[이가은는을를의에도과와중])", "group", lambda v: []),
    (r"대(?=\s?(?:초반|중반|후반|초|중|후|쯤|정도|로|의|에|이|가|는|남성|여성|남자|여자|청년|사내|때|였|인|$|[^가-힣]))",
     "agedecade", _age_decade),
    (r"\s?대", "decade", lambda v: _age_decade(v) + [ordinal_words(v)]),     # 2대 = the second
    (r"\s?(?:등|위)(?=[^가-힣]|$|[이가은는을를의에도과와를권인였로])", "rank", _rank),
    (r"\s?월", "month", lambda v: [MONTHS[v - 1]] if 1 <= v <= 12 else []),
    (r"\s?분의\s?", "fraction", lambda v: [FRACTION.get(v, NEVER)]),
    (r"\s?(?:여\s?)?년", "years", _year_alts),
    (r"\s?%|\s?퍼센트|\s?프로", "percent", lambda v: [r"half"] if v == 50 else (
        [r"fully|complete|entire|whole|full|all|certain|absolute|perfect|sure"] if v == 100 else [])),
    (r"\s?시(?=[^가-힣]|$|[에가는쯤경반])", "clock", lambda v: [r"o'?clock", r"[ap]\.?m\b", r"noon", r"midnight", r"dawn",
                                                              r"morning", r"evening", r"night"]),
    (r"\s?일(?=[^가-힣]|$|[이가은는을를의에도만째씩쯤동간전후뒤])", "days", _day_alts),
]


def digit_facts(src: str) -> list[DigitFact]:
    """What each number written with digits in a source line stands for, read from the word right after it."""
    out = []
    pos = 0
    for raw, values in source_numbers(src):
        i = src.find(raw, pos)
        if i < 0:
            continue
        pos = i + len(raw)
        after = src[pos:pos + 12]
        digits = re.sub(r"\D", "", raw.split()[0].replace(",", ""))
        value = int(digits) if raw[0].isdigit() and digits else 0
        kind, alts = "", []
        for rx, k, fn in SUFFIX_RULES:
            if re.match(rx, after):
                kind = k
                alts = [a for a in fn(value) if a]
                break
        if kind == "regnal-or-age":
            before = src[max(0, i - 6):i].rstrip()
            named = bool(re.search(r"[가-힣]$", before)) and not before.endswith(AGE_WORDS)
            kind, alts = ("regnal", []) if named else ("age", _year_alts(value))
        elif raw.endswith("조") and max(values or [0]) < 10**12:
            kind = "team"                    # 2인 1조 (a two-person team), 1조로: source_numbers dropped the 10^12
        out.append(DigitFact(raw, values, kind, alts, i))
    return out


_LIST_RE = re.compile(r"(\d+)\s?[가-힣]{0,2}\s?(?:,|~|∼|-|–|에서|부터|or|내지)\s?(\d+)")


def fact_status(src: str, fact: DigitFact, window: str) -> str:
    """'skipped' (a name, title or rough size), 'literal' (the number is there), 'normalised' (only its normal
    wording is there: a century, the twenties, a quarter, March) or 'missing'."""
    if fact.kind in SKIP_KINDS:
        return "skipped"
    if not fact.values:
        return "skipped"
    if number_present(fact.values, window):
        return "literal"
    for a in fact.alts:
        if re.search(r"(?<![A-Za-z])(?:" + a + r")", window, re.I):
            return "normalised"
    # a range or a list: 1~2, 4, 50 (40 or 50), 10, 12세, 1위에서 5위 - fine when one end is there or "a few"
    seg = src[max(0, fact.start - 8):fact.start + len(fact.raw) + 8]
    for m in _LIST_RE.finditer(seg):
        a, b = int(m.group(1)), int(m.group(2))
        cands = {a, b} | ({a * 10} if a < 10 <= b and b % 10 == 0 else set())
        if number_present(sorted(cands), window) or re.search(rf"\b(?:{APPROX})\b", window.lower()):
            return "normalised"
    return "missing"


def fact_present(src: str, fact: DigitFact, window: str) -> bool:
    return fact_status(src, fact, window) != "missing"


# ---------------------------------------------------------------------------------------------
# the English side: "five men", "three days", "12 knights"

# words before a number that make it a name, a rank or a position, not a count (level 5, chapter 12)
_LABEL_BEFORE = re.compile(r"(?:level|lv\.?|chapter|rank|grade|stage|class|no\.?|number|episode|volume|vol\.?|page|floor|"
                           r"room|year|age|aged|part|act)\s*$", re.I)
_NEXT_WORD = re.compile(r"\s+([A-Za-z]+)")


def target_cards(tgt: str) -> list[tuple[int, str, str, bool]]:
    """(number, the noun after it, the text, may be a name) for every count of 2 or more in an English line. The
    whole number phrase is read (a hundred and fifty = 150), and a number that belongs to a name or a title is no
    count: Eight Great Sects, Five Qi, Thousand Hands Buddha Gate (a capital inside a sentence). At the start of a
    sentence a capital says nothing: "Five Sword Masters clashed" is a count, "Eight Great Sects fell silent" a name -
    when a capitalised word follows, the card is kept but marked as possibly a name (the check only makes a candidate
    of it)."""
    out = []
    for p in english_numbers(tgt):
        if p.value < 2:
            continue
        after = tgt[p.end:]
        if after[:1] in ("-", "’", "'") or p.start > 0 and tgt[p.start - 1] in "-’'":
            continue                              # five-year, the 3rd's: part of a compound or a possessive
        m = _NEXT_WORD.match(after)
        if not m:
            continue
        noun = m.group(1)
        capital = tgt[p.start:p.start + 1].isupper()
        if capital and not is_sentence_start(tgt, p.start):
            continue                              # Thousand Hands, Eight Great Sects inside a sentence: a name
        if _LABEL_BEFORE.search(tgt[max(0, p.start - 12):p.start]):
            continue
        out.append((p.value, noun.lower(), tgt[p.start:p.end + m.end()], capital and noun[:1].isupper()))
    return out
