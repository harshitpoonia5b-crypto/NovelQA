"""Facts that must survive translation: counts, numbers, time units, relative days and plain opposites.

* number-conflict: the English states a count that contradicts the source - 세 명 (three) translated "five men",
  세 시간 / 3년 with another number of hours / years. Certain on a sure line pairing, otherwise a candidate.
  A count that is only left out is NOT a problem: Korean says 두 사람 where English says "they" or "the pair"
  (these are only counted in project.stats["facts"]["counts_not_literal"]).
* time-unit: the number is there but with another unit - 세 시간 is hours, not days; 사흘 is days, not weeks
* relative-day: 어제 / 어젯밤 (yesterday / last night) translated as "three nights earlier"
* number-missing (candidate): a number written with digits whose English is nowhere near, after reading it the
  way English says it (100년 = a century, 30대 = the thirties, 4분의 1 = a quarter, 3월 = March; see numnorm.py).
  Absence alone is usually not an error, so this only goes to the AI keep/reject filter.
* opposite-meaning (candidate): 검은 / 흰 (black / white) and 느리- / 빠르- (slow / fast) turned into their
  opposites, unless the source has both words or either side negates or contrasts them ("not black but white",
  "neither fast nor slow", "instead of snow, soot").

Only numbers followed by a counter are read as counts, so ordinary words that look like numbers (세 = world, 네 =
yes, 한 = did, 세대 = generation) are never taken for numbers.
"""
from __future__ import annotations

import re

from ..align import UNCERTAIN
from ..buckets import CANDIDATE, CERTAIN, DIAGNOSTIC
from ..model import Issue, Project
from ..numnorm import DigitFact, digit_facts, fact_status, target_cards
from ..text import number_present, snippet, source_numbers
from .common import Occurrences, pair_conf, pair_label

CHECK = "facts"

NATIVE = {"한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "석": 3, "네": 4, "넷": 4,
          "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9}
NATIVE_TENS = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50, "예순": 60, "일흔": 70, "여든": 80,
               "아흔": 90}
SINO = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9}
SINO_UNITS = {"십": 10, "백": 100, "천": 1000, "만": 10000}
# whole-word day counts
DAY_WORDS = {"하루": 1, "이틀": 2, "사흘": 3, "나흘": 4, "닷새": 5, "엿새": 6, "이레": 7, "여드레": 8, "아흐레": 9,
             "열흘": 10, "보름": 15}

# counter -> (kind, English words for it). kind "time" units must match; others only need the number.
COUNTERS = {
    "초": ("second", r"seconds?"), "분": ("minute", r"minutes?"), "시간": ("hour", r"hours?"),
    "일": ("day", r"days?"), "주": ("week", r"weeks?"), "주일": ("week", r"weeks?"),
    "개월": ("month", r"months?"), "달": ("month", r"months?"), "년": ("year", r"years?"),
    "해": ("year", r"years?"),
    "마리": ("", ""), "명": ("", ""), "장": ("", ""), "개": ("", ""), "번": ("", ""), "번째": ("ordinal", ""),
    "권": ("", ""), "살": ("", ""), "층": ("", ""), "걸음": ("", ""), "사람": ("", ""), "잔": ("", ""),
    "자루": ("", ""), "송이": ("", ""), "척": ("", ""), "대": ("", ""), "겹": ("", ""),
}
TIME_WORDS = {"second": r"seconds?", "minute": r"minutes?", "hour": r"hours?", "day": r"days?|nights?",
              "week": r"weeks?", "month": r"months?", "year": r"years?"}
# Sino numbers go with these counters, native numbers with the rest (세 시간, 삼십 분, 열 마리)
SINO_COUNTERS = {"초", "분", "일", "주", "주일", "개월", "년", "층"}
NATIVE_COUNTERS = set(COUNTERS) - {"일", "년", "개월", "주", "주일", "초"}

# a native number joins these only with a space: 세 대 (three vehicles) but 세대 (generation) is one word
SPACED_COUNTERS = {"대", "장", "척", "권", "잔"}

_native_ones = "|".join(sorted(NATIVE, key=len, reverse=True))
_native_tens = "|".join(sorted(NATIVE_TENS, key=len, reverse=True))
# tens and ones are one numeral with or without a space: 열세 = 열 세 = 13, 스물셋 = 스물 세 = 23
NATIVE_NUM = rf"(?:(?:{_native_tens})(?:\s?(?:{_native_ones}))?|(?:{_native_ones}))"
SINO_NUM = r"(?:[일이삼사오육칠팔구]?[천])?(?:[일이삼사오육칠팔구]?[백])?(?:[일이삼사오육칠팔구]?[십])?[일이삼사오육칠팔구]?"
_counters = "|".join(sorted(COUNTERS, key=len, reverse=True))
QUANTITY_RE = re.compile(rf"(?<![가-힣\d])(?P<num>\d[\d,]*|{NATIVE_NUM}|{SINO_NUM})\s?(?P<counter>{_counters})"
                         rf"(?=[^가-힣]|$|[이가은는을를의에도만째씩쯤동간전후뒤])")
DAYS_RE = re.compile(r"(?<![가-힣])(" + "|".join(DAY_WORDS) + r")(?=[^가-힣]|$|[이가은는을를의에도만째씩쯤동간전후뒤])")
OBJECT_BEFORE = re.compile(r"[을를]\s?$")
# 열흘하고도 이틀 (ten days and also two days): the day words are added up, unlike 하루 이틀 (a day or two)
DAY_SUM_RE = re.compile(r"(?<![가-힣])(" + "|".join(DAY_WORDS) + r")(?:하고도|하고|과|와|에다가?|하고서)\s?(" +
                        "|".join(DAY_WORDS) + r")(?=[^가-힣]|$|[이가은는을를의에도만째씩쯤동간전후뒤])")
YESTERDAY_RE = re.compile(r"(?<![가-힣])(?:어젯밤|어제|간밤)(?![가-힣]*(?:처럼|같))")
NOT_YESTERDAY = re.compile(r"\b(?:two|three|four|five|six|seven|several|many|\d+)\s+(?:nights?|days?|weeks?)\s+"
                           r"(?:ago|earlier|before|prior)\b", re.I)
# the source says another day itself (사흘 전, 그저께, 아니 어제 ...): "three days ago" may be right
OTHER_DAY_RE = re.compile(r"(?<![가-힣])(?:그저께|그제|엊그제|엊그저께|(?:이틀|사흘|나흘|닷새|엿새|이레|열흘|며칠|\d+\s?일)\s?(?:전|前|이전|앞))"
                          r"|(?<![가-힣])(?:지난주|지난달|작년|재작년|전날|그날)")
# (Korean word, the opposite word in Korean, English that is fine, English that is the opposite, word, opposite)
OPPOSITES = [
    (re.compile(r"(?<![가-힣])(?:검은|검정|까만|새까만|시커먼|새카만|검었|까맣|시커멓|새카맣)"), re.compile(r"(?:흰|하얀|새하얀|하얗|희|백색|순백)"),
     re.compile(r"\b(?:black|dark|jet|ebony|pitch|inky|onyx|coal|raven|sable)", re.I), re.compile(r"\bwhite\b", re.I),
     "black", "white"),
    (re.compile(r"(?<![가-힣])(?:흰|하얀|새하얀|하얗|백색|순백)(?!자위)"), re.compile(r"(?:검|까만|까맣|새까|시커|새카|흑)"),
     re.compile(r"\b(?:white|pale|snowy|ivory|silver|alabaster|milky|pure)", re.I), re.compile(r"\bblack\b", re.I),
     "white", "black"),
    (re.compile(r"느리|느린|느려|느렸|느릿"), re.compile(r"빠르|빠른|빨라|빨랐|빨리|재빨|급히|서둘"),
     re.compile(r"\b(?:slow|sluggish|leisurely|unhurried|crawl|gradual)", re.I),
     re.compile(r"\b(?:fast|faster|fastest|quick|quicker|quickly|rapid|rapidly|swift|swiftly)\b", re.I), "slow", "fast"),
    (re.compile(r"빠르|빠른|빨라|빨랐"), re.compile(r"느리|느린|느려|느렸|느릿|천천히|서서히|느긋"),
     re.compile(r"\b(?:fast|quick|rapid|swift|speed|hurried|hasty|brisk|instant)", re.I),
     re.compile(r"\b(?:slow|slower|slowest|slowly)\b", re.I), "fast", "slow"),
]
KO_NEGATION = re.compile(r"아니|않|없|말고|대신|못|지도|듯|보다|커녕")            # 검은 것이 아닌, 빠르지도 느리지도, 느린 듯
EN_NEGATION = re.compile(r"\b(?:not|no|never|without|instead|neither|nor|rather|than|devoid|lacking|lacked|lack|nothing"
                         r"|but)\b|n't\b", re.I)


def _sino_value(s: str) -> int | None:
    if not s:
        return None
    total, digit = 0, None
    for c in s:
        if c in SINO:
            digit = SINO[c]
        elif c in SINO_UNITS:
            total += (digit or 1) * SINO_UNITS[c]
            digit = None
        else:
            return None
    return total + (digit or 0)


def _native_value(s: str) -> int | None:
    s = re.sub(r"\s", "", s)
    for tens in sorted(NATIVE_TENS, key=len, reverse=True):
        if s.startswith(tens):
            rest = s[len(tens):]
            if not rest:
                return NATIVE_TENS[tens]
            return NATIVE_TENS[tens] + NATIVE[rest] if rest in NATIVE else None
    return NATIVE.get(s)


def quantities(src: str) -> list[tuple[str, int, str]]:
    """(source words, value, unit kind) for every counted quantity in a Korean line."""
    out = []
    for m in QUANTITY_RE.finditer(src):
        num, counter = m.group("num"), m.group("counter")
        if not num:
            continue
        if counter == "분" and src[m.end():m.end() + 1] == "의":
            continue                        # 100분의 1: a fraction
        if num[0].isdigit():
            value = int(num.replace(",", ""))
        elif counter in NATIVE_COUNTERS and _native_value(num) is not None:
            if counter in SPACED_COUNTERS and m.group(0) == num + counter:
                continue                    # 세대 (generation), not 세 대
            if num == "한" and OBJECT_BEFORE.search(src[max(0, m.start() - 3):m.start()]) and \
                    re.match(r"[은는이가]", src[m.end():m.end() + 1]):
                continue                    # 치료를 한 시간은 (the time one did the treatment): 한 is the verb here
            value = _native_value(num)
        elif counter in SINO_COUNTERS and _sino_value(num) is not None:
            spaced = m.group(0).strip() != num + counter
            if len(num) == 1 and not (num in "삼사오육칠팔구십" and counter in ("분", "초", "년") and spaced):
                continue                    # 이 분 (this person), 칠 일 (치다), 구분, 십분: ordinary words
            value = _sino_value(num)
        else:
            continue
        if value is None or value == 0:
            continue
        out.append((m.group(0).strip(), value, COUNTERS[counter][0]))
    summed: set[int] = set()
    for m in DAY_SUM_RE.finditer(src):
        out.append((m.group(0), DAY_WORDS[m.group(1)] + DAY_WORDS[m.group(2)], "day"))
        summed.update((m.start(1), m.start(2)))
    days = [d for d in DAYS_RE.finditer(src) if d.start(1) not in summed]
    for n, m in enumerate(days):
        near = [d for d in days[max(0, n - 1):n] + days[n + 1:n + 2] if abs(d.start() - m.start()) <= 6]
        if not near:                        # 하루 이틀 (a day or two): an idiom, not a count
            out.append((m.group(1), DAY_WORDS[m.group(1)], "day"))
    return out


# other ways to say a number of days
DAY_ALTERNATIVES = {7: r"(?:a|one) week", 14: r"two weeks|(?:a )?fortnight",
                    15: r"two weeks|(?:a )?fortnight|half (?:a )?month|half-month", 30: r"(?:a|one) month"}


def _unit_near(value: int, tgt: str) -> set[str]:
    """Time units written right after the number in the English (three days -> {'day'})."""
    from ..text import number_forms
    found = set()
    low = tgt.lower()
    forms = sorted({f.strip() for f in number_forms(value) if len(f.strip()) > 1}, key=len, reverse=True)
    for f in forms:
        for m in re.finditer(r"(?<![a-z\d])" + re.escape(f) + r"(?![a-z\d])", low):
            after = low[m.end():m.end() + 30]
            for kind, rx in TIME_WORDS.items():
                if re.match(rf"[\s-]+(?:[a-z]+[\s-]+)?(?:{rx})\b", after):
                    found.add(kind)
    return found




# ---------------------------------------------------------------------------------------------
# number-conflict: what else the source may stand for, and which English counts are not counts of things

NATIVE_WORD_RE = re.compile(rf"(?<![가-힣])({NATIVE_NUM}|하나|둘|셋|넷)(?=[^가-힣]|$|[이가은는을를의에도만째씩쯤살])")
NOT_A_COUNT = re.compile(r"^(?:" + "|".join(TIME_WORDS.values()) + r"|times|of|or|and|to|percent|more|less|in|at|on|a|p|am|pm|"
                         r"steps?|paces?|meters?|metres?|feet|foot|miles?|inches?|cm|kg|pounds?|hundred|thousand)$", re.I)


def broad_source_values(src: str) -> set[int]:
    """Every number the source line (and its neighbours) may be saying, in any way: digits, counts, day words,
    bare native numbers, 양 / 쌍 (two), and 30대 / 170센티 후반대 / 10여 명 style ranges."""
    vals: set[int] = set()
    for _raw, values in source_numbers(src):
        vals.update(values)
    for m in re.finditer(r"(\d+)0\s?[가-힣]{0,3}?\s?(?:초반|중반|후반)?(?:대|여|남짓|넘)", src):
        base = int(m.group(1)) * 10
        vals.update(range(base, base + 10))
    for _words, value, _kind in quantities(src):
        vals.add(value)
    if re.search(r"(?<![가-힣])(?:양|쌍|둘|두)", src):
        vals.add(2)                                   # 양쪽, 양손, 쌍검: both / two
    for m in DAYS_RE.finditer(src):
        vals.add(DAY_WORDS[m.group(1)])
    for m in DAY_SUM_RE.finditer(src):
        vals.add(DAY_WORDS[m.group(1)] + DAY_WORDS[m.group(2)])
    for m in NATIVE_WORD_RE.finditer(src):
        v = _native_value(m.group(1)) or {"하나": 1, "둘": 2, "셋": 3, "넷": 4}.get(m.group(1))
        if v:
            vals.add(v)
    for m in re.finditer(r"(?<![가-힣])([일이삼사오육칠팔구십백천]+)(?=\s?(?:번|년|명|살|세|분|초|개월|일|층|마리|개|장))", src):
        v = _sino_value(m.group(1))
        if v:
            vals.add(v)
    return vals


def _same_number(words: str, raw: str) -> bool:
    """The digits of a counted quantity (words: 3시간) are the digit number raw (3), not just start like it (30)."""
    head = raw.split()[0]
    return words.startswith(head) and not words[len(head):len(head) + 1].isdigit()


def _counter_of(words: str) -> str:
    return next((c for c in sorted(COUNTERS, key=len, reverse=True) if words.endswith(c)), "")


def conflicting_count(words: str, value: int, kind: str, cards, source_values: set[int]):
    """The English count (number, text, may be a name) that contradicts a source count, or None. The English number
    must be one the source never says, followed by a noun of the same sort (years for 년, times for 번, a thing for 명)."""
    counter = _counter_of(words)
    for w, noun, span, maybe_name in cards:
        if w == value or w in source_values:
            continue
        if kind in TIME_WORDS:
            if not re.fullmatch(TIME_WORDS[kind], noun):
                continue
        elif counter == "번":
            if noun != "times":
                continue
        elif counter == "살":
            if not re.fullmatch(r"years?", noun):
                continue
        elif NOT_A_COUNT.match(noun):
            continue
        return w, span, maybe_name
    return None


def opposite_findings(src: str, tgt: str, src_window: str) -> list[tuple[str, str, str, str]]:
    """(word, other, source word, English word) where the English has the opposite colour or speed and nothing
    explains it: the source window has both words, or either side negates or contrasts them."""
    out = []
    for src_rx, anti_rx, ok_rx, bad_rx, word, other in OPPOSITES:
        ms = src_rx.search(src)
        if not ms or ok_rx.search(tgt):
            continue
        mb = bad_rx.search(tgt)
        if not mb or anti_rx.search(src_window):
            continue
        if KO_NEGATION.search(src[max(0, ms.start() - 12):ms.end() + 12]):
            continue
        if EN_NEGATION.search(tgt[max(0, mb.start() - 40):mb.end() + 25]):
            continue
        out.append((word, other, ms.group(0), mb.group(0)))
    return out


# ---------------------------------------------------------------------------------------------

def run(project: Project) -> list[Issue]:
    if not any(ch.source for ch in project.chapters):
        return []
    korean = project.lang == "ko"
    out: list[Issue] = []
    normalised, not_literal = Occurrences(), Occurrences()

    def make(ch, k, code, sev, msg, sug, src, tgt, mark, bucket=CERTAIN, anchor=None):
        return Issue(CHECK, code, sev, msg, chapter=ch.name, loc=pair_label(ch, k), source=snippet(src),
                     target=snippet(tgt, mark), highlight=[mark] if mark and mark in tgt else [],
                     suggestion=sug, bucket=bucket, anchor=anchor or {})

    def add(*args, **kw):
        out.append(make(*args, **kw))

    for ch in project.chapters:
        for k, (si, ti) in enumerate(ch.pairs):
            if not si or not ti:
                continue
            src = " ".join(ch.source[i].text for i in si)
            tgt = " ".join(ch.target[j].text for j in ti)
            src_window, window = ch.window(k, 1)
            where = {"s": list(si), "t": list(ti)}

            # numbers written with digits: only what the English says nowhere near, after normalising
            digits_missing: list[DigitFact] = []
            pending: list[tuple[DigitFact, Issue]] = []
            if ch.source[si[0]].kind != "h":
                facts = digit_facts(src) if korean else [DigitFact(raw, vals, "", [], 0)
                                                         for raw, vals in source_numbers(src) if vals]
                for fact in facts:
                    status = fact_status(src, fact, window)
                    if status == "normalised":
                        normalised.add(ch.name, pair_label(ch, k), snippet(src, fact.raw), snippet(tgt))
                    elif status == "missing" and not any(f.raw == fact.raw for f in digits_missing):
                        digits_missing.append(fact)
                        pending.append((fact, make(ch, k, "number-missing", "low",
                            f"The number “{fact.raw}” in the source is not in the translation (unverified: it may "
                            f"be written another way).", "Check that the number was kept.",
                            snippet(src, fact.raw), tgt, "", CANDIDATE,
                            {**where, "claim": f"The source number {fact.raw} does not appear in the translation.",
                             "kind": "number"})))
            conflicted: set[str] = set()         # numbers the English contradicts: no separate "missing" for them
            if not korean or not re.search(r"[가-힣]", src):
                out.extend(i for _, i in pending)
                continue

            # counted quantities: a time unit that changed, or an English count the source never says
            source_values = None
            cards = target_cards(tgt)
            counted = quantities(src)
            # a count is only anchored when it is the only one of its sort on both sides (one quantity in the
            # source line, one number of things in the English) or when its unit says what it counts (years, days)
            things = [q for q in counted if q[2] not in TIME_WORDS and q[2] != "ordinal" and q[1] >= 2]
            for words, value, kind in counted:
                unit = f"{kind}{'s' if value > 1 else ''}"
                if kind == "day" and value in DAY_ALTERNATIVES and \
                        re.search(rf"\b(?:{DAY_ALTERNATIVES[value]})\b", window, re.I):
                    continue
                if kind in TIME_WORDS:
                    # a unit that another quantity of the same number in the source accounts for is not a mistake
                    units = _unit_near(value, window) - {k for _w, v, k in counted if v == value}
                    if units and kind not in units and not re.search(rf"\b(?:{TIME_WORDS[kind]})\b", window, re.I):
                        add(ch, k, "time-unit", "high",
                            f"The source says {words} ({value} {unit}), but the translation has the number with "
                            f"another time unit ({', '.join(sorted(units))}).",
                            f"Use {value} {unit}.", src, tgt, "")
                        continue
                if kind == "ordinal" or value == 1:
                    continue            # 1 ("a", "an" ... are everywhere); ordinals: not checked
                if words[0].isdigit() and not any(_same_number(words, f.raw) for f in digits_missing):
                    continue            # digits that the English has (maybe written another way)
                if number_present([value], tgt):
                    continue
                if source_values is None:
                    source_values = broad_source_values(src_window)
                found = conflicting_count(words, value, kind, cards, source_values)
                if found:
                    w, span, maybe_name = found
                    conflicted.add(words)
                    sure = pair_conf(ch, k) >= UNCERTAIN and not maybe_name and \
                        (kind in TIME_WORDS or (len(things) == 1 and len(cards) == 1))
                    claim = f"The source says {words} ({value}), the translation “{span}”."
                    add(ch, k, "number-conflict", "high",
                        f"The source says {words} ({value}{' ' + unit if kind in TIME_WORDS else ''}), but the "
                        f"translation says “{span}”.", f"Check the number against the source: it is {value}.",
                        src, tgt, span, CERTAIN if sure else CANDIDATE,
                        None if sure else {**where, "claim": claim, "kind": "number"})
                elif not words[0].isdigit() and not number_present([value], window):
                    not_literal.add(ch.name, pair_label(ch, k), snippet(src, words), snippet(tgt))

            out.extend(i for f, i in pending if not any(_same_number(c, f.raw) for c in conflicted))

            # 어제 / 어젯밤 translated as "three nights earlier" (unless the source itself says another day)
            if YESTERDAY_RE.search(src) and not OTHER_DAY_RE.search(src):
                m = NOT_YESTERDAY.search(tgt)
                if m:
                    add(ch, k, "relative-day", "high",
                        f"The source says yesterday / last night (어제 / 어젯밤), the translation “{m.group(0)}”.",
                        "Use “yesterday” / “last night”.", src, tgt, m.group(0))

            for word, other, src_word, bad in opposite_findings(src, tgt, src_window):
                add(ch, k, "opposite-meaning", "medium",
                    f"The source says {word} ({src_word}), the translation “{bad}” (unverified).",
                    f"Check the line: the source means {word}, not {other}.", src, tgt, bad, CANDIDATE,
                    {**where, "claim": f"The source says {word} ({src_word}); the translation says “{bad}”.",
                     "kind": "meaning"})

    project.stats["facts"] = {"numbers_normalised": normalised.count, "counts_not_literal": not_literal.count}
    for occ, code, msg in ((normalised, "number-normalised",
                            "Numbers the translation writes another way (a century, the twenties, a quarter, March)."),
                           (not_literal, "count-not-literal",
                            "Counts the translation leaves out or turns into a pronoun (두 사람 = they, the pair).")):
        if occ.count:
            issue = occ.to_issue(CHECK, code, "info", msg)
            issue.bucket = DIAGNOSTIC
            out.append(issue)
    return out
