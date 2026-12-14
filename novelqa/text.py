"""Language detection, tokenisation, Korean particles, numbers and small string helpers."""
from __future__ import annotations

import re
from collections import Counter
from typing import NamedTuple

HANGUL_RE = re.compile(r"[가-힣]")
HAN_RE = re.compile(r"[一-鿿㐀-䶿]")
KANA_RE = re.compile(r"[぀-ヿ]")
CJK_RE = re.compile(r"[가-힣㄰-㆏一-鿿㐀-䶿぀-ヿ]")

# Korean words: Hangul runs (optionally with internal middle dots for names like 레오·나).
KO_WORD_RE = re.compile(r"[가-힣]+")
ZH_RUN_RE = re.compile(r"[一-鿿㐀-䶿]+")
EN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*[A-Za-z]|[A-Za-z]")

# Particles / copula endings that may follow a noun. Longest first so stripping prefers them.
KO_PARTICLES = sorted(set("""
이 가 은 는 을 를 의 에 와 과 도 만 로 랑 야 아 여 님 씨 군 양 께 들
에게 에서 한테 으로 처럼 보다 까지 부터 마저 조차 이나 나 이랑 라고 이라고 라는 이라는 이며 며
이고 고 이야 이여 이다 다 입니다 이었다 였다 이지 지 인 이란 란 께서 께는 께도 에겐 한텐 이든 든
이면 면 이라면 라면 이었 였 으로서 로서 으로써 로써 에게서 한테서 에서는 에서도 에게는 에게도
에는 에도 으로는 로는 만큼 대로 밖에 뿐 뿐이다 이랑은 와는 과는 와의 과의 와도 과도 이지만 지만
님께서 님은 님이 님의 님을 님께 님에게 님도 님과 님이여 들이 들은 들의 들을 들에게 들도 들과 들로
""".split()), key=len, reverse=True)
KO_PARTICLE_ALT = "|".join(KO_PARTICLES)
# A glossary term must end at a word boundary, optionally followed by up to two particles.
KO_BOUNDARY_AFTER = rf"(?=(?:(?:{KO_PARTICLE_ALT}){{0,2}})(?![가-힣]))"
KO_BOUNDARY_BEFORE = r"(?<![가-힣])"


_TRAD_ONLY = set("們這說國會來時個為學對後應發開關見長門問間現動體點過還進經語讀實邊無歲變聽買賣飛馬鳥魚書車東樂業務")
_SIMP_ONLY = set("们这说国会来时个为学对后应发开关见长门问间现动体点过还进经语读实边无岁变听买卖飞马鸟鱼书车东乐业务")


def chinese_script(texts) -> str:
    """'hant' (Traditional) or 'hans' (Simplified), from characters that differ between the two."""
    trad = simp = 0
    for t in texts:
        trad += sum(1 for c in t if c in _TRAD_ONLY)
        simp += sum(1 for c in t if c in _SIMP_ONLY)
        if trad + simp > 2000:
            break
    return "hant" if trad > simp else "hans"


def chapter_chars(segs) -> int:
    """Characters in a chapter, spaces included, one separator between paragraphs (scene breaks ignored)."""
    texts = [s.text for s in segs if s.kind != "hr"]
    return sum(len(t) for t in texts) + max(0, len(texts) - 1)


LATIN_RE = re.compile(r"[A-Za-z]")


def script_profile(texts, limit: int = 60000) -> dict:
    """Share of Hangul, Han (Chinese characters), kana and Latin letters in a sample of texts."""
    counts = Counter()
    seen = 0
    for t in texts:
        counts["hangul"] += len(HANGUL_RE.findall(t))
        counts["han"] += len(HAN_RE.findall(t))
        counts["kana"] += len(KANA_RE.findall(t))
        counts["latin"] += len(LATIN_RE.findall(t))
        seen += len(t)
        if seen > limit:
            break
    total = sum(counts.values())
    out = {k: counts[k] / total if total else 0.0 for k in ("hangul", "han", "kana", "latin")}
    out["cjk"] = out["hangul"] + out["han"] + out["kana"]
    out["letters"] = total
    return out


def describe_script(profile: dict) -> str:
    parts = [(profile[k], name) for k, name in (("hangul", "Hangul"), ("han", "Chinese characters"),
                                                ("kana", "kana"), ("latin", "Latin letters"))]
    return ", ".join(f"{name} {share:.0%}" for share, name in sorted(parts, reverse=True) if share >= 0.01) or "no text"


def detect_lang(texts) -> str:
    counts = Counter()
    for t in texts:
        counts["ko"] += len(HANGUL_RE.findall(t))
        counts["zh"] += len(HAN_RE.findall(t))
        counts["ja"] += len(KANA_RE.findall(t))
        if sum(counts.values()) > 20000:
            break
    if counts["ja"] > counts["ko"] and counts["ja"] > 0.05 * counts["zh"]:
        return "ja"
    return "ko" if counts["ko"] >= counts["zh"] else "zh"


def ko_stems(token: str) -> list[str]:
    """The token plus versions with one or two trailing particles removed (반에게는 -> 반에게, 반)."""
    out = [token]
    cur = token
    for _ in range(2):
        for p in KO_PARTICLES:
            if cur.endswith(p) and len(cur) > len(p):
                cur = cur[: -len(p)]
                out.append(cur)
                break
        else:
            break
    return out


def source_words(text: str, lang: str) -> list[str]:
    """Candidate source-language words (Korean: words + particle-stripped stems)."""
    if lang == "ko":
        words = []
        for w in KO_WORD_RE.findall(text):
            words.extend(ko_stems(w))
        return words
    return ZH_RUN_RE.findall(text)


def letters(text: str) -> int:
    """Number of letters/digits/CJK characters (whitespace and punctuation ignored)."""
    return sum(1 for c in text if c.isalnum())


# ---------------------------------------------------------------------------------------------
# English sentence positions

SENT_START_RE = re.compile(r"(?:^|[.!?…:;—–]\s*[\"“”'‘’)\]]*\s+|[\"“‘(\[—–\-*~<]\s*)$")


def is_sentence_start(text: str, pos: int) -> bool:
    """True when the word starting at `pos` begins a sentence (so its capital tells us nothing)."""
    before = text[max(0, pos - 6):pos]
    return pos == 0 or bool(SENT_START_RE.search(before))


# ---------------------------------------------------------------------------------------------
# Numbers

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen " \
        "fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
        "nine": "ninth", "twelve": "twelfth"}


def num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            head, rest = divmod(n, size)
            return num_words(head) + " " + name + (" " + num_words(rest) if rest else "")
    return str(n)


def ordinal_words(n: int) -> str:
    w = num_words(n)
    head, _, last = w.rpartition(" ") if " " in w else ("", "", w)
    pre, dash, tail = last.rpartition("-")
    if tail in _ORD:
        tail = _ORD[tail]
    elif tail.endswith("y"):
        tail = tail[:-1] + "ieth"
    else:
        tail += "th"
    last = pre + dash + tail
    return (head + " " + last).strip()


def number_forms(n: int) -> list[str]:
    forms = [str(n), f"{n:,}", num_words(n), ordinal_words(n)]
    if n < 100:
        forms += [f"{n}st", f"{n}nd", f"{n}rd", f"{n}th"]
    if n >= 100 and num_words(n).startswith("one "):
        forms.append("a " + num_words(n)[4:])     # "a hundred thousand"
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size and n % (size // 10) == 0:
            forms.append(f"{n / size:g} {name}")  # "30 million", "2.5 million"
    if n % 10 == 0 and 20 <= n <= 90:
        forms.append(num_words(n)[:-1] + "ies")   # "twenties", "thirties" (not "thirtys")
    if n == 10:
        forms += ["teens", "teenage", "teenager", "teenagers"]
    if n == 2:
        forms += ["twice", "both", "pair", "couple", "double", "second"]
    if n == 1:
        forms += ["once", "a ", "an ", "single", "lone", "first"]
    if n == 3:
        forms += ["thrice", "triple"]
    if n == 12:
        forms += ["dozen"]
    # a bare "hundred" / "thousand" is checked in number_present, so "three hundred" is not 100
    if n == 10000:
        forms += ["ten thousand", "10k", "myriad"]
    if n == 50:
        forms += ["half"]
    return forms


# digits followed by unit characters: 1만, 2,300만, 2천만 (천 x 만), 1.5억, 3천5백 ...
KO_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([십백천]?[만억조]|[십백천])?")
ZH_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([十百千]?[万萬亿億兆]|[十百千])?")
_UNITS = {"십": 10, "백": 100, "천": 1000, "만": 10**4, "억": 10**8, "조": 10**12,
          "十": 10, "百": 100, "千": 1000, "万": 10**4, "萬": 10**4, "亿": 10**8, "億": 10**8, "兆": 10**12}


def _is_team_word(text: str, m: re.Match) -> bool:
    """1조 as a team or squad (2인 1조, 1조로, 3조가), not the unit 10^12."""
    return text[max(0, m.start() - 2):m.start()].rstrip().endswith("인") or bool(re.match(r"[로가는이]", text[m.end():m.end() + 1]))


def _unit_value(units: str) -> int:
    value = 1
    for u in units or "":
        value *= _UNITS[u]
    return value


def source_numbers(text: str) -> list[tuple[str, list[int]]]:
    """Numbers written with digits in the source, with the values they may stand for. Unit characters are
    applied (1만 = 10,000; 2,300만 = 23,000,000; 2천만 = 20,000,000), and a run such as 1억 2천만 or 10만 5천
    also stands for its total (120,000,000; 105,000)."""
    matches = list((KO_NUM_RE if HANGUL_RE.search(text) else ZH_NUM_RE).finditer(text))
    out, groups = [], []                 # groups: (match, value with units, unit) for building totals
    for m in matches:
        raw = m.group(1).replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        unit = m.group(2)
        if unit and unit[-1] == "조" and _is_team_word(text, m):
            unit = unit[:-1] or None         # 2인 1조 (two-person team), 1조로 (as a team): not 10^12
        vals = [val]
        if unit:
            vals.append(val * _unit_value(unit))
        out.append((m.group(0).strip(), [int(v) for v in vals if v == int(v)]))
        groups.append((m, vals[-1], unit, len(out) - 1))
    # runs of unit numbers written next to each other, largest unit first: add their total
    i = 0
    while i < len(groups):
        j, total = i, groups[i][1]
        while j + 1 < len(groups) and groups[j][2] and groups[j + 1][2] and \
                not text[groups[j][0].end():groups[j + 1][0].start()].strip() and groups[j + 1][1] < groups[j][1]:
            j += 1
            total += groups[j][1]
        if j > i and total == int(total):
            for *_, k in groups[i:j + 1]:
                out[k][1].append(int(total))
        i = j + 1
    return out


NUMBER_WORDS = set(_ONES) | set(_TENS[2:]) | {"hundred", "thousand", "million", "billion", "and", "a", "one"}


ROMAN = {2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X", 11: "XI", 12: "XII",
         13: "XIII", 14: "XIV", 15: "XV", 16: "XVI", 17: "XVII", 18: "XVIII", 19: "XIX", 20: "XX"}


def _roman_present(v: int, target: str) -> bool:
    """A Roman numeral written in capitals (Martellus II). A lone V or X must follow a capitalised word."""
    numeral = ROMAN.get(v)
    if not numeral:
        return False
    if len(numeral) == 1:
        return bool(re.search(r"[A-Z][a-z]+ " + numeral + r"(?![A-Za-z])", target))
    return bool(re.search(r"(?<![A-Za-z])" + numeral + r"(?![A-Za-z])", target))


# ---------------------------------------------------------------------------------------------
# English number phrases: the whole phrase is the number ("a hundred and fifty", not "fifty")

_WORD_NUM = {w: i for i, w in enumerate(_ONES)}
_WORD_NUM.update({w: 10 * i for i, w in enumerate(_TENS) if w != "_"})
_BIG_SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "dozen": 12}
_ATOM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?|[A-Za-z]+")


class NumberPhrase(NamedTuple):
    start: int
    end: int
    value: int
    text: str


def _atoms(text: str) -> list[tuple[int, int, str, int]]:
    """(start, end, kind, value) for the words and digits of a text; kind: ones, teens, tens, hundred, scale, digit,
    and, a or other. A hyphenated word is cut at its hyphens (twenty-five)."""
    out = []
    for m in _ATOM_RE.finditer(text):
        w = m.group(0).lower()
        kind, value = "other", 0
        if w[0].isdigit():
            try:
                f = float(w.replace(",", ""))
                kind, value = "digit", (int(f) if f == int(f) else -1)
            except ValueError:
                pass
        elif w in _WORD_NUM and w != "zero":
            value = _WORD_NUM[w]
            kind = "ones" if value < 10 else "teens" if value < 20 else "tens"
        elif w == "hundred":
            kind, value = "hundred", 100
        elif w in _BIG_SCALE:
            kind, value = "scale", _BIG_SCALE[w]
        elif w == "and":
            kind = "and"
        elif w in ("a", "an"):
            kind = "a"
        out.append((m.start(), m.end(), kind, value))
    return out


def _joined(text: str, a_end: int, b_start: int) -> bool:
    """Nothing but spaces and hyphens between two words."""
    return text[a_end:b_start].strip(" -") == ""


def _take_phrase(text: str, atoms: list, i: int):
    """The number phrase that starts at atom i: (NumberPhrase or None, index of the next atom to look at)."""
    n = len(atoms)
    total = cur = 0
    state = ""                       # what the last atom was: a, digit, ones, ones2 (twenty-FIVE), teens, tens, ...
    last, j = None, i
    while j < n:
        a_s, a_e, k, v = atoms[j]
        if j > i and not _joined(text, atoms[j - 1][1], a_s):
            break
        if k == "a":
            if j != i or not (j + 1 < n and atoms[j + 1][2] in ("hundred", "scale")):
                break
            cur, state = 1, "a"
        elif k == "digit":
            if j != i or v < 0:
                break
            cur, state = v, "digit"
        elif k == "ones":
            if state not in ("", "tens", "hundred", "and", "scale"):
                break
            cur += v
            state = "ones2" if state == "tens" else "ones"
        elif k in ("teens", "tens"):
            if state not in ("", "hundred", "and", "scale"):
                break
            cur += v
            state = k
        elif k == "hundred":
            if state not in ("", "ones", "teens", "a", "digit"):
                break
            cur, state = (cur or 1) * 100, "hundred"
        elif k == "scale":
            if state in ("scale", "and") or (state == "" and j != i):
                break
            total, cur, state = total + (cur or 1) * v, 0, "scale"
        elif k == "and":
            if state in ("hundred", "scale") and j + 1 < n and atoms[j + 1][2] in ("ones", "teens", "tens") \
                    and _joined(text, a_e, atoms[j + 1][0]):
                state = "and"
                j += 1
                continue
            break
        else:
            break
        last = j
        j += 1
    if last is None:
        return None, max(j, i + 1)
    s, e = atoms[i][0], atoms[last][1]
    return NumberPhrase(s, e, total + cur, text[s:e]), last + 1


def english_numbers(text: str) -> list[NumberPhrase]:
    """Every complete number phrase of an English text with its value: 150, 1,500, fifty, twenty-five, a hundred and
    fifty, two hundred thirty, fifteen hundred, two thousand five hundred, 5 million, a dozen. Two numbers side by
    side that do not make one (one two three) are separate phrases; a hyphenated compound (five-year) is cut at its
    hyphen, which the caller sees right after the phrase."""
    atoms = _atoms(text)
    out, i = [], 0
    while i < len(atoms):
        phrase, i = _take_phrase(text, atoms, i)
        if phrase:
            out.append(phrase)
    return out


def number_present(values: list[int], target: str) -> bool:
    t = target.lower().replace("‑", "-")
    digits = {int(d.replace(",", "")) for d in re.findall(r"\d[\d,]*", t) if d.replace(",", "").isdigit()}
    phrases = {p.value for p in english_numbers(target)}
    for v in values:
        if v in digits or v in phrases:
            return True
        if _roman_present(v, target):
            return True
        if 1100 <= v <= 9900 and v % 100 == 0 and v % 1000 and \
                re.search(rf"(?<![a-z]){num_words(v // 100)} hundred(?![a-z])", t):
            return True                                  # "twelve hundred" = 1200
        if v == 1 and re.search(r"(?<![a-z])(?:another|year-round)(?![a-z])", t):
            return True
        for f in number_forms(v):
            if f.strip() and re.search(r"(?<![a-z])" + re.escape(f.strip()) + r"(?![a-z])", t):
                return True
        words = num_words(v) if v >= 100 else ""
        if words.startswith("one "):                     # "a full hundred thousand", "hundred thousand men"
            bare = words[4:]
            for m in re.finditer(r"(?<![a-z])" + re.escape(bare) + r"(?![a-z])", t):
                before = re.findall(r"[a-z]+", t[:m.start()])
                if not before or before[-1] not in NUMBER_WORDS:   # not "two hundred thousand"
                    return True
    return False


# ---------------------------------------------------------------------------------------------

def levenshtein(a: str, b: str, limit: int = 99) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        best = i
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            cur.append(v)
            best = min(best, v)
        if best > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def snippet(text: str, around: str | None = None, width: int = 220) -> str:
    """Shorten text for the report, keeping `around` visible when given."""
    text = text.strip()
    if len(text) <= width:
        return text
    if around:
        i = text.find(around)
        if i < 0:
            i = text.lower().find(around.lower())
        if i >= 0:
            start = max(0, i - width // 2)
            end = min(len(text), start + width)
            return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")
    return text[:width] + "…"
