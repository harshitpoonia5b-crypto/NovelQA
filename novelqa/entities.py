"""Characters as entities: who a line is about (from the source and the glossary) and their gender.

The glossary's gender is a fact. When the source line is about one character, the pronouns of the English line
must match that character's glossary gender - the surrounding English may itself be wrong, so it is never used
to decide a character's gender.

The first half of this file pairs lines (CharacterIndex.find / by_form / regex): its behaviour must not change,
because the pairing and the caches depend on it. The second half serves the character checks
(checks/characters.py): who is meant where a line only seems to name someone - counters such as 두 마리, short
forms of long names, the English spelling a translator really uses, and which pronoun is syntactically bound to a
name. Those are new methods and functions, so they can be strict without moving a single pair.
"""
from __future__ import annotations

import re

from .hangul import hangul_key, latin_key

MALE = re.compile(r"\b(?:he|him|his|himself)\b", re.I)
FEMALE = re.compile(r"\b(?:she|her|hers|herself)\b", re.I)
# Korean pronouns: 그녀 = she; 그는/그가/그의/그를/그에게 = he (그 alone is often "that")
KO_SHE = re.compile(r"그녀")
KO_HE = re.compile(r"그(?:는|가|의|를|에게|도|와|한테)(?=\s|$|[.,!?…”’\"'])")
# other words for a person of one gender: when the source has one, an English pronoun of that gender may be
# about them (놈과 베스 공작 부인은 -> "He and Duchess Beth")
KO_FEMALE_WORDS = re.compile(r"(?<![가-힣])(?:그녀|여자|소녀|아가씨|계집|어머니|언니|누나|여동생|할머니|아내|딸)")
KO_MALE_WORDS = re.compile(r"(?<![가-힣])(?:그(?:는|가|의|를|에게|도|와|한테)(?![가-힣])|(?:그|저|이)?놈|녀석|그자|사내|"
                           r"남자|소년|청년|아버지|아들|오빠|할아버지|남편)")
OBJECT_AFTER = re.compile(r"(?:을|를|에게|한테|께|의)(?![가-힣])")
FEMALE_NOUNS = re.compile(r"\b(?:girl|woman|women|lady|ladies|mother|sister|daughter|queen|princess|wife|"
                          r"maid|aunt|grandmother|mom|madam|miss|duchess|empress|marchioness|countess|baroness|"
                          r"viscountess|priestess|saintess|nun|heroine|mistress)\b", re.I)
MALE_NOUNS = re.compile(r"\b(?:boy|man|men|gentleman|father|brother|son|king|prince|husband|uncle|"
                        r"grandfather|dad|sir|lord|duke|archduke|emperor|marquis|marquess|baron|viscount|earl|"
                        r"monk|patriarch|hero|master|guy|bastard|fellow)\b", re.I)


def gender_of(entry) -> str | None:
    """'m', 'f' or None from a glossary entry's gender field."""
    g = (getattr(entry, "gender", "") or "").strip().lower()
    if g.startswith(("f", "woman", "girl")) or g in ("w",):
        return "f"
    if g.startswith(("m", "man", "boy")):
        return "m"
    return None


def pronoun_genders(text: str) -> tuple[int, int]:
    return len(MALE.findall(text)), len(FEMALE.findall(text))


def pronoun_flip(before: str, after: str) -> str | None:
    """'m' or 'f' when a change turns pronouns towards that gender (his -> her = 'f'); None otherwise."""
    bm, bf = pronoun_genders(before)
    am, af = pronoun_genders(after)
    if af > bf and am <= bm:
        return "f"
    if am > bm and af <= bf:
        return "m"
    return None


def source_genders(src: str, index, entries) -> set[str]:
    """Genders of the characters the source line is about: glossary characters it names, plus Korean 그녀/그는."""
    out = set()
    if index is not None and src:
        for i in index.source_ids(src):
            g = gender_of(entries[i])
            if g and entries[i].is_character:
                out.add(g)
    if KO_SHE.search(src or ""):
        out.add("f")
    if KO_HE.search(src or ""):
        out.add("m")
    return out


def line_gender(src: str, index, entries) -> str | None:
    """The one gender the line's characters share, or None when there is none or more than one."""
    genders = source_genders(src, index, entries)
    return next(iter(genders)) if len(genders) == 1 else None


def characters_in(src: str, index, entries) -> list[int]:
    if index is None or not src:
        return []
    return [i for i in index.source_ids(src) if entries[i].is_character]


COMPOUND_SURNAMES = ("남궁", "황보", "제갈", "선우", "독고", "사공", "서문", "동방", "을지", "어금", "망절", "장곡")
# one-syllable Korean surnames: 천유린 is 천 + 유린, but 라이란 or 율리아 are not split
KO_SURNAMES = set("김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진나지엄채원천방공"
                  "현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예경봉사부가복태목형피두감음빈"
                  "동온호범좌팽승간상시갈단견당화창옹")
# titles after a name: 알폰소 공작 is 알폰소, 라펠 교수 is 라펠 (교수 alone is anyone)
TITLE_WORDS = {"공작", "후작", "백작", "자작", "남작", "대공", "공작가", "소공작", "교수", "교수님", "부인", "영애", "영식",
               "황자", "황녀", "왕자", "공주", "황제", "황후", "왕비", "국왕", "폐하", "전하", "각하", "선생", "선생님",
               "학장", "단장", "기사", "경", "님", "씨", "양", "군", "공녀", "상단주", "장군", "대신", "사제", "성녀",
               "마법사", "학생", "조교", "총장", "대주교", "추기경", "왕", "여왕", "공", "영주", "가주", "부단장", "회장"}


def given_name(raw: str) -> str | None:
    """The given name of a Korean full name (천유린 -> 유린, 남궁주희 -> 주희), or None."""
    if " " in raw.strip():
        return None
    r = raw.strip()
    if not re.fullmatch(r"[가-힣]{3,4}", r):
        return None
    if len(r) == 4:
        return r[2:] if r[:2] in COMPOUND_SURNAMES else None
    if r[:2] in COMPOUND_SURNAMES or r[0] not in KO_SURNAMES:
        return None                         # 남궁린 (two-syllable surname), 라이란 (not a Korean name)
    return r[1:]


def _name_word(w: str) -> bool:
    """A word that can be a name on its own (알폰소, 후암), not a describing word (검은, 달의, 붉은)."""
    return bool(re.fullmatch(r"[가-힣]{2,}", w)) and w not in TITLE_WORDS and not re.search(r"(?:은|는|의|던|한|운|인)$", w)


def name_forms(raw: str, family_names: set[str] = frozenset()) -> set[str]:
    """Ways a source line can name this character: the full name, the given name of a Korean name, the name
    before a title (알폰소 공작 -> 알폰소) and the first name of a "first family" name whose family name other
    characters share (후암 에클레시아 -> 후암)."""
    raw = raw.strip()
    forms = {raw, raw.replace(" ", ""), given_name(raw) or ""}
    words = raw.split()
    if len(words) >= 2:
        core = list(words)
        while len(core) > 1 and (core[-1] in TITLE_WORDS or re.fullmatch(r"\d+세", core[-1])):
            core.pop()
        if len(core) == 2 and core[0].endswith("의") and _name_word(core[1]):
            forms.add(core[1])              # 달의 리벨 -> 리벨
        if len(core) < len(words) and len(core) == 1 and _name_word(core[0]):
            forms.add(core[0])
        if len(core) == 2 and core[1] in family_names and _name_word(core[0]):
            forms.add(core[0])
    return {f for f in forms if len(f) >= 2}


def confusable(a: str, b: str) -> bool:
    """Two different source names one syllable apart (천유린 / 천유림, 주린 / 유린): easy to swap by mistake."""
    a, b = a.replace(" ", ""), b.replace(" ", "")
    if a == b or len(a) != len(b) or len(a) < 2:
        return False
    return sum(x != y for x, y in zip(a, b)) == 1


# a counter after a number is not a name: 소 두 마리 (two cows) is not the character 마리
COUNTER_FORMS = {"마리", "명", "분", "개", "장", "권", "척", "필", "대"}
NUM_BEFORE = re.compile(r"(?:\d+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|스무|몇|여러|수십|수백|수천|대여섯|두어|서너|너덧|댓|"
                        r"예닐곱|몇십|몇백|열댓)\s*$")
# particles between the first name and the rest of a long name: 칼데로 폰 베른 is also just 칼데로
NAME_PARTICLES = {"폰", "반", "판", "드", "디", "데", "델", "본", "오브"}


def extra_forms(raw: str) -> set[str]:
    """Short forms of a long name that name_forms() does not give: the first name before a von / van / de
    particle (칼데로 폰 베른 -> 칼데로) or before a patronymic (잉가르 브란손 -> 잉가르). For the checks only."""
    words = raw.split()
    if len(words) == 3 and words[1] in NAME_PARTICLES or \
            len(words) == 2 and re.search(r"(?:손|센|슨|도티르)$", words[1]):
        if _name_word(words[0]):
            return {words[0]}
    return set()


class CharacterIndex:
    """Finds the glossary characters a Korean source line is about, by full name or given name.

    A given name that is also a glossary term (유무림 -> 무림, the word for the martial world) only counts when
    the English line names that character ("Mu-rim explained"), never on the source alone."""

    def __init__(self, entries):
        from .text import KO_BOUNDARY_AFTER, KO_BOUNDARY_BEFORE
        self.entries = entries
        self.by_form: dict[str, set[int]] = {}
        self.shadowed: dict[str, set[int]] = {}
        self.heads: dict[int, set[str]] = {}
        last_words = {}
        for e in entries:
            if e.is_character and len(e.raw.split()) == 2:
                last_words[e.raw.split()[1]] = last_words.get(e.raw.split()[1], 0) + 1
        family = {w for w, n in last_words.items() if n >= 2}
        terms = {e.raw.strip() for e in entries if not e.is_character}
        for i, e in enumerate(entries):
            if not e.is_character or not e.raw:
                continue
            self.heads[i] = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'’\-]+", e.target) if len(w) >= 3}
            for form in name_forms(e.raw, family):
                if form in terms and form != e.raw.strip():
                    self.shadowed.setdefault(form, set()).add(i)
                else:
                    self.by_form.setdefault(form, set()).add(i)
        # a given name shared by two characters says nothing about who is meant
        forms = sorted(set(self.by_form) | set(self.shadowed), key=len, reverse=True)
        self.regex = re.compile(KO_BOUNDARY_BEFORE + "(?:" + "|".join(map(re.escape, forms)) + ")" +
                                KO_BOUNDARY_AFTER) if forms else None
        # for the character checks only (never used to pair lines): short forms of long names, see extra_forms()
        self.alias_forms: dict[str, set[int]] = {}
        for i, e in enumerate(entries):
            if e.is_character and e.raw:
                for form in extra_forms(e.raw):
                    if form not in terms and form not in self.by_form and form not in self.shadowed:
                        self.alias_forms.setdefault(form, set()).add(i)
        wide = sorted(set(self.by_form) | set(self.shadowed) | set(self.alias_forms), key=len, reverse=True)
        self.wide_regex = re.compile(KO_BOUNDARY_BEFORE + "(?:" + "|".join(map(re.escape, wide)) + ")" +
                                     KO_BOUNDARY_AFTER) if wide else None
        self._family_names = family

    def _who(self, form: str, tgt: str = "") -> int | None:
        ids = self.by_form.get(form)
        if ids is None and tgt and form in self.shadowed:
            words = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'’\-]+", tgt)}
            ids = {i for i in self.shadowed[form] if self.heads.get(i, set()) & words}
        return next(iter(ids)) if ids and len(ids) == 1 else None

    def mentions(self, src: str, tgt: str = "") -> list[tuple[int, int]]:
        """(character, end position) for every unambiguous name in the source line."""
        out = []
        for m in (self.regex.finditer(src) if self.regex and src else ()):
            i = self._who(m.group(0), tgt)
            if i is not None:
                out.append((i, m.end()))
        return out

    def find(self, src: str, tgt: str = "") -> list[int]:
        out = []
        for i, _ in self.mentions(src, tgt):
            if i not in out:
                out.append(i)
        return out

    def subjects(self, src: str, tgt: str = "") -> tuple[str | None, list[int]]:
        """(gender, characters) of the subject of a Korean line: a character name with a subject/topic particle
        (유린은, 주린이) or a subject pronoun (그녀는, 그는). The gender is None when unclear or when both genders
        are subjects."""
        if not src:
            return None, []
        found, ids_out = set(), []
        for m in (self.regex.finditer(src) if self.regex else ()):
            if re.match(r"(?:은|는|이|가|께서|도)(?![가-힣])", src[m.end():m.end() + 3]):
                i = self._who(m.group(0), tgt)
                if i is not None:
                    g = gender_of(self.entries[i])
                    if g:
                        found.add(g)
                        ids_out.append(i)
        if re.search(r"그녀(?:는|가|도)(?![가-힣])", src):
            found.add("f")
        if re.search(r"(?<![가-힣])그(?:는|가)(?![가-힣])", src):
            found.add("m")
        return (next(iter(found)) if len(found) == 1 else None), ids_out

    def subject_gender(self, src: str) -> str | None:
        return self.subjects(src)[0]

    def genders(self, src: str) -> set[str]:
        out = {g for g in (gender_of(self.entries[i]) for i in self.find(src)) if g}
        if KO_SHE.search(src or ""):
            out.add("f")
        if KO_HE.search(src or ""):
            out.add("m")
        return out

    # ---- the same questions read more strictly, for the character checks (the methods above pair lines) ----

    def _who_wide(self, form: str, tgt: str = "") -> int | None:
        ids = self.alias_forms.get(form)
        if ids is not None:
            return next(iter(ids)) if len(ids) == 1 else None
        return self._who(form, tgt)

    def mentions_checked(self, src: str, tgt: str = "") -> list[tuple[int, int]]:
        """mentions(), minus a counter after a number (소 두 마리 is not the name 마리), plus the short forms of long
        names (칼데로 for 칼데로 폰 베른)."""
        out = []
        for m in (self.wide_regex.finditer(src) if self.wide_regex and src else ()):
            if m.group(0) in COUNTER_FORMS and NUM_BEFORE.search(src[:m.start()]):
                continue
            i = self._who_wide(m.group(0), tgt)
            if i is not None:
                out.append((i, m.end()))
        return out

    def find_checked(self, src: str, tgt: str = "") -> list[int]:
        out = []
        for i, _ in self.mentions_checked(src, tgt):
            if i not in out:
                out.append(i)
        return out

    def subjects_checked(self, src: str, tgt: str = "") -> tuple[str | None, list[int]]:
        """subjects() on mentions_checked(): (gender, characters) of the subject of the line."""
        if not src:
            return None, []
        found, ids_out = set(), []
        for i, end in self.mentions_checked(src, tgt):
            if re.match(r"(?:은|는|이|가|께서|도)(?![가-힣])", src[end:end + 3]):
                g = gender_of(self.entries[i])
                if g:
                    found.add(g)
                    if i not in ids_out:
                        ids_out.append(i)
        if re.search(r"그녀(?:는|가|도)(?![가-힣])", src):
            found.add("f")
        if re.search(r"(?<![가-힣])그(?:는|가)(?![가-힣])", src):
            found.add("m")
        return (next(iter(found)) if len(found) == 1 else None), ids_out

    def forms_of(self, i: int) -> set[str]:
        """Every way a source line can name character i, short forms included."""
        raw = self.entries[i].raw
        return name_forms(raw, self._family_names) | extra_forms(raw)

    def present_in(self, i: int, src: str, english: str = "") -> str:
        """Why character i is in this source text, or "" when i is not: a name form, any name word of two or
        more syllables (니벨룽거 of a long name), or - given the English spelling seen - a Korean word that
        starts with the sounds of that spelling (칼데베르트 for "Caldebert")."""
        if not src:
            return ""
        if i in self.find_checked(src):
            return "name"
        for w in self.entries[i].raw.split():
            if len(w) >= 2 and _name_word(w) and w in src:
                return f"name word {w}"
        found = sound_match(english, src, 3)
        return f"sound {found}" if found else ""


_cached: list = [None, None]


def character_index(entries) -> CharacterIndex | None:
    """One CharacterIndex per glossary (built once)."""
    if not entries:
        return None
    if _cached[0] is not entries:
        _cached[0], _cached[1] = entries, CharacterIndex(entries)
    return _cached[1]


def gender_conflict(src: str, before: str, after: str, people: CharacterIndex | None) -> str:
    """Why a change of pronouns contradicts the glossary, or "": the change turns pronouns to one gender while
    the source line's subject has the other in the glossary, and the source names nobody of the new gender."""
    if people is None or not src:
        return ""
    flip = pronoun_flip(before, after)
    if not flip:
        return ""
    g, ids = people.subjects(src)
    if not g or g == flip:
        return ""
    if any(gender_of(people.entries[i]) == flip for i in people.find(src)):
        return ""                                       # the pronoun can be about that other character
    if (KO_MALE_WORDS if flip == "m" else KO_FEMALE_WORDS).search(src):
        return ""
    who = ", ".join(f"{people.entries[i].raw} ({people.entries[i].target})" for i in ids) or \
        ("그녀 (she)" if g == "f" else "그 (he)")
    return (f"changes pronouns to {'male' if flip == 'm' else 'female'}, but the source line is about {who} - "
            f"{'female' if g == 'f' else 'male'} in the glossary")


def gender_supported(src: str, before: str, after: str, people: CharacterIndex | None) -> bool:
    """A pronoun change the source backs up: it turns pronouns to the gender of the line's subject, or of a
    character (or a word such as 그녀 / 놈) the source line has. Changes that touch no gender count as backed."""
    flip = pronoun_flip(before, after)
    if not flip:
        return True
    if people is None or not src:
        return False
    g, _ = people.subjects(src)
    if g == flip or any(gender_of(people.entries[i]) == flip for i in people.find(src)):
        return True
    return bool((KO_MALE_WORDS if flip == "m" else KO_FEMALE_WORDS).search(src))


# ------------------------------------------------------------------------------------------------------------
# For the character checks (checks/characters.py)
# ------------------------------------------------------------------------------------------------------------

# Person words beyond KO_*_WORDS, so that a line which talks about "the noblewoman" or "the prostitute" is seen as
# being about someone else (귀부인, 창녀, 황녀 ... were missing). Bare 년 is left out on purpose: it is inside 소년
# and 청년. 부인 is only a noun when it is not 부인했다 / 부인하다 (to deny).
KO_FEMALE_PERSON = re.compile(
    r"(?:그녀|여자|소녀|아가씨|계집|어머니|엄마|언니|누나|누님|여동생|할머니|할멈|아내|딸|부인|귀부인|창녀|여인|하녀|시녀|"
    r"수녀|성녀|황녀|공주|왕비|황후|여왕|여제|마녀|아줌마|형수|처녀|과부|여학생|영애|공녀|숙녀|여자애|계집애|"
    r"(?<![가-힣])년)(?:들|친구|아이)?(?![가-힣]{2})(?!하|했|할|함|된|숙)")
KO_MALE_PERSON = re.compile(
    r"(?:(?<![가-힣])그(?:는|가|의|를|에게|도|와|한테)(?![가-힣])|(?:그|저|이)?놈|녀석|그자|사내|남자|소년|청년|아버지|"
    r"아빠|아들|오빠|형님|할아버지|영감|남편|황자|왕자|아저씨|노인|사나이|총각|신사|남학생|공자|도련님)")

# Source words that can stand for a person other than the named subject: pronouns, kinship words and roles. When a
# line has one, an English name that is not in the line may well be who it means (아버지 = "Lord Orsi").
KO_REFERENCE_WORD = re.compile(
    r"(?<![가-힣])(?:그녀|그(?:는|가|의|를|에게|한테|와|도)|그자|아버지|아버님|어머니|어머님|큰형|작은형|형님|형|누나|누님|오빠|"
    r"언니|동생|아들|딸|아내|남편|부인|영주|상대|상대방|놈|녀석|황제|폐하|전하|스승|사부|친구|주인|단장|대장|백작|공작|"
    r"후작|남작|자작|왕|여왕|황녀|황자|공주|왕자|나는|내가|나를|나의|내|난|날|저는|제가)(?![가-힣]{2})")


def has_reference_word(src: str) -> bool:
    """The source line has a word that can stand for a person other than the named subject (see
    KO_REFERENCE_WORD). The subject's own relatives do not count: 자기 아버지 is the subject's father, nobody else."""
    src = re.sub(r"자기\s*(?:의\s*)?[가-힣]+|[남여]자\s*친구", " ", src)
    return bool(KO_REFERENCE_WORD.search(src))

PRONOUN_GENDER = {"he": "m", "him": "m", "his": "m", "himself": "m", "she": "f", "her": "f", "hers": "f",
                  "herself": "f"}
PRONOUN_RE = re.compile(r"\b(he|him|his|himself|she|her|hers|herself)\b", re.I)
# "her" is about the subject only as a possessive (her hand), not as an object (watched her)
POSSESSIVE_HER = re.compile(r"\bher\b(?!\s*(?:[.,;:!?…)”’\"']|$|\b(?:and|or|but|to|at|with|in|on|as|for|from|"
                            r"again|too|back|away|up|down|out|off|into|onto|over|now|then|so|that|if|when|while|"
                            r"because|before|after|until|alone|once|here|there|a|an|the|some|any|this|these|"
                            r"toward|towards|through|across|around|along|behind|beside|between|beyond|by|near|"
                            r"under|upon|within|inside|outside|against|about|like|than|till|past|"
                            r"those|my|your|his|our|their|its|one|all|both|each|every|no|what|how|why|where)\b))",
                            re.I)
CAPITAL_WORD = re.compile(r"\b[A-Z][a-z]+(?:[-'’][A-Za-z]+)*")
QUOTE_MARK = re.compile(r"[\"“”]")
# capitalised words that are not names
FUNCTION_WORDS = {"He", "She", "His", "Her", "Him", "I", "Himself", "Herself", "The", "A", "An", "But", "And", "Yet",
                  "So", "Then", "When", "While", "As", "Though", "Although", "If", "Still", "Even", "Now", "Just",
                  "Only", "It", "They", "Their", "That", "This", "There", "What", "Why", "How", "Who", "Where", "No",
                  "Not", "Yes", "Meanwhile", "Instead", "After", "Before", "Once", "Perhaps", "Maybe", "Of", "In",
                  "On", "At", "With", "For", "From", "To", "By", "Whether", "Since", "Because", "Unlike", "Like",
                  "Without", "Despite", "Surprisingly", "Suddenly", "Finally", "Thankfully", "Fortunately",
                  "Unfortunately", "Given"}

_FEMALE_TITLES = (r"princess|duchess|countess|baroness|empress|priestess|saintess|goddess|mistress|hostess|waitress|"
                  r"actress|heiress|sorceress|enchantress|seamstress|stewardess|governess|abbess|marchioness|"
                  r"viscountess|archduchess|temptress")
# closed lists: a bare \w+ess pattern also matches "hopeless", and "man" must not match inside "woman"
FEMALE_PERSON_EN = re.compile(
    rf"\b(?:\w*(?:woman|women)|girls?|lady|ladies|(?:{_FEMALE_TITLES})(?:es)?|mothers?|sisters?|daughters?|wives|wife|"
    r"queens?|maids?|nuns?|witch(?:es)?|aunts?|grandmothers?|moms?|mums?|brides?|widows?|prostitutes?|whores?)\b",
    re.I)
MALE_PERSON_EN = re.compile(
    r"\b(?:\w*(?<![Ww]o)(?:man|men)|boys?|fathers?|brothers?|sons?|husbands?|kings?|princes?|emperors?|lords?|sirs?|"
    r"dukes?|counts?|barons?|monks?|uncles?|grandfathers?|dads?|grooms?|lads?|priests?|wizards?)\b", re.I)
NEUTRAL_PERSON_EN = re.compile(
    r"\b(?:child|children|kid|kids|baby|babies|students?|opponents?|strangers?|someone|somebody|everyone|anyone|"
    r"nobody|elders?|youths?|merchants?|traders?|soldiers?|guards?|servants?|mages?|fair(?:y|ies)|el(?:f|ves)|"
    r"dwarfs?|orcs?|creatures?|beasts?|persons?|people|lovers?|friends?|teachers?|masters?|captains?|commanders?|"
    r"subjects?|messengers?|guests?|owners?|innkeepers?|villagers?|enem(?:y|ies)|rivals?|partners?|companions?|"
    r"healers?|apprentices?|squires?|attendants?|thie(?:f|ves)|bandits?|assassins?|leaders?|heirs?|knights?|"
    r"figures?|others?|couriers?)\b", re.I)
ANY_PERSON_EN = re.compile("|".join(p.pattern for p in (FEMALE_PERSON_EN, MALE_PERSON_EN, NEUTRAL_PERSON_EN)), re.I)


def sound_match(english: str, src: str, min_key: int = 2) -> str:
    """The Korean word of src (a particle may follow) that has the sounds of this English name, else "":
    칼데베르트 for "Caldebert" or "Kaldebert", 엘라인 for "Elaine". Names whose sound key is shorter than min_key
    letters match too much to say anything."""
    key = latin_key(english)
    if len(key) < min_key:
        return ""
    for tok in re.findall(r"[가-힣]{2,}", src or ""):
        for cut in range(len(tok), 1, -1):
            if hangul_key(tok[:cut]) == key:
                return tok[:cut]
    return ""


def _sentences(text: str) -> list[str]:
    return [m.group(0) for m in re.finditer(r"[^.!?…]+[.!?…]*[\"”’)]*\s*", text)]


def _name_of(token: str) -> str:
    return re.sub(r"['’]s$", "", token)


def other_people(text: str, own) -> list[str]:
    """Capitalised words that may be other people: not one of this character's spellings, not a function word,
    and not an ordinary English word at the start of a sentence."""
    from .english import is_common_english
    out = []
    for m in CAPITAL_WORD.finditer(text):
        w = _name_of(m.group(0))
        if w in own or w in FUNCTION_WORDS:
            continue
        starts = not text[:m.start()].strip() or re.search(r"[.!?…:\"“—]\s*$", text[:m.start()])
        if starts and is_common_english(w):
            continue
        out.append(w)
    return out


def blocking_people(text: str, own, pg: str, known: dict[str, str], skip=()) -> bool:
    """Something in this English text, besides the subject, that a pronoun of gender pg can be about: a name that
    is not the subject's (unless it is a glossary character of the other gender - known maps spelling -> gender -
    or one of the names in skip), a person noun of that gender, or a person noun that has no gender (opponent,
    student)."""
    for w in other_people(text, own):
        g = known.get(w)
        if (g and g != pg) or w in skip:
            continue
        return True
    return bool((FEMALE_PERSON_EN if pg == "f" else MALE_PERSON_EN).search(text) or NEUTRAL_PERSON_EN.search(text))


_SELF_VERB = (r"(?:tilt|shake|shook|nod|scratch|lower|raise|bow|turn|bit|bite|narrow|close|open|roll|shrug|clench|"
              r"cross|furrow|knit|purse|puff|lick|rub|stretch|straighten|hang|hung|wrinkle|crack|drop|lift|squint|"
              r"blink|fold|steel|brace|compose|calm|collect|hold|held|catch|caught|clear|bury|buried|hug|hugg|"
              r"cradl)\w*")
_BODY = (r"(?:head|eyes|eye|lips|lip|brow|brows|eyebrows?|shoulders?|fists?|arms|chin|neck|teeth|tongue|jaw|"
         r"forehead|face|nose|mouth|cheeks?|throat|chest|legs|knees|fingers|breath|posture|thoughts|composure|"
         r"nerves|temples?|hair)")
_CLAUSE_START = re.compile(r"(?:^|[,;:—–]\s*)(?:(?:and|but|yet|so|then|when|while|as|though|although)\s+)?$")
_THOUGHT_WORDS = re.compile(r"\b(?:that|if|how|why|what|whether|as if|as though|thought|knew|realized|wondered|"
                            r"guessed|surprised|insisted|said|asked)\b")


def strict_binding(tgt: str, names) -> tuple[str, str, str] | None:
    """(kind, pronoun, gender) when the first gendered pronoun after a character's name is syntactically that
    character's, else None. The name must be the clause subject (not a possessive, not after a quote), and the
    scan stops at a quote or colon, at another name and at a person noun - any of them can be who a pronoun is
    about. The kinds: reflexive (himself), own (her own), body (tilted her head), best (gave her best), coord
    (", but she"), feltasif (felt as if she), next (the next sentence starts with She).
    Not strict, so None: an object pronoun (caught her), a pronoun in a that / if / as if clause, in a quote or in
    a thought after a colon, and any pronoun after another person."""
    sents = _sentences(tgt)
    for n, s in enumerate(sents):
        for m in CAPITAL_WORD.finditer(s):
            if _name_of(m.group(0)) not in names:
                continue
            before = s[:m.start()]
            possessive = m.group(0).endswith(("'s", "’s")) or bool(re.match(r"['’]s\b", s[m.end():]))
            if possessive or not _CLAUSE_START.search(before) or QUOTE_MARK.search(before):
                return None
            rest = s[m.end():]
            stop = len(rest)
            q = re.search(r"[\"“”:]", rest)
            if q:
                stop = q.start()
            others = [c for c in CAPITAL_WORD.finditer(rest)
                      if _name_of(c.group(0)) not in names and _name_of(c.group(0)) not in FUNCTION_WORDS]
            if others:
                stop = min(stop, others[0].start())
            person = ANY_PERSON_EN.search(rest)
            if person:
                stop = min(stop, person.start())
            r = rest[:stop]
            first = PRONOUN_RE.search(r)
            if first is None:
                # the next sentence starts with He / She (not "She who ..."), and nothing at all came between
                nxt = sents[n + 1] if n + 1 < len(sents) else ""
                mm = re.match(r"\s*(He|She)\b(?!\s+who\b)", nxt)
                if stop == len(rest) and mm and not QUOTE_MARK.search(s) and ":" not in s:
                    return "next", mm.group(1), PRONOUN_GENDER[mm.group(1).lower()]
                return None
            word, low, pre = first.group(1), first.group(1).lower(), r[:first.start()]
            g = PRONOUN_GENDER[low]
            if low in ("himself", "herself"):
                return "reflexive", word, g
            if re.match(r"(?:his|her)\s+own\b", r[first.start():], re.I):
                return "own", word, g
            if low in ("his", "her") and re.fullmatch(r"\s+(?:\w+ly\s+)?" + _SELF_VERB + r"\s+", pre) and \
                    re.match(r"(?:his|her)\s+(?:\w+\s+)?" + _BODY + r"\b", r[first.start():], re.I):
                return "body", word, g
            if low in ("his", "her") and re.search(r"\b(?:gave|give|gives|giving|did|do|tried|try)\s+$", pre) and \
                    re.match(r"(?:his|her)\s+(?:very\s+)?(?:best|utmost|all)\b", r[first.start():], re.I):
                return "best", word, g
            if low in ("he", "she"):
                if re.search(r"(?:,|;|—)\s*(?:and|but|yet|so)?\s*$|\b(?:and|but|yet)\s+$", pre) and \
                        not _THOUGHT_WORDS.search(pre):
                    return "coord", word, g
                if re.search(r"\b(?:felt|feel|feels|looked|seemed|sounded|acted)\s+(?:as if|as though|like)\s+$", pre):
                    return "feltasif", word, g
            return None
    return None


_SPEECH_VERBS = {"said", "says", "asked", "asks", "replied", "answered", "added", "remarked", "confirmed", "continued",
                 "muttered", "whispered", "shouted", "cried", "called", "declared", "explained", "noted", "agreed",
                 "insisted", "snapped", "sighed", "laughed", "murmured", "growled", "demanded", "responded",
                 "stated", "announced", "warned", "suggested", "offered", "admitted", "yelled", "exclaimed"}
_NOT_A_VERB = {"and", "or", "but", "who", "whose", "whom", "with", "of", "in", "on", "at", "to", "for", "from", "by",
               "the", "a", "an", "as", "than", "that", "which", "himself", "herself", "too", "also", "then", "if"}
_ADVERBS = r"(?:(?:\w+ly|also|then|just|only|still|never|not|already|even|simply)\s+)*"


def named_as_subject(text: str, name: str) -> bool:
    """The name is the subject of a clause in this English text: it starts a sentence or clause (titles and first
    names before it are fine: "Lord Orsi frowned"), is not a possessive, and a verb follows. A name after a closing
    quote followed by a speech verb ("...," Molti remarked) is a speech tag, which the source can put in another
    line, so it does not count."""
    for m in re.finditer(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z\-])", text):
        if re.match(r"['’]s\b", text[m.end():]):
            continue
        before = re.sub(r"(?:[A-Z][A-Za-z'’\-]*\s+)+$", "", text[:m.start()])
        after = re.match(rf"\s+{_ADVERBS}([a-z]+)", text[m.end():])
        if not after or after.group(1) in _NOT_A_VERB:
            continue
        after_quote = re.search(r"[”\"]\s*$", before)
        if after_quote and (after.group(1) in _SPEECH_VERBS or text[m.end():m.end() + 1] == ","):
            continue
        if after_quote or re.search(r"(?:^|[.!?…—;:,]\s*)(?:(?:and|but|while|as|when|then|though|yet)\s+)?$", before):
            return True
    return False


def english_spellings(people: CharacterIndex, observations, min_lines: int = 3) -> dict[int, set[str]]:
    """The names a translation really uses for each glossary character. Starts from the glossary's English name
    parts and adds every capitalised word that (a) shows up in at least min_lines translated lines whose source
    names only that character and (b) sounds like one of the character's source names (리카르 -> Rickard, Rikart).
    That is how Rikart / Rickard, or Mina / Minah, become one character even when the glossary has one
    spelling. observations: (characters named in the source line, English text) per aligned pair."""
    from collections import Counter
    from .checks.common import head_tokens
    from .english import is_common_english
    spell: dict[int, set[str]] = {}
    for i, e in enumerate(people.entries):
        if e.is_character and e.target:
            spell[i] = {h for h in head_tokens(e.target) if len(h) >= 3 and h.lower() not in ("von", "van", "the")}
    seen: dict[int, Counter] = {i: Counter() for i in spell}
    for ids, text in observations:
        if len(ids) == 1 and ids[0] in seen:
            for t in {_name_of(w) for w in CAPITAL_WORD.findall(text)}:
                seen[ids[0]][t] += 1
    for i, counts in seen.items():
        keys = {k for k in (hangul_key(f) for f in people.forms_of(i)) if k}
        for t in sorted(counts):
            if (counts[t] >= min_lines and len(t) >= 3 and t not in FUNCTION_WORDS and
                    len(latin_key(t)) >= 2 and latin_key(t) in keys and not is_common_english(t)):
                spell[i].add(t)
    return spell


ALIAS_PHRASE = re.compile(r"(?:nick-?named|a\.?k\.?a\.?|also (?:called|known as|referred to as)|later called|"
                          r"alias(?:ed)?|known as)\s+[\"“'‘]?([A-Z][\w'’\-]*(?:\s+[A-Z][\w'’\-]*)?)", re.I)


def aliases_from_descriptions(entries) -> dict[int, set[int]]:
    """Glossary characters that are the same person under two entries, as the glossary itself says it
    ("third son of Orsi (nicknamed Mimi)", with Mimi as an entry of its own). Symmetric."""
    from .checks.common import head_tokens
    heads: dict[int, set[str]] = {}
    for i, e in enumerate(entries):
        if e.is_character and e.target:
            heads[i] = {h.lower() for h in head_tokens(e.target)} | {e.target.lower()}
    out: dict[int, set[int]] = {}
    for i, e in enumerate(entries):
        if i not in heads:
            continue
        for m in ALIAS_PHRASE.finditer(e.description or ""):
            words = {w.lower().strip("'’") for w in m.group(1).split()} | {m.group(1).lower()}
            for j, hs in heads.items():
                if j != i and words & hs:
                    out.setdefault(i, set()).add(j)
                    out.setdefault(j, set()).add(i)
    return out
