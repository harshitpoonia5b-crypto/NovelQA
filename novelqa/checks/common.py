"""Helpers shared by the checks: glossary matching on both sides, proper-noun spotting, variant keys."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from functools import lru_cache

from ..english import is_common_english, zipf
from ..glossary import MODE_WORDS
from ..model import GlossaryEntry, Issue, Project
from ..text import (EN_WORD_RE, KO_BOUNDARY_AFTER, KO_BOUNDARY_BEFORE, is_sentence_start)

# Words that only describe rank/role; a name minus these is its distinctive "head".
TITLE_WORDS = set("""
sir lord lady baron baroness count countess duke duchess marquis marquess marchioness margrave viscount
viscountess earl prince princess king queen emperor empress crown professor young master miss mr mrs ms
dame saint elder the of former president house family ducal marquisate county clan sect head chief
knight knights captain commander general instructor teacher dean director vice senior junior old
first second third fourth fifth sixth seventh eighth ninth tenth great grand archduke archmage mage
witch father mother brother sister uncle aunt madam madame little big lv level
""".split())


# Words that say what kind of thing a name is (Adelorn Kingdom, Viola Clan, Stone Tower): the class word alone is
# not the name, so it does not show that the name is there.
CLASS_WORDS = set("""
kingdom region tribe family clan island academy guild order swamp swamps plateau plains fortress tower village
city stream county duchy empire brotherhood council church cult corps mercenary market forest mountain
mountains river lake sea castle palace temple school
""".split())
# words that carry no meaning of their own inside a term (the, of, great, old ...)
GENERIC_WORDS = {"the", "of", "a", "an", "and", "great", "old", "new", "first", "second", "third", "high", "red",
                 "black", "white", "grand"}


def norm_en(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def en_term_regex(term: str) -> str:
    """Regex for an English term: case-insensitive, flexible spaces/hyphens, word boundaries."""
    words = [re.escape(w) for w in re.split(r"[\s\-]+", norm_en(term)) if w]
    body = r"[\s\-]?".join(words).replace("'", "['’]")
    return rf"(?<![A-Za-z]){body}(?![A-Za-z])"


def _word_forms(w: str) -> list[str]:
    """The word, its singular and its plural (cuirass/cuirasses, flower/flowers, city/cities, wolf/wolves), longest
    first so the regex prefers the fullest form."""
    w = re.sub(r"['’]s?$", "", w.lower())
    alts = {w}
    if w.endswith("ies"):
        alts.add(w[:-3] + "y")
    if w.endswith("ves"):
        alts |= {w[:-3] + "f", w[:-3] + "fe"}
    if w.endswith("es"):
        alts.add(w[:-2])
    if w.endswith("s") and not w.endswith("ss"):
        alts.add(w[:-1])
    for b in sorted(alts):
        alts |= {b + "s", b + "es"}
        if b.endswith("y"):
            alts.add(b[:-1] + "ies")
        if b.endswith("f"):
            alts.add(b[:-1] + "ves")
        if b.endswith("fe"):
            alts.add(b[:-2] + "ves")
    return sorted(alts, key=lambda a: (-len(a), a))


DEMONYM_ENDINGS = r"(?:n|ns|an|ans|ian|ians|ese|ish)?"


def en_term_forms_regex(term: str, single_name: bool = False) -> str:
    """Regex for an English term as a translator may write it: any case, singular or plural (Leather Cuirass /
    layered leather cuirasses), a possessive after any word, spaced, hyphenated or closed (Sword Master /
    Swordmaster), up to three more letters on the end of a long last word (Mastery). A single capitalised name
    (single_name) also accepts a demonym ending (Sinatria -> Sinatrian). en_term_regex stays the exact matcher."""
    words = [w for w in re.split(r"[\s\-‐]+", term.replace("’", "'")) if w]
    if not words:
        return r"(?!x)x"
    parts = ["(?:" + "|".join(re.escape(a) for a in _word_forms(w)) + r")(?:['’]s?)?" for w in words]
    body = r"[\s\-‐]*".join(parts)
    last = re.sub(r"['’]s?$", "", words[-1])
    if single_name and len(last) >= 5:
        tail = DEMONYM_ENDINGS
    elif not single_name and len(last) >= 5:
        tail = r"(?:[a-z]{0,3})"
    else:
        tail = ""
    return rf"(?<![A-Za-z]){body}{tail}(?![A-Za-z])"


def head_tokens(translation: str) -> list[str]:
    """Distinctive capitalised words of a translation, possessives stripped (Dragon's -> Dragon)."""
    toks = [re.sub(r"['’]s?$", "", t) for t in re.findall(r"[A-Za-z][A-Za-z'’\-]*", translation)]
    return [t for t in dict.fromkeys(toks) if t.lower() not in TITLE_WORDS and t[:1].isupper() and len(t) > 1]


STUTTER_RE = re.compile(r"^([A-Za-z]{1,3})-\1", re.I)


@lru_cache(maxsize=100_000)
def variant_key(token: str) -> str:
    """Spelling-insensitive key: Libel/Ribel/Ribell, Ban/Van, Randolf/Randolph, Katrin/Katrine."""
    s = token.lower().replace("’", "'")
    s = re.sub(r"'s$", "", s)
    s = re.sub(r"[^a-z]", "", s)
    s = s.replace("ph", "p").replace("ck", "k").replace("th", "t")
    # letters Korean/Chinese spelling cannot tell apart: ㅂ b/v/w, ㄹ l/r, ㅍ p/f
    s = s.translate(str.maketrans({"v": "b", "w": "b", "l": "r", "f": "p", "y": "i", "c": "k", "q": "k",
                                   "z": "s"}))
    s = re.sub(r"(.)\1+", r"\1", s)
    if len(s) > 3:
        s = re.sub(r"e$", "", s)
    return s


class GlossaryIndex:
    """Finds glossary terms in source text and their translations in target text."""

    def __init__(self, entries: list[GlossaryEntry], lang: str):
        self.entries = entries
        self.lang = lang
        self.by_raw: dict[str, list[int]] = defaultdict(list)
        for i, e in enumerate(entries):
            if e.raw and e.target:
                self.by_raw[e.raw].append(i)
        raws = [r for r in self.by_raw if self._matchable(r)]
        raws.sort(key=len, reverse=True)
        self.src_re = None
        if raws:
            alt = "|".join(re.escape(r) for r in raws)
            if lang == "ko":
                self.src_re = re.compile(rf"{KO_BOUNDARY_BEFORE}(?:{alt}){KO_BOUNDARY_AFTER}")
            else:
                self.src_re = re.compile(rf"(?:{alt})")
        # target side: full translations and distinctive head words
        self.full_res: dict[int, re.Pattern] = {}
        self.head_res: dict[int, re.Pattern] = {}
        for i, e in enumerate(entries):
            if not e.target:
                continue
            self.full_res[i] = re.compile(en_term_regex(e.target), re.I)
            heads = head_tokens(e.target)
            if heads and len(heads) < len(e.target.split()):
                self.head_res[i] = re.compile("|".join(en_term_regex(h) for h in heads), re.I)
        # target lookup: squashed word n-grams -> entry ids (one dict lookup per n-gram, no big regex)
        self._norm_to_ids: dict[str, set[int]] = defaultdict(set)
        self._max_words = 1
        for i, e in enumerate(entries):
            if not e.target:
                continue
            for form in [e.target] + head_tokens(e.target):
                key = self._squash(form)
                if key:
                    self._norm_to_ids[key].add(i)
                    self._max_words = max(self._max_words, min(8, len(re.split(r"[\s\-]+", form))))

    @staticmethod
    def _squash(s: str) -> str:
        s = s.lower().replace("’", "'")
        s = re.sub(r"'s?\b", "", s)
        return re.sub(r"[^a-z0-9]", "", s)

    def _matchable(self, raw: str) -> bool:
        if self.lang == "zh":
            return len(raw) >= 2
        return bool(raw.strip())

    def find_source(self, text: str) -> list[tuple[str, int, int]]:
        if not self.src_re:
            return []
        return [(m.group(0), m.start(), m.end()) for m in self.src_re.finditer(text)]

    def source_ids(self, text: str) -> frozenset:
        return frozenset(i for raw, _, _ in self.find_source(text) for i in self.by_raw.get(raw, ()))

    def target_ids(self, text: str) -> frozenset:
        if not self._norm_to_ids:
            return frozenset()
        words = [self._squash(w) for w in re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?", text)]
        out = set()
        table = self._norm_to_ids
        for i in range(len(words)):
            key = ""
            for n in range(self._max_words):
                if i + n >= len(words):
                    break
                key += words[i + n]
                hit = table.get(key)
                if hit:
                    out |= hit
        return frozenset(out)

    def presence(self, idx: int, text: str) -> str | None:
        """'full', 'partial' (distinctive name part only) or None."""
        r = self.full_res.get(idx)
        if r and r.search(text):
            return "full"
        h = self.head_res.get(idx)
        if h and h.search(text):
            return "partial"
        return None

    # ---- normalised matching: plural, possessive, hyphenation, closed compounds, shortened references

    def _build_norm(self) -> None:
        if getattr(self, "norm_res", None) is not None:
            return
        self.norm_res: dict[int, re.Pattern] = {}
        self.distinct_res: dict[int, re.Pattern] = {}
        self.content_res: dict[int, re.Pattern] = {}
        self.content_words: dict[int, set[str]] = {}
        single_words = defaultdict(set)                 # lowercase one-word translation -> entries
        for i, e in enumerate(self.entries):
            if e.target and len(re.split(r"[\s\-]+", e.target.strip())) == 1:
                single_words[e.target.strip().lower()].add(i)
        for i, e in enumerate(self.entries):
            if not e.target:
                continue
            words = [w for w in re.split(r"[\s\-‐]+", re.sub(r"['’]s\b", "", e.target)) if w]
            single = len(words) == 1 and words[0][:1].isupper()
            self.norm_res[i] = re.compile(en_term_forms_regex(e.target, single), re.I)
            if len(words) < 2:
                continue
            distinct = [w for w in words
                        if w[:1].isupper() and w.lower() not in TITLE_WORDS and w.lower() not in CLASS_WORDS
                        and w.lower() not in GENERIC_WORDS and not is_common_english(w)
                        and not (single_words.get(w.lower(), set()) - {i})]       # Mana inside Mana Drive
            if distinct:
                self.distinct_res[i] = re.compile(r"(?<![A-Za-z])(?:" + "|".join(re.escape(x) for x in distinct) +
                                                  r")(?:['’]s|s|n|ns|ian|ians)?(?![A-Za-z])", re.I)
            content = [w for w in words if w.lower() not in GENERIC_WORDS and len(w) >= 3]
            if content:
                self.content_words[i] = {w.lower() for w in content}
                self.content_res[i] = re.compile(
                    r"(?<![A-Za-z])(?:" + "|".join("|".join(re.escape(a) for a in _word_forms(w)) for w in content) +
                    r")(?![A-Za-z])", re.I)

    def presence_norm(self, idx: int, text: str, reference: bool = True) -> str | None:
        """Is the translation of entry idx in the text, allowing for how translators write terms? 'full' (the term,
        any case, plural / possessive / hyphenated / closed), 'partial' (a distinctive word of a longer name:
        Adelorn for Adelorn Kingdom), 'reference' (a content word of a longer term, lower case allowed: 'the Cult',
        'the Debate' - only when `reference`), or None. presence() stays the exact matcher."""
        self._build_norm()
        r = self.norm_res.get(idx)
        if r is None:
            return None
        if r.search(text):
            return "full"
        d = self.distinct_res.get(idx)
        if d and d.search(text):
            return "partial"
        c = self.content_res.get(idx) if reference else None
        if c and c.search(text):
            return "reference"
        return None

    def approved_words(self) -> set[str]:
        """Lowercase words that appear in any glossary translation."""
        words = set()
        for e in self.entries:
            for w in re.findall(r"[A-Za-z][A-Za-z'’\-]*", e.target):
                words.add(w.lower().replace("’", "'"))
                words.update(p for p in w.lower().split("-") if p)
        return words


def proper_noun_stats(project: Project, word_re=EN_WORD_RE) -> tuple[Counter, Counter, Counter]:
    """Counts over all target text: capitalised mid-sentence, capitalised anywhere, lowercase.
    word_re: what a word is (the default is ASCII letters only; pass an accent-aware one for names like Café)."""
    mid, cap, low = Counter(), Counter(), Counter()
    for ch in project.chapters:
        for seg in ch.target:
            t = seg.text
            for m in word_re.finditer(t):
                w = m.group(0).replace("’", "'")
                w = re.sub(r"'s$", "", w)
                if not w:
                    continue
                if w[0].isupper():
                    cap[w] += 1
                    if not is_sentence_start(t, m.start()) and not w.isupper():
                        mid[w] += 1
                else:
                    low[w] += 1
    return mid, cap, low


HARD_MODES = ("hard", "unused")


def glossary_modes(project: Project, evidence: dict | None = None) -> dict[str, str]:
    """How strictly each glossary term must show up in the translation: {raw: mode} with mode
    'name' (a character: routinely replaced by a pronoun, so never reported per line), 'hard' (a proper name,
    organisation, rank or mandated term: a miss is worth a look), 'unused' (hard because its translation is a
    made-up word, but too rare in the translation to judge by its capitals) or 'soft' (a descriptive or common
    term the translator may render by meaning: no glossary-missing for it).
    Decided in this order: (1) the glossary's own mode column / [hard] [soft] tag (GlossaryEntry.mode), or
    project.stats["options"]["glossary_modes"]; (2) characters are names; (3) how the translation writes the term:
    evidence[raw] = (times written capitalised mid-sentence, times in lower case) - with two or more uses it is
    hard when at least 60 % are capitalised; (4) a term used fewer times is hard when its translation has a
    capitalised word that is not ordinary English, else soft. Cached in project.stats["glossary_modes"]."""
    index = build_index(project)
    chosen = (project.stats.get("options") or {}).get("glossary_modes") or {}
    lower = None
    modes: dict[str, str] = {}
    for raw, ids in index.by_raw.items():
        entries = [project.glossary[i] for i in ids]
        explicit = MODE_WORDS.get(str(chosen.get(raw, "")).strip().lower(), "") or \
            next((e.mode for e in entries if e.mode in ("hard", "soft", "allow")), "")
        if explicit:
            modes[raw] = explicit
        elif any(e.is_character for e in entries):
            modes[raw] = "name"
        else:
            cap, low = (evidence or {}).get(raw, (0, 0))
            if cap + low >= 2:
                modes[raw] = "hard" if cap >= 0.6 * (cap + low) else "soft"
            else:
                if lower is None:
                    lower = proper_noun_stats(project)[2]
                words = [w for e in entries for w in re.findall(r"[A-Za-z]+", e.target)
                         if w.lower() not in ("the", "of", "a", "an", "and")]
                rare = any(w[:1].isupper() and (zipf(w) or 0) < 3.0 and not lower.get(w.lower(), 0) for w in words)
                modes[raw] = "unused" if rare else "soft"
    project.stats["glossary_modes"] = modes
    return modes


def note_carded(project: Project, issues) -> None:
    """Remember which words a romanization check already reported, and where, so a later check (the pinyin phrases,
    the scan for unknown words) does not report the same word at the same place again. A word reported in one
    chapter is still looked at in the others. project.stats["carded"]: {word (no case/spaces/hyphens): {(chapter,
    loc)}}."""
    from ..romanlist import norm
    carded = project.stats.setdefault("carded", {})
    for i in issues:
        if i.check != "romanization" or i.code in ("unknown-word", "unlisted-names", "sound-effects"):
            continue
        words = set()
        if i.key and ":" not in i.key and "=" not in i.key:
            words.add(norm(i.key))
        for h in i.highlight:
            words.add(norm(h))
            words.update(norm(w) for w in re.split(r"[\s\-‐]+", h) if w)
        places = {(i.chapter, i.first_loc or i.loc)} | {(e.get("chapter"), e.get("loc")) for e in i.examples}
        for w in words:
            if w:
                carded.setdefault(w, set()).update(places)


def build_index(project: Project) -> GlossaryIndex:
    idx = project.stats.get("_gindex")
    if idx is None:
        idx = GlossaryIndex(project.glossary, project.lang)
        project.stats["_gindex"] = idx
    return idx


class Occurrences:
    """Collects occurrences of one finding so it can be reported once with examples."""

    MAX_EXAMPLES = 40

    def __init__(self):
        self.count = 0
        self.chapters: list[str] = []
        self.examples: list[dict] = []

    def add(self, chapter: str, loc: str, source: str = "", target: str = "", highlight=None):
        self.count += 1
        if not self.chapters or self.chapters[-1] != chapter:
            self.chapters.append(chapter)
        if len(self.examples) < self.MAX_EXAMPLES:
            self.examples.append({"chapter": chapter, "loc": loc, "source": source, "target": target,
                                  "highlight": list(highlight or [])})

    def where(self) -> str:
        chs = list(dict.fromkeys(self.chapters))
        shown = ", ".join(chs[:6]) + (f" +{len(chs) - 6} more" if len(chs) > 6 else "")
        return f"{self.count}× in {len(chs)} chapter{'s' if len(chs) != 1 else ''}: {shown}"

    def to_issue(self, check: str, code: str, severity: str, message: str, suggestion: str = "",
                 highlight=None) -> Issue:
        first = self.examples[0] if self.examples else {}
        return Issue(check, code, severity, message, chapter=first.get("chapter", ""), loc=self.where(),
                     source=first.get("source", ""), target=first.get("target", ""),
                     highlight=list(highlight or first.get("highlight", [])), suggestion=suggestion,
                     count=self.count, examples=self.examples[1:], first_loc=first.get("loc", ""))


def pair_conf(ch, k) -> float:
    """How sure the line pairing of pair k is (1.0 when not known, e.g. SDLXLIFF segments)."""
    conf = getattr(ch, "pair_conf", None)
    return conf[k] if conf and k is not None and 0 <= k < len(conf) else 1.0


def pair_label(ch, k: int) -> str:
    s, t = ch.pairs[k]
    if s:
        return f"¶{s[0] + 1}" + (f"–{s[-1] + 1}" if len(s) > 1 else "")
    return f"(target ¶{t[0] + 1})" if t else ""
