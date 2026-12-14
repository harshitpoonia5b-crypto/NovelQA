"""Your own list of known romanizations (Korean and pinyin): data/romanizations.csv next to the program.

One row per romanized word or phrase that should always be translated (Cheonma -> Heavenly Demon, Geomma ->
Sword Demon, or a sect name your novel translates: Chang Dao True World -> Prosperous Dao True World), or that
the report should leave alone (policy skip: Tai Xuan Sect, or any word you keep romanized). Words every reader
knows (Qi, Dantian, Dao ...) are skipped already. Only the first column is required, so you can paste the
romanizations you found before, one per line, and fill in the rest later:

    romanization  the spelling to look for (Cheonma)
    variants      other spellings, separated by |  (Chunma | Cheon-ma)   - spaces/hyphens/case never matter
    language      ko or zh (blank = both)
    source        the Korean/Chinese it stands for, separated by |  (천마)
    english       what to use instead (Heavenly Demon)
    policy        translate (default) | often_kept (genre words some translations keep, e.g. Murim) |
                  skip (left out of the report - Qi, a sect name your novel keeps ...; the rest of the row
                  stays as you wrote it. "keep" and "name" mean the same)
    note          anything

A list of about 135 rows ships with the program (novelqa/assets/romanizations_builtin.csv: martial-arts terms, titles
and ranks, kinship words, and the words kept romanized on purpose), so every novel and every fresh install starts
with them. The file next to the program is yours: a row in it replaces the built-in row for the same word (any
spelling of it, and the built-in row's other spellings follow your row), so to switch a built-in word off, add it
there with policy skip. Rows whose note says
"source context required" (short syllables such as Mo, Jing or Man are also names and English words) are only
used when the source line really has the word they stand for, and never for English words; rows with the same
spelling (Lingqi 灵器 / 灵气, Dipin 地品 / 帝品) are told apart by the source line. A row for the other language
(ko / zh) never applies.

How a match is judged (most important first):
1. the glossary allows it (glossary says 천마 = Cheonma)      -> never reported
2. policy skip                                               -> never reported
3. the line's source contains one of the source forms        -> high: romanization confirmed
4. otherwise                                                 -> medium (source not confirmed)
   policy often_kept                                         -> low: "kept untranslated - check the glossary"
Names such as Cheon Ma-hyeon are not mistaken for Cheonma: words are compared whole.
"""
from __future__ import annotations

import csv
import io
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .lexicon import ENGLISH_LOOKALIKES
from .text import is_sentence_start

COLUMNS = ("romanization", "variants", "language", "source", "english", "policy", "note")
POLICIES = ("translate", "often_kept", "skip")
POLICY_ALIASES = {"keep": "skip", "name": "skip", "accepted": "skip", "keep_romanized": "skip", "ok": "skip",
                  "ignore": "skip"}
TEMPLATE_ROWS = [
    ("Cheonma", "Chunma|Cheon-ma|Chun-ma", "ko", "천마", "Heavenly Demon", "translate", "example - edit or delete"),
    ("Geomma", "Gumma|Geom-ma", "ko", "검마", "Sword Demon", "translate", "example"),
    ("Chang Dao True World", "Dao Chang True World", "zh", "昌道真界", "Prosperous Dao True World", "translate",
     "a sect/realm name that is translated in this novel"),
    ("Wei Yang True World", "", "zh", "", "Main Happiness True World", "translate", "example"),
    ("Tai Xuan Sect", "", "zh", "", "", "skip", "example: stays romanized, never reported"),
]
TOKEN_RE = re.compile(r"[A-Za-z]+(?:[-‐'’][A-Za-z]+)*")


def default_path() -> Path:
    from .paths import data_dir
    return data_dir() / "romanizations.csv"


def builtin_path() -> Path:
    """The list that ships with the program."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", "")) / "novelqa" / "assets" / "romanizations_builtin.csv"
    return Path(__file__).resolve().parent / "assets" / "romanizations_builtin.csv"


def fold_marks(text: str) -> str:
    """The text with tone marks and diaeresis letters turned into plain letters, one character for one character
    (Lún Huí -> Lun Hui, Shengnü -> Shengnv), so positions in the folded text are positions in the original."""
    if text.isascii():
        return text
    out = []
    for ch in text:
        if ch.isascii():
            out.append(ch)
            continue
        if ch in "üǖǘǚǜ":
            out.append("v")
        elif ch in "ÜǕǗǙǛ":
            out.append("V")
        elif ch == "ɑ":
            out.append("a")
        else:
            base = unicodedata.normalize("NFD", ch)[:1]
            out.append(base if base.isascii() and base.isalpha() else ch)
    return "".join(out)


def norm(s: str) -> str:
    """Comparison form: no case, accents, spaces, hyphens or apostrophes (Cheon-ma = Cheon Ma = CHEONMA,
    Lún Huí = Lunhui)."""
    return re.sub(r"[\s\-‐'’]", "", fold_marks(s).casefold())


ZH_STEM_ENDS = ("境",)          # 炼虚境 is also written Lianxu: the realm word is dropped


def _is_english(form: str) -> bool:
    """A comparison form that is an everyday English word (never a romanization to look for)."""
    from .english import zipf
    z = zipf(form)
    return form in ENGLISH_LOOKALIKES or (z is not None and z >= 3.0)


def _derived_forms(raw: str, lang: str) -> list[str]:
    """The romanizations of a Korean or Chinese glossary term: Korean Revised Romanization, or pinyin."""
    forms: list[str] = []
    if lang == "ko" and re.fullmatch(r"[가-힣\s]{2,}", raw):
        from . import hangul
        forms.append(norm(hangul.romanize(raw.replace(" ", ""))))
    elif lang == "zh" and re.fullmatch(r"[\u4e00-\u9fff\s]{2,}", raw):
        from . import pinyin
        full = norm(pinyin.hanzi_to_pinyin(raw.replace(" ", "")))
        if full:
            forms.append(full)
            for end in ZH_STEM_ENDS:
                if raw.endswith(end) and len(raw) > len(end) + 1:
                    forms.append(norm(pinyin.hanzi_to_pinyin(raw[:-len(end)])))
            forms += [f.replace("v", "u") for f in forms if "v" in f]
    return [f for f in dict.fromkeys(forms) if len(f) >= 4]


def _split(cell: str) -> list[str]:
    return [x.strip() for x in re.split(r"[|;]", cell or "") if x.strip()]


@dataclass
class KnownRomanization:
    romanization: str
    variants: list[str] = field(default_factory=list)
    language: str = ""
    source: list[str] = field(default_factory=list)
    english: list[str] = field(default_factory=list)
    policy: str = "translate"
    note: str = ""
    line: int = 0                    # line in its file; negative for the built-in rows
    builtin: bool = False
    derived: bool = False            # made from your glossary (not a row of any file)
    inherited: set = field(default_factory=set)   # spellings of a built-in row that your row replaced

    def forms(self) -> set[str]:
        return {norm(x) for x in [self.romanization, *self.variants] if norm(x)} | self.inherited

    @property
    def needs_source(self) -> bool:
        """The note says the row only applies when the source line has the word it stands for."""
        note = self.note.lower()
        return bool(self.source) and ("source context required" in note or "source disambiguates" in note)


# Homonyms: a spelling that is a martial title in a murim novel and a real place elsewhere. Jeonju is 殿主 (Hall
# Master) after a hall, palace or name, and the city 全州 otherwise. The city is recognised by its cues, never flagged.
CITY_BEFORE = re.compile(r"(?:\b(?:in|to|from|at|near|toward|towards|reached|visited|outside|around)\s+)$", re.I)
CITY_AFTER = re.compile(r"^[’']?s?\s*(?:city|province|station|hanok|airport|bibimbap|mayor|district)\b", re.I)
CITY_SOURCE = re.compile(r"전주시|전북|전라|全州|전주\s*한옥|전주(?:에서|에는|에도|로|까지|에)(?!\s*의)")
HOMONYMS = {"jeonju": "city"}


def _is_city(entry_name: str, text: str, start: int, end: int, src: str | None) -> bool:
    if HOMONYMS.get(norm(entry_name)) != "city":
        return False
    s = src or ""
    if CITY_SOURCE.search(s) or CITY_BEFORE.search(text[:start]) or CITY_AFTER.search(text[end:]) \
            or "north jeolla" in text.lower():
        return True
    if text[:start].strip() == "" and text[end:].strip(" .,!?'\"’”") == "":
        return True                      # "Jeonju" on its own (a glossary entry, a one-word line) is the city
    return False


class RomanList:
    def __init__(self, path: Path | str | None = None, create: bool = True, builtin: bool = True, lang: str = ""):
        """Your list (the file) on top of the built-in one. lang: the novel's language (ko / zh); a row for
        the other language never applies. builtin=False: only the file (used to read a list that is merged)."""
        self.path = Path(path) if path else default_path()
        self.use_builtin = builtin
        self.lang = lang
        self.entries: list[KnownRomanization] = []
        self.by_form: dict[str, KnownRomanization] = {}           # the first row for each spelling
        self.alternatives: dict[str, list[KnownRomanization]] = {}  # every row for each spelling, yours first
        self.max_words = 1
        self.builtin_count = 0
        self.derived_count = 0
        self._glossary: tuple | None = None
        if create and not self.path.exists():
            self.write_template()
        self.reload()

    @property
    def user_count(self) -> int:
        return len(self.entries) - self.builtin_count

    def reload(self) -> None:
        """Read the file again, then the built-in rows that your file does not replace."""
        self.entries, self.by_form, self.alternatives, self.max_words, self.builtin_count = [], {}, {}, 1, 0
        try:
            self._parse(self.path.read_text(encoding="utf-8-sig"))
        except OSError:
            pass
        if self.use_builtin:
            try:
                text = builtin_path().read_text(encoding="utf-8-sig")
            except OSError:
                text = ""
            if text:
                self.builtin_count = self._parse(text, builtin=True, replaced=set(self.alternatives))
        if self._glossary:
            self.derive_from_glossary(*self._glossary)

    def derive_from_glossary(self, glossary, lang: str = "") -> int:
        """A row for every term of your glossary: the pinyin (or Korean romanization) of its raw term maps back to
        the English the glossary gives, so a term left romanized is found without anyone listing it. Names, terms
        marked allow and words English already has are left out; a row made here only applies when the source line
        has the raw term. Returns how many rows were made."""
        lang = lang or self.lang
        self._glossary = (glossary, lang)
        self.entries = [e for e in self.entries if not e.derived]
        for form, row in list(self.alternatives.items()):
            kept = [e for e in row if not e.derived]
            if kept:
                self.alternatives[form] = kept
            else:
                del self.alternatives[form]
                self.by_form.pop(form, None)
        for form, e in list(self.by_form.items()):
            if e.derived:
                alt = self.alternatives.get(form)
                if alt:
                    self.by_form[form] = alt[0]
                else:
                    del self.by_form[form]
        made = 0
        seen = set()
        for g in glossary or ():
            if g.is_character or g.mode == "allow" or not g.raw or not g.target:
                continue
            raw = g.raw.strip()
            forms = _derived_forms(raw, lang)
            # your own rows win; a built-in row for the same spelling gives way to the glossary's English
            forms = [f for f in forms if not any(not e.builtin and not e.derived for e in self.alternatives.get(f, ()))
                     and f not in seen and f != norm(g.target) and not _is_english(f)]
            if not forms:
                continue
            seen.update(forms)
            entry = KnownRomanization(
                romanization=forms[0], variants=forms[1:], language=lang, source=[raw], english=[g.target.strip()],
                policy="translate", note="from your glossary; source context required", line=-(10_000 + made),
                derived=True)                                   # a line of its own: one card per glossary term
            self.entries.append(entry)
            made += 1
            for form in entry.forms():
                self.by_form.setdefault(form, entry)
                self.alternatives.setdefault(form, []).insert(0, entry)
        if made:
            self.max_words = max(self.max_words, 6)         # a split pinyin term: Ben Ming Fa Bao
        self.derived_count = made
        return made

    def write_template(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", newline="", encoding="utf-8-sig") as f:     # Excel opens it as UTF-8
                w = csv.writer(f)
                w.writerow(COLUMNS)
                w.writerows(TEMPLATE_ROWS)
        except OSError:
            pass

    def _parse(self, text: str, builtin: bool = False, replaced: set | None = None) -> int:
        """Add the rows of a CSV text; returns how many. A built-in row is left out when one of its spellings is
        in `replaced` (your file has a row for that word)."""
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            return 0
        added = 0
        header = [h.strip().lower() for h in rows[0]]
        if "romanization" in header:
            cols, body = header, rows[1:]
            start = 2
        else:
            cols, body, start = list(COLUMNS), rows, 1
        for n, r in enumerate(body, start):
            if not r or not r[0].strip() or r[0].strip().startswith("#"):
                continue
            row = {cols[i]: (r[i].strip() if i < len(r) else "") for i in range(len(cols))}
            policy = row.get("policy", "").lower().replace(" ", "_").replace("-", "_") or "translate"
            policy = POLICY_ALIASES.get(policy, policy)
            entry = KnownRomanization(
                romanization=row.get("romanization", r[0]).strip(), variants=_split(row.get("variants", "")),
                language=row.get("language", "").lower()[:2], source=_split(row.get("source", "")),
                english=_split(row.get("english", "")), policy=policy if policy in POLICIES else "translate",
                note=row.get("note", ""), line=-n if builtin else n, builtin=builtin)
            if builtin and replaced and entry.forms() & replaced:
                # your row for this word wins; the other spellings of the built-in row follow it
                owner = self.by_form[min(entry.forms() & replaced)]
                for form in sorted(entry.forms() - replaced):
                    owner.inherited.add(form)
                    self.by_form.setdefault(form, owner)
                    self.alternatives.setdefault(form, []).append(owner)
                continue
            self.entries.append(entry)
            added += 1
            for form in entry.forms():
                self.by_form.setdefault(form, entry)
                self.alternatives.setdefault(form, []).append(entry)
            for x in [entry.romanization, *entry.variants]:
                self.max_words = max(self.max_words, min(6, len(TOKEN_RE.findall(x)) or 1))
        return added

    def __len__(self) -> int:
        return len(self.entries)

    def upsert(self, romanization: str, policy: str = "skip", english: str = "", source: str = "",
               language: str = "", note: str = "") -> str:
        """Add a romanization to the file, or change the row that already has it (its policy, and the English
        when given). Returns "added" or "updated". Other rows are kept exactly as they are."""
        romanization = re.sub(r"\s+", " ", romanization).strip()
        if not norm(romanization):
            raise ValueError("empty romanization")
        policy = POLICY_ALIASES.get(policy, policy)
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        try:
            rows = list(csv.reader(io.StringIO(self.path.read_text(encoding="utf-8-sig"))))
        except OSError:
            rows = []
        if not rows or "romanization" not in [h.strip().lower() for h in rows[0]]:
            rows.insert(0, list(COLUMNS))
        header = [h.strip().lower() for h in rows[0]]
        for name in COLUMNS:                         # an older file without some columns: add them
            if name not in header:
                header.append(name)
                rows[0].append(name)
        col = {name: header.index(name) for name in COLUMNS}
        wanted = norm(romanization)
        action = "added"
        for r in rows[1:]:
            if not r or not r[0].strip() or r[0].strip().startswith("#"):
                continue
            r += [""] * (len(header) - len(r))
            forms = {norm(x) for x in [r[col["romanization"]], *_split(r[col["variants"]])]}
            if wanted in forms:
                r[col["policy"]] = policy
                if english:
                    r[col["english"]] = english
                if source and not r[col["source"]]:
                    r[col["source"]] = source
                if note:
                    r[col["note"]] = (r[col["note"]] + "; " if r[col["note"]] else "") + note
                action = "updated"
                break
        else:
            row = [""] * len(header)
            for name, value in (("romanization", romanization), ("language", language), ("source", source),
                                ("english", english), ("policy", policy), ("note", note)):
                row[col[name]] = value
            rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows(rows)
        os.replace(tmp, self.path)
        self.reload()
        return action

    def merge_file(self, other: Path | str) -> tuple[int, int]:
        """Add every row of another list (for example a keep list downloaded from a report).
        Returns (added, updated)."""
        added = updated = 0
        for e in RomanList(other, create=False, builtin=False).entries:
            action = self.upsert(e.romanization, e.policy, " | ".join(e.english), " | ".join(e.source), e.language,
                                 e.note)
            added += action == "added"
            updated += action == "updated"
        return added, updated

    def _applies(self, entry: KnownRomanization, lang: str = "") -> bool:
        lang = lang or self.lang
        return not lang or not entry.language or entry.language == lang

    def _pick(self, form: str, lang: str, src: str | None, text: str, start: int, spelling: str):
        """The row for a spelling in an English line: the one the source line confirms (Lingqi 灵器 / 灵气), else
        the first that needs no source. A row that needs the source is used only when the source has its word,
        and never for an English word (man) or a capitalised short syllable inside a sentence (Mo Fan, Lin Jing)."""
        options = [e for e in self.alternatives.get(form, ()) if self._applies(e, lang)]
        confirmed = [e for e in options if src and any(s in src for s in e.source)]
        for e in confirmed + [e for e in options if e not in confirmed]:
            if e.needs_source:
                word = norm(spelling)
                short = 3 if e.derived else 4          # one syllable: Mo, Jing; a glossary term has two or more
                ordinary = word in ENGLISH_LOOKALIKES or (len(word) <= short and spelling[:1].isupper() and
                                                          not is_sentence_start(text, start))
                if e not in confirmed or ordinary:
                    continue
            return e
        return None

    def find(self, text: str, lang: str = "", src: str | None = None
             ) -> list[tuple[int, int, str, KnownRomanization]]:
        """Known romanizations in an English line: (start, end, text, entry), longest match first. src: the
        source line it translates ("" when there is none); rows that need the source never match without it."""
        if not self.alternatives:
            return []
        folded = fold_marks(text)
        toks = [(m.start(), m.end(), re.sub(r"['’]s$", "", m.group(0))) for m in TOKEN_RE.finditer(folded)]
        out, i = [], 0
        while i < len(toks):
            hit = None
            for n in range(min(self.max_words, len(toks) - i), 0, -1):
                joined = "".join(t[2] for t in toks[i:i + n])
                entry = self._pick(norm(joined), lang, src, text, toks[i][0], joined)
                if entry:
                    hit = (toks[i][0], toks[i + n - 1][1], entry, n)
                    break
            if hit and _is_city(hit[2].romanization, text, hit[0], hit[1], src):
                i += hit[3]                           # the real city, not the title: leave it alone
            elif hit:
                a, b, entry, n = hit
                out.append((a, b, text[a:b], entry))
                i += n
            else:
                i += 1
        return out

    def _entry(self, word: str, lang: str = "") -> KnownRomanization | None:
        """The row for a word on its own (no source line): not one that needs the source, not one for the
        other language."""
        for e in self.alternatives.get(norm(word), ()):
            if self._applies(e, lang) and not e.needs_source:
                return e
        return None

    def status(self, word: str, lang: str = "") -> str | None:
        """For the knowledge lookups: 'translate', 'accepted' (names and often-kept words) or None."""
        entry = self._entry(word, lang)
        if entry is None:
            return None
        return "translate" if entry.policy == "translate" else "accepted"

    def meaning(self, word: str, lang: str = "") -> str:
        entry = self._entry(word, lang)
        return " / ".join(entry.english) if entry else ""
