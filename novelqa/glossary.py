"""Glossary loading. Supports:

* Glossarion text style:  ``* 리벨 = Libel [Male]: description`` under ``=== CHARACTERS ===`` headers.
  A tag ``[hard]`` or ``[soft]`` after the translation (``* 베렌 = Beren [hard]: ...``) says how strictly the
  term must be used (see MODE_KEYS); it can stand next to a gender tag (``[Male] [hard]``).
* CSV/TSV with a header (raw_name, translated_name, type, gender, description - or source/target ...); an
  optional ``mode`` column holds hard or soft
* Headerless two-column CSV/TSV (raw, translation)
* JSON: {"raw": "translation"} or a list of objects with the same column names as the CSV
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from .model import GlossaryEntry

RAW_KEYS = ("raw_name", "raw", "source", "original", "original_name", "korean", "chinese", "term", "src",
            "source_term", "source_name", "raw_term", "korean_name", "chinese_name", "hangul", "hanzi", "ko", "zh",
            "kr", "cn")
TR_KEYS = ("translated_name", "translation", "translated", "target", "english", "name", "tgt",
           "canonical_english", "canonical", "english_name", "english_term", "preferred_english",
           "preferred_translation", "translation_en", "en", "target_term", "tl")
TYPE_KEYS = ("type", "category", "section", "kind")
GENDER_KEYS = ("gender", "sex")
DESC_KEYS = ("description", "desc", "notes", "note", "comment")
# How strictly a term must appear in the translation: "hard" (a name or mandated term: a miss is worth a look) or
# "soft" (a descriptive term the translator may render by meaning). Empty = decided from the translation itself.
MODE_KEYS = ("mode", "match", "glossary_mode")
MODE_WORDS = {"hard": "hard", "strict": "hard", "exact": "hard", "soft": "soft", "loose": "soft", "free": "soft",
              "allow": "allow", "allowed": "allow", "preserve": "allow", "preserved": "allow", "keep": "allow"}
# a term written with one of these types is kept as it is (Dao, qi, kimchi, hotel): mode allow unless a mode says
# otherwise. Allowed terms are never reported missing, varied or romanized.
ALLOW_TYPES = {"allowed", "allow", "preserve", "preserved", "cultural", "loanword", "loanwords", "borrowed"}

LINE_RE = re.compile(r"^\s*[*\-•]\s*(?P<raw>.+?)\s+=\s+(?P<rest>.+?)\s*$")
GENDER_RE = re.compile(r"\s*\[(?P<g>[^\]]{1,20})\]\s*$")
SECTION_RE = re.compile(r"^\s*=+\s*(?P<name>[^=]+?)\s*=+\s*$")


def _pick(row: dict, keys) -> str:
    low = {k.strip().lower(): v for k, v in row.items() if k}
    for k in keys:
        if k in low and low[k] is not None:
            return str(low[k]).strip()
    return ""


def _mode(s: str) -> str:
    """'hard' / 'soft' for a mode word (any case), else ''."""
    return MODE_WORDS.get(str(s or "").strip().lower(), "")


def _section_name(s: str) -> str:
    s = re.sub(r"^[\W_]+|[\W_]+$", "", s.strip().lower())         # "[TERMS]" and '("terms"' are the section terms
    if META_RE.search(s) or len(s) > 40:
        return ""                                                 # a header the glossary AI wrote about itself
    if s.startswith("char") or s in ("person", "people", "name", "names", "npc", "persons"):
        return "characters"
    if s.startswith("term"):
        return "terms"
    return s


# ---------------------------------------------------------------------------------------------
# Glossary sanitation: rows that are not terms

# what a glossary-extracting AI writes about its own work ("I'll extract the glossary entries from this text ...")
META_RE = re.compile(
    r"\b(?:i['’]ll (?:extract|identify|now)|i will (?:extract|identify)|let me (?:carefully |now )?(?:identify|extract|"
    r"analy[sz]e|go through)|here (?:are|is) (?:the|a|my|an)\b|and their details|terms and their|glossary entries|"
    r"the provided text|i['’]ve (?:excluded|extracted|identified|included)|as requested|following (?:the )?format|"
    r"ensuring the translated|no (?:additional|other) (?:terms|entries)|extract(?:ed|ing) the (?:glossary|proper))\b|"
    r"^\s*(?:note|notes)\s*:|```|^#{1,6}\s", re.I)
STRUCTURE_WORDS = {"character", "characters", "term", "terms", "glossary", "entry", "entries", "name", "names", "note",
                   "notes", "description", "details", "type", "gender", "raw", "translation", "translated", "terms:"}
_SOURCE_SCRIPT = re.compile(r"[가-힣一-鿿㐀-䶿぀-ヿ]")


def contamination(e: GlossaryEntry) -> str:
    """Why a glossary row is not a term (AI chatter, a structure word, a sentence, a reversed row), else ""."""
    raw, target = e.raw.strip(), e.target.strip()
    if META_RE.search(raw) or META_RE.search(target) or META_RE.search(e.section or ""):
        return "AI explanatory text, not a term"
    prose = len(target.split()) >= 3 and (target.endswith(".") or target[:1].islower())
    if raw.lower().strip(":") in STRUCTURE_WORDS and (prose or _SOURCE_SCRIPT.search(target)):
        return "a structure word of the glossary file, not a term"
    if len(raw) > 60 or (len(raw.split()) >= 6 and re.search(r"[.!?]\s", raw)):
        return "a sentence in the term column"
    if not _SOURCE_SCRIPT.search(raw) and _SOURCE_SCRIPT.search(target) and not re.search(r"[A-Za-z]{2,}$", target):
        return "a reversed row (source and translation swapped)"
    return ""


class GlossaryList(list):
    """The usable entries of a glossary; .quarantined holds the rows left out, as (entry, reason)."""

    quarantined: list = []


def sanitize(entries: list[GlossaryEntry]) -> GlossaryList:
    """The entries that are terms. Rows that are AI chatter or broken extraction are set aside in .quarantined: they do
    not take part in any check (a raw like "ensuring the translated names ..." would match nothing, and "terms" would
    match every line that has the word)."""
    clean, bad = GlossaryList(), []
    for e in entries:
        why = contamination(e)
        (bad if why else clean).append((e, why) if why else e)
    clean.quarantined = bad
    return clean


def _finish(entries: list[GlossaryEntry]) -> list[GlossaryEntry]:
    """Entries of an allow-type (type or section 'allowed', 'cultural', 'loanword') with no mode of their own are
    allow-mode."""
    for e in entries:
        if not e.mode and e.section in ALLOW_TYPES:
            e.mode = "allow"
    return entries


def load_glossary(path: str | Path) -> list[GlossaryEntry]:
    """The glossary of a file, without the rows that are not terms (sanitize: see .quarantined)."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    if p.suffix.lower() == ".json":
        return sanitize(_from_json(json.loads(text)))
    if any(LINE_RE.match(l) for l in text.splitlines()[:50]):
        return sanitize(_from_lines(text))
    return sanitize(_from_csv(text))


def _from_lines(text: str) -> list[GlossaryEntry]:
    out, section = [], ""
    for n, line in enumerate(text.splitlines(), 1):
        m = SECTION_RE.match(line)
        if m:
            section = _section_name(m.group("name"))
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        rest = m.group("rest")
        # "Translation [Gender]: description" - the description starts at the first ": "
        tr, sep, desc = rest.partition(": ")
        if not sep and rest.endswith(":"):
            tr = rest[:-1]
        gender, mode = "", ""
        for _ in range(2):                              # "[Male] [hard]", "[hard]", "[Female]"
            g = GENDER_RE.search(tr)
            if not g:
                break
            tag = g.group("g").strip()
            if _mode(tag):
                mode = mode or _mode(tag)
            else:
                gender = gender or tag
            tr = tr[: g.start()]
        out.append(GlossaryEntry(raw=m.group("raw").strip(), target=tr.strip(), gender=gender,
                                 description=desc.strip(), section=section, line=n, mode=mode))
    return _finish(out)


def _from_csv(text: str) -> list[GlossaryEntry]:
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
    except csv.Error:
        dialect = csv.excel_tab if sample.count("\t") > sample.count(",") else csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    if not rows:
        return []
    header = [h.strip().lower() for h in rows[0]]
    out = []
    if not (any(h in RAW_KEYS for h in header) and any(h in TR_KEYS for h in header)):
        header = _guess_header(rows) or header
    if any(h in RAW_KEYS for h in header) and any(h in TR_KEYS for h in header):
        for n, r in enumerate(rows[1:], 2):
            row = dict(zip(header, r))
            raw, tr = _pick(row, RAW_KEYS), _pick(row, TR_KEYS)
            if raw and tr:
                out.append(GlossaryEntry(raw=raw, target=tr, gender=_pick(row, GENDER_KEYS),
                                         description=_pick(row, DESC_KEYS),
                                         section=_section_name(_pick(row, TYPE_KEYS)), line=n,
                                         mode=_mode(_pick(row, MODE_KEYS))))
    else:
        for n, r in enumerate(rows, 1):
            if len(r) >= 2 and r[0].strip() and r[1].strip():
                out.append(GlossaryEntry(raw=r[0].strip(), target=r[1].strip(),
                                         description=r[2].strip() if len(r) > 2 else "", line=n))
    return _finish(out)


def _guess_header(rows: list[list[str]]) -> list[str] | None:
    """A header row with unfamiliar column names: the column holding Korean/Chinese text is the source, the next
    column with English text the translation; gender / type / notes columns are recognised by their names."""
    cjk = re.compile(r"[가-힣一-鿿぀-ヿ]")
    first = rows[0]
    if any(cjk.search(c) for c in first) or len(rows) < 2:
        return None                                     # the first row is data, not a header
    width = max(len(r) for r in rows[1:20])
    counts = [sum(1 for r in rows[1:50] if len(r) > c and cjk.search(r[c])) for c in range(width)]
    if not counts or max(counts) == 0:
        return None
    src = counts.index(max(counts))
    names = [h.strip().lower() for h in first] + [""] * (width - len(first))
    out = list(names)
    out[src] = "source"
    tgt = next((c for c in range(width) if c != src and re.search(r"eng|transl|target|canon|name", names[c])), None)
    if tgt is None:
        tgt = next((c for c in range(width) if c != src and counts[c] == 0), None)
    if tgt is None:
        return None
    out[tgt] = "translation"
    for c, h in enumerate(names):
        if c in (src, tgt):
            continue
        if re.search(r"gender|sex", h):
            out[c] = "gender"
        elif re.search(r"type|categor|kind|class", h):
            out[c] = "type"
        elif re.search(r"note|desc|comment|info|role", h):
            out[c] = "description"
        elif re.fullmatch(r"mode|match|glossary.?mode", h):
            out[c] = "mode"
    return out


def _from_json(data) -> list[GlossaryEntry]:
    out = []
    if isinstance(data, dict):
        for n, (k, v) in enumerate(data.items(), 1):
            if isinstance(v, str):
                out.append(GlossaryEntry(raw=k, target=v, line=n))
            elif isinstance(v, list):          # {"characters": [...], "terms": [...]}
                for e in _from_json(v):
                    e.section = e.section or _section_name(k)
                    out.append(e)
        return out
    for n, row in enumerate(data, 1):
        if isinstance(row, dict):
            raw, tr = _pick(row, RAW_KEYS), _pick(row, TR_KEYS)
            if raw and tr:
                out.append(GlossaryEntry(raw=raw, target=tr, gender=_pick(row, GENDER_KEYS),
                                         description=_pick(row, DESC_KEYS),
                                         section=_section_name(_pick(row, TYPE_KEYS)), line=n,
                                         mode=_mode(_pick(row, MODE_KEYS))))
    return _finish(out)
