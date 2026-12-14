"""AI review that reports only material translation errors (the default since 1.1; --ai-answers issues).

The old review (--ai-answers compact / full, kept as an option) gave the model an editing checklist - "every piece
of information", "nothing condensed", "natural English", glossary wording - and the model rewrote good literary
translation towards the literal: thousands of changes per novel, most of them preferences. This review looks for
places where the English says something materially different from the source, and does everything code can do
without the model:

1. Code first. Name spellings the rule checks proved wrong (glossary 리카르트 = Ricart, translation "Rickert")
   are fixed by the program on every line under review: they go into the corrected line and the fixed EPUB, and
   are never sent to the model or rediscovered by it. The glossary card reports them once for the novel.
2. Lines already reviewed with the same text, the same neighbours, the same glossary entries, model, reasoning
   and prompts come from the review cache (review_lines.sqlite in the AI cache folder): a re-run only pays for
   the lines that changed and the lines next to them.
3. The rest is sent in passages filled up to a token budget (default 6,000 input tokens per request in careful
   mode, 7,500 in fast) with 3 context pairs before and 1 after each part under review. With "flagged only",
   the flagged spots of a chapter share requests instead of costing one request each. Review by chapter
   (--ai-unit chapter) sends whole chapters instead (default budget 24,000 tokens; long chapters are split,
   preferably at a scene break): every line of the section is there, those not under review as context - with
   "flagged only", the model judges the flagged lines with the whole chapter around them. The instructions are one
   stable system message - over 1,024 tokens so OpenAI can cache it - and the user message holds only what
   changes: this passage's glossary entries, names mentioned just before, notes from the semantic rule checks
   and the two text blocks.
4. The model answers with problems only: {"issues": [...], "missing": [...]}; a passage without errors is
   {"issues": [], "missing": []}. Each problem names its error category (person, negation, action ...), its
   severity, whether the model is sure, the wrong words and the smallest correction - never a whole line.
5. Code screens every problem: categories that are not material errors, glossary re-spellings, changes of only
   number/articles/capitals ("the gods" -> "God"), "more literal / smoother" reasons and low omissions or
   additions are dropped; severity floors follow the error (a wrong person is high).
6. Careful mode keeps sure, serious errors of meaning (a reversed subject, a lost negation) as they are and
   sends only the doubtful problems (not sure, low, omissions and additions below high) to a skeptical second check, which sorts them into A material error / B literary variation / C preference; only A stays.
   Fast mode drops doubtful problems instead of asking.
7. Cards are built from what survives. The program's glossary fixes are in the corrected line but do not make
   a card or raise its severity.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path

from .. import progress, prompts
from ..copies import chapter_copies
from ..entities import CharacterIndex, gender_conflict
from ..model import Issue, Project
from ..tokens import EXACT as TOKENS_EXACT, MESSAGE_OVERHEAD, count_tokens
from . import ai_refine as base
from .common import STUTTER_RE, build_index, pair_conf

CHECK = "refine"
POLICY_VERSION = "material-4"          # part of every cache key: bump when screening or layout changes
SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}

# error category -> (change type used by the fixer and the report, lowest severity)
ERRORS = {
    "person": ("mistranslation", "high"),     # wrong person, subject, object or speaker
    "negation": ("mistranslation", "high"),   # negation lost or added, opposite meaning
    "action": ("mistranslation", "high"),     # wrong action or event
    "relation": ("mistranslation", "medium"),  # wrong relationship, intent, cause or effect
    "number": ("mistranslation", "medium"),   # wrong number, time or order of events
    "fact": ("mistranslation", "low"),        # another statement of fact that differs
    "gender": ("pronoun", "medium"),
    "missing": ("omission", "low"),
    "added": ("addition", "low"),
    "untranslated": ("omission", "medium"),
    "repeated": ("addition", "medium"),
    "broken": ("grammar", "low"),             # English that cannot be understood
}
CAPS = {"broken": "medium"}
ALIASES = {"subject": "person", "object": "person", "speaker": "person", "identity": "person", "who": "person",
           "wrong-person": "person", "wrong person": "person", "character": "person", "opposite": "negation",
           "reversal": "negation", "reversed": "negation", "event": "action", "relationship": "relation",
           "intent": "relation", "cause": "relation", "motive": "relation", "chronology": "number",
           "time": "number", "quantity": "number", "pronoun": "gender", "omission": "missing",
           "omitted": "missing", "addition": "added", "hallucination": "added", "invented": "added",
           "duplicate": "repeated", "repetition": "repeated", "grammar": "broken", "nonsense": "broken",
           "untranslated text": "untranslated"}
# what the model may call a problem although it is none (the program checks glossary spellings itself)
NOT_MATERIAL = {"glossary", "spelling", "name", "names", "romanization", "style", "fluency", "punctuation",
                "capitalisation", "capitalization", "wording", "literal", "literalness", "preference", "tone",
                "register", "naturalness", "consistency", "tense", "word choice"}
LABELS = {"person": "wrong person", "negation": "negation / opposite meaning", "action": "wrong action or event",
          "relation": "wrong relationship, intent or cause", "number": "wrong number or time", "fact": "wrong fact",
          "gender": "wrong pronoun or gender", "missing": "meaning missing", "added": "invented content",
          "untranslated": "untranslated", "repeated": "translated twice", "broken": "broken English"}
# reasons that describe a preference, not an error
PREFERENCE_RE = re.compile(
    r"more (?:literal|natural|faithful|direct|precise|accurate|idiomatic|fluent|exact)|literally|"
    r"closer to (?:the )?(?:source|original|korean|chinese|japanese|text)|smoother|flows? better|reads? better|"
    r"stylistic|\bstyle\b|preserves? the (?:source|original)|technically closer|preferable|\bprefer|"
    r"better (?:reflects|captures|conveys|matches)|more closely|word choice|wording", re.I)
# rule findings worth showing the model as notes (and what "flagged only" reviews): questions of meaning, and only
# where the line pairing is sure (the CLI passes sure_only). Glossary spellings, romanizations, length ratios,
# chapter numbers and duplicates are proven or measured by code; unmatched, merged or moved lines are the line
# pairing's own uncertainty, not a sign of an error - the model sees the passage and judges omissions itself.
SEMANTIC_HINTS = {"number-missing", "quantity-missing", "time-unit", "relative-day", "opposite-meaning",
                  "name-substitution", "wrong-character", "gender-pronoun"}

FORMAT = """Layout of each request: the source passage has numbered lines [S…] and the English translation has numbered lines
[T…]. Lines marked "· context" lie outside the part under review: read them to know who and what is meant and to
find content that moved, but do not report them. "[…]" marks lines left out of the request. The glossary lists
the entries for the names and terms of this passage (source = English); a gender in brackets is a fact about that
character, and characters with similar names are different people.

Reply with JSON only, as short as possible:
{"issues": [{"id": "T<n>", "source": ["S<n>"], "error": "<category>", "severity": "high|medium|low",
   "sure": true or false, "original": "<the exact wrong English words, as few as possible - but they must occur only
   once in the English line: when the same words appear twice, include the words next to the wrong one (to drive away
   jam), never just jam>",
   "replacement": "<the smallest correction>", "reason": "<5-12 words>"}],
 "missing": [{"source": "S<n>", "after": "T<n>", "translation": "<English for the missing sentence>",
   "severity": "high|medium", "sure": true or false, "reason": "<5-12 words>"}]}
No material error: {"issues": [], "missing": []}. Never list or explain correct lines, never rewrite a whole line,
never offer alternatives. "missing" is only for a source sentence with no English anywhere in the passage and no
line to fit into; meaning missing inside a line is an issue with error "missing".

error - pick the category that fits; if none fits, it is not a material error:
person = wrong person, subject, object or speaker; negation = negation lost or added, or the opposite meaning;
action = wrong action or event; relation = wrong relationship, intent, cause or effect; number = wrong number,
time or order of events; fact = another statement of fact that differs; gender = wrong pronoun or gender;
missing = meaning absent from the English; added = invented content that changes the scene; untranslated =
source text left untranslated; repeated = the same content translated twice; broken = English that cannot be
understood.
severity - the impact on the reader. high: wrong person, subject and object reversed, wrong action or event,
opposite meaning or negation, an important sentence missing, invented events, an untranslated passage. medium: a
real error of meaning in one place, a missing action or description that matters, a nuance that changes a
character or the scene, a wrong number, title or rank. low: a small discrepancy that still changes information.
If it is not worth fixing, leave it out: no finding is better than a low one.
sure - false when the context leaves room for the English to be right."""

VERIFY_FORMAT = """Layout of each request: the source lines [S…] and the English lines [T…] around the findings, then the findings
[C…], each with the English words it says are wrong, the proposed correction and the first reviewer's reason.

Reply with JSON only: {"A": ["C<n>", ...], "B": ["C<n>", ...], "C": ["C<n>", ...]} - every finding in exactly one
list, nothing else."""


def review_system(lang: str, style: str = "", prompts_dir=None) -> str:
    return prompts.render("review", lang, style, prompts_dir) + "\n\n" + FORMAT


def verify_system(lang: str, style: str = "", prompts_dir=None) -> str:
    return prompts.render("second_check", lang, style, prompts_dir) + "\n\n" + VERIFY_FORMAT


# ---------------------------------------------------------------------------------------------
# Screening: decisions code can make without the model

def category(value) -> str:
    """The error category of a problem ('' when it is not one of the material categories)."""
    text = str(value or "").strip().lower().replace("_", "-")
    text = ALIASES.get(text, text)
    return text if text in ERRORS else ("" if text in NOT_MATERIAL else "?" + text)


def _words(s: str) -> list[str]:
    out = []
    for w in re.findall(r"[A-Za-z0-9]+", s.lower()):
        if w in ("the", "a", "an"):
            continue
        out.append(re.sub(r"(?:es|s)$", "", w) if len(w) > 3 else w)
    return out


def form_only(original: str, replacement: str) -> bool:
    """True when the change only touches singular/plural, articles, capitals or punctuation: "the gods" -> "God"."""
    a, b = _words(original), _words(replacement)
    return bool(a) and a == b


def severity_for(cat: str, given: str) -> str:
    """The model's severity, raised to the floor of the error category and capped where a cap applies."""
    sev = given if given in SEVERITY_RANK else "medium"
    floor = ERRORS.get(cat, (None, "low"))[1]
    if SEVERITY_RANK[floor] < SEVERITY_RANK[sev]:
        sev = floor
    cap = CAPS.get(cat)
    if cap and SEVERITY_RANK[sev] < SEVERITY_RANK[cap]:
        sev = cap
    return sev


def _sure(value) -> bool:
    return value is True or str(value).strip().lower() in ("true", "yes", "1")


UNSURE = "kept unsure"

# a "minor" omission or addition that still touches a concrete fact is not dropped: a name, a number, a thing, a
# place, a role, a change of state, a motive or a cause ("one branch" -> a branch named Hanta; "emerged" -> "emerged
# changed"; "Descent" -> "Descent of the Demon God")
CONCRETE_RE = re.compile(
    r"\b(?:names?|named|called|titles?|titled|ranks?|roles?|characters?|persons?|someone|speakers?|who|whom|"
    r"places?|locations?|city|village|realms?|sects?|clans?|branch(?:es)?|school|house|family|"
    r"weapons?|swords?|objects?|items?|artifacts?|techniques?|skills?|arts?|moves?|"
    r"chang(?:e|ed|es|ing)|transform\w*|becom\w+|emerg\w+|injur\w+|wound\w*|di(?:e|ed|es)|dead|death|kill\w*|"
    r"because|reasons?|caus(?:e|ed|es)|motives?|purposes?|relationships?|master|disciples?|brother|sister|"
    r"numbers?|how (?:many|much))\b", re.I)
NUMBER_RE = re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|hundred|thousand|"
                       r"dozen)\b", re.I)
SENTENCE_STARTERS = {"The", "A", "An", "He", "She", "It", "They", "We", "You", "His", "Her", "Their", "I", "This",
                     "That", "There", "Then", "But", "And", "As", "In", "On", "At", "With", "After", "Before"}


def concrete_fact(c: dict) -> bool:
    """The change is about something concrete (see CONCRETE_RE): a capital inside the changed words (a name, a title,
    a technique), a number, or a reason that speaks of a person, a thing, a place, a change or a cause."""
    words = re.findall(r"[A-Za-z][A-Za-z'’-]*", f"{c.get('original', '')} {c.get('replacement', '')}")
    if any(w[:1].isupper() and w not in SENTENCE_STARTERS for w in words[1:]) or \
            (len(words) == 1 and words[0][:1].isupper() and words[0] not in SENTENCE_STARTERS):
        return True
    text = f"{c.get('original', '')} {c.get('replacement', '')} {c.get('reason', '')}"
    return bool(NUMBER_RE.search(text) or CONCRETE_RE.search(text))


FLOOD_MINOR = 6        # more minor omissions / additions than this in one request: the lines are probably offset


def screen(c: dict, careful: bool, respell=None, recall: bool = False, flood: bool = False) -> tuple[str, str]:
    """('keep' | 'check' | 'drop', why). respell(text) applies the program's glossary fixes for the line.
    recall: a report that someone checks again afterwards - what is doubtful but materially plausible is kept
    (the why starts with UNSURE) instead of being asked about or dropped; style, wording and form-only changes are
    still dropped, and a sentence the review calls missing everywhere still gets its second check."""
    cat, sev = c["error"], c["severity"]
    original, replacement = c.get("original", ""), c.get("replacement", "")
    if cat == "":
        return "drop", "not a material error (style, wording, glossary spelling or punctuation)"
    if cat != "missing" and not original and not replacement:
        return "drop", "nothing to change"
    if original and replacement and respell is not None and \
            _words(respell(original)) == _words(respell(replacement)):
        return "drop", "only a glossary spelling - the program fixes it"
    if original and replacement and form_only(original, replacement):
        return "drop", "only singular/plural, articles, capitals or punctuation"
    if sev != "high" and PREFERENCE_RE.search(c.get("reason", "")):
        return "drop", "a preference (more literal / smoother), not an error"
    if sev == "low" and cat in ("missing", "added"):
        if flood:
            return "drop", "many minor omissions or additions in one passage: the lines are probably offset"
        if not concrete_fact(c):
            return "drop", "a minor omission or addition"
    if c.get("insert"):
        # a whole sentence "not translated anywhere": its English may sit just outside the request, so it is
        # always checked with more English around it (fast mode keeps only sure, high ones)
        if careful:
            return "check", ""
        return ("keep", "") if c.get("sure") and sev == "high" else ("drop", "not sure enough without a second check")
    # real reversals must stay strong: a sure, serious error of meaning is kept without asking again; what is
    # doubtful (not sure, low, an omission or addition below high, a vague "fact") goes to the second check
    doubtful = cat.startswith("?") or not c.get("sure") or sev == "low" or \
        (cat in ("missing", "added") and sev != "high") or (cat == "fact" and sev != "high") or \
        bool(c.get("glossary_conflict"))        # the fix replaces a glossary term: the glossary proves a mapping, not
    #                                             that this occurrence has that sense (homographs, another person)
    if not doubtful:
        return "keep", ""
    if recall:
        return "keep", UNSURE
    return ("check", "") if careful else ("drop", "doubtful, and no second check (fast mode)")


# ---------------------------------------------------------------------------------------------
# The program's glossary fixes

def variant_fixes(project: Project) -> list[tuple[str, str, str, re.Pattern]]:
    """(source term, wrong spelling, glossary spelling, pattern) for the spellings the glossary check proved wrong
    (kind "variant": the same name spelled differently). Runs the glossary check when it did not run yet."""
    if "glossary_variants" not in project.stats and project.glossary:
        from . import glossary_usage
        glossary_usage.run(project)
    out, seen = [], set()
    for raw, expected, found in project.stats.get("glossary_variants", []):
        found, expected = found.strip(), expected.strip()
        if not found or not expected or found.lower() == expected.lower() or (raw, found) in seen:
            continue
        if len(found.split()) != len(expected.split()):
            continue                        # "While Rickert": a capitalised word before the name
        if re.search(r"([a-z])\1\1", found, re.I):
            continue                        # "Rickyyy": a drawn-out shout - left as written
        if STUTTER_RE.match(found):
            continue                        # "M-Marie": a stutter; the plain spelling inside it is fixed (not Do-hyon)
        seen.add((raw, found))
        out.append((raw, found, expected, re.compile(rf"(?<![\w’']){re.escape(found)}(?!\w)")))
    return out


def program_changes(tgt: str, raws: set[str], fixes) -> list[dict]:
    """One glossary change per wrong spelling in the line (the source near it has the term)."""
    out = []
    for raw, found, expected, pattern in fixes:
        if raw not in raws:
            continue
        for _ in pattern.finditer(tgt):
            out.append({"type": "glossary", "severity": "high", "original": found, "replacement": expected,
                        "reason": f"glossary: {raw} = {expected}", "error": "glossary", "origin": "program",
                        "span": found})
    return out


def respeller(changes: list[dict]):
    pairs = [(c["original"], c["replacement"]) for c in changes]

    def respell(text: str) -> str:
        for a, b in pairs:
            text = re.sub(rf"(?<![\w’']){re.escape(a)}(?!\w)", b, text)
        return text
    return respell


# ---------------------------------------------------------------------------------------------
# Review cache: one entry per aligned pair

class LineCache:
    """Final review results per aligned pair (after the second check), keyed by everything that can change them."""

    def __init__(self, directory: Path | None):
        self.lock = threading.Lock()
        self.db = None
        if directory is not None:
            try:
                Path(directory).mkdir(parents=True, exist_ok=True)
                self.db = sqlite3.connect(str(Path(directory) / "review_lines.sqlite"), check_same_thread=False,
                                          timeout=30)
                self.db.execute("CREATE TABLE IF NOT EXISTS lines (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                self.db.commit()
            except sqlite3.Error:
                self.db = None

    def get(self, key: str):
        if self.db is None:
            return None
        with self.lock:
            row = self.db.execute("SELECT value FROM lines WHERE key = ?", (key,)).fetchone()
        try:
            return json.loads(row[0]) if row else None
        except ValueError:
            return None

    def put(self, rows: list[tuple[str, dict]]) -> None:
        if self.db is None or not rows:
            return
        with self.lock:
            self.db.executemany("INSERT OR REPLACE INTO lines (key, value) VALUES (?, ?)",
                                [(k, json.dumps(v, ensure_ascii=False)) for k, v in rows])
            self.db.commit()

    def close(self) -> None:
        if self.db is not None:
            with self.lock:
                self.db.close()
                self.db = None


# ---------------------------------------------------------------------------------------------
# Request text

def _row(rid: str, text: str, context: bool) -> str:
    return f"[{rid}{' · context' if context else ''}] {text}"


def passage_user(lang: str, glossary_lines: list[str], seq: list, ch, notes: dict, reference_lines=None) -> str:
    """seq: (k, context) per aligned pair in reading order, None for a gap. notes: {k: [program notes]}."""
    name = base.LANG_NAMES.get(lang, "source")
    src, tgt = [], []
    for entry in seq:
        if entry is None:
            src.append("[…]")
            tgt.append("[…]")
            continue
        k, context = entry
        si, ti = ch.pairs[k]
        src += [_row(f"S{i + 1}", ch.source[i].text, context) for i in si]
        for n, j in enumerate(ti):
            tgt.append(_row(f"T{j + 1}", ch.target[j].text, context))
            if n == 0 and not context and notes.get(k):
                tgt.append("    Program check (may be wrong): " + " | ".join(notes[k]))
    parts = ["Glossary:\n" + "\n".join(glossary_lines)] if glossary_lines else []
    parts.append(f"Source ({name}):\n" + "\n".join(src))
    parts.append("English (report only lines not marked context):\n" + "\n".join(tgt))
    parts += base._reference_part(reference_lines)
    return "\n\n".join(parts)


def verify_user(lang: str, glossary_lines: list[str], src_rows, tgt_rows, cands: list[dict]) -> str:
    name = base.LANG_NAMES.get(lang, "source")
    parts = ["Glossary:\n" + "\n".join(glossary_lines)] if glossary_lines else []
    parts.append(f"Source ({name}):\n" + "\n".join(f"[{r}] {t}" for r, t in src_rows))
    parts.append("English:\n" + "\n".join(f"[{r}] {t}" for r, t in tgt_rows))
    lines = []
    for c in cands:
        where = f"{c['where']} (source {', '.join(c['sids']) or 'not given'})"
        label = LABELS.get(c["error"].lstrip("?"), c["error"].lstrip("?") or "error")
        if c.get("insert"):
            lines.append(f"[{c['cid']}] {where}, {label}, {c['severity']}: not translated anywhere - add "
                         f"“{c['replacement']}” - {c['reason']}")
        else:
            lines.append(f"[{c['cid']}] {where}, {label}, {c['severity']}: “{c['original']}” → "
                         f"“{c['replacement']}” - {c['reason']}"
                         + (f" [this replaces the glossary term “{c['glossary_conflict']}”: decide whether the source "
                            f"word really means that term here]" if c.get("glossary_conflict") else ""))
    parts.append("Findings:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def _ask(client, system: str, user: str, what: str, usable) -> tuple[object, str]:
    """(parsed answer or None, finish reason). An unusable answer is forgotten and asked once more."""
    data, finish = None, ""
    for _attempt in range(2):
        content, finish = client.chat(system, user, what)
        data = base._parse_obj(content)
        if usable(data):
            return data, finish
        client.forget(system, user)
        if finish == "length":
            break
    return None, finish


def _review_usable(data) -> bool:
    return isinstance(data, dict) and any(isinstance(data.get(k), list) for k in ("issues", "missing", "lines"))


def _verify_usable(data) -> bool:
    return isinstance(data, dict) and any(isinstance(data.get(k), list) for k in ("A", "B", "C", "a", "b", "c"))


def _issue_rows(data) -> list[dict]:
    """Problems from the answer; an answer in the old line format is read too."""
    rows = [x for x in data.get("issues") or [] if isinstance(x, dict)] if isinstance(data.get("issues"), list) \
        else []
    for line in data.get("lines") or [] if isinstance(data.get("lines"), list) else []:
        if not isinstance(line, dict):
            continue
        for c in line.get("changes") or []:
            if isinstance(c, dict):
                rows.append(dict(c, id=line.get("id"), source=line.get("source"),
                                 error=c.get("error") or c.get("type")))
    return rows


# ---------------------------------------------------------------------------------------------

def run(project: Project, cfg: "base.AIConfig", hints: dict | None = None, facts: dict | None = None) -> list[Issue]:
    """hints/facts: {(chapter name, pair index): [notes from the rule checks]} - shown to the model as notes."""
    cfg.resolve()
    careful = cfg.mode != "fast"
    notes_by = {}
    for src_dict in (hints or {}, facts or {}):
        for key, notes in src_dict.items():
            for note in notes:
                if note not in notes_by.setdefault(key, []):
                    notes_by[key].append(note)
    chapters = [ch for n, ch in enumerate(project.chapters, 1)
                if ch.source and ch.pairs and (cfg.chapters is None or base.chapter_number(ch.name, n) in cfg.chapters)]
    index = build_index(project) if project.glossary else None
    entries = project.glossary
    people = CharacterIndex(entries) if entries else None
    lang = project.lang
    r_system = review_system(lang, cfg.style_guide, cfg.prompts_dir)
    v_system = verify_system(lang, cfg.style_guide, cfg.prompts_dir)
    sys_tokens = count_tokens(r_system) + MESSAGE_OVERHEAD
    fixes = variant_fixes(project) if entries else []
    chapter_unit = cfg.unit == "chapter"
    policy = hashlib.sha256("\n".join([POLICY_VERSION + ("/chapter" if chapter_unit else ""), cfg.model,
                                       str(cfg.reasoning_effort), cfg.mode, "recall" if cfg.recall else "",
                                       r_system, v_system]).encode("utf-8")).hexdigest()
    store = LineCache(cfg.cache_dir)
    stats = cfg.stats
    before_ctx = max(0, cfg.context_lines)
    after_ctx = min(1, before_ctx)

    def pair_text(ch, k):
        si, ti = ch.pairs[k]
        return " ".join(ch.source[i].text for i in si), " ".join(ch.target[j].text for j in ti)

    def gl_line(i) -> str:
        e = entries[i]
        return f"- {e.raw} = {e.target}" + (f" ({e.gender})" if e.gender else "")

    def ids_in(text: str) -> set[int]:
        found = set(index.source_ids(text)) if index else set()
        if people and people.regex:
            for m in people.regex.finditer(text):
                ids = people.by_form.get(m.group(0), set())
                if len(ids) == 1:
                    found |= ids
        return found

    # ---- per chapter: which pairs are reviewed, cache keys, cached results
    cached: dict[tuple[str, int], dict] = {}
    plan: list[tuple] = []                 # (chapter, [pair indexes]) per request
    skipped_copies = 0
    copies = {} if cfg.review_copies else chapter_copies(project)
    pair_tok: dict[tuple[str, int], int] = {}
    keys: dict[tuple[str, int], str] = {}
    sbase: dict[str, list[int]] = {}
    tbase: dict[str, list[int]] = {}
    doubtful = []
    sections: dict[tuple[str, int], tuple[int, int]] = {}      # review by chapter: (chapter, first k) -> range
    for ch in chapters:
        if not cfg.review_doubtful and doubtful_pairing(ch):
            doubtful.append(ch.name)
            continue
        s_at, t_at, s_next, t_next = [], [], 0, 0
        for si, ti in ch.pairs:
            s_at.append(min(si) if si else s_next)
            t_at.append(min(ti) if ti else t_next)
            s_next = max(si) + 1 if si else s_next
            t_next = max(ti) + 1 if ti else t_next
        sbase[ch.name], tbase[ch.name] = s_at, t_at
        reviewable = []
        cut_src, cut_tgt = copies.get(ch.name, (None, None))
        for k, (si, ti) in enumerate(ch.pairs):
            if (cut_tgt is not None and ti and min(ti) >= cut_tgt) or \
                    (cut_tgt is not None and not ti and cut_src is not None and si and min(si) >= cut_src):
                skipped_copies += 1
                continue
            s, t = pair_text(ch, k)
            if not s.strip() and not t.strip():
                continue
            if si and {ch.source[i].kind for i in si} == {"hr"}:
                continue
            reviewable.append(k)
        if cfg.focus == "flagged":
            hot = {k for (name, k) in notes_by if name == ch.name}
            near = {x for k in hot for x in (k - 1, k, k + 1)}
            reviewable = [k for k in reviewable if k in near]
        n_pairs = len(ch.pairs)
        for k in reviewable:
            s, t = pair_text(ch, k)
            prev = pair_text(ch, k - 1) if k > 0 else ("", "")
            nxt = pair_text(ch, k + 1) if k + 1 < n_pairs else ("", "")
            gl = sorted(gl_line(i) for i in ids_in(s))
            ref = cfg.reference.lines_for(ch.name, list(ch.pairs[k][1])) if cfg.reference else []
            key = hashlib.sha256(json.dumps([policy, s, t, prev, nxt, gl, notes_by.get((ch.name, k), []), ref],
                                            ensure_ascii=False).encode("utf-8")).hexdigest()
            keys[(ch.name, k)] = key
            si, ti = ch.pairs[k]
            pair_tok[(ch.name, k)] = sum(count_tokens(ch.source[i].text) + 5 for i in si) + \
                sum(count_tokens(ch.target[j].text) + 5 for j in ti)
            hit = store.get(key)
            if hit is not None:
                cached[(ch.name, k)] = hit
        todo = [k for k in reviewable if (ch.name, k) not in cached]
        if chapter_unit:
            for lo, hi in _sections(ch, cfg, sys_tokens, lambda k, ch=ch: ids_in(pair_text(ch, k)[0]), before_ctx):
                ks = [k for k in todo if lo <= k < hi]
                if ks:
                    plan.append((ch, ks))
                    sections[(ch.name, ks[0])] = (lo, hi)
        else:
            plan += [(ch, ks) for ks in _batches(ch, todo, pair_tok, cfg, sys_tokens, before_ctx, after_ctx,
                                                 lambda k, ch=ch: ids_in(pair_text(ch, k)[0]))]
    if cfg.max_requests is not None:
        plan = plan[: cfg.max_requests]

    n_lines = sum(len(ks) for _, ks in plan)
    hits = len(cached)
    per_req = n_lines / len(plan) if plan else 0
    avoided = sum(pair_tok[key] for key in cached) + (int(hits / per_req * sys_tokens) if per_req else 0)
    est = [_estimate(ch, ks, pair_tok, sys_tokens, before_ctx, after_ctx, sections.get((ch.name, ks[0])))
           for ch, ks in plan]
    stats.update(lines=n_lines + hits, lines_sent=n_lines, review_requests=len(plan), mode=cfg.mode,
                 unit="chapter" if chapter_unit else "passage",
                 answers="issues", chapters=len({c.name for c, _ in plan} | {name for name, _ in cached}),
                 est_review_tokens=sum(est), line_cache_hits=hits, line_cache_misses=n_lines,
                 tokens_avoided_est=avoided, instruction_tokens=sys_tokens)
    method = "counted with tiktoken" if TOKENS_EXACT else "estimated; pip install tiktoken for exact counts"
    print(f"AI review (material errors only, {cfg.mode}{', by chapter' if chapter_unit else ''}): "
          f"{n_lines + hits:,} lines from {stats['chapters']} "
          f"chapter(s); {hits:,} already reviewed (cache, free), {n_lines:,} to send in {len(plan):,} request(s), "
          f"model {cfg.model}{', tier ' + cfg.service_tier if cfg.service_tier else ''}, up to {cfg.workers} at once.",
          file=sys.stderr)
    if est:
        size = f"budget {cfg.input_tokens:,}" if cfg.input_tokens else f"up to {cfg.batch_lines} lines each"
        print(f"  input tokens per request ({method}): avg {sum(est) // len(est):,}, max {max(est):,}, {size}; "
              f"total ~{sum(est):,}; instructions {sys_tokens:,} tokens"
              + (" (one stable prefix, cacheable by OpenAI)" if sys_tokens >= 1024 else
                 " (under 1,024 tokens: OpenAI does not cache prefixes this short)"), file=sys.stderr)
        print(f"  second check: {'high-recall: doubtful findings are kept as unsure; only sentences reported missing are checked' if cfg.recall else 'only for doubtful findings' if careful and cfg.verify else 'off - doubtful findings are dropped'}"
              + (f"; ~{avoided:,} input tokens saved by the cache" if hits else ""), file=sys.stderr)
        if base.is_reasoning_model(cfg.model) and cfg.reasoning_effort in (None, "medium", "high", "xhigh", "max"):
            print(f"  reasoning “{cfg.reasoning_effort or 'model default'}”: hidden thinking is billed as output; "
                  f"“low” is usually enough for this review (compare with --ai-benchmark).", file=sys.stderr)
    if skipped_copies:
        print(f"  skipped {skipped_copies:,} lines in the second copy of chapters that contain the chapter twice.",
              file=sys.stderr)
    if doubtful:
        stats["chapters_doubtful"] = len(doubtful)
        print(f"  not reviewed: {len(doubtful)} chapter(s) whose raw and translation do not seem to match (most line "
              f"pairs uncertain): {', '.join(doubtful[:8])}{' …' if len(doubtful) > 8 else ''} - check the chapter "
              f"order, or --ai-review-doubtful-chapters to review them anyway.", file=sys.stderr)
    if cfg.dry_run:
        store.close()
        return []
    if plan:
        base.require_key(cfg)
    client = base._Client(cfg) if plan else None

    # ---- one request: review, screen, second check for the doubtful ones
    def work(batch):
        ch, ks = batch
        progress.set_label(f"{ch.name} EN {base._span_label([j for k in ks for j in ch.pairs[k][1]])}")
        return ch, _review(ch, ks)

    def _review(ch, ks, depth: int = 0) -> dict[int, dict]:
        section = sections.get((ch.name, ks[0])) if depth == 0 else None
        seq = [(k, k not in set(ks)) for k in range(max(0, section[0] - before_ctx), section[1])] if section \
            else _sequence(ch, ks, before_ctx, after_ctx)
        seq_ks = [e[0] for e in seq if e is not None]
        gl_ids = set()
        for k in seq_ks:
            gl_ids |= ids_in(pair_text(ch, k)[0])
        recent = set()
        if people:
            for k in range(max(0, seq_ks[0] - 20), seq_ks[0]):
                recent |= {i for i in ids_in(pair_text(ch, k)[0]) if entries[i].is_character}
        recent = sorted(recent - gl_ids, key=lambda i: entries[i].raw)[:8]
        gl = [gl_line(i) for i in sorted(gl_ids, key=lambda i: (-len(entries[i].raw), entries[i].raw, i))] + \
            [gl_line(i) + "   (mentioned just before)" for i in recent]
        notes = {k: notes_by.get((ch.name, k), [])[:3] for k in ks}
        refs = cfg.reference.lines_for(ch.name, [j for k in seq_ks for j in ch.pairs[k][1]]) if cfg.reference else None
        user = passage_user(lang, gl, seq, ch, notes, refs)
        data, finish = _ask(client, r_system, user, "review", _review_usable)
        if data is None:
            if len(ks) > 1 and depth < 5:
                half = len(ks) // 2
                out = _review(ch, ks[:half], depth + 1)
                out.update(_review(ch, ks[half:], depth + 1))
                return out
            return {k: {"reviewed": False} for k in ks}
        items = {}
        for k in ks:
            si, ti = ch.pairs[k]
            for j in ti:
                items[f"T{j + 1}"] = {"id": f"T{j + 1}", "k": k, "j": j, "tgt": ch.target[j].text, "aligned": list(si),
                                      "refs": set(), "changes": [], "rejected": [], "pending": []}
        s_valid = {i for k in seq_ks for i in ch.pairs[k][0]}
        t_ids = {f"T{j + 1}" for k in seq_ks for j in ch.pairs[k][1]}     # context lines are valid anchors
        cands = []
        for row in _issue_rows(data):
            rid = base._rid(row.get("id"))
            rid = rid if rid in items or f"T{rid}" not in items else f"T{rid}"
            it = items.get(rid)
            if it is None:
                stats["answers_ignored"] = stats.get("answers_ignored", 0) + 1
                continue
            refs = [int(x[1:]) - 1 for x in base._ids_of(row.get("source")) if x.startswith("S")]
            refs = [i for i in refs if i in s_valid]
            it["refs"].update(refs)
            c = _change(row, it["tgt"])
            cands.append((it, c))
        missing = []
        for m in data.get("missing") or [] if isinstance(data.get("missing"), list) else []:
            if not isinstance(m, dict):
                continue
            sids = [x for x in base._ids_of(m.get("source")) if x.startswith("S") and int(x[1:]) - 1 in s_valid]
            src_idx = sorted(int(x[1:]) - 1 for x in sids)
            k = next((x for x in ks if set(ch.pairs[x][0]) & set(src_idx)), None)
            translation = str(m.get("translation") or m.get("replacement") or "").strip()
            if k is None or not translation:
                continue
            after = next((x for x in base._ids_of(m.get("after")) if x.startswith("T") and x in t_ids), "")
            sev = str(m.get("severity", "medium")).lower()
            c = {"type": "omission", "severity": severity_for("missing", sev if sev in SEVERITY_RANK else "medium"),
                 "original": str(m.get("text", "")).strip(), "replacement": translation,
                 "reason": str(m.get("reason", "")).strip(), "error": "missing", "sure": _sure(m.get("sure")),
                 "origin": "ai", "insert": True}
            missing.append({"k": k, "src_idx": src_idx, "after": after, "change": c})
        stats["candidates"] = stats.get("candidates", 0) + len(cands) + len(missing)

        # screening by code
        to_check = []
        flood = sum(1 for _it, c in cands if c["severity"] == "low" and c["error"] in ("missing", "added")) > FLOOD_MINOR
        for it, c in cands:
            raws = _raws_near(ch, it["k"], index, entries)
            prog = program_changes(it["tgt"], raws, fixes)
            term = glossary_conflict(it, c, sorted(it["refs"]) or it["aligned"], ch)
            if term:
                c["glossary_conflict"] = term
            verdict, why = screen(c, careful and cfg.verify, respeller(prog) if prog else None, cfg.recall, flood)
            if verdict == "drop":
                it["rejected"].append(dict(c, verdict_reason=why))
                stats["screened_out"] = stats.get("screened_out", 0) + 1
            elif verdict == "check":
                to_check.append((it, c))
            else:
                if why == UNSURE:
                    c["unsure"] = True
                    stats["kept_unsure"] = stats.get("kept_unsure", 0) + 1
                it["changes"].append(c)
        for m in missing:
            verdict, why = screen(m["change"], careful and cfg.verify, recall=cfg.recall)
            m["verdict"], m["why"] = verdict, why
            if verdict == "drop":
                stats["screened_out"] = stats.get("screened_out", 0) + 1
            elif verdict == "check":
                to_check.append((m, m["change"]))

        # second check: only the doubtful findings, with the lines around them
        if to_check:
            stats["sent_to_check"] = stats.get("sent_to_check", 0) + len(to_check)
            classes = _second_check(ch, to_check, items)
            for n, (owner, c) in enumerate(to_check, 1):
                cls = classes.get(f"C{n}")
                if cls in ("A", "C"):
                    stats["check_kept"] = stats.get("check_kept", 0) + 1
                    c["verdict_reason"] = "second check: material error" if cls == "A" else \
                        "second check: uncertain but materially plausible"
                    if cls == "C":
                        c["unsure"] = True
                        stats["kept_unsure"] = stats.get("kept_unsure", 0) + 1
                    if "change" in owner:
                        owner["verdict"] = "keep"
                    else:
                        owner["changes"].append(c)
                    continue
                why = {"B": "second check: no material difference"}.get(cls, "second check gave no verdict")
                stats["check_rejected"] = stats.get("check_rejected", 0) + 1
                if "change" in owner:
                    owner["verdict"], owner["why"] = "drop", why
                else:
                    owner["rejected"].append(dict(c, verdict_reason=why))

        # results per pair (what the cache keeps)
        out = {k: {"reviewed": True, "items": [], "missing": []} for k in ks}
        for it in items.values():
            k = it["k"]
            src_idx = sorted(it["refs"]) or it["aligned"]
            it["changes"] = _guard(it, src_idx, ch)
            out[k]["items"].append({
                "jr": ch.pairs[k][1].index(it["j"]), "src": [i - sbase[ch.name][k] for i in src_idx],
                "ai_paired": bool(it["refs"]), "changes": [_plain(c) for c in it["changes"]],
                "rejected": [_plain(c) for c in it["rejected"]]})
        for m in missing:
            k = m["k"]
            after_j = int(m["after"][1:]) - 1 if m["after"] else None
            out[k]["missing"].append({
                "src": [i - sbase[ch.name][k] for i in m["src_idx"]],
                "after": None if after_j is None else after_j - tbase[ch.name][k],
                "accepted": m["verdict"] == "keep", "why": m.get("why", ""),
                "change": _plain(m["change"])})
        return out

    def glossary_conflict(it, c, src_idx, ch) -> str:
        """The English of a glossary term the line has now and this change would take away ('' = none). The
        glossary proves that a mapping exists, not that every identical source string has that sense here (신의 is
        a Divine Doctor in one place and integrity in another; 무구 a man's name or weapons): a finding that does
        this is kept and doubted, never dropped."""
        if not index or not c.get("span"):
            return ""
        src = " ".join(ch.source[i].text for i in src_idx)
        after = base.apply_changes(it["tgt"], [c])
        for i in index.source_ids(src):
            if index.presence(i, it["tgt"]) == "full" and index.presence(i, after) != "full":
                return entries[i].target
        return ""

    def _guard(it, src_idx, ch) -> list[dict]:
        """The deterministic safeguard on what the model proposes: never against the glossary gender. A fix that
        replaces a glossary term stays (it was doubted when screened); its reason says so."""
        kept = []
        src = " ".join(ch.source[i].text for i in src_idx)
        for c in it["changes"]:
            why = gender_conflict(src, c["original"], c["replacement"], people)
            if why:
                it["rejected"].append(dict(c, verdict_reason=why))
                continue
            term = c.get("glossary_conflict") or glossary_conflict(it, c, src_idx, ch)
            if term and "glossary term" not in c.get("reason", ""):
                c["reason"] = (c.get("reason", "") + f" (this replaces the glossary term “{term}”: the source word may "
                                                     f"mean something else here)").strip()
            kept.append(c)
        return kept

    def _second_check(ch, to_check, items) -> dict[str, str]:
        want_s, want_t, cands = set(), set(), []
        for n, (owner, c) in enumerate(to_check, 1):
            if "change" in owner:                       # a missing sentence: wide English context
                src_idx, where = owner["src_idx"], (f"after {owner['after']}" if owner["after"] else "missing")
                if owner["after"]:
                    j = int(owner["after"][1:]) - 1
                else:
                    k = owner["k"]
                    j = ch.pairs[k][1][0] if ch.pairs[k][1] else tbase[ch.name][k]
                want_t.update(range(j - 3, j + 5))
            else:
                src_idx, where = sorted(owner["refs"]) or owner["aligned"], owner["id"]
                want_t.update((owner["j"] - 1, owner["j"], owner["j"] + 1))
            for i in src_idx:
                want_s.update((i - 1, i, i + 1))
            cands.append(dict(c, cid=f"C{n}", where=where, sids=[f"S{i + 1}" for i in src_idx]))
        src_rows = [(f"S{i + 1}", ch.source[i].text) for i in sorted(want_s) if 0 <= i < len(ch.source)]
        tgt_rows = [(f"T{j + 1}", ch.target[j].text) for j in sorted(want_t) if 0 <= j < len(ch.target)]
        gl_ids = set()
        for _, text in src_rows:
            gl_ids |= ids_in(text)
        gl = [gl_line(i) for i in sorted(gl_ids, key=lambda i: (-len(entries[i].raw), entries[i].raw, i))]
        user = verify_user(lang, gl, src_rows, tgt_rows, cands)
        data, _ = _ask(client, v_system, user, "second check", _verify_usable)
        classes = {}
        if isinstance(data, dict):
            for cls in ("A", "B", "C"):
                for cid in data.get(cls) or data.get(cls.lower()) or []:
                    cid = base._rid(cid).upper()
                    cid = cid if cid.startswith("C") else f"C{cid}"
                    classes.setdefault(cid, cls)
        return classes

    # ---- run the requests
    results: dict[tuple[str, int], dict] = dict(cached)
    errors, done = [], 0
    if plan:
        with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
            futures = {pool.submit(work, b): b for b in plan}
            started = time.monotonic()
            progress.report("AI review", 0, len(plan))
            for fut in as_completed(futures):
                ch, ks = futures[fut]
                if progress.stop_requested():
                    for other in futures:
                        other.cancel()
                try:
                    ch, out = fut.result()
                except (RuntimeError, CancelledError) as e:
                    errors.append(str(e) or "stopped")
                    out = {k: {"reviewed": False} for k in ks}
                done += 1
                progress.report("AI review", done, len(plan))
                store.put([(keys[(ch.name, k)], v) for k, v in out.items() if v.get("reviewed")])
                for k, v in out.items():
                    results[(ch.name, k)] = v
                if (done % 10 == 0 or done == len(plan)) and not progress.stop_requested():
                    spent = time.monotonic() - started
                    eta = spent / done * (len(plan) - done)
                    print(f"  AI review: {done}/{len(plan)} requests, {spent / 60:.1f} min"
                          f"{f', ~{eta / 60:.0f} min left' if done < len(plan) else ''}", file=sys.stderr, flush=True)
    store.close()

    # ---- records (every reviewed line, for the fixer and the line-by-line export) and cards
    pos = {ch.name: n for n, ch in enumerate(project.chapters)}
    by_name = {ch.name: ch for ch in chapters}
    found: list[tuple] = []
    for (name, k), v in sorted(results.items(), key=lambda x: (pos[x[0][0]], x[0][1])):
        ch = by_name[name]
        si, ti = ch.pairs[k]
        if not v.get("reviewed"):
            for j in ti:
                _record(cfg, ch, pos[name], {"k": k, "j": j, "tgt": ch.target[j].text, "src_idx": list(si),
                                             "reviewed": False, "changes": [], "rejected": []})
            continue
        for x in v.get("items", []):
            if x["jr"] >= len(ti):
                continue
            j = ti[x["jr"]]
            src_idx = [sbase[name][k] + r for r in x["src"] if 0 <= sbase[name][k] + r < len(ch.source)] or list(si)
            tgt = ch.target[j].text
            raws = _raws_near(ch, k, index, entries)
            prog = program_changes(tgt, raws, fixes)
            it = {"k": k, "j": j, "tgt": tgt, "src_idx": src_idx, "reviewed": True,
                  "changes": [dict(c, span=base.find_span(c.get("original", ""), tgt)) for c in x["changes"]],
                  "rejected": x["rejected"], "program": prog,
                  "pair_conf": 1.0 if x.get("ai_paired") else pair_conf(ch, k)}
            issue = _record(cfg, ch, pos[name], it)
            if issue:
                found.append((pos[name], k, j, issue))
        for m in v.get("missing", []):
            src_idx = [sbase[name][k] + r for r in m["src"] if 0 <= sbase[name][k] + r < len(ch.source)]
            after_j = None if m["after"] is None else tbase[name][k] + m["after"]
            issue = _record_missing(cfg, ch, pos[name], k, src_idx, after_j, m)
            if issue:
                found.append((pos[name], k, (after_j if after_j is not None else -1) + 0.5, issue))
    cfg.records.sort(key=lambda r: (r.pop("chapter_pos"), r["k"], r["j"]))
    issues = [i for *_, i in sorted(found, key=lambda x: (x[0], x[1], x[2]))]
    unreviewed = [r for r in cfg.records if not r["reviewed"]]
    if unreviewed:
        issues.append(Issue(CHECK, "ai-unreviewed", "info",
                            f"{len(unreviewed)} line(s) could not be reviewed by the AI (no usable answer for them).",
                            chapter=unreviewed[0]["chapter"], loc=", ".join(r["loc"] for r in unreviewed[:15]),
                            suggestion="Run again (lines already reviewed are free)."))
    if doubtful:
        issues.append(Issue(CHECK, "ai-chapter-skipped", "info",
                            f"{len(doubtful)} chapter(s) not reviewed by the AI: most of their line pairs are "
                            f"uncertain, so the raw and the translation probably do not match (another chapter, or "
                            f"a chapter missing before it). Comparing them would only produce false "
                            f"\"missing\" findings.", chapter=doubtful[0], loc=", ".join(doubtful[:20]),
                            count=len(doubtful),
                            suggestion="Check that the raw and translated chapters are in the same order; "
                                       "--ai-review-doubtful-chapters reviews them anyway."))
    if progress.stop_requested():
        print(f"AI review: stopped by you after {done - len(errors)} of {len(plan)} requests; the report has the "
              f"lines reviewed so far.", file=sys.stderr)
        stats["stopped"] = True
    elif errors:
        print(f"AI review: {len(errors)} request(s) failed, first error: {errors[0]}", file=sys.stderr)
        stats["errors"] = len(errors)
    return issues


def doubtful_pairing(ch) -> bool:
    """The line pairing of the whole chapter is mostly guesswork: the raw and translation are probably different
    chapters. Measured on a 293-chapter novel: matching chapters had at most 17 % uncertain pairs (mean
    confidence 0.82 or more); a raw paired with the next chapter's translation had 29-53 % (mean 0.70 or less)."""
    conf = getattr(ch, "pair_conf", None)
    if not conf or len(conf) < 12:
        return False
    from ..align import UNCERTAIN
    unsure = sum(1 for c in conf if c < UNCERTAIN) / len(conf)
    return unsure >= 0.25 and sum(conf) / len(conf) < 0.75


def _raws_near(ch, k: int, index, entries) -> set[str]:
    """Glossary source terms in the source of this pair and its neighbours (a name may sit a line away)."""
    if index is None:
        return set()
    text = " ".join(ch.source[i].text for x in (k - 1, k, k + 1) if 0 <= x < len(ch.pairs) for i in ch.pairs[x][0])
    return {entries[i].raw for i in index.source_ids(text)}


def _change(row: dict, tgt: str) -> dict:
    cat = category(row.get("error") or row.get("category") or row.get("type"))
    sev = str(row.get("severity", "medium")).lower().strip()
    original = str(row.get("original", "")).strip()
    replacement = str(row.get("replacement", "")).strip()
    typ = ERRORS[cat][0] if cat in ERRORS else "mistranslation"
    span = base.find_span(original, tgt)
    reason = str(row.get("reason") or row.get("why") or "").strip()
    if span and tgt.count(span) > 1:                 # which one? the program does not guess (see apply_changes)
        reason += " (these words occur more than once in the line: not changed automatically)"
    return {"type": typ, "severity": severity_for(cat, sev) if cat in ERRORS else
            (sev if sev in SEVERITY_RANK else "medium"), "original": original, "replacement": replacement,
            "reason": reason, "error": cat, "sure": _sure(row.get("sure")), "span": span, "origin": "ai"}


def _plain(c: dict) -> dict:
    return {k: v for k, v in c.items() if k not in ("span", "cid", "where", "sids")}


def _sequence(ch, ks: list[int], before: int, after: int) -> list:
    """The pairs of a request in reading order: (k, is context), None where lines are left out."""
    review = set(ks)
    want = set(ks)
    for k in ks:
        want.update(range(max(0, k - before), k))
        want.update(range(k + 1, min(len(ch.pairs), k + 1 + after)))
    seq, last = [], None
    for k in sorted(want):
        if last is not None and k != last + 1:
            seq.append(None)
        seq.append((k, k not in review))
        last = k
    return seq


def _estimate(ch, ks, pair_tok, sys_tokens, before, after, section=None) -> int:
    seq = [(k, False) for k in range(max(0, section[0] - before), section[1])] if section else \
        _sequence(ch, ks, before, after)
    return sys_tokens + 40 + sum(pair_tok.get((ch.name, e[0])) or _ptok(ch, e[0]) for e in seq if e is not None) + \
        12 * len(ks) // 3


def _ptok(ch, k) -> int:
    si, ti = ch.pairs[k]
    return sum(count_tokens(ch.source[i].text) + 5 for i in si) + sum(count_tokens(ch.target[j].text) + 5 for j in ti)


def _sections(ch, cfg, sys_tokens: int, gl_ids, before: int = 3) -> list[tuple[int, int]]:
    """Review by chapter: the chapter as (start, end) ranges of aligned pairs that fit the token budget (with the
    `before` context pairs each section is shown after). A section that must end early ends at a scene break (a
    separator line) in its last quarter when there is one."""
    budget = (cfg.input_tokens or 24000) - sys_tokens - 60
    n = len(ch.pairs)
    tok = [_ptok(ch, k) for k in range(n)]
    out, lo = [], 0
    while lo < n:
        hi, size, ids = lo, sum(tok[max(0, lo - before):lo]), set()
        while hi < n:
            add = tok[hi] + 4 + 12 * len(gl_ids(hi) - ids)
            if hi > lo and size + add > budget:
                break
            size += add
            ids |= gl_ids(hi)
            hi += 1
        if hi < n:
            breaks = [k for k in range(lo + 1, hi) if k >= hi - max(1, (hi - lo) // 4) and _scene_break(ch, k)]
            if breaks:
                hi = breaks[-1]
        out.append((lo, hi))
        lo = hi
    return out


def _scene_break(ch, k: int) -> bool:
    si, ti = ch.pairs[k]
    return any(ch.source[i].kind == "hr" for i in si) or any(ch.target[j].kind == "hr" for j in ti)


def _batches(ch, todo: list[int], pair_tok, cfg, sys_tokens: int, before: int, after: int, gl_ids) -> list[list[int]]:
    """Requests for one chapter: the pairs to review, filled up to the token budget (and the line cap); pairs far
    apart (flagged only, or cached lines in between) share a request with a gap marker between them."""
    budget = (cfg.input_tokens or 10**9) - sys_tokens - 60
    cap = cfg.batch_lines or 10**6
    out, cur, size, ids = [], [], 0, set()

    def tok(k):
        return pair_tok.get((ch.name, k)) or _ptok(ch, k)

    def ctx(ks):
        return sum(tok(x) for x in ks)

    for k in todo:
        add = tok(k)
        new_ids = gl_ids(k) - ids
        if cur:
            last = cur[-1]
            if k != last + 1:
                gap_after = range(last + 1, min(k, last + 1 + after))
                gap_before = range(max(k - before, last + 1 + after), k)
                add += ctx(gap_after) + ctx(gap_before) + 4
            if len(cur) >= cap or size + add + 12 * len(new_ids) > budget:
                out.append(cur)
                cur, size, ids = [], 0, set()
                add = tok(k)
                new_ids = gl_ids(k)
        if not cur:
            size = ctx(range(max(0, k - before), k)) + ctx(range(k + 1, min(len(ch.pairs), k + 1 + after)))
        cur.append(k)
        size += add + 12 * len(new_ids)
        ids |= new_ids
    if cur:
        out.append(cur)
    return out


def _record(cfg, ch, chapter_pos: int, it: dict) -> Issue | None:
    """Store the line-by-line record; return a card when the AI found a material error in the line."""
    ai = it.get("changes", [])
    prog = it.get("program", [])
    changes = ai + prog
    verdict = "unreviewed" if not it["reviewed"] else ("fix" if changes else "ok")
    stats = cfg.stats
    key = "unreviewed" if not it["reviewed"] else ("fix" if ai else "ok")
    stats[f"lines_{key}"] = stats.get(f"lines_{key}", 0) + 1
    stats["changes_accepted"] = stats.get("changes_accepted", 0) + len(ai)
    stats["changes_rejected"] = stats.get("changes_rejected", 0) + len(it.get("rejected", []))
    if prog:
        stats["program_glossary_fixes"] = stats.get("program_glossary_fixes", 0) + len(prog)
        stats["lines_program_fix"] = stats.get("lines_program_fix", 0) + 1
    label = base._span_label(it["src_idx"])
    loc = f"{label} (EN ¶{it['j'] + 1})" if label else f"(target ¶{it['j'] + 1})"
    src = " ".join(ch.source[i].text for i in it["src_idx"])
    corrected = it["tgt"]
    if ai:
        corrected = base.apply_changes(corrected, ai)
    if prog:
        corrected = base.apply_changes(corrected, [dict(c, span=c["original"]) for c in prog])
    cfg.records.append({
        "chapter": ch.name, "chapter_pos": chapter_pos, "k": it["k"], "j": it["j"], "loc": loc, "source": src,
        "translation": it["tgt"], "verdict": verdict, "corrected": corrected if changes else "",
        "changes": [_plain(c) for c in changes], "rejected": [_plain(c) for c in it.get("rejected", [])],
        "reviewed": it["reviewed"], "double_checked": any(c.get("verdict_reason") for c in ai),
        "glossary_gaps": [], "targets": [it["j"]], "pair_conf": it.get("pair_conf", pair_conf(ch, it["k"])),
    })
    if not ai:
        return None
    ai = sorted(ai, key=lambda c: SEVERITY_RANK[c["severity"]])
    top = ai[0]
    msg = f"{len(ai)} error{'s' if len(ai) > 1 else ''}: " + \
          "; ".join(f"{LABELS.get(c['error'].lstrip('?'), c['type'])} - {c['reason'] or c['replacement']}"
                    + (" (unsure)" if c.get("unsure") else "") for c in ai)
    if prog:
        msg += " (the corrected line also uses the glossary spelling " + \
               ", ".join(dict.fromkeys(f"“{c['replacement']}”" for c in prog)) + ")"
    return Issue(CHECK, f"ai-{top['type']}", top["severity"], msg, chapter=ch.name, loc=loc, source=src,
                 target=it["tgt"], highlight=[c["span"] for c in ai if c.get("span")], suggestion=corrected,
                 details=[{k: c.get(k, "") for k in ("type", "severity", "original", "replacement", "reason", "error")}
                          for c in ai],
                 diff=base.word_diff(it["tgt"], corrected))


def _record_missing(cfg, ch, chapter_pos: int, k: int, src_idx: list[int], after_j, m: dict) -> Issue | None:
    c = m["change"]
    stats = cfg.stats
    accepted = m["accepted"]
    if accepted:
        stats["lines_missing"] = stats.get("lines_missing", 0) + 1
        stats["changes_accepted"] = stats.get("changes_accepted", 0) + 1
    else:
        stats["changes_rejected"] = stats.get("changes_rejected", 0) + 1
    if after_j is None or not 0 <= after_j < len(ch.target):
        after_j = base.english_before(ch, k)        # no anchor: after the English just before this source
    after_text = ch.target[after_j].text if after_j >= 0 else ""
    loc = base._span_label(src_idx) + (f" (after EN ¶{after_j + 1})" if after_j >= 0 else " (at the start)")
    src = " ".join(ch.source[i].text for i in src_idx)
    change = {"type": "omission", "severity": c["severity"], "original": c.get("original", ""),
              "replacement": c["replacement"], "reason": c.get("reason") or "not translated anywhere in the passage",
              "error": "missing", "origin": "ai"}
    insert_after = after_j
    cfg.records.append({
        "chapter": ch.name, "chapter_pos": chapter_pos, "k": k, "j": insert_after + 0.5, "loc": loc, "source": src,
        "translation": "", "verdict": "missing" if accepted else "ok",
        "corrected": c["replacement"] if accepted else "", "changes": [change] if accepted else [],
        "rejected": [] if accepted else [dict(change, verdict_reason=m.get("why", ""))],
        "reviewed": True, "double_checked": accepted and bool(c.get("verdict_reason")), "glossary_gaps": [],
        "targets": [], "insert_after": insert_after, "after_text": after_text,
    })
    if not accepted:
        return None
    msg = "Not translated anywhere in the passage" + (f": {change['reason']}" if c.get("reason") else "")
    return Issue(CHECK, "ai-omission", c["severity"], msg, chapter=ch.name, loc=loc, source=src, target=after_text,
                 highlight=[], suggestion=c["replacement"],
                 details=[{k: change[k] for k in ("type", "severity", "original", "replacement", "reason", "error")}])
