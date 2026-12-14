"""Humanizer: English that reads less stiff and less machine-like. A step of its own, apart from the QA report
and the fixed EPUB (window: Humanize tab; command line: --humanize-scan / --humanize).

1. The scan (no AI, free) finds what makes a translation sound stiff or machine-made:
   * em dashes - machine translations are full of them;
   * the same gesture or reaction again and again ("he smiled", "she nodded", "he sighed" ...), counted for the
     whole novel and flagged where it comes back within a few paragraphs - whether the translation or the
     author's own writing repeats it;
   * the same word piling up within a few lines;
   * tense: past perfect ("had done") piled up where the simple past would do, present tense slipping into past
     narration, many sentences opening with an "-ing" phrase;
   * paragraphs in a row starting with the same word, and stock AI phrases ("a testament to" ...).
   Your synonym list (data/synonyms.csv) adds your own words: "suggest" rows show your alternatives when a word
   comes back too soon, "avoid" rows flag a word every time (each AI model has favourite words), "replace" rows
   let the free pass swap repeats for your alternatives - no AI needed.
   Written to humanize.html and humanize_scan.csv.

2. The rewrite (AI, its own prompt "humanize" on the Prompts tab) gets the flagged lines - or every line - with
   what the scan found, the expressions this novel overuses and, if you like, your word list for variety. It
   returns only the lines it changed. A change is used only if it keeps every name, number, glossary term and
   line of dialogue, does not add em dashes and keeps about the same length; the others are listed as not
   used. Output: <novel>_humanized.epub and <novel>_humanize_changes.txt (before / after for every line).
"""
from __future__ import annotations

import csv
import itertools
import html
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import progress, prompts
from .text import is_sentence_start

KINDS = {"dashes": "em dashes", "repeats": "repeated expressions and words", "tense": "tense",
         "style": "stiff or AI-ish phrasing"}
DASH_RE = re.compile(r"—|―|(?<=\s)–(?=\s)|(?<=\w)--(?=\w)|\s--\s")
QUOTE_RE = re.compile(r"[\"“”]([^\"“”]{1,600})[\"“”]")
THOUGHT_RE = re.compile(r"‘[^‘’]{2,600}’|(?<![\w])'[^'\n]{2,600}'(?![\w])|\*[^*]{2,300}\*")   # thoughts, emphasis
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
NUM_RE = re.compile(r"\d[\d,.]*")
CAP_RE = re.compile(r"\b[A-Z][a-z'’]+(?:[- ][A-Z][a-z'’]+)*")

# Gestures and reactions that machine translations (and many authors) repeat. name -> pattern
EXPRESSIONS = {
    "smiled": r"\bsmil(?:e|es|ed|ing)\b",
    "grinned": r"\bgrin(?:s|ned|ning)?\b",
    "smirked": r"\bsmirk(?:s|ed|ing)?\b",
    "nodded": r"\bnod(?:s|ded|ding)?\b",
    "frowned": r"\bfrown(?:s|ed|ing)?\b",
    "sighed": r"\bsigh(?:s|ed|ing)?\b",
    "chuckled": r"\bchuckl(?:e|es|ed|ing)\b",
    "laughed": r"\blaugh(?:s|ed|ing)?\b",
    "shrugged": r"\bshrug(?:s|ged|ging)?\b",
    "snorted": r"\bsnort(?:s|ed|ing)?\b",
    "scoffed": r"\bscoff(?:s|ed|ing)?\b",
    "sneered": r"\bsneer(?:s|ed|ing)?\b",
    "gasped": r"\bgasp(?:s|ed|ing)?\b",
    "gulped": r"\bgulp(?:s|ed|ing)?\b|\bswallow(?:s|ed|ing)? (?:hard|nervously|dryly)\b",
    "glanced": r"\bglanc(?:e|es|ed|ing)\b",
    "stared": r"\bstar(?:e|es|ed|ing) (?:at|into|blankly|intently)\b",
    "glared": r"\bglar(?:e|es|ed|ing)\b",
    "blinked": r"\bblink(?:s|ed|ing)?\b",
    "froze": r"\bfro(?:ze|zen)\b",
    "trembled": r"\btrembl(?:e|es|ed|ing)\b",
    "clenched": r"\bclench(?:es|ed|ing)?\b",
    "narrowed eyes": r"\b(?:eyes|gaze) narrow(?:ed|ing)?\b|\bnarrow(?:ed|ing) (?:his|her|their|my|its) eyes\b",
    "eyes widened": r"\beyes (?:widen(?:ed|ing)?|went wide|grew wide)\b|\bwiden(?:ed|ing) (?:his|her|their|my) eyes\b",
    "furrowed brows": r"\bfurrow(?:s|ed|ing)?\b",
    "raised an eyebrow": r"\brais(?:e|es|ed|ing) (?:an|his|her|their|one|my) eyebrow\b|\beyebrows? (?:rose|shot up)\b",
    "bit lip": r"\bbit(?:e|es|ing)? (?:his|her|their|my) (?:lower )?lip\b",
    "cleared throat": r"\bclear(?:s|ed|ing)? (?:his|her|their|my) throat\b",
    "deep breath": r"\b(?:took|take|takes|taking) a (?:deep )?breath\b|\bdeep breath\b",
    "let out a sigh": r"\blet(?:s|ting)? out a (?:long |deep |soft |heavy |low )?(?:breath|sigh|laugh|chuckle|groan)\b",
    "tilted head": r"\btilt(?:s|ed|ing)? (?:his|her|their|my) head\b",
    "licked lips": r"\blick(?:s|ed|ing)? (?:his|her|their|my) lips\b",
    "cold sweat": r"\bcold sweat\b",
    "heart pounded": r"\bheart (?:skipped|pounded|raced|sank|thumped|hammered)\b",
    "a chill ran down": r"\b(?:chill|shiver)s? (?:ran|went|crept|shot) (?:down|up)\b",
    "stunned": r"\b(?:stunned|dumbfounded|flabbergasted|taken aback|at a loss for words)\b",
    "expression darkened": r"\bexpression (?:darkened|hardened|stiffened|turned grim|sank)\b",
    "suddenly": r"\bsuddenly\b",
    "in that moment": r"\b(?:in an instant|in that instant|in that moment|at that moment|for a (?:brief )?moment)\b",
    "couldn't help but": r"\bcould(?:n't| not) help but\b",
    "a hint of": r"\ba (?:hint|trace|touch|flicker|flash|glint|sliver) of\b",
}
EXPRESSION_RE = {name: re.compile(rx, re.I) for name, rx in EXPRESSIONS.items()}
CLOSE = 8                      # an expression coming back within this many paragraphs is flagged
WINDOW = 5                     # paragraphs looked at for words piling up

# words not counted as "the same word again": function words, said (dialogue tags are meant to be invisible)
COMMON = set("""a an the and or but nor so yet for of to in on at by with from into onto upon about above below over
under after before behind beside between through during without within against among around across along toward
towards he she it they them him her his hers its their theirs i me my mine we us our ours you your yours this that
these those there here who whom whose which what when where why how not no yes all any some each every both few
many much more most other others such only own same than too very can could would should will shall may might must
is are was were be been being am have has had having do does did done doing just also even still again then now
once ever never always already quite rather really said says say asked one ones two like back down up out off
over away get got going went come came make made know knew think thought see saw seem seemed look looked let""".split())

IRREGULAR = ("been gone done seen taken given known become begun broken chosen come drawn driven eaten fallen felt "
             "found forgotten gotten grown held kept left lost made met paid put read run said sent shown sat slept "
             "spoken spent stood stolen struck taught thought told understood woken won written brought bought "
             "caught fought sought heard hidden hit hurt laid led let lit meant risen shaken shot shut sung sunk "
             "thrown worn beaten bitten blown flown frozen ridden torn arisen awoken borne forgiven mistaken").split()
PAST_PERFECT_RE = re.compile(r"\bhad(?:n't| not)? (?:already |just |never |always |finally |even |long |once |also |"
                             r"barely |only |still )*(?:" + "|".join(IRREGULAR) + r"|[a-z]+ed)\b", re.I)
PRESENT_RE = re.compile(r"\b(?:[Hh]e|[Ss]he|[Tt]hey) (?:is|are|has|does|isn't|aren't|hasn't|doesn't|seems|looks|knows|"
                        r"wants|feels|thinks|says)\b")
PAST_MARK_RE = re.compile(r"\b(?:was|were|had|did|said|looked|turned|felt|thought)\b", re.I)
PRESENT_MARK_RE = re.compile(r"\b(?:is|are|has|does|says|looks|turns|feels|thinks)\b", re.I)
ING_OPENER_RE = re.compile(r"(?:^|[.!?]\s+)([A-Z][a-z]+ing)\b[^.!?\"“”]{0,90},")
PHRASE_STOP = COMMON - {"said"}


@dataclass
class Para:
    chapter: int               # index in book.chapters
    block: int                 # index in the chapter's blocks
    number: int                # paragraph number in the chapter (1-based, text paragraphs only)
    text: str
    found: list[tuple[str, str]] = field(default_factory=list)   # (kind, what the scan found)

    def hint(self, kind: str, text: str) -> None:
        self.found.append((kind, text))

    @property
    def kinds(self) -> set[str]:
        return {k for k, _ in self.found}

    def hints(self, kinds=None) -> list[str]:
        return [t for k, t in self.found if kinds is None or k in kinds]


def _narration(text: str) -> str:
    """The text without dialogue and thoughts in quotes."""
    return THOUGHT_RE.sub(" ", QUOTE_RE.sub(" ", text))


def _stem(w: str) -> str:
    w = re.sub(r"['’]s$", "", w.lower().replace("’", "'"))
    for suf in ("ingly", "edly", "ing", "ied", "ies", "ed", "ly", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _lower_words(text: str) -> list[str]:
    """Lowercase content words (capitalised words are names and terms: never counted)."""
    out = []
    for m in WORD_RE.finditer(text):
        w = m.group(0)
        if w[0].isupper() or len(w) < 4 or w.lower() in COMMON:
            continue
        out.append(w.lower())
    return out


def paragraphs(book, chapters: set[int] | None = None) -> list[Para]:
    out = []
    for ci, ch in enumerate(book.chapters):
        if chapters is not None and ci not in chapters:
            continue
        n = 0
        for bi, b in enumerate(ch.blocks):
            if b.kind in ("p", "li") and b.text.strip():
                n += 1
                out.append(Para(ci, bi, n, b.text))
    return out


def scan(book, protect: set[str] | None = None, word_bank: list[str] | None = None, synonyms=None) -> dict:
    """What makes the English stiff, for the whole book. Returns the figures and the flagged paragraphs."""
    paras = paragraphs(book)
    words = sum(len(p.text.split()) for p in paras) or 1
    protect_low = {t.lower() for t in protect or ()}
    per_chapter: dict[int, dict] = defaultdict(lambda: {"words": 0, "dashes": 0, "past_perfect": 0, "flagged": 0})
    expr_count, expr_close, expr_examples = Counter(), Counter(), defaultdict(list)
    last_seen: dict[tuple[int, str], int] = {}
    phrase_count = Counter()
    ai_count, syn_count = Counter(), Counter()
    from .checks.artifacts import AI_ISM_RE
    past_marks = present_marks = 0
    narration = [_narration(p.text) for p in paras]
    for t in narration:
        past_marks += len(PAST_MARK_RE.findall(t))
        present_marks += len(PRESENT_MARK_RE.findall(t))
    past_narration = past_marks >= 5 * max(1, present_marks)
    totals = Counter()
    # the novel's own topic words (magic, sect, student ...) come back naturally: not counted as repeats
    stems = Counter(_stem(w) for t in narration for w in _lower_words(t))
    topic = {w for w, c in stems.items() if c * 10000 / words >= 6}
    from .english import zipf
    topic |= {w for w in stems if (zipf(w) or 0) >= 5.3}
    window: list[tuple[int, Counter]] = []
    opener_run = (None, None, 0)
    for n, p in enumerate(paras):
        progress.report("Humanizer scan", n, len(paras))
        st = per_chapter[p.chapter]
        nw = len(p.text.split())
        st["words"] += nw
        narr = narration[n]
        # em dashes
        dashes = len(DASH_RE.findall(p.text))
        if dashes:
            st["dashes"] += dashes
            totals["dashes"] += dashes
            totals["dash_paras"] += 1
            p.hint("dashes", f"{dashes} em dash{'es' if dashes > 1 else ''}")
        # gestures and reactions
        for name, rx in EXPRESSION_RE.items():           # narration only: dialogue is never reworded
            hits = list(rx.finditer(narr))
            if not hits:
                continue
            expr_count[name] += len(hits)
            prev = last_seen.get((p.chapter, name))
            if len(hits) > 1 or (prev is not None and n - prev <= CLOSE):
                expr_close[name] += 1
                gap = "twice in this paragraph" if len(hits) > 1 else f"also {n - prev} paragraph(s) before"
                p.hint("repeats", f"“{hits[-1].group(0)}” {gap} - vary it")
                if len(expr_examples[name]) < 4:
                    expr_examples[name].append(_where(book, p) + ": " + _snip(narr, hits[-1].group(0)))
            last_seen[(p.chapter, name)] = n
        # the same word piling up
        mine = Counter(_stem(w) for w in _lower_words(narr) if w not in protect_low and len(w) >= 5)
        window = [(i, c) for i, c in window if n - i < WINDOW and paras[i].chapter == p.chapter]
        recent = sum((c for _, c in window), Counter())
        piled = [w for w, k in mine.items() if w not in topic and k >= 2 and k + recent.get(w, 0) >= 3]
        if piled:
            shown = [_surface(narr, w) for w in piled[:3]]
            p.hint("repeats", "the same word again: " + ", ".join(f"“{w}”" for w in shown) +
                   f" (within {WINDOW} paragraphs)")
            totals["piled_words"] += 1
        window.append((n, mine))
        # phrases for the novel-wide list
        toks = [w.lower() for w in WORD_RE.findall(narr) if not w[0].isupper()]
        for i in range(len(toks) - 2):
            tri = toks[i:i + 3]
            if sum(t not in PHRASE_STOP for t in tri) >= 2:
                phrase_count[" ".join(tri)] += 1
        # tense
        pp = PAST_PERFECT_RE.findall(narr)
        st["past_perfect"] += len(pp)
        totals["past_perfect"] += len(pp)
        if len(pp) >= 3:
            p.hint("tense", f"past perfect {len(pp)}× ({', '.join(f'“{x}”' for x in pp[:3])}) - simple past reads "
                            f"better where the order is clear")
            totals["past_perfect_paras"] += 1
        if past_narration:
            slip = PRESENT_RE.search(narr)
            if slip:
                p.hint("tense", f"possible tense slip: “{slip.group(0)}” in past-tense narration")
                totals["tense_slips"] += 1
        openers = ING_OPENER_RE.findall(narr)
        if len(openers) >= 2:
            p.hint("style", f"{len(openers)} sentences open with an -ing phrase ({', '.join(openers[:3])} …)")
            totals["ing_openers"] += 1
        # paragraphs in a row starting with the same word
        first = re.match(r"\s*([A-Za-z][\w'’-]*)", narr) if not p.text.lstrip().startswith(("“", '"', "‘")) else None
        word = first.group(1) if first and first.group(1) not in ("The", "A", "An") else None
        chap, prev_word, run = opener_run
        run = run + 1 if word and chap == p.chapter and word == prev_word else (1 if word else 0)
        opener_run = (p.chapter, word, run)
        if run >= 3:
            p.hint("style", f"{run} paragraphs in a row start with “{word}”")
            totals["same_openers"] += 1
        # stock AI phrases
        for phrase, rx in AI_ISM_RE:
            m = rx.search(p.text)
            if m:
                ai_count[m.group(0).lower()] += 1
                p.hint("style", f"stock phrase “{m.group(0)}”")
        for entry in synonyms.rows if synonyms else ():
            hits = list(entry.rx.finditer(p.text))
            if not hits:
                continue
            syn_count[entry.word] += len(hits)
            try_ = f" - your list: {', '.join(entry.alternatives[:5])}" if entry.alternatives else ""
            if entry.mode == "avoid":
                p.hint("style", f"“{hits[0].group(0)}” is on your avoid list{try_}")
            else:
                prev = last_seen.get((p.chapter, "syn:" + entry.word))
                if len(hits) > 1 or (prev is not None and n - prev <= CLOSE):
                    p.hint("repeats", f"“{hits[-1].group(0)}” again soon{try_}")
                last_seen[(p.chapter, "syn:" + entry.word)] = n
        if p.found:
            st["flagged"] += 1
    progress.report("Humanizer scan", len(paras), len(paras))
    rate = lambda c: 10000 * c / words
    expressions = sorted(({"name": k, "count": v, "per_10k_words": round(rate(v), 1), "close": expr_close[k],
                           "examples": expr_examples[k]} for k, v in expr_count.items()),
                         key=lambda e: (-e["close"], -e["count"]))
    min_phrase = max(6, round(words / 25000))
    phrases = [(ph, c) for ph, c in phrase_count.most_common(400) if c >= min_phrase][:40]
    bank_used = {}
    if word_bank:
        low = " ".join(p.text.lower() for p in paras)
        for w in word_bank:
            c = len(re.findall(rf"\b{re.escape(w.lower())}\b", low))
            if c:
                bank_used[w] = c
    flagged = [p for p in paras if p.found]
    caps, starts = Counter(), Counter()
    for p in paras:
        for m in CAP_RE.finditer(p.text):
            word = m.group(0).split()[0].split("-")[0]
            (starts if is_sentence_start(p.text, m.start()) else caps)[word] += 1
    lower = Counter(w.lower() for p in paras for w in WORD_RE.findall(p.text) if w[0].islower())
    # names: capitalised in mid-sentence more often than not; or only ever at the start of a sentence, never
    # written in lowercase and not an everyday English word (Arthur, not Suddenly)
    names = {w for w, c in caps.items() if lower.get(w.lower(), 0) < c}
    names |= {w for w in starts if w not in caps and not lower.get(w.lower()) and (zipf(w.lower()) or 0) < 4.5}
    return {
        "name_words": names,
        "words": words, "paragraphs": len(paras), "chapters": len(book.chapters), "flagged": flagged,
        "names": [ch.name for ch in book.chapters], "synonyms": syn_count.most_common(),
        "all": paras, "dashes": totals["dashes"], "dash_paras": totals["dash_paras"],
        "dashes_per_1000": round(1000 * totals["dashes"] / words, 2), "expressions": expressions,
        "phrases": phrases, "piled_words": totals["piled_words"], "past_perfect": totals["past_perfect"],
        "past_perfect_per_1000": round(1000 * totals["past_perfect"] / words, 2),
        "past_perfect_paras": totals["past_perfect_paras"], "tense_slips": totals["tense_slips"],
        "past_narration": past_narration, "ing_openers": totals["ing_openers"],
        "same_openers": totals["same_openers"], "ai_phrases": ai_count.most_common(20),
        "per_chapter": [dict(per_chapter[ci], chapter=book.chapters[ci].name) for ci in sorted(per_chapter)],
        "word_bank_in_text": bank_used,
    }


def _surface(text: str, stem: str) -> str:
    for m in WORD_RE.finditer(text):
        if _stem(m.group(0)) == stem:
            return m.group(0).lower()
    return stem


def _snip(text: str, what: str, width: int = 90) -> str:
    i = text.find(what)
    if i < 0:
        return text[:width]
    a = max(0, i - width // 2)
    return ("…" if a else "") + text[a:a + width] + ("…" if a + width < len(text) else "")


def _where(book, p: Para) -> str:
    return f"{book.chapters[p.chapter].name} ¶{p.number}"


# ---------------------------------------------------------------------------------------------
# Word list

DEFAULT_WORDS = """aberration, abhor, ache, acrid, adroit, ancient, appetite, arid, ashen, audacity, backbone, baleful,
bellicose, bereaved, bewildered, bleak, blinding, bloodcurdling, brazen, breath, broken, cashmere, caustic, chaotic,
cherish, clench, coarse, corpulent, courage, crave, crippling, crisp, curious, deafening, decorous, defy, deleterious,
demagogue, desire, diaphanous, disastrous, discordant, dowdy, dulcet, dynamic, eccentric, emollient, enrage, envy,
ephemeral, euphoric, exude, fallen, feckless, feisty, fickle, florid, forbidden, frenetic, frown, gloom, gossamer,
groan, haggard, hard, harpy, havoc, hedonist, hiss, histrionic, hunger, incendiary, ingénue, insolent, intrepid,
irksome, juicy, leathery, lilt, loathe, lurch, lurking, lush, moan, mordant, murmur, need, oath, off-limits, opulent,
pervasive, playful, pliant, pluck, plunge, power, powerful, pungent, rancorous, raspy, recalcitrant, redolent,
rejection, restrained, rigid, ruthless, scheme, searing, secret, seethe, shame, shatter, sheer, shrill, shuffled,
sinew, sinful, skittish, solid, spunk, stark, startle, stubby, succulent, surreptitious, thermal, thick, thrust,
thundering, turbulent, twisted, venomous, visceral, vitriol, voracious"""
WORD_BANK_HEADER = """# Words the Humanizer may use for variety - when one fits the meaning exactly, at most two per passage.
# Separate them with commas or put one per line. Lines starting with # are notes. Delete words you never want.
"""


def word_bank_path(path: str | Path | None = None) -> Path:
    if path:
        return Path(path)
    from .paths import data_dir
    return data_dir() / "word_bank.txt"


def load_word_bank(path: str | Path | None = None) -> list[str]:
    """The word list (written with the default words the first time)."""
    p = word_bank_path(path)
    if not p.exists() and path is None:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(WORD_BANK_HEADER + DEFAULT_WORDS + "\n", encoding="utf-8")
        except OSError:
            pass
    try:
        text = p.read_text(encoding="utf-8-sig")
    except OSError:
        text = DEFAULT_WORDS
    words = []
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        words += [w.strip() for w in line.split(",") if w.strip()]
    return list(dict.fromkeys(words))


# ---------------------------------------------------------------------------------------------
# Your synonym list (data/synonyms.csv)

SYNONYM_MODES = ("suggest", "replace", "avoid")
SYNONYM_TEMPLATE = [
    ("word", "alternatives", "mode", "note"),
    ("suddenly", "abruptly|all at once|without warning", "replace",
     "replace: the free pass swaps repeats for these, in turn - only words that fit in the same place"),
    ("glanced", "looked|peered|peeked", "replace", ""),
    ("smiled", "grinned|beamed|smiled faintly", "suggest", "suggest: shown in the report and given to the AI"),
    ("nodded", "dipped his head|gave a small nod", "suggest", ""),
    ("delve", "dig|look into|explore", "avoid", "avoid: flagged every time (a word an AI model overuses)"),
    ("tapestry", "mix|web|tangle", "avoid", ""),
    ("testament", "proof|sign", "avoid", ""),
]


@dataclass
class SynonymRow:
    word: str
    alternatives: list[str]
    mode: str = "suggest"
    note: str = ""

    def __post_init__(self):
        self.rx = re.compile(rf"(?<![\w'’-]){re.escape(self.word)}(?![\w'’-])", re.I)


class SynonymList:
    """Your words and their alternatives: data/synonyms.csv (columns word, alternatives, mode, note; separate
    alternatives with |). Opens in Excel or Notepad."""

    def __init__(self, path: str | Path | None = None):
        if path:
            self.path = Path(path)
        else:
            from .paths import data_dir
            self.path = data_dir() / "synonyms.csv"
        self.rows: list[SynonymRow] = []
        if not self.path.exists() and path is None:
            self.write_template()
        try:
            with self.path.open(encoding="utf-8-sig", newline="") as f:
                for n, row in enumerate(csv.reader(f)):
                    if not row or not row[0].strip() or row[0].strip().startswith("#"):
                        continue
                    if n == 0 and row[0].strip().lower() == "word":
                        continue
                    word = row[0].strip()
                    alts = [a.strip() for a in (row[1] if len(row) > 1 else "").split("|") if a.strip()]
                    mode = (row[2].strip().lower() if len(row) > 2 else "") or "suggest"
                    self.rows.append(SynonymRow(word, alts, mode if mode in SYNONYM_MODES else "suggest",
                                                row[3].strip() if len(row) > 3 else ""))
        except OSError:
            pass

    def write_template(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows(SYNONYM_TEMPLATE)
        except OSError:
            pass

    def __len__(self) -> int:
        return len(self.rows)

    def for_text(self, text: str) -> list[SynonymRow]:
        return [r for r in self.rows if r.rx.search(text)]


def _match_case(word: str, like: str) -> str:
    if like.isupper() and len(like) > 1:
        return word.upper()
    return word[:1].upper() + word[1:] if like[:1].isupper() else word


def swap(book, sc: dict, synonyms: SynonymList, chapters: set[int] | None = None) -> list["Change"]:
    """The free pass: "replace" rows swap a word that comes back within a few paragraphs (the first stays),
    "avoid" rows with alternatives swap every time. Dialogue is left alone. The book and the scan's paragraphs
    are updated."""
    rows = [r for r in synonyms.rows if r.alternatives and r.mode in ("replace", "avoid")]
    if not rows:
        return []
    turns = {r.word: itertools.cycle(r.alternatives) for r in rows}
    last: dict[tuple[int, str], int] = {}
    changes = []
    for n, p in enumerate(sc["all"]):
        if chapters is not None and p.chapter not in chapters:
            continue
        quoted = [(m.start(), m.end()) for m in QUOTE_RE.finditer(p.text)]
        text, notes = p.text, []
        for r in rows:
            hits = [m for m in r.rx.finditer(text) if not any(a <= m.start() < b for a, b in quoted)]
            if not hits:
                continue
            prev = last.get((p.chapter, r.word))
            todo = hits if r.mode == "avoid" else \
                (hits if prev is not None and n - prev <= CLOSE else hits[1:])
            last[(p.chapter, r.word)] = n
            for m in reversed(todo):
                new = _match_case(next(turns[r.word]), m.group(0))
                text = text[:m.start()] + new + text[m.end():]
                notes.append(f"{m.group(0)} → {new}")
            if todo:
                quoted = [(m.start(), m.end()) for m in QUOTE_RE.finditer(text)]
        if text != p.text:
            changes.append(Change(p.chapter, p.block, _where(book, p), p.text, text,
                                  "your list: " + ", ".join(reversed(notes)), source="list"))
    apply(book, changes)
    for c in changes:                                    # the AI sees the swapped text
        for p in sc["all"]:
            if p.chapter == c.chapter and p.block == c.block:
                p.text = c.after
    return changes


# ---------------------------------------------------------------------------------------------
# The rewrite

ANSWER_FORMAT = """Reply with JSON only:
{"lines": [{"id": "<line id>", "text": "<the whole new line>", "changes": "<what you changed, in a few words>"}]}
List only the lines you changed; leave out every line that stays as it is ({"lines": []} if none)."""


@dataclass
class Change:
    chapter: int
    block: int
    where: str
    before: str
    after: str
    note: str = ""
    used: bool = True
    why_not: str = ""
    source: str = "ai"         # ai | list


def guard(before: str, after: str, protect: set[str], names: set[str] = frozenset()) -> str:
    """Why a rewritten line cannot be used ('' when it can). names: words the novel writes with a capital in
    mid-sentence - names, even where they start a sentence."""
    if not after.strip():
        return "the new line is empty"
    if sorted(NUM_RE.findall(before)) != sorted(NUM_RE.findall(after)):
        return "a number changed"
    for m in CAP_RE.finditer(before):
        name = m.group(0)
        if name in ("I", "I'm", "I'd", "I'll", "I've"):
            continue
        if is_sentence_start(before, m.start()) and name.split()[0].split("-")[0] not in names:
            continue
        if not re.search(rf"\b{re.escape(name)}", after):
            return f"the name “{name}” is missing"
    low_before, low_after = before.lower(), after.lower()
    for term in protect:
        t = term.lower()
        if len(t) > 2 and re.search(rf"\b{re.escape(t)}\b", low_before) and \
                not re.search(rf"\b{re.escape(t)}\b", low_after):
            return f"the glossary term “{term}” is missing"
    q_before, q_after = QUOTE_RE.findall(before), QUOTE_RE.findall(after)
    if len(q_before) != len(q_after):
        return "the dialogue was changed (quotes added, removed or merged)"
    words = lambda x: re.findall(r"[a-z0-9]+", x.lower().replace("’", "'").replace("'", ""))
    for a, b in zip(q_before, q_after):
        if words(a) != words(b):
            return "the dialogue was reworded (inside quotes only dashes and punctuation may change)"
    if len(DASH_RE.findall(after)) > len(DASH_RE.findall(before)):
        return "more em dashes than before"
    ratio = len(after) / max(1, len(before))
    if ratio < 0.6 or ratio > 1.6:
        return "much shorter or longer than the original"
    return ""


def _system(lang: str, kinds: set[str], style: str = "", prompts_dir=None) -> str:
    focus = ", ".join(KINDS[k] for k in KINDS if k in kinds)
    return (prompts.render("humanize", lang, style, prompts_dir) +
            f"\n\nThis run works on: {focus}. Leave everything else as it is.\n\n" + ANSWER_FORMAT)


def _novel_notes(sc: dict, kinds: set[str], bank: list[str], synonyms: SynonymList | None) -> str:
    """What every request is told about the whole novel (kept the same for every request, so answers cache)."""
    parts = []
    if "dashes" in kinds and sc["dashes"]:
        parts.append(f"This novel has {sc['dashes_per_1000']} em dashes per 1,000 words (natural prose: under 2).")
    over = [e for e in sc["expressions"] if e["close"] >= 3 or e["per_10k_words"] >= 5][:12]
    if "repeats" in kinds and over:
        parts.append("Overused in this novel - vary them: " +
                     ", ".join(f"“{e['name']}” {e['count']}×" for e in over) + ".")
    if "repeats" in kinds and sc["phrases"]:
        parts.append("Frequent phrases in this novel: " + ", ".join(f"“{p}” {c}×" for p, c in sc["phrases"][:10]) +
                     ".")
    avoid = [r.word for r in (synonyms.rows if synonyms else ()) if r.mode == "avoid"]
    if avoid:
        parts.append("Never use these words (the translator's avoid list): " + ", ".join(avoid) + ".")
    if bank:
        used = sc.get("word_bank_in_text", {})
        free = [w for w in bank if used.get(w, 0) < 5]
        if free:
            parts.append("Word list for variety (use one only where it fits exactly; at most two per passage; never "
                         "change the meaning for a word): " + ", ".join(free) + ".")
    return "\n".join(parts)


@dataclass
class Passage:
    segments: list[list[Para]]  # runs of paragraphs shown together (one chapter), in order
    edit: set[int]              # id() of the paragraphs the AI may change


def passages(paras: list[Para], editable, max_lines: int = 12, max_chars: int = 3500,
             context: int = 1) -> list[Passage]:
    """Requests: up to max_lines editable paragraphs of one chapter each, every one shown with `context`
    paragraphs around it (scattered lines are batched together, so the instructions are sent fewer times)."""
    by_ch: dict[int, list[Para]] = defaultdict(list)
    for p in paras:
        by_ch[p.chapter].append(p)
    out = []
    for ps in by_ch.values():
        groups, cur, chars = [], [], 0
        for i, p in enumerate(ps):
            if not editable(p):
                continue
            if cur and (len(cur) >= max_lines or chars + len(p.text) > max_chars):
                groups.append(cur)
                cur, chars = [], 0
            cur.append(i)
            chars += len(p.text)
        if cur:
            groups.append(cur)
        for g in groups:
            shown = sorted({j for i in g for j in range(max(0, i - context), min(len(ps), i + context + 1))})
            runs = []
            for j in shown:
                if runs and j == runs[-1][-1] + 1:
                    runs[-1].append(j)
                else:
                    runs.append([j])
            out.append(Passage([[ps[j] for j in run] for run in runs], {id(ps[i]) for i in g}))
    return out


def rewrite(book, cfg, sc: dict, kinds: set[str], protect: set[str], bank: list[str], lang: str,
            flagged_only: bool = True, chapters: set[int] | None = None, synonyms: SynonymList | None = None,
            log=None) -> list[Change]:
    """Ask the AI to rewrite; returns every proposed change (used or not)."""
    from .checks.ai_refine import _Client, _parse_obj, _rows, require_key
    from .tokens import count_tokens
    log = log or (lambda m: print(m, file=sys.stderr))
    cfg.resolve()
    paras = [p for p in sc["all"] if chapters is None or p.chapter in chapters]
    editable = (lambda p: bool(p.kinds & kinds)) if flagged_only else (lambda p: True)
    budget = cfg.input_tokens
    groups = passages(paras, editable, max_lines=10**6 if budget else cfg.batch_lines,
                      max_chars=budget * 3 if budget else cfg.max_chars, context=1 if flagged_only else 2)
    system = _system(lang, kinds, cfg.style_guide, cfg.prompts_dir)
    notes = _novel_notes(sc, kinds, bank, synonyms)

    def build(g: Passage) -> tuple[str, dict[str, Para]]:
        ids, parts_rows = {}, []
        for run in g.segments:
            rows = []
            for p in run:
                if id(p) in g.edit:
                    rid = f"L{p.number}"
                    ids[rid] = p
                    found = p.hints(kinds)
                    rows.append(f"[{rid}] {p.text}" + (f"\n    found: {'; '.join(found)}" if found else ""))
                else:
                    rows.append(f"(context, do not edit) {p.text}")
            parts_rows.append("\n".join(rows))
        parts = [notes] if notes else []
        text = " ".join(p.text for run in g.segments for p in run)
        mine = [r for r in (synonyms.for_text(text) if synonyms else ()) if r.mode != "avoid" and r.alternatives]
        if mine:
            parts.append("The translator's alternatives for words in these lines: " +
                         "; ".join(f"{r.word} → {' / '.join(r.alternatives)}" for r in mine) + ".")
        chapter = book.chapters[g.segments[0][0].chapter].name
        parts.append(f"Lines ({chapter}; “…” = lines left out) - edit only lines with an id:\n" +
                     "\n…\n".join(parts_rows))
        return "\n\n".join(parts), ids

    requests = [build(g) for g in groups]
    est = sum(count_tokens(system) + count_tokens(r) + 20 for r, _ in requests)
    log(f"Humanizer: {sum(len(ids) for _, ids in requests):,} line(s) in {len(requests)} request(s) "
        f"({'flagged lines' if flagged_only else 'every line'}; {', '.join(KINDS[k] for k in KINDS if k in kinds)}), "
        f"~{est:,} input tokens, model {cfg.model}.")
    if cfg.dry_run or not requests:
        return []
    require_key(cfg)
    client = _Client(cfg)

    def work(n: int) -> list[Change]:
        user, ids = requests[n]
        nums = [p.number for p in ids.values()]
        progress.set_label(f"{book.chapters[groups[n].segments[0][0].chapter].name} ¶{min(nums)}–{max(nums)}")
        content, _finish = client.chat(system, user, "humanize")
        out = []
        for r in _rows(_parse_obj(content), ("lines", "changes")):
            rid = str(r.get("id", "")).strip("[] ")
            p = ids.get(rid if rid.startswith("L") else "L" + rid)
            new = re.sub(r"\s+", " ", str(r.get("text", "")).strip())
            if p is None or not new or new == p.text:
                continue
            why = guard(p.text, new, protect, sc.get("name_words", set()))
            out.append(Change(p.chapter, p.block, _where(book, p), p.text, new, str(r.get("changes", ""))[:200],
                              not why, why))
        return out

    changes: list[Change] = []
    errors, done = [], 0
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        futures = [pool.submit(work, n) for n in range(len(requests))]
        progress.report("Humanizing", 0, len(requests))
        for fut in as_completed(futures):
            if progress.stop_requested():
                for other in futures:
                    other.cancel()
            try:
                changes += fut.result()
            except (RuntimeError, CancelledError) as e:
                errors.append(str(e) or "stopped")
            done += 1
            progress.report("Humanizing", done, len(requests))
    if progress.stop_requested():
        log(f"Humanizer: stopped by you after {done - len(errors)} of {len(requests)} requests; the book has the "
            f"lines rewritten so far.")
    elif errors:
        log(f"Humanizer: {len(errors)} request(s) failed, first error: {errors[0]}")
    changes.sort(key=lambda c: (c.chapter, c.block))
    return changes


def apply(book, changes: list[Change]) -> int:
    """Put the used changes into the book (inline formatting kept where possible)."""
    from .checks.ai_refine import word_diff
    from .epub_out import Block
    from .fixer import fixed_html
    n = 0
    for c in changes:
        if not c.used:
            continue
        ch = book.chapters[c.chapter]
        b = ch.blocks[c.block]
        if b.text != c.before:
            c.used, c.why_not = False, "the paragraph changed in the meantime"
            continue
        spans, old, new = [], [], []
        for op, text in word_diff(c.before, c.after) + [["=", ""]]:
            if op == "=":
                if old or new:
                    spans.append({"original": "".join(old).strip(), "replacement": "".join(new).strip()})
                old, new = [], []
            elif op == "-":
                old.append(text)
            else:
                new.append(text)
        new_html, _kept = fixed_html(b.html, c.before, c.after, spans)
        ch.blocks[c.block] = Block(b.kind, new_html, c.after, b.tag)
        n += 1
    return n


# ---------------------------------------------------------------------------------------------
# Output

def write_scan(sc: dict, out_dir: Path, name: str, changes: list[Change] | None = None,
               after: dict | None = None, model: str = "") -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"html": out_dir / "humanize.html", "csv": out_dir / "humanize_scan.csv",
             "json": out_dir / "humanize_scan.json"}
    with paths["csv"].open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["chapter", "paragraph", "kinds", "found", "text"])
        for p in sc["flagged"]:
            w.writerow([sc["names"][p.chapter], p.number, ", ".join(sorted(p.kinds)), "; ".join(p.hints()), p.text])
    summary = {k: v for k, v in sc.items() if k not in ("flagged", "all", "name_words")}
    summary["flagged_paragraphs"] = len(sc["flagged"])
    if after:
        summary["after"] = {k: v for k, v in after.items() if k not in ("flagged", "all", "name_words")}
    paths["json"].write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    paths["html"].write_text(_html(sc, name, changes, after, model), encoding="utf-8")
    return paths


def write_changes(changes: list[Change], path: Path, title: str, model: str, before: dict, after: dict | None) -> Path:
    used = [c for c in changes if c.used]
    unused = [c for c in changes if not c.used]
    out = [f"NovelQA Humanizer - changes made to {title}", f"Written {datetime.now():%Y-%m-%d %H:%M}"
           + (f", model {model}" if model else ""),
           f"Lines changed: {len(used)} ({sum(c.source == 'list' for c in used)} from your synonym list, "
           f"{sum(c.source == 'ai' for c in used)} by the AI); AI proposals not used: {len(unused)} (they would "
           f"have changed a name, a number, a glossary term or dialogue, or added em dashes)."]
    if after:
        out.append(f"Em dashes per 1,000 words: {before['dashes_per_1000']} → {after['dashes_per_1000']}; "
                   f"past perfect per 1,000 words: {before['past_perfect_per_1000']} → "
                   f"{after['past_perfect_per_1000']}; flagged paragraphs: {len(before['flagged'])} → "
                   f"{len(after['flagged'])}")
    out.append("")
    for c in used:
        out += [f"[{c.where}]" + (f"  {c.note}" if c.note else ""), f"  before: {c.before}", f"  after:  {c.after}", ""]
    if unused:
        out += ["=" * 70, "NOT USED", ""]
        for c in unused:
            out += [f"[{c.where}]  not used: {c.why_not}", f"  before:   {c.before}", f"  proposed: {c.after}", ""]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _html(sc: dict, name: str, changes, after, model: str) -> str:
    e = lambda s: html.escape(str(s))

    def num(label, value, note=""):
        return f'<div class="num"><b>{value}</b><span>{e(label)}</span>{f"<i>{e(note)}</i>" if note else ""}</div>'

    head = (num("em dashes per 1,000 words", sc["dashes_per_1000"], "natural prose: under 2") +
            num("paragraphs with em dashes", f"{sc['dash_paras']:,}") +
            num("expressions repeated close together", f"{sum(x['close'] for x in sc['expressions']):,}") +
            num("paragraphs where a word piles up", f"{sc['piled_words']:,}") +
            num("past perfect per 1,000 words", sc["past_perfect_per_1000"]) +
            num("possible tense slips", f"{sc['tense_slips']:,}") +
            num("paragraphs flagged", f"{len(sc['flagged']):,}", f"of {sc['paragraphs']:,}"))
    if after:
        head += (num("em dashes per 1,000 words after", after["dashes_per_1000"]) +
                 num("paragraphs flagged after", f"{len(after['flagged']):,}"))
    expr = "".join(f"<tr><td>{e(x['name'])}</td><td>{x['count']:,}</td><td>{x['per_10k_words']}</td>"
                   f"<td>{x['close']:,}</td><td class=ex>{'<br>'.join(e(s) for s in x['examples'][:2])}</td></tr>"
                   for x in sc["expressions"][:30])
    chips = lambda items: ", ".join(f"<span class=chip>{e(p)} <b>{c}</b></span>" for p, c in items) or "none"
    syn = f"<section><h2>Words from your synonym list</h2>{chips(sc['synonyms'][:40])}</section>" \
        if sc.get("synonyms") else ""
    chapters = "".join(f"<tr><td>{e(c['chapter'])}</td><td>{c['words']:,}</td><td>{c['dashes']}</td>"
                       f"<td>{1000 * c['dashes'] / max(1, c['words']):.1f}</td><td>{c['past_perfect']}</td>"
                       f"<td>{c['flagged']}</td></tr>" for c in sc["per_chapter"])
    flagged = "".join(f"<div class=p><div class=where>{e(sc['names'][p.chapter])} ¶{p.number}</div>"
                      f"<div>{e(p.text)}</div><div class=hint>{e('; '.join(p.hints()))}</div></div>"
                      for p in sc["flagged"][:400])
    more = f"<p class=sub>… and {len(sc['flagged']) - 400:,} more in humanize_scan.csv</p>" \
        if len(sc["flagged"]) > 400 else ""
    ch_html = ""
    if changes:
        from .checks.ai_refine import word_diff
        rows = []
        for c in [c for c in changes if c.used][:600]:
            d = "".join(f"<del>{e(t)}</del>" if op == "-" else f"<ins>{e(t)}</ins>" if op == "+" else e(t)
                        for op, t in word_diff(c.before, c.after))
            rows.append(f"<div class=p><div class=where>{e(c.where)} <span class=sub>{e(c.note)}</span></div>"
                        f"<div>{d}</div></div>")
        unused = sum(not c.used for c in changes)
        ch_html = (f"<section><h2>Changes ({sum(c.used for c in changes):,} lines changed, {unused:,} AI "
                   f"proposals not used - see the changes file)</h2>{''.join(rows)}</section>")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Humanizer - {e(name)}</title>
<style>:root{{--bg:#2b2b2b;--card:#333;--ink:#d6d6d6;--muted:#9a9a9a;--line:#454545;--accent:#8fa6d4;--del:#7a3b3b;
--ins:#2f5f3f}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,"Segoe UI",sans-serif}}
main{{max-width:1000px;margin:0 auto;padding:24px 16px}}h1{{font-size:20px;margin:0}}h2{{font-size:16px}}
.sub{{color:var(--muted);font-size:13px}}section{{background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:14px 16px;margin:14px 0;overflow-x:auto}}
.nums{{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}}
.num{{background:#3a3a3a;border-radius:8px;padding:10px}}.num b{{display:block;font-size:24px}}
.num span{{font-size:13px}}.num i{{display:block;color:var(--muted);font-size:12px;font-style:normal}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid var(--line);padding:5px 8px;
text-align:left;vertical-align:top}}.ex{{color:var(--muted);font-size:12px}}
.chip{{display:inline-block;background:#3a3a3a;border-radius:6px;padding:1px 7px;margin:2px;font-size:13px}}
.p{{border-top:1px solid var(--line);padding:8px 0;overflow-wrap:anywhere}}.where{{color:var(--accent);font-size:13px}}
.hint{{color:#d9b46a;font-size:13px}}del{{background:var(--del);text-decoration:line-through}}
ins{{background:var(--ins);text-decoration:none}}</style></head><body><main>
<h1>Humanizer - {e(name)}</h1>
<p class=sub>{datetime.now():%Y-%m-%d %H:%M} · {sc['words']:,} words in {sc['chapters']:,} chapters{(' · model ' + e(model)) if model else ''}</p>
<section><div class=nums>{head}</div></section>
<section><h2>Gestures and reactions</h2><p class=sub>“close” = came back within {CLOSE} paragraphs (or twice in
one paragraph) - what readers notice.</p><table><tr><th>expression</th><th>times</th><th>per 10k words</th>
<th>close</th><th>examples</th></tr>{expr}</table></section>
<section><h2>Frequent phrases</h2>{chips(sc['phrases'][:30])}</section>
{syn}
<section><h2>Stock AI phrases</h2>{chips(sc['ai_phrases'])}<p class=sub>Paragraphs with several sentences opening with
an -ing phrase: {sc['ing_openers']:,}; paragraphs in a row with the same first word: {sc['same_openers']:,}.</p></section>
{ch_html}
<section><h2>Flagged paragraphs</h2>{flagged}{more}</section>
<section><h2>Chapters</h2><table><tr><th>chapter</th><th>words</th><th>em dashes</th><th>per 1,000</th>
<th>past perfect</th><th>flagged</th></tr>{chapters}</table></section>
</main></body></html>"""
