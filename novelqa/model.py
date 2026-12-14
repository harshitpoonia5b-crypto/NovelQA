"""Plain data classes shared by the loaders, checks and report."""
from __future__ import annotations

from dataclasses import dataclass, field

SEVERITIES = ("high", "medium", "low", "info")


@dataclass
class Segment:
    """One paragraph / heading / list item / scene break."""
    idx: int
    text: str
    kind: str = "p"            # p | h | li | hr
    chunk: int | None = None   # Glossarion chunk number this target line was translated in


@dataclass
class Chapter:
    name: str
    source: list[Segment]
    target: list[Segment]
    # Alignment: list of (source indices, target indices). Filled by align.align_chapter().
    pairs: list[tuple[list[int], list[int]]] = field(default_factory=list)
    prealigned: bool = False   # True when the file already pairs source/target segments
    pair_conf: list = field(default_factory=list)   # how sure the pairing of each pair is, 0-1 (align.py)
    meta: dict = field(default_factory=dict)   # where the chapter came from (e.g. its Glossarion progress entry)

    def window(self, pair_no: int, radius: int = 1) -> tuple[str, str]:
        """Source and target text of an aligned pair plus `radius` neighbouring pairs."""
        lo, hi = max(0, pair_no - radius), min(len(self.pairs), pair_no + radius + 1)
        src = " ".join(self.source[i].text for p in self.pairs[lo:hi] for i in p[0])
        tgt = " ".join(self.target[j].text for p in self.pairs[lo:hi] for j in p[1])
        return src, tgt


@dataclass
class GlossaryEntry:
    raw: str
    target: str
    gender: str = ""
    description: str = ""
    section: str = ""          # e.g. "characters", "terms"
    line: int = 0
    mode: str = ""             # hard | soft | "" (decided automatically, see checks/common.py)

    @property
    def is_character(self) -> bool:
        return self.section.startswith("char") or bool(self.gender)


@dataclass
class Issue:
    check: str                 # romanization | glossary | consistency | compression | refine
    code: str                  # short machine id, e.g. "omitted-line"
    severity: str              # high | medium | low | info
    message: str
    chapter: str = ""
    loc: str = ""              # human readable location, e.g. "¶12" or "glossary line 40"
    source: str = ""
    target: str = ""
    highlight: list[str] = field(default_factory=list)   # substrings to highlight in target
    suggestion: str = ""
    count: int = 1             # occurrences this (aggregated) issue stands for
    examples: list[dict] = field(default_factory=list)   # more {chapter, loc, source, target}
    details: list[dict] = field(default_factory=list)    # AI: each change {type, original, replacement, reason}
    diff: list = field(default_factory=list)             # AI: word diff [[op, text], ...] old -> suggestion
    key: str = ""              # stable identity (e.g. the romanized word) used to remember dismissals
    also: list[dict] = field(default_factory=list)       # the same problem found by other checks (merge.py)
    first_loc: str = ""        # aggregated findings: the place of the first occurrence (loc holds the summary)
    bucket: str = ""           # certain | candidate | diagnostic; "" = the code's default (novelqa/buckets.py)
    anchor: dict = field(default_factory=dict)   # candidates: where to look, for the AI filter (buckets.py)
    verdict: str = ""          # candidates after the AI filter: kept | rejected; "" = not checked

    def as_dict(self) -> dict:
        return {
            "check": self.check, "code": self.code, "severity": self.severity,
            "message": self.message, "chapter": self.chapter, "loc": self.loc,
            "source": self.source, "target": self.target,
            "highlight": self.highlight, "suggestion": self.suggestion,
            "count": self.count, "examples": self.examples, "details": self.details, "diff": self.diff,
            "key": self.key, "also": self.also, "first_loc": self.first_loc, "bucket": self.bucket,
            "anchor": self.anchor, "verdict": self.verdict,
        }


@dataclass
class Project:
    name: str
    lang: str                  # ko | zh | ja
    chapters: list[Chapter]
    glossary: list[GlossaryEntry]
    ignore: set[str] = field(default_factory=set)   # lowercase words/terms to never flag
    knowledge: object = None                         # knowledge.Knowledge (accepted/translate/dismissed)
    stats: dict = field(default_factory=dict)
    romanizations: object = None                     # romanlist.RomanList: your list of known romanizations
    emoticons: object = None                         # emoticons.Emoticons: never reported as untranslated text
    word_list: object = None                         # align.WordList learned while pairing lines (checks reuse it)
