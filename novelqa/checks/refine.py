"""Rule-based polish of the English: leftovers, AI artefacts, punctuation, mixed conventions, chapter titles.

Chapter titles are compared with the SOURCE title, never only with each other: in a novel with titled arcs every
titled chapter differs from "Chapter N" by design, so the real defects are one source title translated several ways
(title-variant) and a number glued to the last word of a title (title-spacing)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..model import Issue, Project
from ..text import snippet
from .common import Occurrences, pair_label

CHECK = "refine"

PER_LINE = [
    # (code, severity, regex, message, suggestion)
    ("cjk-punctuation", "medium", re.compile(r"[「」『』〈〉《》【】・～！？，。：；（）　]"),
     "Korean/Chinese (full-width) punctuation in the English text.", "Use English punctuation."),
    ("double-ellipsis", "low", re.compile(r"……|\.…|…\.(?!\.)|\.{4,}"),
     "Korean-style or doubled ellipsis.", "Use a single ellipsis."),
    ("tilde", "low", re.compile(r"[A-Za-z!?]~|~[A-Za-z]"),
     "Tilde used as in Korean/Japanese text (“Hello~”).", "Remove it or rephrase."),
    ("double-hyphen", "low", re.compile(r"(?<!-)--(?!-)"),
     "Double hyphen instead of a dash.", "Use an em dash (—)."),
    ("space-before-punct", "low", re.compile(r"[A-Za-z]\s+[,;:!?](?![!?.])|[A-Za-z]\s+\.(?!\.)"),
     "Space before punctuation.", "Remove the space."),
    ("missing-space", "low", re.compile(r"[a-z]{2}[,;:!?][A-Za-z]|[a-z]{3}\.[A-Z][a-z]"),
     "Missing space after punctuation.", "Add a space."),
]
# A lowercase word after a full stop. Not after ? or ! ("An actor? the merchant wondered" is a tag, not a new
# sentence) and not after an abbreviation.
LOWERCASE_START_RE = re.compile(r"(?<![.\w])[a-z]{3,}\.\s+[a-z]{2,}")
ABBREVIATIONS = {"etc", "vol", "vols", "approx", "lit", "mrs", "prof", "fig", "est", "ave", "inc", "ltd", "gen", "col",
                 "capt", "sgt", "cmdr", "rev", "hon", "gov", "pres"}
# The same function word twice in a row is a typo ("the the"). Content words repeat on purpose (Clap clap clap,
# Yeah yeah), a pronoun is a stutter ("I I don't know"), and a doubled word inside a longer run is rhythm.
REPEAT_RE = re.compile(r"(?<![\w'’-])([A-Za-z]+)\s+\1(?![\w'’-])", re.I)
FUNCTION_WORDS = {"the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "and", "but", "or", "his", "her",
                  "their", "its", "was", "were", "be", "by", "from", "as", "into", "my", "your", "our", "this", "is",
                  "are", "not", "if", "when"}
NUMBER_ONLY_TITLES = {"프롤로그", "에필로그", "외전", "후기", "서장", "종장", "prologue", "epilogue"}
TITLE_NUMBER_TAIL = re.compile(r"[\s(（]*\d+[)）]?\s*$")
EN_NUMBER_HEAD = re.compile(r"(?i)^\s*#*\s*(?:chapter|episode|ch\.?|ep\.?)\s*\d+\s*[.:\-–—|)]*")
KO_NUMBER_HEAD = re.compile(r"^\s*[제第]?\s*\d+\s*[화장회話章回话集]?")


def lowercase_start(text: str) -> str | None:
    for m in LOWERCASE_START_RE.finditer(text):
        if m.group(0).split(".")[0] not in ABBREVIATIONS:
            return m.group(0)
    return None


def repeated_function_word(text: str) -> str | None:
    for m in REPEAT_RE.finditer(text):
        w = m.group(1).lower()
        if w not in FUNCTION_WORDS:
            continue
        before = text[max(0, m.start() - len(w) - 2):m.start()].lower().strip()
        after = text[m.end():m.end() + len(w) + 2].lower().strip()
        if before.endswith(w) or after.startswith(w):
            continue                                  # a run of three or more
        if w == "is" and re.search(r"\b(?:what|it)\s*$", text[:m.start()].lower()):
            continue                                  # "what is is ..." reads as emphasis
        return m.group(0)
    return None


def _source_stem(title: str) -> str:
    """The source title without its chapter number, digits, brackets and punctuation (a bare "12화" has none)."""
    t = re.sub(r"\d+", "", KO_NUMBER_HEAD.sub("", title))
    return re.sub(r"[\s().\-–—:·,完\[\]]+", "", t)


def _english_stem(title: str) -> str:
    t = re.sub(r"\d+", "", EN_NUMBER_HEAD.sub("", title))                  # "Chapter N" is title-style's job
    t = re.sub(r"\(\s*\)", "", t)
    return re.sub(r"\s+", " ", re.sub(r"[().:\-–—,]", " ", t)).strip().casefold()


def _bare(title: str, head: re.Pattern) -> str:
    """The title as shown in the message: no chapter number in front, no part number behind."""
    return TITLE_NUMBER_TAIL.sub("", head.sub("", title)).strip()


def _title_issues(project: Project) -> list[Issue]:
    """title-variant: one source title translated more than one way. title-spacing: a number glued to the title."""
    groups: dict[str, list] = defaultdict(list)       # source title stem -> [(chapter, ¶ index, source title, English)]
    glued = Occurrences()
    for ch in project.chapters:
        head = next(((j, s.text) for j, s in enumerate(ch.target[:3]) if s.kind == "h"), None)
        if head is None:
            continue
        j, title = head
        tail = re.search(r"[a-z]{2}(\d+\)?)\s*$", title)
        if tail:
            glued.add(ch.name, f"target ¶{j + 1}", "", title, [tail.group(1)])
        src = next((s.text for s in ch.source[:3] if s.kind == "h"), None)
        stem = _source_stem(src) if src else ""
        if len(stem) >= 2 and stem.casefold() not in NUMBER_ONLY_TITLES:
            groups[stem].append((ch.name, j, src, title))
    out = []
    for stem in sorted(groups):
        rows = groups[stem]
        forms: dict[str, list] = defaultdict(list)
        for row in rows:
            forms[_english_stem(row[3])].append(row)
        if len(rows) < 2 or len(forms) < 2:
            continue
        ranked = sorted(forms.values(), key=lambda r: (-len(r), rows.index(r[0])))
        shown = ", ".join(f"“{_bare(r[0][3], EN_NUMBER_HEAD)}” ({len(r)})" for r in ranked[:4])
        first = rows[0]
        out.append(Issue(CHECK, "title-variant", "low",
                         f"The source title “{_bare(first[2], KO_NUMBER_HEAD)}” is translated "
                         f"{len(ranked)} ways: {shown}.",
                         chapter=first[0], loc=f"{len(rows)} chapters, from {first[0]}",
                         first_loc=f"target ¶{first[1] + 1}", source=first[2], target=first[3], count=len(rows),
                         examples=[{"chapter": c, "loc": f"target ¶{j + 1}", "source": sh, "target": en,
                                    "highlight": []} for c, j, sh, en in rows[1:]],
                         key=f"title-variant:{stem}",
                         suggestion="Use one translation of the title for the whole arc."))
    if glued.count:
        out.append(glued.to_issue(CHECK, "title-spacing", "low",
                                  "A chapter title has its number glued to the last word (“Heart6”).",
                                  suggestion="Put a space (or brackets) before the number: “Heart (6)”."))
    return out
SPELLING_PAIRS = [("color", "colour"), ("honor", "honour"), ("favor", "favour"), ("armor", "armour"),
                  ("behavior", "behaviour"), ("gray", "grey"), ("center", "centre"), ("defense", "defence"),
                  ("realize", "realise"), ("recognize", "recognise"), ("apologize", "apologise"),
                  ("organize", "organise"), ("traveled", "travelled"), ("toward", "towards"),
                  ("practice", "practise"), ("analyze", "analyse"), ("meter", "metre"), ("vigor", "vigour"),
                  ("rumor", "rumour"), ("neighbor", "neighbour"), ("valor", "valour"), ("splendor", "splendour")]


def run(project: Project) -> list[Issue]:
    issues: list[Issue] = []
    per_rule = defaultdict(Occurrences)
    convention = Counter()
    convention_occ = defaultdict(Occurrences)
    spelling = defaultdict(Occurrences)
    emo = getattr(project, "emoticons", None)

    for ch in project.chapters:
        tgt_pair = {}
        for k, (si, ti) in enumerate(ch.pairs):
            for j in ti:
                tgt_pair[j] = k
        for j, seg in enumerate(ch.target):
            t = seg.text
            plain = emo.strip(t) if emo is not None else t      # whitelisted emoticons are not leftovers
            k = tgt_pair.get(j)
            loc = pair_label(ch, k) if k is not None else f"target ¶{j + 1}"
            src = " ".join(ch.source[i].text for i in ch.pairs[k][0]) if k is not None and ch.source else ""
            for code, sev, rx, msg, sug in PER_LINE:
                m = rx.search(plain)
                if m:
                    per_rule[(code, sev, msg, sug)].add(ch.name, loc, snippet(src), snippet(t, m.group(0)),
                                                        [m.group(0)])
            m = lowercase_start(plain)
            if m:
                per_rule[("lowercase-start", "low", "Sentence seems to start with a lowercase letter.",
                          "Capitalise or fix the punctuation.")].add(ch.name, loc, snippet(src), snippet(t, m), [m])
            m = repeated_function_word(t)
            if m:
                per_rule[("repeated-word", "medium", "Word repeated twice in a row.",
                          "Delete the duplicate (unless it is deliberate stuttering).")
                         ].add(ch.name, loc, snippet(src), snippet(t, m), [m])
            if t.count("“") != t.count("”") and seg.kind != "hr":
                nxt = ch.target[j + 1].text if j + 1 < len(ch.target) else ""
                if not (t.count("“") > t.count("”") and nxt.startswith("“")) or t.count("”") > t.count("“"):
                    per_rule[("unbalanced-quotes", "low", "Opening and closing quotation marks do not match.",
                              "Check the quotation marks.")].add(ch.name, loc, snippet(src), snippet(t), [])
            # conventions that should be uniform across the novel
            for name, rx in (("straight double quotes \"", r"\""), ("curly double quotes “”", r"[“”]"),
                             ("straight apostrophe '", r"[A-Za-z]'[A-Za-z]"),
                             ("curly apostrophe ’", r"[A-Za-z]’[A-Za-z]"),
                             ("three dots ...", r"(?<!\.)\.\.\.(?!\.)"), ("ellipsis character …", r"…")):
                n = len(re.findall(rx, t))
                if n:
                    convention[name] += n
                    convention_occ[name].add(ch.name, loc, "", snippet(t), [])
            for us, uk in SPELLING_PAIRS:
                for word in (us, uk):
                    for m in re.finditer(rf"\b{word}(?:s|ed|ing|es|ation|ations)?\b", t, re.I):
                        spelling[word].add(ch.name, loc, "", snippet(t, m.group(0)), [m.group(0)])

    for (code, sev, msg, sug), occ in per_rule.items():
        issues.append(occ.to_issue(CHECK, code, sev, msg, suggestion=sug))

    for a, b in (("straight double quotes \"", "curly double quotes “”"),
                 ("straight apostrophe '", "curly apostrophe ’"), ("three dots ...", "ellipsis character …")):
        if convention[a] and convention[b]:
            minor, major = (a, b) if convention[a] < convention[b] else (b, a)
            occ = convention_occ[minor]
            issues.append(occ.to_issue(CHECK, "mixed-convention", "low",
                                       f"Mixed punctuation: {major} ({convention[major]}×) but also {minor} "
                                       f"({convention[minor]}×).", suggestion=f"Use {major} everywhere."))
    for us, uk in SPELLING_PAIRS:
        if spelling[us].count and spelling[uk].count:
            minor, major = (us, uk) if spelling[us].count < spelling[uk].count else (uk, us)
            if us == "toward":
                continue                         # both are fine in either variety
            issues.append(spelling[minor].to_issue(
                CHECK, "mixed-spelling", "low",
                f"Mixed US/UK spelling: “{major}” ({spelling[major].count}×) and “{minor}” "
                f"({spelling[minor].count}×).", suggestion=f"Use “{major}” consistently."))
    issues.extend(_title_issues(project))
    return issues
