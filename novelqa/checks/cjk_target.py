"""Korean / Chinese / Japanese characters left in the English: what kind of leftover is it?

Only the English target is read; no source line and no AI are needed. Every run of CJK characters is one of

* a source-script ANNOTATION (code cjk-annotation, low): the characters stand in brackets right after an English word or
  name that already says it - Iron Blood Demon Emperor (鐵血魔帝), Sima Jong-cheon (司馬終天), Thunderbolt True Scripture
  (雷錠?經). Nothing is untranslated; the fix is to remove the bracket and what is in it. The bracket may hold more
  than the characters: a stray "?" where a character did not survive, a comma, a short English gloss (鐵血魔帝, Iron
  Blood Demon Emperor) - then only the characters go.
* EMBEDDED untranslated characters (embedded-cjk): inside an English sentence - "the martial口诀 dictated". High when
  nothing says what they mean; medium when an English gloss in brackets follows ("口诀 (mnemonic verses)"), because then
  deleting the characters is enough. A character glued to an English word needs a space when it is replaced.
* a RAW untranslated passage (untranslated, high): the clause or the whole line is still in the source language -
  神威浩蕩 天地滅. It needs a real translation.

The old rule called every line with CJK characters "untranslated" (216 of the 260 in a 326-chapter novel were annotations).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..model import Issue, Project
from ..text import snippet
from .common import Occurrences, pair_label

CHECK = "refine"

CJK = "가-힣㄰-㆏一-鿿㐀-䶿぀-ヿ"
SPAN_RE = re.compile(rf"[{CJK}]+(?:[ 　·・]+[{CJK}]+)*")
PAIRS = {"(": ")", "（": "）", "[": "]", "［": "］", "【": "】", "「": "」", "『": "』", "《": "》", "〈": "〉", "<": ">"}
GAP = " 　"
# what may stand right before an opening bracket for the characters in it to annotate an English word or name
ENGLISH_BEFORE = re.compile(r"[A-Za-z0-9’'\"”)\]]$")
# what a bracket that annotates a name or term may hold besides the characters: punctuation, digits, a short gloss
ANNOTATION_REST = re.compile(r"[\s,;，、·・/\\\-–—~?？!！:：'’\"“”.0-9]*")
MAX_RUN, MAX_RUNS, MAX_GLOSS_WORDS = 20, 4, 5
GLOSS_AFTER = re.compile(r"\s*[(（]\s*[A-Za-z][A-Za-z’'\- ,]{2,50}[)）]")
SENTENCE_END = ".!?…\n"


@dataclass
class Span:
    start: int
    end: int
    text: str
    kind: str                  # annotation | embedded | untranslated
    glossed: bool = False      # embedded: an English gloss in brackets follows
    glued: bool = False        # embedded: the characters touch an English letter (several口诀)
    bracket: tuple = ()        # annotation: (start, end) of the whole "(…)" including the bracket characters


def _bracket_pairs(text: str) -> list[tuple[int, int]]:
    """(open index, close index + 1) of every bracket pair, matched by nesting, innermost first."""
    stack, out = [], []
    for i, c in enumerate(text):
        if c in PAIRS:
            stack.append((c, i))
        elif stack and c == PAIRS[stack[-1][0]]:
            out.append((stack.pop()[1], i + 1))
    return out


def _annotates(text: str, a: int, b: int) -> bool:
    """The bracket text[a:b] holds a source-script annotation: it follows an English word, and what is in it is the
    characters of a name or term - with punctuation, digits or a short English gloss at most - not a sentence."""
    before = text[:a].rstrip(GAP)
    if not ENGLISH_BEFORE.search(before):
        return False
    inner = text[a + 1:b - 1]
    runs = list(SPAN_RE.finditer(inner))
    if not runs or len(runs) > MAX_RUNS or any(len(re.sub(r"[ 　·・]", "", m.group(0))) > MAX_RUN for m in runs):
        return False
    rest = SPAN_RE.sub(" ", inner)
    if re.search(r"[(（\[［【「『《〈<]", rest) or len(re.findall(r"[A-Za-z]{2,}", rest)) > MAX_GLOSS_WORDS:
        return False                                            # an English clause with a word in it, or nesting
    letters_free = re.sub(r"[A-Za-z’'\- ]+", " ", rest)         # what is left once the gloss words are gone
    if not ANNOTATION_REST.fullmatch(letters_free):
        return False
    if len(runs) >= 2 and all(re.fullmatch(r"[가-힣 ]+", m.group(0)) for m in runs) and re.search(r"[,，]", rest):
        return False                                            # (그래, 좋아): two Korean words, something said
    if re.search(r"[.!…。！]\s*$", inner.strip()) and re.search(r"[가-힣]", inner):
        return False                                            # a Korean sentence that ends
    return True


def classify(text: str) -> list[Span]:
    """One Span per annotation bracket and per run of CJK characters outside one."""
    spans: list[Span] = []
    raw = list(SPAN_RE.finditer(text))
    if not raw:
        return spans
    annotations: list[tuple[int, int]] = []
    for a, b in _bracket_pairs(text):                            # innermost first: an inner annotation wins
        if any(x <= a and b <= y for x, y in annotations):
            continue
        if any(a <= x and y <= b for x, y in annotations):
            continue                                            # it holds an annotation already
        if _annotates(text, a, b):
            annotations.append((a, b))
    inside = lambda m: any(a < m.start() and m.end() < b for a, b in annotations)
    bare = text
    for a, b in sorted(annotations, key=lambda x: -x[0]):
        bare = bare[:a] + " " * (b - a) + bare[b:]                  # the text without its annotations
    letters_cjk = len(re.findall(rf"[{CJK}]", bare))
    letters_latin = len(re.findall(r"[A-Za-z]", bare))
    for a, b in sorted(annotations):
        inner = text[a + 1:b - 1]
        spans.append(Span(a + 1 + (len(inner) - len(inner.lstrip(GAP))), b - 1 - (len(inner) - len(inner.rstrip(GAP))),
                          inner.strip(GAP), "annotation", bracket=(a, b)))
    for m in raw:
        if inside(m):
            continue
        a, b = m.start(), m.end()
        n = len(re.sub(r"[ 　·・]", "", m.group(0)))
        left = max((bare.rfind(c, 0, a) for c in SENTENCE_END), default=-1)
        rights = [p for p in (bare.find(c, b) for c in SENTENCE_END) if p >= 0]
        clause = bare[left + 1:min(rights) + 1 if rights else len(bare)]
        english = len(re.findall(r"[A-Za-z]{2,}", re.sub(rf"[{CJK}]+", " ", clause)))
        if letters_cjk >= 0.6 * max(1, letters_cjk + letters_latin) or (n >= 4 and english <= 2):
            spans.append(Span(a, b, m.group(0), "untranslated"))
            continue
        glossed = bool(GLOSS_AFTER.match(text, b))
        glued = bool(re.search(r"[A-Za-z]$", text[:a])) or bool(re.match(r"[A-Za-z]", text[b:b + 1]))
        spans.append(Span(a, b, m.group(0), "embedded", glossed=glossed, glued=glued))
    return sorted(spans, key=lambda sp: sp.start)


def without_annotation(text: str, span: Span) -> str:
    """The text with one annotation removed: its brackets and the space before it - or, when the bracket also holds
    an English gloss, only the characters (and the punctuation between them)."""
    s, e = span.bracket
    gloss = re.sub(r"^[\s,;，、·・/?？-]+|[\s,;，、·・/?？-]+$", "", SPAN_RE.sub(" ", text[s + 1:e - 1]).replace("?", " "))
    gloss = re.sub(r"\s{2,}", " ", gloss)
    if re.search(r"[A-Za-z]{2,}", gloss):
        return text[:s + 1] + gloss + text[e - 1:]
    before, after = text[:s].rstrip(GAP), text[e:]
    if not after or after[0] in ",.;:!?)]”\"'":
        return (before + after).strip()
    return (before + " " + after.lstrip(GAP)).strip()


def run(project: Project) -> list[Issue]:
    annotations = Occurrences()
    embedded: dict[tuple, Occurrences] = {}          # (characters, a gloss follows): the fix differs, so the card does
    glued: set[tuple] = set()
    issues: list[Issue] = []
    emo = getattr(project, "emoticons", None)
    first_fix = ""
    for ch in project.chapters:
        tgt_pair = {}
        for k, (si, ti) in enumerate(ch.pairs):
            for j in ti:
                tgt_pair[j] = k
        for j, seg in enumerate(ch.target):
            t = seg.text
            plain = emo.strip(t) if emo is not None else t          # whitelisted emoticons are not leftovers
            spans = classify(plain)
            if not spans:
                continue
            k = tgt_pair.get(j)
            loc = pair_label(ch, k) if k is not None else f"target ¶{j + 1}"
            src = " ".join(ch.source[i].text for i in ch.pairs[k][0]) if k is not None and ch.source else ""
            for sp in spans:
                if sp.kind == "annotation":
                    annotations.add(ch.name, loc, snippet(src), snippet(t, sp.text), [sp.text])
                    first_fix = first_fix or f"“{snippet(plain, sp.text, 100)}” → “{snippet(without_annotation(plain, sp), None, 100)}”"
                elif sp.kind == "embedded":
                    key = (sp.text, sp.glossed)
                    occ = embedded.setdefault(key, Occurrences())
                    if sp.glued:
                        glued.add(key)
                    occ.add(ch.name, loc, snippet(src), snippet(t, sp.text), [sp.text])
                else:
                    issues.append(Issue(
                        CHECK, "untranslated", "high",
                        f"Untranslated source text: this passage is still in the source language: {sp.text[:40]}",
                        chapter=ch.name, loc=loc, source=snippet(src), target=t, highlight=[sp.text][:5],
                        suggestion="Translate the passage."))
    if annotations.count:
        issue = annotations.to_issue(
            CHECK, "cjk-annotation", "low",
            "Source-script annotation in brackets after an English name or term (Iron Blood Demon Emperor "
            "(鐵血魔帝)). Nothing is untranslated; the characters only repeat the name.",
            suggestion="Remove only the bracketed annotation" + (f": {first_fix}" if first_fix else "."))
        issue.key = "cjk-annotation"
        issues.append(issue)
    for (text, glossed), occ in embedded.items():
        tail = " A space is needed where they touch an English word." if (text, glossed) in glued else ""
        if glossed:
            issue = occ.to_issue(
                CHECK, "embedded-cjk", "medium",
                f"Untranslated characters inside an English sentence: {text}. An English gloss in brackets follows.",
                suggestion="Delete the characters: the gloss already gives the meaning." + tail)
        else:
            issue = occ.to_issue(
                CHECK, "embedded-cjk", "high",
                f"Untranslated characters inside an English sentence: {text}.",
                suggestion="Translate the characters into English (or delete them if the sentence says it already)." + tail)
        issue.key = f"embedded-cjk:{text}:{'gloss' if glossed else 'bare'}"
        issues.append(issue)
    return issues
