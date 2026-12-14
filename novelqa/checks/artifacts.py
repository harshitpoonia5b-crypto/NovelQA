"""AI artifacts: things machine/LLM translation leaves behind that are not part of the story.

* assistant chatter ("Here is the translation", "I hope this helps"), refusals, "As an AI"
* translator/AI notes, prompt or glossary leakage (KO:/EN:, "Glossary:", line ids like [12])
* pipeline leftovers: chunk markers, placeholders, escaped HTML, markdown
* explanations added in brackets after a romanized word that the source does not have ("hyung (older brother)")
* looping repetition of a sentence or phrase
* lines cut off where translation chunks join
* a chunk translated twice (often at the end of a chapter): the same names, rare words and numbers in the
  same order in two neighbouring blocks, even when the wording differs
* over-used "AI-style" phrases (reported per novel, low severity)

Ordinary prose and dialogue ("I can't help but be kind", "Of course I will go with you") must not look like these,
so the weak markers need company: a refusal is scored on several markers, chatter and a "Translation:" label
need the words around them, and only a romanized word followed by its meaning counts as an added gloss.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict

from .. import hangul
from ..english import zipf
from ..model import Issue, Project
from ..text import KO_WORD_RE, ZH_RUN_RE, is_sentence_start, ko_stems, snippet
from ..copies import chapter_copies
from .common import Occurrences, build_index, pair_label
from .romanization import knowledge_of

CHECK = "artifacts"

PROMPT_LEAK_MSG = "Prompt, glossary or source text leaked into the translation."

# a web address: no spaces around a literal dot ("the boss. Co-workers" is prose), "dot" may be spelled out
DOMAIN = r"\b[a-z0-9]{3,}(?:\.|\s+dot\s+)(?:com|net|org|io|co)\b(?![\w-])"

# (code, severity, regex, message, suggestion). The weak markers (a refusal, "Sure, I will ...", a "Translation:"
# label) are scored in code below, not matched on their own.
PATTERNS = [
    # Only strong meta phrases: ordinary dialogue says "here is my rest", "I cannot", "let me help"
    ("assistant-chatter", "high",
     r"\bhere(?:'s| is| are) (?:the|your|my) (?:(?:full |complete |final |revised |corrected |polished |english )*"
     r"(?:translation|translated (?:text|chapter|version|lines?|passage|content)|continuation)|"
     r"next (?:part|section|chunk|chapter)|rest of the (?:translation|chapter|text))\b|"
     r"\bi apologi[sz]e\b[^.!?\n]{0,60}\b(?:translat\w*|(?:my |the )?(?:previous|earlier|last) "
     r"(?:response|message|reply|answer|version|attempt|output|translation)|(?:the )?(?:confusion|mistake|error)s? "
     r"(?:in|with) (?:my|the) (?:previous|earlier|last|translation|response|output))\b|"
     r"^\s*[(\[]?\s*let me (?:translate|re-?translate|provide (?:the|a) translation|continue (?:the )?translat\w*)\b|"
     r"\bthe translation (?:maintains|preserves|keeps|retains|captures|follows|reflects|stays (?:true|faithful))\b|"
     r"\bi(?:'ll| will) (?:now )?(?:remove|delete|correct|fix|re-?translate|re-?post)\b[^.!?\n]{0,40}"
     r"\b(?:note|notes|translation|commentary|response|chapter)\b|"
     r"\b(?:no commentary|only (?:the )?translation)[!.]",
     "Assistant chatter left in the text.", "Delete it."),
    ("ai-note", "high",
     r"[\[(（【]\s*(?:ai|assistant|model|llm|gpt|claude|gemini|system)(?:'s)?\s*"
     r"(?:note|comment|remark|suggestion)s?\s*[:：\-]",
     "A note from the AI inside the story text.", "Delete the note."),
    ("site-ad", "high",
     r"\b(?:read|find|get)\s+(?:the\s+)?(?:latest|newest|next|more|advance[d]?|early|new|all)\s+(?:chapters?|"
     r"releases?|episodes?)\b[^.!?]{0,40}\b(?:at|on|from)\s+(?:(?:our|my|the)\s+)?(?:site|website|blog|discord|"
     rf"patreon|{DOMAIN})|{DOMAIN}|"
     r"\b(?:support (?:us|me|the translators?) on|join (?:our|my|the) discord|patreon\.com|ko-fi\.com|"
     r"discord\.gg)|\bfor (?:faster|more|early|advance) (?:releases|chapters)\b|\b(?:visit|check out) (?:our|my) "
     r"(?:site|website|page)\b|\btranslated (?:by|at) [^.]{0,40}(?:dot com|\.com)",
     "Website advertisement or watermark in the text.", "Delete it."),
    ("translator-note", "medium",
     r"\b(?:translator'?s?|editor'?s?|tl|t/n|tn)\s*(?:notes?\b|:)|\[(?:note|tl|tn|n/?b|translator)[^\]]*\]|"
     r"\((?:note|tl|tn|lit\.?|literally|original(?:ly)?|orig\.|korean|chinese|japanese|kr|cn|jp|romanized)\s*[:：]",
     "Translator/AI note inside the story text.", "Remove the note (or move it outside the chapter)."),
    ("prompt-leak", "high",
     r"^\s*(?:KO|ZH|JA|EN|SRC|TL|Glossary|Lines to review|Automated checks flagged)\s*[:：]|^\s*\[\d{1,4}\]\s|"
     r"\b(?:system prompt|the glossary (?:says|states|lists)|according to the glossary)\b",
     PROMPT_LEAK_MSG, "Delete it."),
    ("translation-failed", "high",
     r"\[\s*(?:translation failed|ai response unavailable|api (?:error|failure)|failed to translate)[^\]]{0,80}\]",
     "The translation tool's failure placeholder is in the text: this part was never translated.",
     "Translate the chapter again."),
    ("pipeline-marker", "high",
     r"GLOSSARION|\bSPLIT MARKER\b|\bchunk\s*\d+\s*(?:/|of)\s*\d+|\[(?:part|section|chunk)\s*\d+(?:\s*/\s*\d+)?\]|<\|[^|>]{1,40}\|>|"
     r"\{\{[^}]{1,40}\}\}|<unk>|\[(?:image|img|illustration|insert[^\]]*)\]|\[(?:continued|to be continued)\]|"
     r"\((?:continued)\)|\[(?:content (?:removed|omitted|redacted)|redacted|censored|omitted|truncated|\.\.\.)\]|"
     r"\b(?:rest|remainder) of (?:the )?(?:chapter|text) (?:omitted|truncated)\b",
     "Tool marker, placeholder or omission note in the text.", "Remove it and restore anything left out."),
    ("leftover-markup", "medium",
     r"&(?:lt|gt|amp|quot|nbsp);|</?(?:p|br|div|span|em|strong|i|b)\b[^>]*>|^\s*```|^\s*#{1,6}\s|"
     r"\*\*[^*]+\*\*|(?<![\w*])\*[A-Za-z][^*\n]{0,40}\*(?![\w*])|__[^_]+__|^\s*>\s",
     "HTML or markdown left in the text.", "Use real formatting or remove the symbols."),
]
PATTERNS = [(c, sev, re.compile(rx, re.I | re.M), msg, sug) for c, sev, rx, msg, sug in PATTERNS]

# Phrases language models over-use in fiction. Reported only when they pile up across the novel.
AI_ISMS = [
    "couldn't help but", "could not help but", "a testament to", "tapestry of", "sent shivers down",
    "sent a shiver down", "a wave of", "the weight of", "palpable", "a symphony of", "barely above a whisper",
    "a hint of", "little did he know", "little did she know", "for what felt like an eternity",
    "a breath (?:he|she|they) didn't know", "the air (?:was )?thick with", "every fiber of", "a sense of",
    "an unreadable expression", "a mixture of", "a mix of", "delve", "intricate", "unwavering", "in that moment",
    "it was as if", "as if on cue", "a flicker of", "a glint of", "the corners? of (?:his|her|their) (?:lips|mouth)",
    "eyes widened", "let out a (?:breath|sigh)", "(?:his|her|their) heart (?:pounded|raced)",
    "a chill (?:ran|went) down", "steeled (?:himself|herself|themselves)", "unbeknownst",
]
AI_ISM_RE = [(p, re.compile(rf"\b{p}\b", re.I)) for p in AI_ISMS]
# a romanized word with its English meaning in brackets: "hyung (older brother)"
GLOSS_RE = re.compile(r"\b([A-Za-z][A-Za-z'’\-]{1,24})\s\(([a-z][a-z'’ \-]{1,40})\)")

# --- the weak markers: reported only together with other evidence ----------------------------------------------------
_CANT = r"(?:can(?:no|')t|am unable to|'m unable to|am not able to|'m not able to|won't be able to|will not)"
REFUSAL_MARKERS = [re.compile(x, re.I) for x in (
    r"\bas an ai\b",
    r"\b(?:ai|large) language model\b|\bi(?:'m| am) (?:just |only )?an ai\b",
    rf"\bi {_CANT} (?:translate|continue (?:the |this |with (?:the |this )?)?translat\w*|"
    r"provide (?:a |the |this |that |any )?(?:translation|content|assistance)|"
    r"assist with|help with (?:this|that|your) request|comply with|fulfil+ (?:this|that|your))",
    r"\bi(?:'m| am) (?:sorry|afraid),? (?:but )?i " + _CANT + r" (?:help|assist|provide|comply|do that|continue)",
    r"\b(?:this|the|your) (?:content|request|text|passage) (?:violates|goes against|is against)\b",
    r"\b(?:content|usage|safety) (?:policy|policies|guidelines)\b",
    r"\b(?:explicit|graphic|sexual|violent) content\b",                  # alone, a story may say it
    r"\bthe (?:original |source )?text (?:contains|describes|depicts)\b",
)]
BARE_CONTENT_MARKER = REFUSAL_MARKERS[6]
REFUSAL_META = re.compile(r"\btranslat\w*\b|\bthis request\b|\bguidelines\b", re.I)
DIALOGUE_START = re.compile(r"^\s*[\"“‘「]")


def refusal(text: str, src: str = "") -> str | None:
    """The matched text when the paragraph reads like an AI refusal, else None. Ordinary prose says "I can't help
    but be kind" and "I can't help with that", so one weak marker is not enough: a dialogue line needs three
    pieces of evidence (markers plus a word about translating), a narrative paragraph two, or one real marker in
    a short paragraph. A source line that has the marker itself is never reported."""
    hits = [m for rx in REFUSAL_MARKERS if (m := rx.search(text))]
    if not hits or (src and any(rx.search(src) for rx in REFUSAL_MARKERS)):
        return None
    score = len(hits) + (1 if REFUSAL_META.search(text) else 0)
    if DIALOGUE_START.match(text):
        ok = score >= 3                      # a character saying "I can't ..." / "I am an AI"
    else:
        ok = score >= 2 or (len(text) < 300 and score >= 1 and hits[0].re is not BARE_CONTENT_MARKER)
    return hits[0].group(0) if ok else None


CHATTER_OPENER = re.compile(
    r"^\s*(?:sure|certainly|of course|okay|alright)[,!.]?\s+(?:here(?:'s| is)|below|i(?:'ll| will| have))|"
    r"\b(?:i hope (?:this|the|my) (?:translation )?helps|let me know if (?:you(?:'d| would) like|there(?:'s| is) "
    r"anything)|feel free to ask|if you(?:'d| would) like(?: me)? to (?:continue|translate|adjust))\b", re.I)
CHATTER_CONTEXT = re.compile(r"\btranslat\w*|\bchapter\b|\bcontinu\w*|\b(?:the|this) text\b|\blet me know\b", re.I)


def inside_quotes(text: str, pos: int) -> bool:
    """The text at `pos` is somebody speaking: inside “…”, "…" or 「…」. Assistant chatter is never in quotation
    marks (a character who says "I apologize for saying I was disappointed earlier" is not an assistant)."""
    before = text[:pos]
    return before.count("“") > before.count("”") or before.count('"') % 2 == 1 or \
        before.count("「") > before.count("」") or before.count("『") > before.count("』")


def soft_chatter(text: str) -> str | None:
    """"Sure, I will ..." / "I hope this helps": chatter only outside dialogue and next to words about the work."""
    m = CHATTER_OPENER.search(text)
    if m and not DIALOGUE_START.match(text) and CHATTER_CONTEXT.search(text):
        return m.group(0)
    return None


# "Translation:" at the start of a line is a prompt leak only when the lines around it are labelled too (the clear
# labels KO:, EN:, Glossary: are in PATTERNS); alone it may be a story line, so it becomes a candidate.
WEAK_LABEL = re.compile(r"^\s*(?:Source(?: text)?|Original(?: text)?|Translation|Translated text|Output|"
                        r"Context(?: before| after)?)\s*[:：]", re.I | re.M)
ANY_LABEL = re.compile(r"^\s*(?:KO|ZH|JA|EN|SRC|TL|Glossary|Lines to review|Automated checks flagged|Source(?: text)?|"
                       r"Original(?: text)?|Translation|Translated text|Output|Context(?: before| after)?)\s*[:：]",
                       re.I | re.M)
FOREIGN_SHAPE_ZIPF = 1.0


def added_gloss(text: str, kb, approved) -> str | None:
    """"hyung (older brother)": a romanized word followed by its English meaning, as AI translations add it.
    The word must be foreign (a known romanized word, Korean-looking, or unknown to English) and not a glossary
    word; an aside like "(not darts)" or "(unlit)" after an English word is ordinary prose."""
    for m in GLOSS_RE.finditer(text):
        word, inner = m.group(1), m.group(2)
        lw = re.sub(r"['’]s$", "", word.lower())
        if len(inner.split()) > 5 or lw in approved:
            continue
        z = zipf(lw)
        if kb.status(lw) == "translate" or hangul.looks_like_rr(lw) or \
                (z is not None and z < FOREIGN_SHAPE_ZIPF and word[0].islower()):
            return m.group(0)
    return None


STOPWORDS = set("""about above after again against almost along already although always among another anyone
anything around because before behind being below beneath beside besides between beyond cannot could couldn
didn doesn during either enough every everyone everything further having however inside instead itself might
mightn never nothing others otherwise ourselves outside perhaps rather really should shouldn since something
somewhere still their theirs themselves there these those though through together toward towards under until
upon wasn weren where whether which while whole whose within without would wouldn yourself yourselves""".split())
SIG_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*|\d[\d,]*")
BLOCK_SIZES = (3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 64, 80)


def _signature(text: str) -> list[str]:
    """Words that survive rewording: names, numbers and less common words, in order."""
    out = []
    for m in SIG_RE.finditer(text):
        w = m.group(0)
        lw = re.sub(r"['’]s$", "", w.lower()).strip("-")
        if w[0].isdigit():
            out.append(lw.replace(",", ""))
        elif w[0].isupper() and not is_sentence_start(text, m.start()):
            out.append(lw)
        elif len(lw) >= 5 and lw not in STOPWORDS:
            z = zipf(lw)
            if (z is not None and z < 4.8) or (z is None and len(lw) >= 7):
                out.append(lw)
    return out


def _similar(a: list[str], b: list[str]) -> float:
    if len(a) < 6 or len(b) < 6:
        return 0.0
    seq = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    sa, sb = set(a), set(b)
    cover = len(sa & sb) / max(1, min(len(sa), len(sb)))
    return seq if seq >= 0.5 and cover >= 0.6 else 0.0


def _source_signature(text: str) -> list[str]:
    nums = re.findall(r"\d[\d,]*", text)
    words = [w for tok in KO_WORD_RE.findall(text) for w in ko_stems(tok)[-1:] if len(w) >= 2]
    han = [run[i:i + 2] for run in ZH_RUN_RE.findall(text) for i in range(len(run) - 1)]
    return nums + words + han


def _mention_counts(ch, segs, a0: int, b1: int, region_src: list[int], index) -> tuple[int, int]:
    """How often the passage's source numbers and glossary terms are mentioned on each side. Only the
    source's own terms are counted, so broad English matches ("Ban" in many entries) do not inflate it."""
    src_terms, src_numbers = [], []
    for i in region_src:
        text = ch.source[i].text
        src_numbers += [n.replace(",", "") for n in re.findall(r"\d[\d,]*", text)]
        if index:
            src_terms += [raw for raw, _, _ in index.find_source(text)]
    numbers = set(src_numbers)
    src_count = len(src_terms) + len(src_numbers)
    tgt_count = 0
    for _, seg in segs[a0:b1]:
        tgt_count += sum(1 for n in re.findall(r"\d[\d,]*", seg.text) if n.replace(",", "") in numbers)
        for raw in set(src_terms):
            if any(index.presence(e, seg.text) for e in index.by_raw[raw]):
                tgt_count += 1
    return src_count, tgt_count


def _is_retelling(ch, segs, a0: int, b0: int, b1: int, score: float, index=None) -> bool:
    """With source text, require evidence that the source says it only once: the second block has no source
    of its own, or the passage mentions its source's names/terms and numbers about twice as often."""
    if not ch.source or not ch.pairs:
        return score >= 0.7 and b1 - b0 >= 5          # translation only: be strict
    src_of = {j: si for si, ti in ch.pairs for j in ti}
    unaligned = sum(1 for j, _ in segs[b0:b1] if not src_of.get(j))
    if unaligned >= 0.6 * (b1 - b0):
        return True
    region_src = sorted({i for j, _ in segs[a0:b1] for i in src_of.get(j, [])})
    src_count, tgt_count = _mention_counts(ch, segs, a0, b1, region_src, index)
    if tgt_count >= 6:
        return tgt_count >= 1.6 * max(1, src_count)
    # few mentions: fall back to length - the passage is about twice as long as its source warrants
    total_src = sum(len(x.text) for x in ch.source) or 1
    total_tgt = sum(len(x.text) for x in ch.target) or 1
    region_s = sum(len(ch.source[i].text) for i in region_src) or 1
    region_t = sum(len(seg.text) for _, seg in segs[a0:b1])
    return region_t / region_s >= 1.6 * (total_tgt / total_src)


def _duplicate_chunks(ch, index=None) -> list[Issue]:
    """Neighbouring blocks that tell the same thing twice; also chunk markers that repeat."""
    segs = [(j, s) for j, s in enumerate(ch.target) if s.kind != "hr"]
    out = []
    # 1. the same Glossarion chunk number appearing in two separate places
    runs, last = [], object()
    for j, s in segs:
        if s.chunk != last:
            runs.append((s.chunk, j))
            last = s.chunk
    seen = {}
    for c, j in runs:
        if c is None:
            continue
        if c in seen:
            out.append(Issue(CHECK, "duplicate-chunk", "high",
                             f"Translation chunk {c} appears twice (target ¶{seen[c] + 1} and ¶{j + 1}) - the chunk "
                             f"was probably output twice.", chapter=ch.name, loc=f"target ¶{j + 1}",
                             target=ch.target[j].text, key=f"{ch.name}:chunk{c}",
                             suggestion="Keep one copy (compare both with the source)."))
        seen.setdefault(c, j)
    # 2. a block that re-tells the block before it: at chunk joins and at the end of the chapter
    sig = [_signature(s.text) for _, s in segs]
    n = len(segs)
    splits = {i for i in range(1, n) if segs[i][1].chunk is not None and segs[i][1].chunk != segs[i - 1][1].chunk}
    best = None
    for split in splits | {None}:
        for size in BLOCK_SIZES:
            if split is None:                         # the last `size` lines against the ones before
                b0, b1, a0 = n - size, n, n - 2 * size
            else:
                a0, b0, b1 = split - size, split, split + size
            if a0 < 0 or b1 > n:
                continue
            a = [w for x in sig[a0:b0] for w in x]
            b = [w for x in sig[b0:b1] for w in x]
            score = _similar(a, b)
            if score and (best is None or (score, size) > (best[0], best[1])) and \
                    _is_retelling(ch, segs, a0, b0, b1, score, index):
                best = (score, size, a0, b0, b1)
    if best:
        score, size, a0, b0, b1 = best
        ja, jb = segs[a0][0], segs[b0][0]
        jb_end = segs[b1 - 1][0]
        out.append(Issue(CHECK, "duplicate-passage", "high",
                         f"Target ¶{jb + 1}–¶{jb_end + 1} look like a second translation of ¶{ja + 1}–¶{jb} "
                         f"(same names, rare words and numbers in the same order, {score:.0%} alike) - a chunk was "
                         f"probably translated twice.",
                         chapter=ch.name, loc=f"target ¶{jb + 1}–¶{jb_end + 1}", key=f"{ch.name}:dup{jb}",
                         source=f"first copy starts: {snippet(ch.target[ja].text, width=160)}",
                         target=f"second copy starts: {snippet(ch.target[jb].text, width=160)}",
                         suggestion="Keep the better copy, delete the other, and check nothing in between was lost."))
    return out


def _copy_issues(project: Project, copies: dict) -> list[Issue]:
    """One finding per kind: chapter twice in raw and translation, only in the translation, only in the raw."""
    groups = {"both": [], "translation": [], "raw": []}
    for ch in project.chapters:
        if ch.name not in copies:
            continue
        src, tgt = copies[ch.name]
        kind = "both" if src is not None and tgt is not None else ("translation" if tgt is not None else "raw")
        loc = " / ".join(x for x in ((f"raw ¶{src + 1}" if src is not None else ""),
                                     (f"EN ¶{tgt + 1}" if tgt is not None else "")) if x)
        source = " | ".join(s.text for s in ch.source[src:src + 2]) if src is not None else ""
        target = " | ".join(t.text for t in ch.target[tgt:tgt + 2]) if tgt is not None else ""
        groups[kind].append({"chapter": ch.name, "loc": loc, "source": snippet(source), "target": snippet(target)})
    out = []
    texts = {
        "both": ("high", "{n} chapter(s) contain the whole chapter twice, in the raw and in the translation (the second "
                         "copy starts with the chapter heading again and was translated a second time)",
                 "Remove the second copy (from the repeated heading on) - the fixed EPUB does this by default. The "
                 "AI review skips the second copies."),
        "translation": ("high", "{n} chapter(s) of the translation contain a second translation of the chapter, "
                                "starting at a repeated chapter heading, although the raw has one copy",
                        "Remove the second copy - the fixed EPUB does this by default."),
        "raw": ("medium", "{n} chapter(s) of the raw contain the chapter twice, but the translation has one copy",
                "The second half of these raw chapters has no translation, so its lines also show up as missing."),
    }
    for kind, rows in groups.items():
        if not rows:
            continue
        sev, msg, sug = texts[kind]
        first = rows[0]
        out.append(Issue(CHECK, f"chapter-copy-{kind}", sev, msg.format(n=len(rows)) + ".", chapter=first["chapter"],
                         loc=first["loc"], source=first["source"], target=first["target"], suggestion=sug,
                         count=len(rows), examples=[{k: r[k] for k in ("chapter", "loc", "source", "target")}
                                                    for r in rows[1:]], key=f"copies:{kind}"))
    return out


def _title_style(title: str) -> str:
    """The shape of a chapter title: "Chapter #. …", "Episode # - …", "# …" (words and numbers removed)."""
    t = re.sub(r"^\s*#{1,6}\s*", "", title).strip()
    m = re.match(r"(?i)\s*((?:chapter|episode|ch\.?|ep\.?)?\s*)(\d+)(\s*[.:\-–—|)]?\s*)", t)
    if not m:
        return ""
    word = m.group(1).strip().lower().rstrip(".")
    sep = m.group(3).strip()
    rest = " …" if t[m.end():].strip() else ""
    return (f"{word.capitalize()} " if word else "") + "#" + (f"{sep}" if sep in ".:)" else f" {sep}" if sep else "") + rest


def _number_issues(numbered: list) -> list[Issue]:
    """Chapter numbers in the titles against the raw's. A translation that numbers every chapter one lower (a
    prologue counted as chapter 0, or the raw starting at 2) is a numbering choice, not a mistake: one note.
    Only a chapter that breaks the numbering of the chapters around it is reported on its own (low)."""
    runs = []                                       # stretches of chapters with the same offset (title - raw)
    for k, row in enumerate(numbered):
        d = row[4] - row[3]
        if runs and runs[-1][0] == d:
            runs[-1][1].append(k)
        else:
            runs.append((d, [k]))
    least = 3 if len(numbered) >= 6 else 2
    stable = [(d, ks) for d, ks in runs if len(ks) >= least]
    in_stable = {k for _, ks in stable for k in ks}
    # stable stretches with the same numbering, split only by odd chapters, are one stretch
    groups = []
    for d, ks in stable:
        if groups and groups[-1][0] == d:
            groups[-1][1].extend(ks)
        else:
            groups.append((d, list(ks)))
    out = []
    for k, (ch, (j, title), src, s_num, t_num) in enumerate(numbered):
        if k in in_stable:
            continue
        before = [d for d, ks in stable if ks[-1] < k]
        after = [d for d, ks in stable if ks[0] > k]
        expect = before[-1] if before else after[0] if after else 0
        want = s_num + expect
        if t_num == want:
            continue
        note = "" if expect == 0 else f" (the chapters around it are numbered {abs(expect)} " \
                                      f"{'higher' if expect > 0 else 'lower'} than the raw)"
        out.append(Issue(CHECK, "chapter-number", "low",
                         f"The title says chapter {t_num}, the source chapter is {s_num}{note}.", chapter=ch.name,
                         loc=f"target ¶{j + 1}", source=src, target=title, highlight=[str(t_num)],
                         suggestion=f"Number it {want}.", key=f"{ch.name}:title-number"))
    for d, ks in groups:
        if d == 0:
            continue
        rows = [numbered[k] for k in ks]
        ch, (j, title), src, s_num, t_num = rows[0]
        whole = len(groups) == 1
        where = "its chapters" if whole else f"{len(rows)} chapters, from {ch.name} to {rows[-1][0].name},"
        out.append(Issue(CHECK, "chapter-numbering", "info" if whole else "low",
                         f"The translation numbers {where} {abs(d)} {'higher' if d > 0 else 'lower'} than the raw "
                         f"(raw {s_num} = translation {t_num}) - a numbering choice (a prologue counted as a "
                         f"chapter, or a different start), not a wrong title.", chapter=ch.name, loc=f"target ¶{j + 1}",
                         source=src, target=title, highlight=[str(t_num)], count=len(rows),
                         examples=[{"chapter": c.name, "loc": f"target ¶{jj + 1}", "source": ss, "target": tt}
                                   for c, (jj, tt), ss, _s, _t in rows[1:]],
                         suggestion="Nothing to fix if this is how you number the chapters." if whole else
                                    "Check where the numbering changes: a chapter left out, put in twice, or "
                                    "numbered differently.", key=f"numbering:{ch.name}"))
    return out


def _title_issues(project: Project) -> list[Issue]:
    """Chapter titles: the number must match the source chapter's, and the style should be the same everywhere."""
    from ..copies import _heading_number
    out = []
    styles: dict[str, list] = defaultdict(list)
    numbered = []                                   # (chapter, (¶, title), source heading, raw number, title number)
    for ch in project.chapters:
        t_head = next(((j, s.text) for j, s in enumerate(ch.target[:3]) if _heading_number(s.text) is not None), None)
        if t_head is None:
            continue
        style = _title_style(t_head[1])
        if style:
            styles[style].append((ch, t_head))
        src = next((s.text for s in ch.source[:3] if _heading_number(s.text) is not None), None)
        t_num = _heading_number(t_head[1])
        if src is not None and t_num is not None:
            numbered.append((ch, t_head, src, _heading_number(src), t_num))
    out += _number_issues(numbered)
    if len(styles) > 1:
        main = max(styles, key=lambda k: len(styles[k]))
        if len(styles[main]) >= 3:
            odd = [(ch, h) for k, rows in styles.items() if k != main for ch, h in rows]
            first_ch, (j, text) = odd[0]
            out.append(Issue(CHECK, "title-style", "low",
                             f"{len(odd)} chapter title(s) are written differently from the rest (“{main}”).",
                             chapter=first_ch.name, loc=f"target ¶{j + 1}", target=text, count=len(odd),
                             examples=[{"chapter": c.name, "loc": f"target ¶{jj + 1}", "source": "", "target": tt}
                                       for c, (jj, tt) in odd[1:]],
                             suggestion="Use one title style (the fixed EPUB writes every title the same way).",
                             key="titles:style"))
    return out


def _repeat_issues(project: Project, copies: dict) -> list[Issue]:
    """Paragraphs translated twice, found by source coverage (copies.find_repeats)."""
    from ..copies import find_repeats
    out = []
    by_name = {ch.name: ch for ch in project.chapters}
    prev_of = {b.name: a for a, b in zip(project.chapters, project.chapters[1:])}
    for r in find_repeats(project.chapters, copies):
        ch = by_name[r["chapter"]]
        rows = r["paragraphs"]
        js = [j for j, *_ in rows]
        first_i = rows[0][1]
        where = f"target ¶{js[0] + 1}" + (f"–¶{js[-1] + 1}" if len(js) > 1 else "")
        if first_i < 0:
            prev = prev_of.get(ch.name)
            n_prev = len(prev.target) if prev else 0
            earlier = f"the end of the previous chapter ({prev.name if prev else ''} ¶{n_prev + first_i + 1}" + \
                      (f"–¶{n_prev + rows[-1][1] + 1})" if len(rows) > 1 else ")")
            first_text = prev.target[first_i].text if prev else ""
        else:
            earlier = f"¶{first_i + 1}" + (f"–¶{rows[-1][1] + 1}" if len(rows) > 1 else "")
            first_text = ch.target[first_i].text
        identical = all(x[3] for x in rows)
        if r["kind"] == "exact" or identical:
            code, sev = "duplicate-paragraph", "high"
            msg = f"{where.capitalize()} repeats {earlier} word for word, but the source says it once."
            sug = "Delete the repeat - the fixed EPUB does this by default."
        else:
            code, sev = "duplicate-translation", "medium" if r["kind"] == "paraphrase" else "high"
            msg = (f"{where.capitalize()} looks like a second translation of {earlier} (different wording, same content), "
                   f"and the source says it once - the translation is longer than its source here by about that much.")
            sug = ("Keep the better version and delete the other. The fixed EPUB lists this removal for your review "
                   "(made only with 'also apply review fixes').")
        out.append(Issue(CHECK, code, sev, msg, chapter=ch.name, loc=where, key=f"{ch.name}:repeat{js[0]}",
                         source=f"first: {snippet(first_text, width=160)}",
                         target=f"repeat: {snippet(ch.target[js[0]].text, width=160)}", suggestion=sug))
    return out


def run(project: Project) -> list[Issue]:
    issues: list[Issue] = []
    per_rule = defaultdict(Occurrences)
    glosses = Occurrences()
    loops = Occurrences()
    cutoffs = Occurrences()
    isms = Counter()
    ism_occ = defaultdict(Occurrences)
    words = 0

    index = build_index(project) if project.glossary else None
    approved = index.approved_words() if index else set()
    kb = knowledge_of(project)
    chatter_key = next((c, sev, msg, sug) for c, sev, _rx, msg, sug in PATTERNS if c == "assistant-chatter")
    copies = chapter_copies(project)
    issues.extend(_copy_issues(project, copies))
    repeats = _repeat_issues(project, copies)
    issues.extend(repeats)
    issues.extend(_title_issues(project))
    covered = {i.chapter for i in repeats}
    for ch in project.chapters:
        if copies.get(ch.name, (None, None))[1] is None:          # a whole second copy is reported above
            for issue in _duplicate_chunks(ch, index):
                if issue.code == "duplicate-passage" and ch.name in covered:
                    continue                                      # the same repeat, found by source coverage
                issues.append(issue)
        pair_of = {j: k for k, (_, ti) in enumerate(ch.pairs) for j in ti}
        for j, seg in enumerate(ch.target):
            t = seg.text
            words += len(t.split())
            k = pair_of.get(j)
            loc = pair_label(ch, k) if k is not None else f"target ¶{j + 1}"
            src = " ".join(ch.source[i].text for i in ch.pairs[k][0]) if k is not None and ch.source else ""
            for code, sev, rx, msg, sug in PATTERNS:
                m = rx.search(t)
                if m and code == "assistant-chatter" and inside_quotes(t, m.start()):
                    continue                                    # a character speaking, not the assistant
                if m and not (src and rx.search(src)):         # the source itself may contain it
                    per_rule[(code, sev, msg, sug)].add(ch.name, loc, snippet(src), snippet(t, m.group(0)),
                                                        [m.group(0)])
            if not (src and CHATTER_OPENER.search(src)):
                m = soft_chatter(t)
                if m:
                    per_rule[chatter_key].add(ch.name, loc, snippet(src), snippet(t, m), [m])
            m = refusal(t, src)
            if m:
                per_rule[("ai-refusal", "high", "An AI refusal or disclaimer replaced the translation.",
                          "Translate this part again.")].add(ch.name, loc, snippet(src), snippet(t, m), [m])
            m = WEAK_LABEL.search(t)
            if m and not (src and WEAK_LABEL.search(src)):
                near = [ch.target[x].text for x in (j - 1, j + 1) if 0 <= x < len(ch.target)]
                if any(ANY_LABEL.search(x) for x in near):          # a block of labelled lines: a leaked prompt
                    per_rule[("prompt-leak", "high", PROMPT_LEAK_MSG, "Delete it.")].add(
                        ch.name, loc, snippet(src), snippet(t, m.group(0).strip()), [m.group(0).strip()])
                else:                                               # one label alone may be a story line
                    label = m.group(0).strip()
                    issues.append(Issue(
                        CHECK, "prompt-leak", "high", PROMPT_LEAK_MSG, chapter=ch.name, loc=loc,
                        source=snippet(src), target=snippet(t, label), highlight=[label],
                        suggestion="Delete it if it is not part of the story.", key=f"{ch.name}:label{j}",
                        bucket="candidate",
                        anchor={"s": list(ch.pairs[k][0]) if k is not None else [], "t": [j],
                                "claim": f"“{label}” at the start of the line may be a label left from the "
                                         f"translation prompt, not story text.", "kind": "added"}))
            # a romanized word explained in brackets where the source has no brackets
            if src and not re.search(r"[(（\[【]", src):
                m = added_gloss(t, kb, approved)
                if m:
                    glosses.add(ch.name, loc, snippet(src), snippet(t, m), [m])
            # looping repetition
            sentences = [x.strip().lower() for x in re.split(r"(?<=[.!?…])\s+", t) if len(x.split()) >= 4]
            rep = Counter(sentences).most_common(1)
            tri = re.findall(r"\b(\w+ \w+ \w+)\b(?:\W+\1\b){3,}", t, re.I)
            if (rep and rep[0][1] >= 3) or tri:
                what = rep[0][0] if rep and rep[0][1] >= 3 else tri[0]
                loops.add(ch.name, loc, snippet(src), snippet(t, what[:40]), [what[:40]])
            # cut off where translation chunks join
            nxt = ch.target[j + 1] if j + 1 < len(ch.target) else None
            if seg.chunk is not None and nxt is not None and nxt.chunk is not None and nxt.chunk != seg.chunk \
                    and seg.kind == "p" and not re.search(r"[.!?…\"”’)\]—~*:]\s*$", t) and \
                    src and re.search(r"[.!?…\"”’」』)\]]\s*$", src):
                cutoffs.add(ch.name, loc, snippet(src), snippet(t), [])
            for phrase, rx in AI_ISM_RE:
                n = len(rx.findall(t))
                if n:
                    isms[phrase] += n
                    m = rx.search(t)
                    ism_occ[phrase].add(ch.name, loc, "", snippet(t, m.group(0)), [m.group(0)])

    for (code, sev, msg, sug), occ in per_rule.items():
        issues.append(occ.to_issue(CHECK, code, sev, msg, suggestion=sug))
    if glosses.count:
        issues.append(glosses.to_issue(CHECK, "added-gloss", "medium",
                                       "Romanized word explained in brackets, which the source does not have "
                                       "(typical of AI translation, e.g. “hyung (older brother)”).",
                                       suggestion="Remove the bracketed explanation, or translate the word directly."))
    if loops.count:
        issues.append(loops.to_issue(CHECK, "repetition-loop", "high",
                                     "The same sentence or phrase repeats over and over - an AI generation loop.",
                                     suggestion="Keep one occurrence and check the source for what was lost."))
    if cutoffs.count:
        issues.append(cutoffs.to_issue(CHECK, "chunk-cutoff", "medium",
                                       "Line seems cut off where two translation chunks join (no closing "
                                       "punctuation, though the source line is complete).",
                                       suggestion="Finish the sentence from the source."))
    per_10k = 10000 / max(words, 1)
    for phrase, n in isms.most_common():
        if n >= 15 and n * per_10k >= 1.5:
            o = ism_occ[phrase]
            issue = o.to_issue(CHECK, "ai-phrase", "low",
                               f"“{phrase.replace('(?:', '').replace(')', '').replace('?', '')}” is used {n}× "
                               f"({n * per_10k:.1f} per 10,000 words) - a phrase AI translations over-use.",
                               suggestion="Vary or cut it where it does not match the source.")
            issue.count = n
            issue.key = phrase
            issues.append(issue)

    # glossary entries with explanations or alternatives instead of one translation
    for e in project.glossary:
        if e.mode != "allow" and re.search(r"\(|\)|/|\bor\b|\?|;", e.target):
            issues.append(Issue(CHECK, "glossary-artifact", "medium",
                                f"Glossary translation of “{e.raw}” contains an explanation or alternatives: "
                                f"“{e.target}”.", chapter="(glossary)", loc=f"glossary line {e.line}",
                                source=e.raw, target=e.target,
                                suggestion="Keep a single translation; move explanations to the description."))
    return issues
