"""Spot romanizations: in the glossary, known romanized words, honorific suffixes, and words in the
translation that simply spell out the Korean (or pinyin) of the aligned source line.

A word that spells out its source is NOT by itself an error, so what is reported depends on the evidence:

* a known romanized word (noona, unnie, sunbae, -nim ...) is certain: the reader cannot know it;
* an English word the Korean borrowed (폼멜 -> pommel) is never reported: it is the loanword turned back;
* a lowercase word or a Korean-only spelling (Hyeonjo for 현조) that spells out the source is a CANDIDATE for the
  AI keep/reject filter, one per occurrence, with the paragraph it sits in as the anchor;
* every other capitalized spelling is just an unlisted name, which is normal in a fantasy novel: it is not a
  finding here - project.stats["spelled_names"] hands it to unknown_words, whose ONE "unlisted-names" note suggests
  adding the recurring ones to the glossary;
* laughter English readers know (Hohoho, Kikiki) and a name called out with a held vowel (Buchii) are not
  sound effects; the sound effects that remain are candidates too.
Glossary entries whose translation is exactly the textbook romanization are only a diagnostic: user-chosen names
usually are."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from .. import hangul, pinyin
from ..english import is_english, zipf
from ..knowledge import Knowledge
from .. import honorific
from ..lexicon import ENGLISH_LOOKALIKES, HONORIFIC_SUFFIX_RE
from ..model import Issue, Project
from ..text import EN_WORD_RE, KO_WORD_RE, ZH_RUN_RE, is_sentence_start, ko_stems, snippet
from .common import Occurrences, TITLE_WORDS, build_index, pair_label

CHECK = "romanization"
AMBIGUOUS = {"appa", "omo", "didi", "gege"}       # also English words or common names
# Spellings English words almost never use: Korean double consonants, RR digraphs, sound-effect vowels
KOREAN_LOOKING = re.compile(r"^(?:kk|tt|pp|jj|ss)|eo|eu|yeo|ae[a-z]|[a-z]-[a-z]{2,}-?|aa[a-z]|[a-z]aa")


def knowledge_of(project: Project) -> Knowledge:
    """The project's knowledge file, or just the built-in lists (tests, library use)."""
    if project.knowledge is None:
        project.knowledge = Knowledge(path=Path("/nonexistent/novelqa-knowledge.json"), learn=False)
    return project.knowledge


def accepted_spans(text: str, kb: Knowledge) -> list[tuple[int, int]]:
    """Character spans of accepted multi-word terms (Mount Hua, Kung Fu) in a line."""
    low = text.lower()
    spans = []
    for phrase in kb.accepted_phrases():
        start = 0
        while True:
            i = low.find(phrase, start)
            if i < 0:
                break
            end = i + len(phrase)
            if (i == 0 or not low[i - 1].isalpha()) and (end == len(low) or not low[end].isalpha()):
                spans.append((i, end))
            start = end
    return spans


def _pinyin_link(word: str, raw: str) -> str | None:
    """The Hanzi in a glossary raw term whose pinyin the English word spells (道昌真界: Chang -> 昌)."""
    if not pinyin.HAVE_PYPINYIN:
        return None
    w = word.lower().replace("-", "")
    for run in ZH_RUN_RE.findall(raw):
        for i in range(len(run)):
            for j in range(min(len(run), i + 4), i, -1):
                if pinyin.hanzi_to_pinyin(run[i:j]).lower() == w:
                    return run[i:j]
    return None


def zipf_known(word: str) -> bool:
    """The word is in the English word list at all (any frequency)."""
    z = zipf(word)
    return bool(z) or word.lower() in ENGLISH_LOOKALIKES


ORG_WORDS = re.compile(r"\b(?:sect|clan|palace|valley|mountain|mount|pavilion|hall|school|gate|realm|world|manor|"
                       r"villa|peak|temple|monastery|family|house|alliance|guild|faction|cult|society|city|"
                       r"kingdom|empire|dynasty|mansion|tower|court|academy|island|lake|river|forest)\b", re.I)


def norm_rom(s: str) -> str:
    return re.sub(r"[\s\-‐'’]", "", s.casefold())


def _glossary_forms(project: Project) -> set[str]:
    """Comparison forms of every word run in the glossary translations: what the glossary allows."""
    out = set()
    for e in project.glossary:
        words = re.findall(r"[A-Za-z]+(?:[-‐'’][A-Za-z]+)*", e.target)
        for i in range(len(words)):
            for j in range(i + 1, min(len(words), i + 4) + 1):
                out.add(norm_rom("".join(words[i:j])))
    return out


def _clean_token(w: str) -> str | None:
    """Lowercase word without a possessive; None for contractions like I'll / don't."""
    w = re.sub(r"['’]s$", "", w).lower()
    return None if ("'" in w or "’" in w) else w


def _glossary_links(word: str, raw: str, lang: str):
    """Best (level, raw piece) for an English word against the Hangul of a glossary raw term."""
    if lang == "ko":
        best = None
        for run in KO_WORD_RE.findall(raw):
            for i in range(len(run)):
                for j in range(len(run), i, -1):
                    piece = run[i:j]
                    lvl = hangul.match_level(word, piece)
                    if lvl and (best is None or (lvl == "strict" and best[0] != "strict") or
                                (lvl == best[0] and len(piece) > len(best[1]))):
                        best = (lvl, piece)
        return best
    if lang == "zh":
        piece = _pinyin_link(word, raw)
        return ("strict", piece) if piece else None
    return None


_VOWEL_TAIL = {9: 0, 2: 0, 14: 4, 6: 4, 12: 8, 17: 13, 10: 5, 15: 5, 3: 1, 7: 5}   # ㅘ->ㅏ, ㅝ->ㅓ, ...
_TENSE = {1, 4, 8, 10, 13, 15, 16, 17}        # ㄲ ㄸ ㅃ ㅆ ㅉ ㅋ ㅌ ㅍ


def _is_sound_effect(word: str) -> bool:
    """키키키킥, 콰아아앙, 파파팟, 쾅: repeated syllables, a drawn-out vowel, or a short tense burst."""
    syl = [hangul.decompose(c) for c in word]
    if not syl or any(p is None for p in syl):
        return False
    if re.search(r"(.)\1", word):
        return True
    for a, b in zip(syl, syl[1:]):
        if a[2] == 0 and b[0] == 11 and b[2] in (0, 21) and _VOWEL_TAIL.get(a[1], a[1]) == b[1]:
            return True                        # 콰아, 크으, 오오: vowel held
    last = syl[-1]
    return len(syl) <= 2 and last[2] in (1, 19, 21) and any(p[0] in _TENSE for p in syl)


LOANWORD_ZIPF = 1.0       # a lowercase word at least this common is an English word, not a Korean one
# hoho, hohoho, ohohoho, ihihihi, kikiki, haha, hehe: laughter written the same way in English
LAUGH_RE = re.compile(r"(?:[aeiou]?(?:h[aeiou]|k[aeiu]|[aeiou]h)){2,}h?")


def _keeps_korean_vowel(token: str, word: str) -> bool:
    """The token writes a ㅓ/ㅕ/ㅡ syllable of the source the Korean way (현 -> hyeo, 스 -> seu): Hyeonjo, not
    Leonia (레오니아: its eo comes from the vowel pair 레+오, not from ㅓ)."""
    t = token.lower().replace("-", "")
    for c in word:
        p = hangul.decompose(c)
        if p and p[1] in (4, 6, 18) and (hangul.CHO[p[0]] + hangul.JUNG[p[1]]) in t:
            return True
    return False


def _name_stretched(word: str, corpus_words: Counter) -> bool:
    """부치이 = 부치 + a held vowel: a name called out, not a sound effect (the name is used 3+ times)."""
    syl = [hangul.decompose(c) for c in word]
    k = len(word)
    while k > 1 and syl[k - 1] and syl[k - 1][0] == 11 and syl[k - 1][2] == 0:
        k -= 1
    if k == len(word) or k < 2:
        return False
    return corpus_words.get(hangul.romanize(word[:k]), 0) >= 3


# a number or a quantifier right before a word (6척, 한 시진, 몇 시진, 두 척): it is counted, so it is a unit, not a sound
_QUANTIFIED = re.compile(r"(?:\d|[한두세네몇수여러]|[일이삼사오육칠팔구십백천만])\s?$")
_SFX_AFTER = re.compile(r"\s*[!?.,…~\-—\"”’')]|\s*(?:하고|하며|하는|하게|소리|울리|터지)|\s*$")


def _sfx_here(src: str, word: str, shaped: bool = False) -> bool:
    """The Korean word works as a sound effect somewhere in this source line: it is a whole word (not the end of a
    longer one or followed by a particle), nothing counts it (6척, 한 시진), and it stands the way a sound effect
    does - set apart by punctuation, in a very short line, or in front of 하고 / 소리. A word that is built like
    onomatopoeia (클클, 쿠구궁: `shaped`) needs no particular place - a laugh in front of speech (클클클 반갑소) is
    still a sound; and a line that writes it another way (콰아앙 for 콰앙) has the sound all the same."""
    seen = False
    for m in re.finditer(re.escape(word), src):
        seen = True
        before, after = src[:m.start()], src[m.end():]
        if re.search(r"[가-힣]$", before) or re.match(r"[가-힣]", after):
            continue
        if _QUANTIFIED.search(before):
            continue
        if shaped or _SFX_AFTER.match(after) or len(re.findall(r"[가-힣]+", src)) <= 2:
            return True
    return shaped and not seen


def _shown(token: str) -> str:
    """The spelling as shown to the reader: no possessive (Hyeonjo's -> Hyeonjo)."""
    return re.sub(r"['’]s$", "", token)


def _hit(ch, k, si, ti, loc, src_piece, tgt, w) -> dict:
    return {"chapter": ch.name, "pair": (ch.name, k), "loc": loc, "source": src_piece, "target": snippet(tgt, w),
            "highlight": [w], "s": list(si), "t": list(ti)}


def _candidates(hits: list[dict], code: str, severity: str, message: str, suggestion: str, claim: str,
                key: str) -> list[Issue]:
    """One candidate finding per paragraph the word occurs in (count 1), anchored for the AI filter."""
    out, seen = [], set()
    for h in hits:
        if h["pair"] in seen:
            continue
        seen.add(h["pair"])
        out.append(Issue(CHECK, code, severity, message, chapter=h["chapter"], loc=h["loc"], source=h["source"],
                         target=h["target"], highlight=list(h["highlight"]), suggestion=suggestion, key=key,
                         bucket="candidate",
                         anchor={"s": h["s"], "t": h["t"], "claim": claim, "kind": "romanization"}))
    return out


def romanized_glossary(project: Project) -> list[dict]:
    """Glossary entries whose translation romanizes the source: {entry, word, code, severity, why}."""
    out = []
    lang, ignore = project.lang, project.ignore
    kb = knowledge_of(project)
    rlist = project.romanizations
    for e in project.glossary:
        if e.mode == "allow":
            continue                    # allowed as it is (Dao, qi, kimchi): the romanization is meant
        # your romanization list says this phrase is translated, but the glossary still keeps it
        listed = [x for x in (rlist.find(e.target, lang, e.raw) if rlist is not None else ())
                  if x[3].policy == "translate" and x[3].english and
                  not any(norm_rom(en) in norm_rom(e.target) for en in x[3].english)]
        if listed:
            _, _, text, entry = listed[0]
            out.append({"entry": e, "word": text, "code": "glossary-romanized", "severity": "high",
                        "why": f"your romanization list says “{text}” should be “{' / '.join(entry.english)}”"})
            continue
        spans = accepted_spans(e.target, kb)
        english_words = [t for t in re.findall(r"[A-Za-z][A-Za-z'’]*", e.target)
                         if t.lower() in TITLE_WORDS or is_english(t)]
        for m in re.finditer(r"[A-Za-z][A-Za-z'’]*", e.target):
            w = m.group(0)
            lw = _clean_token(w)
            if not lw or lw in ignore or lw in TITLE_WORDS or len(lw) < 2:
                continue
            if any(a <= m.start() < b for a, b in spans):
                continue                # part of an accepted term such as "Mount Hua"
            status = kb.status(lw)
            if status == "accepted":
                continue
            if status == "translate" and e.is_character:
                continue                # a syllable of a person's name (Jin of Jin Seo-ha), not the word "jin"
            sev = code = why = None
            if status == "translate":
                sev, code = "high", "glossary-romanized"
                meaning = kb.meaning(lw)
                why = f"“{w}” is a romanized word" + (f" (≈ {meaning})" if meaning else "")
            elif lang == "zh" and (piece := _pinyin_link(w, e.raw)):
                # pinyin of the entry's own characters - checked before the English filter, since
                # pinyin syllables (chang, hua, dao) often look like English words
                if e.is_character:
                    continue            # names in pinyin are normal
                inside_translation = len(english_words) >= 1 and len(pinyin.parse(lw) or ()) == 1
                if inside_translation and ORG_WORDS.search(e.target):
                    sev, code = "info", "glossary-romanized"     # Tai Xuan Sect: names of sects stay romanized
                    why = (f"“{w}” is the pinyin of “{piece}” in a name (sect, clan, realm …) - fine if it stays "
                           f"romanized; add the translated name to your romanization list if this novel "
                           f"translates it")
                elif inside_translation:
                    sev, code = "low", "glossary-romanized"
                    why = (f"“{w}” is the pinyin of “{piece}” left inside an otherwise translated term - check "
                           f"whether it should be translated")
                else:
                    sev, code = "low", "glossary-romanized"
                    why = f"“{w}” is the pinyin of “{piece}” (fine if it is a name)"
            elif is_english(lw):
                continue                # English word, Korean loanword or well-known name (tent, Seoul)
            elif lang == "ko":
                link = _glossary_links(w, e.raw, lang)
                if link and link[0] == "strict" and len(lw) >= 3:
                    if hangul.strict_uses_korean_digraph(w, link[1]) and not e.is_character:
                        sev, code = ("medium" if e.is_character else "high"), "glossary-romanized"
                        why = (f"“{w}” is the Revised Romanization of “{link[1]}” and keeps Korean-only spelling "
                               f"(eo/eu/ae…). Fine for a Korean name; for a foreign or Western-style name use its "
                               f"original spelling" if e.is_character else
                               f"term “{w}” only spells out the Korean “{link[1]}” instead of translating it")
                    else:
                        sev, code = "info", "glossary-textbook-romanization"
                        why = (f"“{w}” is exactly the textbook romanization of “{link[1]}”. Fine if intended; for a "
                               f"Western-style name check the original spelling (e.g. 다비트 is usually “David”, "
                               f"not “Dabit”)")
            elif lang == "zh" and not e.is_character and not pinyin.HAVE_PYPINYIN and not zipf_known(lw) \
                    and pinyin.looks_like_pinyin(w):
                # without pypinyin the entry's own pinyin cannot be checked: shape only, unknown words only
                sev, code = "medium", "glossary-romanized"
                why = f"term “{w}” looks like pinyin rather than a translation"
            if sev:
                out.append({"entry": e, "word": w, "code": code, "severity": sev, "why": why})
        m = HONORIFIC_SUFFIX_RE.search(e.target)
        if m and honorific.supported_in_entry(m.group(1), e.raw, lang):
            # only a term that itself ends in the address morpheme (이도님): 적개산 = Jeok Gae-san is a name
            out.append({"entry": e, "word": m.group(0), "code": "glossary-honorific", "severity": "high",
                        "why": f"romanized honorific suffix “-{m.group(1)}”"})
    return out


def _honorific_backed(match, src: str, index, entries, lang: str) -> bool:
    """The source line has the address morpheme the English suffix stands for (novelqa/honorific.py)."""
    names, raws = [], set()
    if index is not None:
        for raw, _a, _b in index.find_source(src):
            raws.add(raw)
            names.extend(entries[i].target for i in index.by_raw[raw])
    return honorific.supported(match.group(1), match.group(0), src, lang, names, raws)


def _pinyin_pieces(src: str) -> dict[str, str]:
    """pinyin of every 1-4 character piece of the Chinese source line -> the characters."""
    out = {}
    for run in ZH_RUN_RE.findall(src):
        for i in range(len(run)):
            for j in range(i + 1, min(len(run), i + 4) + 1):
                py = pinyin.hanzi_to_pinyin(run[i:j]).lower()
                if len(py) >= 2:
                    out.setdefault(py, run[i:j])
    return out


def run(project: Project) -> list[Issue]:
    issues: list[Issue] = []
    kb = knowledge_of(project)
    index = build_index(project) if project.glossary else None
    approved = index.approved_words() if index else set()
    ignore = project.ignore
    lang = project.lang
    corpus_words = Counter()
    for ch in project.chapters:
        for seg in ch.target:
            corpus_words.update(w.lower() for w in EN_WORD_RE.findall(seg.text))

    # --- A. romanized glossary translations ---------------------------------------------------
    flagged_glossary = set()
    for f in romanized_glossary(project):
        e, w = f["entry"], f["word"]
        if f["code"] == "glossary-honorific":
            issues.append(Issue(CHECK, "glossary-honorific", "high",
                                f"Glossary: {e.raw} = {e.target} - romanized honorific suffix.",
                                chapter="(glossary)", loc=f"glossary line {e.line}", source=e.raw,
                                target=e.target, highlight=[w], key=f"{e.raw}={w.lower()}",
                                suggestion="Translate the honorific (Sir, Lady, senior …)."))
            continue
        lw = w.lower()
        uses = corpus_words.get(lw, 0)
        usage = f"used {uses}× in the translation" if uses else "not used in these chapters"
        flagged_glossary.add(lw)
        issues.append(Issue(CHECK, f["code"], f["severity"], f"Glossary: {e.raw} = {e.target} - {f['why']}; {usage}.",
                            chapter="(glossary)", loc=f"glossary line {e.line}", source=e.raw,
                            target=e.target, highlight=[w], count=max(uses, 1), key=f"{e.raw}={lw}",
                            suggestion="Translate it, use the original spelling, or add it to the "
                                       "ignore list if the romanization is intended.",
                            # a user-chosen name that happens to equal the textbook spelling is the normal case
                            bucket="diagnostic" if f["code"] == "glossary-textbook-romanization" else ""))

    # --- B/C/D. romanizations inside the translation ------------------------------------------
    lex = defaultdict(Occurrences)       # known romanized word
    hon = defaultdict(Occurrences)       # Name-nim
    spelled = defaultdict(list)          # spells the aligned source word: word -> hits
    spelled_src = defaultdict(Counter)
    spelled_rep = Counter()              # lines where the source repeats the spelled word (치링, 치링)
    shaped = defaultdict(list)           # just looks like RR / pinyin
    known = defaultdict(Occurrences)     # from your romanization list: (entry line, confirmed?) -> occurrences
    known_entry = {}
    dense = Occurrences()                # paragraphs with several romanized terms
    rlist = project.romanizations
    if rlist is not None and project.glossary:
        rlist.derive_from_glossary(project.glossary, lang)      # every glossary term's own pinyin / romanization
    glossary_forms = _glossary_forms(project)
    have_source = any(ch.source for ch in project.chapters)
    for ch in project.chapters:
        for k, (si, ti) in enumerate(ch.pairs or [([], [j]) for j in range(len(ch.target))]):
            tgt = " ".join(ch.target[j].text for j in ti)
            if not tgt:
                continue
            src = " ".join(ch.source[i].text for i in si) if si else ""
            loc = pair_label(ch, k) if ch.pairs else f"¶{ti[0] + 1}"
            for m in HONORIFIC_SUFFIX_RE.finditer(tgt):
                if m.group(0).lower() in ignore:
                    continue
                if have_source and src and not _honorific_backed(m, src, index, project.glossary, lang):
                    continue                      # Jeok Gae-san, Wi-gun: the -san / -gun is part of a name
                hon[m.group(1).lower()].add(ch.name, loc, snippet(src), snippet(tgt, m.group(0)), [m.group(0)])
            src_words = None
            src_pinyin = None
            spans = accepted_spans(tgt, kb)
            terms_here = set()
            # E. your list of known romanizations (glossary first, then the list's source forms)
            for a, b, text, entry in (rlist.find(tgt, lang, src) if rlist is not None else ()):
                spans.append((a, b))
                if entry.policy == "skip" or norm_rom(text) in glossary_forms or norm_rom(text) in ignore:
                    continue                      # the glossary (or you) chose to keep this spelling
                confirmed = bool(src) and any(form in src for form in entry.source)
                tier = "kept" if entry.policy == "often_kept" else ("confirmed" if confirmed else "unconfirmed")
                key = (entry.line, tier)
                known_entry[key] = entry
                piece = next((f for f in entry.source if f in src), "")
                known[key].add(ch.name, loc, snippet(src, piece) if piece else snippet(src), snippet(tgt, text),
                               [text])
                if entry.policy == "translate":
                    terms_here.add(entry.romanization.lower())
            for m in EN_WORD_RE.finditer(tgt):
                w = m.group(0)
                lw = _clean_token(w)
                if not lw or lw in ignore or lw in flagged_glossary:
                    continue
                if spans and any(a <= m.start() < b for a, b in spans):
                    continue                      # inside an accepted term ("Mount Hua") or a listed one
                status = kb.status(lw)
                if status == "accepted":
                    continue
                if status == "translate":
                    one_syllable = len(pinyin.parse(lw) or ()) == 1 or len(lw) <= 4
                    capital_mid = w[0].isupper() and not is_sentence_start(tgt, m.start())
                    if lw in approved or len(lw) < 3 or (lw in AMBIGUOUS and w[0].isupper()) or \
                            (one_syllable and capital_mid):
                        continue                  # glossary word, or a short word used as a name (Zhen, Jin)
                    lex[lw].add(ch.name, loc, snippet(src), snippet(tgt, w), [w])
                    terms_here.add(lw)
                    continue
                if lw in approved or lw in ENGLISH_LOOKALIKES or lw in TITLE_WORDS or len(lw) < 3:
                    continue
                if re.search(r"(.)\1\1", lw):
                    short = re.sub(r"(.)\1{2,}", r"\1", lw)
                    if kb.status(short) == "translate" and short not in approved and len(short) >= 3:
                        lex[short].add(ch.name, loc, snippet(src), snippet(tgt, w), [w])    # unnieee -> unnie
                    continue                      # other elongated words (Goooo, Ahhhh) are ambiguous
                z = zipf(lw)
                if z is not None and (z >= 2.5 or (w[0].isupper() and z >= 2.0)):
                    continue                      # English word or known name
                rr_shape = lang == "ko" and hangul.looks_like_rr(lw)
                korean_looking = bool(KOREAN_LOOKING.search(lw)) or rr_shape
                if z is None and not korean_looking:
                    continue                      # without wordfreq, only spellings English never uses
                if have_source and src and lang == "ko" and (corpus_words[lw] <= 40 or rr_shape):
                    if src_words is None:                 # longest first, in a fixed order (same result every run)
                        src_words = sorted({s for tok in KO_WORD_RE.findall(src) for s in ko_stems(tok)},
                                           key=lambda x: (-len(x), x))
                    hit = lenient = None
                    plain = lw.replace("-", "")
                    for sw in src_words:
                        lvl = hangul.match_level(plain, sw)
                        if lvl == "strict":
                            hit = sw
                            break
                        if lenient is None and lvl == "lenient" and korean_looking and \
                                hangul.korean_only_features(sw):
                            lenient = sw
                    hit = hit or lenient
                    if hit:
                        if src.count(hit) >= 2:
                            spelled_rep[lw] += 1          # 치링, 치링: the source repeats it like a sound
                        spelled[lw].append(_hit(ch, k, si, ti, loc, snippet(src, hit), tgt, w))
                        spelled_src[lw][hit] += 1
                        continue
                shaped_ok = (z is not None and z < 1.5) or (z is None and corpus_words[lw] <= 3 and
                                                            not re.search(r"[cfqvxz]", lw) and len(lw) >= 5)
                if not shaped_ok:
                    continue
                if have_source and src and lang == "zh" and pinyin.HAVE_PYPINYIN:
                    if src_pinyin is None:
                        src_pinyin = _pinyin_pieces(src)
                    piece = src_pinyin.get(lw.replace("-", ""))
                    if piece:
                        spelled[lw].append(_hit(ch, k, si, ti, loc, snippet(src, piece), tgt, w))
                        spelled_src[lw][piece] += 1
                        continue
                checked = have_source and src and lang == "zh" and pinyin.HAVE_PYPINYIN
                if rr_shape or (lang == "zh" and not checked and pinyin.looks_like_pinyin(lw.replace("-", ""))):
                    shaped[lw].append(_hit(ch, k, si, ti, loc, snippet(src), tgt, w))
            if len(terms_here) >= 3:
                dense.add(ch.name, loc, snippet(src), snippet(tgt), sorted(terms_here))

    for (line, tier), occ in sorted(known.items(), key=lambda kv: kv[0]):
        entry = known_entry[(line, tier)]
        english = " / ".join(entry.english)
        src_note = f" (← {' / '.join(entry.source)})" if entry.source else ""
        if tier == "kept":
            issue = occ.to_issue(CHECK, "retained-genre-term", "low",
                                 f"“{entry.romanization}”{src_note} is kept untranslated. Many translations keep it; "
                                 f"your glossary does not say either way.",
                                 suggestion=(f"Fine if intended; otherwise use “{english}”." if english else
                                             "Fine if intended - add it to the glossary to decide."))
        elif tier == "confirmed" and entry.derived:
            shown = occ.examples[0]["highlight"][0] if occ.examples and occ.examples[0]["highlight"] else \
                entry.romanization
            issue = occ.to_issue(CHECK, "known-romanization", "high",
                                 f"Glossary term left romanized: {entry.source[0]} = “{english}”, but the English has "
                                 f"“{shown}”.", suggestion=f"Use “{english}”.")
        elif tier == "confirmed":
            issue = occ.to_issue(CHECK, "known-romanization", "high",
                                 f"Untranslated romanization “{entry.romanization}”{src_note}: the source line has the "
                                 f"word it stands for" + (f" - translate as “{english}”." if english else "."),
                                 suggestion=f"Use “{english}”." if english else "Translate it.")
        else:
            issue = occ.to_issue(CHECK, "known-romanization", "medium",
                                 f"Romanization “{entry.romanization}” from your list{src_note}" +
                                 (f" (≈ {english})" if english else "") + " - the source line could not confirm it.",
                                 suggestion=f"Use “{english}” if it stands for that here." if english else
                                 "Translate it if it stands for that here.")
        issue.key = f"list:{entry.romanization.lower()}:{tier}"
        issues.append(issue)
    if dense.count:
        issue = dense.to_issue(CHECK, "romanization-density", "medium",
                               f"{dense.count} paragraph(s) contain three or more untranslated romanized terms - "
                               f"these passages may not have been localized.",
                               suggestion="Translate the terms (each one is also listed on its own).")
        issue.key = "density"
        issues.append(issue)

    for lw, occ in lex.items():
        meaning = kb.meaning(lw)
        issue = occ.to_issue(CHECK, "romanized-word", "high",
                             f"Romanized word “{lw}”" + (f" (≈ {meaning})." if meaning else "."),
                             suggestion=(f"Translate it (≈ {meaning})" if meaning else "Translate it") +
                                        " or mark it as accepted if readers know it.")
        issue.key = lw
        issues.append(issue)
    for suf, occ in hon.items():
        issue = occ.to_issue(CHECK, "romanized-honorific", "high",
                             f"Romanized honorific suffix “-{suf}” attached to a name.",
                             suggestion="Drop the suffix or translate it (Sir/Lady, senior, Brother…).")
        issue.key = suf
        issues.append(issue)
    language = "Korean" if lang == "ko" else "Chinese"
    glossary_raws = [e.raw for e in project.glossary if len(e.raw) >= 2]
    unlisted = []                         # capitalized spellings of source words: names the glossary lacks
    for lw, hits in sorted(spelled.items()):
        # most common source word; on a tie the longer one (빠아 over 빠), so every run says the same
        src_word = max(spelled_src[lw].items(), key=lambda kv: (kv[1], len(kv[0]), kv[0]))[0]
        lowercase = all(not h["highlight"][0][:1].isupper() for h in hits)
        z = zipf(lw)
        if lang == "ko" and lowercase and z is not None and z >= LOANWORD_ZIPF and not hangul.looks_like_rr(lw) \
                and not any(r in src_word or src_word in r for r in glossary_raws):
            continue                      # an English word the Korean borrowed (폼멜 = pommel), turned back; but when
            #                               the glossary has the source word, the glossary decides (아카데미 = Academy)
        if lang == "ko" and (_is_sound_effect(src_word) or (lowercase and spelled_rep[lw])):
            if LAUGH_RE.fullmatch(lw) or _name_stretched(src_word, corpus_words):
                continue                  # Hohoho / Kikiki read as laughter; Buchii = the name Buchi called out
            # a sound effect only where the source itself works as one in that line: 시진 (a time unit), 척 (a
            # length), 천풍 (a technique) look like onomatopoeia but are words; those occurrences go on as words
            named = any(r in src_word or src_word in r for r in glossary_raws)       # 형형산: a glossary name
            onomatopoeic = _is_sound_effect(src_word)
            sfx_hits = [] if named else [h for h in hits if _sfx_here(h["source"], src_word, onomatopoeic)]
            if sfx_hits:
                issues.extend(_candidates(
                    sfx_hits, "romanized-sfx", "low", f"Sound effect “{lw}” is the Korean “{src_word}” romanized.",
                    "Use an English sound effect (Boom!, Crack!, Whoosh!…) or describe the sound.",
                    f"“{_shown(sfx_hits[0]['highlight'][0])}” may be a Korean sound effect (“{src_word}”) left "
                    f"romanized.", lw))
            hits = [h for h in hits if h not in sfx_hits]
            if not hits:
                continue
            lowercase = all(not h["highlight"][0][:1].isupper() for h in hits)
        if lowercase:
            issues.extend(_candidates(
                hits, "spelled-out-source", "high",
                f"“{lw}” just spells out the {language} “{src_word}” - a romanized word.", "Translate it.",
                f"“{_shown(hits[0]['highlight'][0])}” only spells out “{src_word}” instead of translating it.", lw))
        elif lang == "ko" and _keeps_korean_vowel(lw, src_word):
            shown = _shown(next((h["highlight"][0] for h in hits if h["highlight"][0][:1].isupper()), lw))
            issues.extend(_candidates(
                hits, "spelled-out-source", "medium",
                f"“{shown}” keeps the Korean spelling of “{src_word}” - if it is a word (a title, kinship term, "
                f"object) rather than a name, translate it.",
                "Translate it, or add it to the glossary if it is a name.",
                f"“{shown}” keeps the Korean spelling of “{src_word}”: a word that should be translated, "
                f"or a name?", lw))
        else:
            unlisted.append((len(hits), lw, src_word, hits))
    if unlisted:
        # not a finding of its own: unknown_words (which runs next) lists these with the other unlisted names in ONE
        # note, with the source word each one spells
        project.stats["spelled_names"] = {
            lw: {"n": n, "source": sw, "hit": hs[0],
                 "shown": _shown(next((h["highlight"][0] for h in hs if h["highlight"][0][:1].isupper()), lw))}
            for n, lw, sw, hs in unlisted}
    for lw, hits in sorted(shaped.items()):
        kind = "Korean romanization" if lang == "ko" else "pinyin"
        issues.extend(_candidates(
            hits, "romanization-shape", "low", f"“{lw}” looks like {kind}.",
            "Check whether this word should be translated.",
            f"“{_shown(hits[0]['highlight'][0])}” looks like {kind}: a word left untranslated, or a name?", lw))
    return issues
