"""Fix a glossary BEFORE the novel is translated: no raw or translated book is needed, only the glossary file.

Murim / wuxia / xianxia glossaries are often 40 % romanizations (Cheongryong Geommun, Geomma, Qinglong Jianmen);
the translation then repeats them. This finds the entries whose English only spells out the Korean / Chinese,
asks the AI to translate them (terms first: techniques, sects, ranks, items, realms; and the titles and epithets of
characters - Geomma = Sword Demon; a person's own name stays), and writes

* <glossary>_fixed.<ext>   the glossary in its own format with the SURE fixes applied
* glossary_proposals.json  every decision (fixes, unsure fixes, kept names) for the review window
* glossary_changes.csv     the same as a table (Excel)

Nothing in the original file is changed.
"""
from __future__ import annotations

import csv
import random
import json
import re
import sys
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from . import hangul, pinyin, prompts, rawcontext
from .checks.ai_refine import AIConfig, _Client, _parse, require_key
from .checks.glossary_fix import GLOSSARY_FORMAT, write_fixed
from .checks.romanization import romanized_glossary
from .english import english_by_form, is_english, zipf
from .glossary import load_glossary
from .knowledge import Knowledge
from .model import GlossaryEntry, Project
from .romanlist import RomanList
from .text import CJK_RE, detect_lang

BATCH = 30
PROPOSALS = "glossary_proposals.json"
CHANGES = "glossary_changes.csv"
SCOPES = ("romanized", "thorough")
KINDS = ("person", "title", "sect", "technique", "item", "rank", "place", "term", "other")

FORMAT = """Reply with JSON only:
{"entries": [{"id": "<id>", "action": "keep" or "fix", "translation": "<the full English entry>",
  "kind": "person|title|sect|technique|item|rank|place|term|other", "sure": true or false, "reason": "<short>"}]}
Return one entry for every id; for "keep" leave "translation" empty."""

KO_SURNAMES = set("김이박최정강조윤장임한오서신권황안송류유홍전고문양손배백허남심노하곽성차주우구민나진지엄채원천방공현함변염"
                  "여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용예경봉사부")
KO_SURNAMES2 = ("남궁", "제갈", "독고", "황보", "서문", "사마", "선우", "동방", "하후", "공손", "상관", "사공", "모용", "당가")
ZH_SURNAMES = set("王李张刘陈杨黄赵周吴徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾萧田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭"
                  "陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤")
ZH_SURNAMES2 = ("欧阳", "司马", "诸葛", "上官", "慕容", "东方", "公孙", "夏侯", "令狐", "皇甫", "独孤")
TITLE_CUE = re.compile(r"\b(?:title|nickname|epithet|alias|moniker|known as|titled|sobriquet)\b", re.I)
HANGUL_RUN = re.compile(r"[가-힣]+")
HAN_RUN = re.compile(r"[一-鿿㐀-䶿]+")


def _bare(raw: str) -> str:
    return re.sub(r"[(（\[【].*?[)）\]】]", "", raw).strip()


SURNAME_RR = set("kang gang song park moon shin kim lee choi jung jeon yoon yun lim han seo oh min baek bae ryu yoo hong nam heo mok sim noh gong jang seok yang kwon gwon hwang ahn an cha joo ju woo koo gu ma won chun cheon bang ha kwak gwak".split())
TITLE_SUFFIX = set("마왕존성신제황선귀객협군룡봉의독검권도괴수")


def _syllables(pieces: list[str]) -> int:
    n = 0
    for x in pieces:
        parsed = hangul.parse_rr(x) or hangul.parse_rr(re.sub(r"(?<=[a-z])l(?=[aeiouy])", "r", x.lower()))
        if not parsed:
            return -1
        n += len(parsed)
    return n


PERSON_CUE = re.compile(r"\b(?:he|she|his|her|him|disciple|monk|nun|boy|girl|young man|young woman|commander|"
                        r"bandit|servant|villager|merchant|swordsman|swordswoman|warrior|guard|soldier|child|"
                        r"person|man|woman|character)\b", re.I)


def _described_person(e: GlossaryEntry) -> bool:
    """The description describes a person, and does not call the entry a title, nickname or epithet."""
    d = e.description or ""
    return bool(PERSON_CUE.search(d)) and not TITLE_CUE.search(d)


def _spelled_name(e: GlossaryEntry, lang: str, titles_too: bool = False) -> bool:
    """One Latin syllable per Hangul syllable (현수 = Hyeon-su, 방이남 = Bang Yi-nam): a spelled-out personal name."""
    if lang != "ko":
        return False
    raw = _bare(e.raw)
    run = HANGUL_RUN.findall(raw)
    pieces = [x for x in re.split(r"[\s\-]+", e.target.strip()) if x]
    return (len(run) == 1 and " " not in raw and 2 <= len(run[0]) <= 4 and _syllables(pieces) == len(run[0])
            and all(x.isalpha() and x.isascii() and (x[0].isupper() or x.islower()) for x in pieces)
            and (titles_too or not (len(run[0]) == 2 and run[0][-1] in TITLE_SUFFIX)))


def person_shaped(e: GlossaryEntry, lang: str) -> bool:
    """A character entry that looks like a person's own name (surname + given name, both romanized, no English word in
    it), so it is left alone. Titles and epithets (Geomma, Golden Heaven Divine Sword Ma Heuk-rang) are not."""
    raw = _bare(e.raw)
    if lang == "ko":
        run = HANGUL_RUN.findall(raw)
        pieces = [x for x in re.split(r"[\s\-]+", e.target.strip()) if x]
        if (len(run) == 1 and " " not in raw and 2 <= len(run[0]) <= 4 and _syllables(pieces) == len(run[0])
                and all(x.isalpha() and x.isascii() and x[0].isupper() or x.isalpha() and x.isascii() and x.islower() for x in pieces)
                and not (len(run[0]) == 2 and run[0][-1] in TITLE_SUFFIX)):
            return True                 # one Latin syllable per Hangul syllable: a spelled-out personal name
    toks = _latin_words(e.target)
    if not toks or any(len(t) >= 4 and is_english(t.lower()) and t.lower() not in SURNAME_RR and not hangul.looks_like_rr(t.lower()) for t in toks) \
            or not all(t[0].isupper() for t in toks):
        return False
    if lang == "ko":
        runs = HANGUL_RUN.findall(raw)
        if len(runs) != 1 or " " in raw or not 2 <= len(runs[0]) <= 5:
            return False
        r = runs[0]
        if len(toks) == 1 and len(r) == 2 and r[-1] in TITLE_SUFFIX:
            return False
        return True
    runs = HAN_RUN.findall(raw)
    if len(runs) != 1 or " " in raw or not 2 <= len(runs[0]) <= 5:
        return False
    r = runs[0]
    return r.startswith(ZH_SURNAMES2) or (r[0] in ZH_SURNAMES and len(toks) >= 2)


def is_title(e: GlossaryEntry, lang: str) -> bool:
    """A character entry that is probably a title, epithet or nickname (Geomma), not a name."""
    if _described_person(e) and _spelled_name(e, lang, titles_too=True):
        return False                      # a described person with a spelled-out name (Mun-do, Tae-su)
    return not person_shaped(e, lang)


@dataclass
class Options:
    scope: str = "thorough"        # romanized: entries that clearly romanize the source; thorough: any non-English word
    places: str = "translate"            # keep: a place's own name stays, its generic words are translated; translate
    people: str = "titles"          # titles: character entries that look like titles / epithets are included; names
                                    # are never changed; "none": character entries are left out entirely
    context: object = None          # rawcontext.RawContext: the raw novel, shown to the AI around each entry


def _project(entries, lang: str) -> Project:
    kb = Knowledge("/nonexistent/knowledge.json", learn=False)
    rl = RomanList(None, lang=lang)
    kb.roman_list = rl
    return Project(name="glossary", lang=lang, chapters=[], glossary=entries, ignore=set(), knowledge=kb,
                   romanizations=rl)


def _latin_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'’\-]*", text)


PINYIN_ONLY = re.compile(r"^[xq]|[aeiou][xq]|zh|ian|uan|iao|ao|ou|ai|ei|ong$")      # spellings Korean romanization does not have
STYLE_COMPOUNDS = set("""taijiquan taichichuan baguazhang xingyiquan bajiquan piguaquan yiquan changquan nanquan
    qigong wushu gongfu sanda sanshou""".split())
KOREAN_SPELLING = re.compile(r"oo|ee|woo|hyu|ryu|^kw|^gw|ssi$|ae$|eo|eu|ui$")    # informal Korean spellings (Poong, Hyuk, Sangwoo)


def _source_match(word: str, raw: str, lang: str) -> str | None:
    """'strict', 'lenient' or None: how well the Latin word spells out some stretch of the Hangul in the source
    (Mok <- 목 strict, Asura <- 아수라 strict, Anhui <- 안휘 lenient, Gansu <- 감숙 none)."""
    if lang != "ko":
        return None
    t = re.sub(r"[^a-z]", "", word.lower())
    best = None
    for run in HANGUL_RUN.findall(raw):
        for i in range(len(run)):
            for j in range(i + 1, min(len(run), i + 6) + 1):
                level = hangul.match_level(t, run[i:j])
                if level == "strict":
                    return "strict"
                best = best or level
    return best


def classify_word(word: str, raw: str, lang: str) -> str:
    """What a Latin word in a glossary translation is, judged by the word and by its source, not by a list:
      english    real English: Peerless, Entrails, Severing (the lexicon lacks them but their form is English)
      attested   English text prints it although it is not everyday English: Sanskrit and Buddhist loanwords
                 (Mahayana, Asura, Tathagata, Sutra), plants (Ginseng), and the pinyin of real Chinese places
                 (Gansu, Hubei, Jiangnan). It is in the word-frequency list and is not a Korean spelling of the
                 source: it does not match it (Gansu / 감숙), matches only loosely and is common (Anhui / 안휘), or
                 matches a long multi-syllable word without Korean-only vowels (Asura / 아수라); Hyeon, Seong and
                 Hyang match one Korean syllable and stay romanizations
      korean     spells out the source in Korean romanization (Mok, Cheonpae, Maheegisin)
      pinyin     pinyin-shaped and unattested (Qingyun, Longzhong): a Chinese spelling of a Korean-source term
      foreign    a long word that is neither Korean nor Chinese syllables (Sanskrit, Latin, Tibetan): not a romanization
      unknown    anything else that is not English
    Only korean, pinyin and unknown are candidates."""
    w = re.sub(r"['’]s$", "", word).lower()
    if len(w) <= 2 or w == "s":
        return "english"
    if english_by_form(w):
        return "english"
    if w in STYLE_COMPOUNDS:
        return "unknown"                    # Taijiquan, Baguazhang ...: never approved on their own (v5 policy)
    z = zipf(w) or 0.0
    match = _source_match(w, raw, lang)
    digraph = hangul.looks_like_rr(w) or bool(KOREAN_SPELLING.search(w))
    syllables = len(hangul.parse_rr(w) or ())
    pinyin_only = bool(re.match(r"[xq]|.*zh", w))                    # letters Korean romanization never uses
    if match == "strict" and syllables >= 2 and z >= 3.0 and not digraph:
        return "english"                                              # Lama: a common word that is also a transliteration
    if not digraph and ((match is None and z >= 1.0 and (len(w) >= 5 or not pinyin_only))
                        or (match == "lenient" and z >= 2.0)
                        or (match == "strict" and syllables >= 3 and z >= 1.0)):
        return "english" if z >= 3.0 and match is None else "attested"
    if is_english(w) and match is None:
        return "english"
    if match is None and pinyin.looks_like_pinyin(w) and (PINYIN_ONLY.search(w) or not hangul.parse_rr(w)):
        return "pinyin"
    if hangul.parse_rr(w):
        return "korean"
    if pinyin.looks_like_pinyin(w):
        return "pinyin"
    if len(w) >= 6 and match is None:
        return "foreign"             # not a Korean or Chinese syllable sequence (Vajras, Sexagenary, Atractylodes)
    return "unknown"


def _word_class(word: str, raw: str, lang: str) -> str:
    parts = [x for x in word.split("-") if x] or [word]
    classes = [classify_word(x, raw, lang) for x in parts]
    return next((k for k in classes if k in ("korean", "pinyin", "unknown")), classes[0])


def _foreign(word: str, raw: str = "", lang: str = "ko") -> bool:
    parts = [x for x in re.split(r"[-]", word) if x] or [word]
    return any(classify_word(x, raw, lang) in ("korean", "pinyin", "unknown") for x in parts)


def _foreign_old(word: str) -> bool:
    """A word that is not English AND is shaped like a romanization (Korean RR or pinyin syllables): Peerless,
    Entrails and Severing are English the dictionary lacks, not romanizations."""
    for part in re.split(r"[-’']", word):
        w = part.lower()
        if len(w) <= 2 or w == "s" or is_english(w) or english_by_form(w):
            continue
        if hangul.parse_rr(w) or pinyin.looks_like_pinyin(w):
            return True
    return False


PLACE_WORDS = {"province", "prefecture", "county", "mountain", "mountains", "mount", "branch", "palace", "river", "region",
               "island", "lake", "valley", "pass", "city", "fortress", "plain", "plains", "temple", "range", "peak", "fort", "port",
               "harbor", "tribe", "desert", "slope", "cave", "cliff", "village", "town", "area", "gorge", "ridge", "hill",
               "forest", "pass"}
CLAN_WORDS = {"clan", "family", "estate", "manor", "mansion", "villa", "residence", "household"}


def _in_target(word: str, target: str) -> bool:
    base = re.sub(r"['’]s$", "", word).lower()
    return any(base == re.sub(r"['’]s$", "", t).lower() or base in t.lower().split("-") for t in _latin_words(target))


def _clan_span(target: str) -> set[str]:
    """The surname(s) in front of Clan / Family (Baekri Clan, Dangsan Iron Family, Capital Gongsun Clan): a family
    name stays romanized, so only this span is exempt - never the rest of the entry."""
    toks = re.findall(r"[A-Za-z'’\-]+", target)
    for i, t in enumerate(toks):
        if t.lower() in CLAN_WORDS and i > 0:
            return {re.sub(r"['’]s$", "", x).lower() for x in toks[max(0, i - 2):i]}
    return set()


def _place_name(e: GlossaryEntry) -> bool:
    toks = re.findall(r"[A-Za-z'’\-]+", e.target)
    # a one-word English entry is not a place just for being one word (Nakgeom, Oryong, Noktuma are an epithet, a
    # group and a creature): it needs a place word in it, or to sit in the glossary's places section
    return bool(toks) and (toks[-1].lower() in PLACE_WORDS or toks[0].lower() in ("mount", "lake", "port") or
                           e.section == "places")


def _titled_person(e: GlossaryEntry, words: list[str]) -> bool:
    """A character whose title or epithet is already in English (Master Gonggong, Young Hero Seol): the romanized
    rest is the person's name, which stays. All-romanized entries (Mok Dae-ju, Heonwon Damcheong) are not."""
    outside = re.sub(r"[(（\[][^)）\]]*[)）\]]", " ", e.target)     # a gloss in brackets (Dark King) is not a title in front
    english = [t for t in _latin_words(outside) if t[:1].isupper() and not _source_match(t, e.raw, "ko") and not any(
        re.sub(r"['’]s$", "", w).lower() == t.lower() or t.lower() in w.lower().split("-") for w in words)
        and t.lower() not in PLACE_WORDS and (zipf(t.lower()) or 0) >= 3.5]
    return bool(english)


STRICT_HONORIFICS = {"사태": "elder nun", "존자": "venerable", "선인": "immortal"}


def _clan_stem(raw: str) -> str:
    """The family name in front of 세가 / 가문 / 가장 / 가의 / 가 (진마가문 -> 진마); '' when no word ends so."""
    for run in HANGUL_RUN.findall(_bare(raw)):
        for suffix in ("세가", "가문", "가장", "가의", "가"):
            if run.endswith(suffix) and len(run) > len(suffix):
                return run[:-len(suffix)]
    return ""


def _entity_filter(e: GlossaryEntry, words: list[str], classes: list[str], why: dict | None = None,
                   places: str = "translate", by_raw: dict | None = None) -> list[str]:
    """Drop the words that are an exempt span of this entry (a surname before Clan, a real Chinese place in
    pinyin, the name in a titled person); the rest of the entry is still judged."""
    clan = _clan_span(e.target)
    out = []
    inconsistent = False
    for w, k in zip(words, classes):
        base = re.sub(r"['’]s$", "", w).lower()
        reason = ""
        raw_words = _bare(e.raw).split()
        tgt_words = re.findall(r"[A-Za-z'’\-]+", e.target)
        stem = _clan_stem(e.raw)
        stem_target = (by_raw or {}).get(stem, "") if stem else ""
        if clan and base in clan and stem_target and base not in stem_target.lower() and not CJK_RE.search(stem_target):
            out.append(w)                  # 진마 = True Demon elsewhere, so Jinma Family should be True Demon Family
            inconsistent = True
            continue
        if w.endswith(("'s", "’s")) and w[:1].isupper():
            reason = "a possessive: a person's or family name"
        elif len(raw_words) >= 2 and len(raw_words[0]) == 1 and tgt_words and base == re.sub(r"['’]s$", "", tgt_words[0]).lower():
            reason = "a surname in front of a title"
        elif clan and base in clan:
            reason = "a family name before Clan / Family stays romanized"
        elif k == "pinyin" and _place_name(e) and not e.is_character:
            reason = "a Chinese place in pinyin"
        elif places == "keep" and _place_name(e) and not e.is_character:
            reason = "a specific place name is kept (Places option)"
        if reason:
            if why is not None:
                why[w] = reason
            continue
        out.append(w)
    if e.is_character and out:
        wrong_honorific = any(h in e.raw and eng not in e.target.lower() for h, eng in STRICT_HONORIFICS.items())
        if not wrong_honorific and not inconsistent and _titled_person(e, out):
            if why is not None:
                why.update({w: "the person's name; the title is already English" for w in out})
            return []
        if wrong_honorific:
            return out
    return out


def candidates(entries: list[GlossaryEntry], lang: str, opts: Options | None = None,
               skipped: list | None = None) -> list[dict]:
    """[{entry, words, why}] - the entries to send to the AI, by raw name. skipped (a list) collects what was left
    out and why: [{entry, words, reason}], so a scan can be audited."""
    opts = opts or Options()
    project = _project(entries, lang)
    kb = project.knowledge
    found: dict[int, dict] = {}
    by_raw = {_bare(x.raw): x.target for x in entries if x.target}
    for f in romanized_glossary(project):
        c = found.setdefault(id(f["entry"]), {"entry": f["entry"], "words": [], "why": []})
        if f["word"] not in c["words"]:
            c["words"].append(f["word"])
            c["why"].append(f["why"])
    if opts.scope == "thorough":
        for e in entries:
            if e.mode == "allow" or id(e) in found:
                continue
            words = [w for w in _latin_words(e.target) if len(w) > 2 and _foreign(w, e.raw, lang)
                     and kb.status(re.sub(r"['’]s$", "", w).lower()) != "accepted"]
            if words:
                found[id(e)] = {"entry": e, "words": words, "why": ["a word that is not English"]}
    out = []
    for c in found.values():
        e = c["entry"]
        if e.mode == "allow":
            continue
        reasons: dict[str, str] = {}
        if not e.is_character and _described_person(e) and _spelled_name(e, lang, titles_too=True):
            if skipped is not None:
                skipped.append({"entry": e, "words": list(c["words"]),
                                "reason": "a person's own name (the description describes a person)"})
            continue
        kept = []
        for w in c["words"]:
            if not _in_target(w, e.target):
                continue
            base = re.sub(r"['’]s$", "", w).lower()
            if kb.status(base) == "accepted":
                reasons[w] = "on the approved-names list"
            elif not _foreign(w, e.raw, lang):
                reasons[w] = "English word or established loanword"
            else:
                kept.append(w)
        classes = [_word_class(w, e.raw, lang) for w in kept]
        kept2 = _entity_filter(e, kept, classes, reasons, opts.places, by_raw)
        if not kept2:
            if skipped is not None and reasons:
                skipped.append({"entry": e, "words": list(reasons), "reason": "; ".join(dict.fromkeys(reasons.values()))})
            continue            # every flagged word is English, a loanword, a real place, a surname or a titled person's name
        c["why"] = [y for w, y in zip(c["words"], c["why"]) if w in kept2]
        c["words"] = kept2
        c["classes"] = [k for w, k in zip(kept, classes) if w in kept2]
        if e.is_character and (opts.people == "none" or not is_title(e, lang)):
            continue
        out.append(c)
    out.sort(key=lambda c: (c["entry"].raw, c["entry"].line))
    return out


def _chunks(raw: str, lang: str) -> set[str]:
    runs = (HANGUL_RUN if lang == "ko" else HAN_RUN).findall(_bare(raw))
    return {r[i:i + 2] for r in runs for i in range(len(r) - 1)}


def _related(items: list[dict], entries: list[GlossaryEntry], lang: str, flagged: set[int]) -> dict[int, list[GlossaryEntry]]:
    """For each candidate, other entries that share two source syllables: their English tells which word to use."""
    index: dict[str, list[GlossaryEntry]] = {}
    for e in entries:
        for ch in _chunks(e.raw, lang):
            index.setdefault(ch, []).append(e)
    out = {}
    for it in items:
        e = it["entry"]
        score: dict[int, tuple[int, GlossaryEntry]] = {}
        for ch in _chunks(e.raw, lang):
            rows = index.get(ch, [])
            if len(rows) > 60:
                continue
            for o in rows:
                if o is not e and o.target and not CJK_RE.search(o.target):
                    n = score.get(id(o), (0, o))[0] + 1
                    score[id(o)] = (n, o)
        ranked = sorted(score.values(), key=lambda t: (id(t[1]) in flagged, -t[0], t[1].raw))
        out[id(e)] = [o for _, o in ranked[:4]]
    return out


def _user(batch: list[dict], examples: list[GlossaryEntry], related: dict, opts: Options) -> str:
    parts = []
    if examples:
        parts.append("Example entries that are already fine:\n" + "\n".join(f"- {e.raw} = {e.target}" for e in examples))
    if opts.places == "translate":
        parts.append("Place names: translate EVERY place name by the meaning of its Hanja (Gayang Pavilion = Fair Sun Pavilion, "
                     "Mount Oji = Five Branch Mountain). Never answer keep for a place, sect, hall, mountain, village, inn or "
                     "prefecture: when you are unsure of the Hanja, give your best rendering and set sure to false. Only a "
                     "person's name, a clan surname, a real Chinese province or city (Zhejiang, Wushan) and a Sanskrit name stay.")
    else:
        parts.append("Place names: keep the name of a specific place, translate only its generic word.")
    lines = []
    for it in batch:
        e = it["entry"]
        kind = "character" if e.is_character else (e.section or "term")
        line = f"[{it['id']}] {e.raw} = {e.target}  ({kind}; romanized: {', '.join(f'{w} [{k}]' for w, k in zip(it['words'], it.get('classes') or [''] * len(it['words'])))})"
        if e.description:
            line += f"\n    description: {e.description[:300]}"
        rel = related.get(id(e)) or []
        if rel:
            line += "\n    related: " + "; ".join(f"{o.raw} = {o.target}" for o in rel)
        if opts.context:
            line += opts.context.lines(e.raw)
        lines.append(line)
    parts.append("Entries to check:\n" + "\n".join(lines))
    if opts.context:
        parts.insert(0, rawcontext.GUIDE.strip())
    return "\n\n".join(parts)


def policy_fixes(entries: list[GlossaryEntry], lang: str) -> list[dict]:
    """Fixes from your romanization list, no AI: Dang -> Tang, Nangong -> Namgung, Zhuge -> Jegal, Cheonma ->
    Heavenly Demon, Geom Qi -> Sword Qi. Every glossary entry is checked (also a person's name: a clan spelling is
    a rule, not a guess); only the word the list names is replaced."""
    rl = RomanList(None, create=False, lang=lang)
    out = []
    for e in entries:
        if e.mode == "allow" or not e.target or CJK_RE.search(e.target):
            continue
        new, notes = e.target, []
        person = e.is_character and person_shaped(e, lang)          # a person's name: only the clan-spelling rules
        for a, b, text, row in sorted(rl.find(e.target, lang, e.raw), key=lambda h: -h[0]):
            if person and "clan" not in row.note.lower():
                continue
            if row.policy == "translate" and row.english and text != row.english[0]:
                new = new[:a] + row.english[0] + new[b:]
                notes.append(f"{text} -> {row.english[0]}")
        if new != e.target:
            out.append({"entry": e, "new": new, "reason": "your romanization list: " + ", ".join(reversed(notes))})
    return out


def _policy_proposal(fix: dict) -> dict:
    e = fix["entry"]
    return {"id": f"P{e.line}", "line": e.line, "raw": e.raw, "old": e.target, "section": e.section,
            "description": e.description[:200], "words": [], "new": clean_translation(fix["new"]), "action": "fix",
            "kind": "person" if e.is_character else "term", "sure": True, "reason": fix["reason"], "apply": True}


def _split_policy(entries, cands: list[dict], lang: str) -> tuple[list[dict], list[dict]]:
    """(candidates the AI still has to see, fixes the romanization list already made)."""
    policy = {id(f["entry"]): f for f in policy_fixes(entries, lang)}
    keep = [c for c in cands if id(c["entry"]) not in policy
            or any(_foreign(w, c["entry"].raw) for w in _latin_words(policy[id(c["entry"])]["new"]))]
    kept = {id(c["entry"]) for c in keep}
    return keep, [f for k, f in policy.items() if k not in kept]


def clean_translation(new: str) -> str:
    """No doubled brackets: 'Shadowless Great Derivation Art (Shadowless Great Derivation Art)' is one copy."""
    m = re.match(r"^(.*?)\s*[(（]\s*(.+?)\s*[)）]$", new)
    if m and m.group(1).strip().casefold() == m.group(2).strip().casefold():
        return m.group(1).strip()
    return new


def _proposal(it: dict, r: dict | None) -> dict:
    e = it["entry"]
    base = {"id": it["id"], "line": e.line, "raw": e.raw, "old": e.target, "section": e.section,
            "description": e.description[:200], "words": it["words"], "new": "", "action": "none", "kind": "",
            "sure": False, "reason": "no answer from the AI", "apply": False}
    if not r:
        return base
    action = str(r.get("action", "")).lower()
    new = clean_translation(re.sub(r"\s+", " ", str(r.get("translation", ""))).strip())
    kind = str(r.get("kind", "")).lower()
    sure = r.get("sure") is not False and str(r.get("sure", "true")).lower() != "false"
    base.update(action=action if action in ("keep", "fix") else "none", kind=kind if kind in KINDS else "other",
                sure=sure, reason=str(r.get("reason", "")).strip())
    if base["action"] == "fix":
        if not new or new == e.target or CJK_RE.search(new):
            base.update(action="keep", reason=base["reason"] or "no usable translation")
        else:
            base.update(new=new, apply=sure)
    return base


def run(entries: list[GlossaryEntry], lang: str, cfg: AIConfig, opts: Options | None = None) -> tuple[list[dict], dict]:
    """(proposals, stats). With cfg.dry_run only the number of entries and requests is reported."""
    from . import progress
    opts = opts or Options()
    cfg.resolve()
    cands = candidates(entries, lang, opts)
    cands, done_by_policy = _split_policy(entries, cands, lang)
    for n, c in enumerate(cands, 1):
        c["id"] = str(n)
    batches = [cands[i:i + BATCH] for i in range(0, len(cands), BATCH)]
    stats = {"entries": len(entries), "candidates": len(cands), "requests": len(batches), "policy": len(done_by_policy)}
    print(f"Glossary: {len(entries)} entries, {len(cands)} to translate in {len(batches)} request(s), model {cfg.model}.",
          file=sys.stderr)
    fixed = [_policy_proposal(f) for f in done_by_policy]
    if done_by_policy:
        print(f"  {len(done_by_policy)} entries fixed by your romanization list (Dang -> Tang ...), no AI needed.", file=sys.stderr)
    if cfg.dry_run or not cands:
        return ([] if cfg.dry_run else fixed), stats
    require_key(cfg)
    flagged = {id(c["entry"]) for c in cands}
    related = _related(cands, entries, lang, flagged)
    examples = [e for e in entries if id(e) not in flagged and not e.is_character and e.target
                and not CJK_RE.search(e.target) and e.section not in ("characters",)][:15]
    system = prompts.render("glossary_translate", lang, cfg.style_guide, cfg.prompts_dir) + "\n\n" + FORMAT
    client = _Client(cfg)
    answers: dict[str, dict] = {}

    def work(batch):
        got, todo = {}, batch
        for _ in range(3):
            content, _ = client.chat(system, _user(todo, examples, related, opts), "glossary translate")
            wanted = {it["id"] for it in todo}
            for r in _parse(content):
                rid = str(r.get("id", "")).strip("[] ")
                if rid in wanted:
                    got[rid] = r
            todo = [it for it in batch if it["id"] not in got]
            if not todo:
                break
        return got

    stopped = ""
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        futures = [pool.submit(work, b) for b in batches]
        progress.report("Glossary", 0, len(batches))
        for done, fut in enumerate(as_completed(futures), 1):
            if progress.stop_requested():
                for other in futures:
                    other.cancel()
            try:
                answers.update(fut.result())
            except (RuntimeError, CancelledError) as e:
                stopped = stopped or str(e) or "stopped"
            progress.report("Glossary", done, len(batches))
    if stopped:
        print(f"  Glossary stopped ({stopped}): using the {len(answers)} answer(s) received", file=sys.stderr)
    proposals = fixed + [_proposal(c, answers.get(c["id"])) for c in cands]
    stats.update(fixes=sum(p["action"] == "fix" for p in proposals), sure=sum(p["apply"] for p in proposals),
                 unsure=sum(p["action"] == "fix" and not p["apply"] for p in proposals),
                 kept=sum(p["action"] == "keep" for p in proposals))
    return proposals, stats


def save_proposals(path: Path, glossary: str | Path, lang: str, proposals: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"glossary": str(glossary), "lang": lang, "proposals": proposals},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_proposals(path: Path) -> tuple[str, list[dict]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["glossary"], data["proposals"]


def write_changes(path: Path, proposals: list[dict]) -> Path:
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["line", "raw", "old translation", "new translation", "decision", "kind", "sure", "reason"])
        for p in sorted(proposals, key=lambda p: p["line"]):
            decision = ("applied" if p["apply"] else "fix not applied (unsure)") if p["action"] == "fix" else \
                ("kept" if p["action"] == "keep" else "no answer")
            w.writerow([p["line"], p["raw"], p["old"], p["new"], decision, p["kind"], "yes" if p["sure"] else "no",
                        p["reason"]])
    return Path(path)


def apply(glossary: str | Path, proposals: list[dict], out_path: Path | None = None,
          out_dir: Path | None = None) -> tuple[Path, int, list[str]]:
    """Write the glossary with every proposal whose "apply" is true (its "new" may have been edited). Returns
    (file, how many were written, problems). The written file is read back to check each change landed."""
    glossary = Path(glossary)
    by_line = {e.line: e for e in load_glossary(glossary)}
    changes = []
    for p in proposals:
        e = by_line.get(p["line"])
        new = str(p.get("new", "")).strip()
        if p.get("apply") and new and e is not None and e.raw == p["raw"] and new != e.target:
            changes.append({"entry": e, "old": e.target, "new": new, "reason": p.get("reason", ""), "words": []})
    out_dir = Path(out_dir or glossary.parent)
    out, _ = write_fixed(glossary, changes, out_dir, out_path=out_path, log=False)
    after = {(e.line, e.raw): e.target for e in load_glossary(out)}
    problems = [f"line {c['entry'].line} {c['entry'].raw}: not written (unusual file layout)"
                for c in changes if after.get((c["entry"].line, c["entry"].raw)) != c["new"]]
    return out, len(changes) - len(problems), problems


PART = 90          # entries per ChatGPT file (three requests' worth)


def write_scan_report(out_dir: Path, glossary: str | Path, entries: list[GlossaryEntry], lang: str, cfg: AIConfig,
                      opts: Options) -> tuple[int, int]:
    """Scan only, no AI: glossary_scan.csv (every candidate) and glossary_scan_partNN.md files, each one a complete
    ChatGPT message (the instructions, then the entries with their descriptions and related entries). Returns
    (candidates, files)."""
    skipped: list = []
    cands, by_policy = _split_policy(entries, candidates(entries, lang, opts, skipped), lang)
    for n, c in enumerate(cands, 1):
        c["id"] = str(n)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "glossary_scan_skipped.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["line", "raw", "current translation", "words left alone", "why"])
        for sk in sorted(skipped, key=lambda x: x["entry"].line):
            w.writerow([sk["entry"].line, sk["entry"].raw, sk["entry"].target, ", ".join(sk["words"]), sk["reason"]])
    with (out_dir / "glossary_policy_fixes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["line", "raw", "current translation", "new translation", "rule"])
        for fx in by_policy:
            w.writerow([fx["entry"].line, fx["entry"].raw, fx["entry"].target, fx["new"], fx["reason"]])
    flagged = {id(c["entry"]) for c in cands}
    related = _related(cands, entries, lang, flagged)
    examples = [e for e in entries if id(e) not in flagged and not e.is_character and e.target
                and not CJK_RE.search(e.target) and e.section not in ("characters",)][:15]
    with (out_dir / "glossary_scan.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "line", "raw", "current translation", "kind", "non-English words", "word class", "why", "description"])
        for c in cands:
            e = c["entry"]
            w.writerow([c["id"], e.line, e.raw, e.target, "character" if e.is_character else (e.section or "term"),
                        ", ".join(c["words"]), ", ".join(c.get("classes") or []),
                        "; ".join(dict.fromkeys(c["why"])), (e.description or "")[:300]])
    system = prompts.render("glossary_translate", lang, cfg.style_guide, cfg.prompts_dir) + "\n\n" + FORMAT
    parts = [cands[i:i + PART] for i in range(0, len(cands), PART)]
    for n, part in enumerate(parts, 1):
        body = [f"# Glossary check - part {n} of {len(parts)}", "", "## Instructions (same for every part)", "", system, "",
                "Answer for every entry below. If the reply would be too long, answer the first half, then I will say "
                "\"continue\".", ""]
        for i in range(0, len(part), BATCH):
            body += [f"## Request {i // BATCH + 1}", "", _user(part[i:i + BATCH], examples, related, opts), ""]
        (out_dir / f"glossary_scan_part{n:02d}.md").write_text("\n".join(body), encoding="utf-8")
    return len(cands), len(parts)


DETECT_BATCH = 80
DETECT_PROBLEMS = ("romanized", "untranslated_title", "inconsistent", "wrong_type", "mistranslation", "partial", "spelling")
ROMANIZATION_PROBLEMS = ("romanized", "untranslated_title", "partial", "spelling")
FOUND = {"both": 0, "ai": 1, "rules-exempt-ai-flags": 2, "rules": 3, "rules-ai-says-fine": 4}      # sort order of the report


def rule_findings(entries: list[GlossaryEntry], lang: str, opts: Options) -> dict[int, dict]:
    """What the spelling scanner knows, by entry line, free: {line: {entry, kind, note, words, classes, new}} with kind
    'list' (your romanization list has a fix), 'flagged' (a word that is romanized) or 'exempt' (a word it judged to be a
    name, a place, a surname or a loanword, with the reason)."""
    skipped: list = []
    cands = candidates(entries, lang, opts, skipped)
    cands, by_policy = _split_policy(entries, cands, lang)
    out: dict[int, dict] = {}
    for sk in skipped:
        e = sk["entry"]
        out[e.line] = {"entry": e, "kind": "exempt", "note": f"exempt: {', '.join(sk['words'])} ({sk['reason']})",
                       "words": sk["words"], "classes": [], "new": ""}
    for c in cands:
        e = c["entry"]
        shown = ", ".join(f"{w} [{k}]" for w, k in zip(c["words"], c.get("classes") or [""] * len(c["words"])))
        out[e.line] = {"entry": e, "kind": "flagged", "note": f"flagged: {shown}", "words": c["words"],
                       "classes": c.get("classes") or [], "new": ""}
    for fx in policy_fixes(entries, lang):
        e = fx["entry"]
        out[e.line] = {"entry": e, "kind": "list", "note": f"{fx['reason']} (would become {fx['new']})", "words": [],
                       "classes": [], "new": fx["new"]}
    return out


def merge_detection(rules: dict[int, dict], ai: dict[int, dict], asked: set[int] | None = None) -> list[dict]:
    """One report from both detectors. found_by: both (the scanner and the AI agree), ai (only the AI), rules (only the
    scanner - the AI was not asked or has no objection), rules-ai-says-fine (the scanner flagged it and the AI disputes it),
    rules-exempt-ai-flags (the scanner exempted a word, the AI says it is a problem)."""
    rows = []
    for line in sorted(set(rules) | set(ai)):
        r, a = rules.get(line), ai.get(line)
        entry = (r or a)["entry"]
        base = {"line": line, "raw": entry.raw, "target": entry.target, "words": "", "scanner": r["note"] if r else "",
                "problem": "", "reason": "", "confidence": "", "found_by": "", "description": (entry.description or "")[:200],
                "votes": (f"{a['votes']}/{a['passes']}" if a and a.get("passes", 1) > 1 else "")}
        fine = bool(a and a["problem"] == "fine")
        if r and r["kind"] == "list":
            base.update(found_by="both" if a and not fine else "rules", problem="romanized", words=r["note"].split(":")[-1],
                        reason=(a["reason"] if a and not fine else r["note"]), confidence="high")
        elif r and r["kind"] == "flagged":
            if a and not fine:
                base.update(found_by="both", problem=a["problem"], words=a["words"] or ", ".join(r["words"]),
                            reason=a["reason"], confidence="high" if a["confidence"] != "low" else "medium")
            elif fine:
                base.update(found_by="rules-ai-says-fine", problem="romanized", words=", ".join(r["words"]),
                            reason=f"AI disagrees: {a['reason']}", confidence="low")
            else:
                base.update(found_by="rules", problem="romanized", words=", ".join(r["words"]),
                            reason=r["note"], confidence="medium" if asked is None or line not in asked else "low")
        elif a and not fine:
            exempt = bool(r and r["kind"] == "exempt")
            base.update(found_by="rules-exempt-ai-flags" if exempt else "ai", problem=a["problem"], words=a["words"],
                        reason=a["reason"] + (f" (the scanner had exempted: {r['note']})" if exempt else ""),
                        confidence="medium" if exempt and a["confidence"] == "high" else a["confidence"])
        else:
            continue
        base["check"] = ""
        if base["problem"] in ("mistranslation", "wrong_type") and HAN_RUN.search(base["reason"]) and \
                not HAN_RUN.search(entry.raw + " " + (entry.description or "")):
            # the AI quotes Chinese characters (Hanja) that neither the entry nor its description has: it guessed which
            # characters the Korean sound stands for, so the claim cannot be trusted
            base["check"] = UNVERIFIED
            base["confidence"] = {"high": "medium", "medium": "low"}.get(base["confidence"], base["confidence"])
        rows.append(base)
    rows.sort(key=lambda x: (FOUND.get(x["found_by"], 9), bool(x["check"]), -_votes(x), x["line"]))
    return rows


UNVERIFIED = "unverified: Hanja not in your glossary"


def _votes(row: dict) -> int:
    """How many reading passes flagged the entry ('3/3' -> 3; one pass -> 0)."""
    head = str(row.get("votes", "")).split("/")[0]
    return int(head) if head.isdigit() else 0


def _approved_spelling(e: GlossaryEntry, words: str) -> bool:
    """A 'spelling' flag on an entry that already spells the name the approved way: Namgung Family when other entries
    say Namgoong is not a problem of this entry."""
    rl = RomanList(None, create=False)
    tokens = [t for t in _latin_words(e.target) if len(t) > 2]
    named = [t for t in tokens if any(norm_word(t) == norm_word(x) for x in re.split(r"[/,]", words) if x.strip())]
    return bool(named) and all(rl.status(t) == "accepted" for t in named)


def norm_word(w: str) -> str:
    return re.sub(r"[^a-z]", "", w.lower())


def detect(entries: list[GlossaryEntry], lang: str, cfg: AIConfig, opts: Options, every_entry: bool = False,
           passes: int = 1, meaning: bool = False) -> tuple[list[dict], dict]:
    """Rules and AI detect together (no fixes). The scanner runs first, free; the AI then reads the entries WITH the
    scanner's verdict as evidence and confirms, disputes or adds what rules cannot see (meaning, a missing title,
    inconsistent renderings, the wrong kind of thing). Returns (merged rows, stats)."""
    from . import progress
    cfg.resolve()
    rules = rule_findings(entries, lang, opts)
    if every_entry:
        items = [{"entry": e} for e in entries if e.mode != "allow" and e.target]
        size = DETECT_BATCH
    else:                                              # the scanner's flags, its exemptions and your list's fixes
        items = [{"entry": r["entry"]} for r in sorted(rules.values(), key=lambda r: r["entry"].line)]
        size = BATCH
    for n, c in enumerate(items, 1):
        c["id"] = str(n)
    batches = [items[i:i + size] for i in range(0, len(items), size)]
    stats = {"entries": len(entries), "sent": len(items), "requests": len(batches),
             "rules_flagged": sum(r["kind"] != "exempt" for r in rules.values()),
             "rules_exempt": sum(r["kind"] == "exempt" for r in rules.values())}
    print(f"Glossary detect: the scanner flagged {stats['rules_flagged']} entries and exempted {stats['rules_exempt']}; "
          f"the AI reads {len(items)} in {len(batches)} request(s), model {cfg.model}.", file=sys.stderr)
    if cfg.dry_run:
        return [], stats
    ai: dict[int, dict] = {}
    asked: set[int] = set()
    if items:
        require_key(cfg)
        system = prompts.render("glossary_detect_full" if meaning else "glossary_detect", lang, cfg.style_guide, cfg.prompts_dir)
        client = _Client(cfg)

        options = ("Options chosen by the user: " + (
            "place names are TRANSLATED by the meaning of their Hanja (Hwangdeok County, Mount Seolgak and Cheongmyeong Bridge "
            "are problems unless the place has an established English form such as Beijing, Hunan or the Gobi); only a person's "
            "name, a clan surname and a real place with an established English form stay."
            if opts.places == "translate" else
            "the name of a specific place stays romanized (Mount Seolgak is fine); only its generic word (Mountain, County, "
            "Port) must be English.") + "\n\n")

        def user(batch):
            lines = []
            for it in batch:
                e = it["entry"]
                kind = "character" if e.is_character else (e.section or "term")
                line = f"[{it['id']}] {e.raw} = {e.target}  ({kind})"
                note = rules.get(e.line, {}).get("note")
                if note:
                    line += f"  rules: {note}"
                if e.description and (not every_entry or e.is_character or note):
                    line += f"\n    description: {e.description[:200 if not every_entry else 90]}"
                if opts.context:
                    line += opts.context.lines(e.raw)
                lines.append(line)
            return (rawcontext.GUIDE if opts.context else "") + options + "Entries:\n" + "\n".join(lines)

        def work(batch):
            content, _ = client.chat(system, user(batch), "glossary detect")
            return _parse_flags(content)

        stopped = ""
        passes = max(1, int(passes))
        votes: dict[int, list[dict]] = {}
        total = len(batches) * passes
        finished = 0
        progress.report("Glossary", 0, total)
        for p_no in range(passes):
            order = list(items)
            if p_no:                                   # another pass: other neighbours, other batch edges, other misses
                random.Random(p_no * 7919).shuffle(order)
            for n, c in enumerate(order, 1):
                c["id"] = str(n)
            pass_batches = [order[i:i + size] for i in range(0, len(order), size)]
            by_id = {it["id"]: it for it in order}
            with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
                futures = [pool.submit(work, b) for b in pass_batches]
                for fut in as_completed(futures):
                    if progress.stop_requested():
                        for other in futures:
                            other.cancel()
                    try:
                        for f in fut.result():
                            it = by_id.get(str(f.get("id", "")).strip("[] "))
                            if not it:
                                continue
                            problem = str(f.get("problem", "")).lower()
                            if not meaning and problem not in ROMANIZATION_PROBLEMS and problem != "fine":
                                continue                  # romanization-only: meaning claims need the Hanja, so they are dropped
                            if problem == "spelling" and _approved_spelling(it["entry"], str(f.get("words", ""))):
                                continue                  # the entry already uses the spelling you approved (Tang, Namgung)
                            votes.setdefault(it["entry"].line, []).append({
                                "pass": p_no, "entry": it["entry"], "problem": "fine" if problem == "fine" else (
                                    problem if problem in DETECT_PROBLEMS else "other"),
                                "words": str(f.get("words", "")), "reason": str(f.get("reason", "")).strip(),
                                "confidence": str(f.get("confidence", "medium")).lower()})
                    except (RuntimeError, CancelledError) as e:
                        stopped = stopped or str(e) or "stopped"
                    finished += 1
                    progress.report("Glossary", finished, total)
        rank = {"high": 2, "medium": 1, "low": 0}
        for line, vs in votes.items():
            flags = [v for v in vs if v["problem"] != "fine"]
            best = max(flags, key=lambda v: rank.get(v["confidence"], 1)) if flags else vs[0]
            ai[line] = dict(best, votes=len({v["pass"] for v in flags}), passes=passes)    # distinct passes
        if stopped:
            print(f"  Glossary detect stopped ({stopped}): using the answers received", file=sys.stderr)
        asked = {it["entry"].line for it in items}
    rows = merge_detection(rules, ai, asked)
    stats.update(flagged=len(rows), **{k: sum(r["found_by"] == k for r in rows) for k in FOUND})
    return rows, stats


def _parse_flags(content: str) -> list[dict]:
    try:
        data = json.loads(re.search(r"\{.*\}", content, re.S).group(0))
    except (AttributeError, ValueError):
        return []
    flags = data.get("flags") if isinstance(data, dict) else None
    return [f for f in (flags or []) if isinstance(f, dict)]


def _stretch(word: str, raw: str) -> str:
    """The stretch of Hangul in raw that the Latin word spells (Mongsa <- 몽사), '' if none matches."""
    t = re.sub(r"[^a-z]", "", re.sub(r"['’]s$", "", word).lower())
    best, best_level = "", None
    for run in HANGUL_RUN.findall(_bare(raw)):
        for i in range(len(run)):
            for j in range(i + 1, min(len(run), i + 6) + 1):
                level = hangul.match_level(t, run[i:j])
                if level == "strict":
                    return run[i:j]
                if level and best_level is None:
                    best, best_level = run[i:j], level
    return best


HONORIFIC_ENGLISH = {"대사": "Great Master", "사태": "Elder Nun", "존자": "Venerable", "성존": "Holy Venerable", "선인": "Immortal",
                     "진인": "Daoist Master", "장로": "Elder", "문주": "Sect Leader", "전주": "Hall Master",
                     "당주": "Hall Master", "각주": "Pavilion Master", "방주": "Guild Leader", "가주": "Clan Head",
                     "궁주": "Palace Lord", "맹주": "Alliance Leader", "소협": "Young Hero", "대협": "Great Hero"}


WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'’\-]+$")


def known_romanization_rows(items: list[tuple[GlossaryEntry, list[str]]], lang: str = "ko", note: str = "") -> list[list[str]]:
    """Rows for your known-romanization list (romanization, variants, language, source, english, policy, note) from
    [(entry, romanized words)]: each word with the Hangul it spells, policy translate, used only when the source line
    has that Hangul (a word that is also a name elsewhere is not reported there). No English is ever attached: the same
    Hangul can mean different things (사신: four gods or four divine beasts), so a learned word is only flagged, never
    rewritten. Only clean words are listed (no punctuation, no fragments of a hyphenated word)."""
    rl = RomanList(None, create=False, lang=lang)
    seen: set[tuple[str, str]] = set()
    rows = []
    for e, words in items:
        for w in words:
            w = re.sub(r"['’]s$", "", w.strip())
            if not WORD_RE.match(w):
                continue                                          # "Dang -> Tang (would ...", "Juyeok),": not a word
            whole = w.replace("-", "")
            parts = [whole] if "-" in w and len(_stretch(whole, e.raw)) >= 2 else [x for x in w.split("-") if len(x) > 2]
            for part in parts:
                src = _stretch(part, e.raw)
                key = (part.lower(), src)
                if len(src) < 2 or key in seen or rl.status(part) == "accepted" or is_english(part.lower()):
                    continue                      # one syllable (Geum, Hwa) is a name as often as a word: not listed
                seen.add(key)
                rows.append([part, "", lang, src, "", "translate",
                             ("source context required: " + note).strip(": ")])
    return rows


def write_known_romanizations(path: Path, rows: list[list[str]]) -> Path:
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["romanization", "variants", "language", "source", "english", "policy", "note"])
        w.writerows(rows)
    return Path(path)


def write_detection(out_dir: Path, rows: list[dict], entries: list[GlossaryEntry] | None = None, lang: str = "ko"
                    ) -> tuple[Path, Path]:
    """glossary_detect.csv (sortable) and glossary_detect.md (paste it into another AI to fix them)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "glossary_detect.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["line", "raw", "current translation", "found by", "problem", "words", "reason", "confidence",
                    "ai passes that flagged it", "scanner said", "description", "check"])
        for r in rows:
            w.writerow([r["line"], r["raw"], r["target"], r["found_by"], r["problem"], r["words"], r["reason"],
                        r["confidence"], r["votes"], r["scanner"], r["description"], r.get("check", "")])
    md = ["# Glossary problems found (detection only)", "",
          "Fix each entry below. Keep person names; translate romanized words and titles; keep the same English for the same "
          "source word everywhere. Reply as a table: line | source | new English. 'both' = the spelling scanner and an AI "
          "agree; 'rules-ai-says-fine' entries are probably fine; 'unverified' means the AI quoted Chinese characters "
          "(Hanja) your glossary does not contain, so it guessed them - check those yourself.", ""]
    for r in rows:
        md.append(f"- line {r['line']}: {r['raw']} = {r['target']}  [{r['found_by']}, {r['problem']}, {r['confidence']}"
                  f"{', ' + r['check'] if r.get('check') else ''}] "
                  f"{r['words'] + ': ' if r['words'] else ''}{r['reason']}")
    md_path = out_dir / "glossary_detect.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    if entries is not None:                                   # the romanizations found, ready for your known list
        by_line = {e.line: e for e in entries}
        sure = [(by_line[r["line"]], [w.strip() for w in re.split(r"[,;]", r["words"]) if w.strip()])
                for r in rows if r["line"] in by_line and r["problem"] in ("romanized", "partial", "untranslated_title")
                and r["found_by"] in ("both", "ai", "rules-exempt-ai-flags") and "->" not in r["words"]
                and (r["found_by"] == "both" or r["confidence"] == "high")]
        write_known_romanizations(out_dir / "romanizations_found.csv", known_romanization_rows(sure, lang, "found in a glossary scan"))
    return csv_path, md_path


def run_file(path: str | Path, cfg: AIConfig, opts: Options, out_dir: Path, lang: str = "auto",
             detect_only: str = "", passes: int = 1, learn: bool = False, meaning: bool = False) -> int:
    """Command line action: find, ask the AI, write the three files."""
    path = Path(path)
    entries = load_glossary(path)
    if not entries:
        print(f"No glossary entries found in {path}", file=sys.stderr)
        return 1
    if lang == "auto":
        lang = detect_lang([e.raw for e in entries[:400]])
    if detect_only:
        try:
            rows, stats = detect(entries, lang, cfg, opts, every_entry=detect_only == "all", passes=passes, meaning=meaning)
        except RuntimeError as e:
            print(f"Glossary detect stopped: {e}", file=sys.stderr)
            return 1
        if cfg.dry_run:
            return 0
        csv_path, md_path = write_detection(out_dir, rows, entries, lang)
        print(f"Detected {len(rows)} problem entries ({stats.get('both', 0)} confirmed by both the scanner and the AI, "
              f"{stats.get('ai', 0)} only the AI, {stats.get('rules', 0)} only the scanner, "
              f"{stats.get('rules-ai-says-fine', 0)} where the AI disputes the scanner, "
              f"{stats.get('rules-exempt-ai-flags', 0)} where the AI disputes an exemption): {csv_path.name}, {md_path.name} "
              f"in {out_dir} (nothing was fixed)")
        if learn and (out_dir / "romanizations_found.csv").is_file():
            rl = RomanList(None, lang=lang)
            added, updated = rl.merge_file(out_dir / "romanizations_found.csv")
            print(f"Remembered: {added} new romanization(s) added to {rl.path.name} ({updated} already there). The glossary "
                  f"scan and the Romanization check know them from now on.")
        return 0
    if cfg.dry_run:
        cfg.resolve()
        n, files = write_scan_report(out_dir, path, entries, lang, cfg, opts)
        print(f"Scan report: {n} entries in {out_dir / 'glossary_scan.csv'}; {files} ready-to-paste ChatGPT file(s) "
              f"glossary_scan_part01.md ... in {out_dir}", file=sys.stderr)
        return 0
    try:
        proposals, stats = run(entries, lang, cfg, opts)
    except RuntimeError as e:
        print(f"Glossary fix stopped: {e}", file=sys.stderr)
        return 1
    if cfg.dry_run or not proposals:
        if not cfg.dry_run:
            print("Nothing to translate: no romanized entries found.", file=sys.stderr)
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    save_proposals(out_dir / PROPOSALS, path, lang, proposals)
    log = write_changes(out_dir / CHANGES, proposals)
    fixed, n, problems = apply(path, proposals, out_dir=out_dir)
    print(f"Fixed glossary: {fixed}  ({n} entries translated; {stats['unsure']} unsure fixes and {stats['kept']} kept "
          f"names are listed in {log.name}; review them with the Glossary tab)")
    for p in problems:
        print("  " + p, file=sys.stderr)
    return 0
