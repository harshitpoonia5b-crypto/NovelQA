"""Unknown words: every word of the translation that is not English, not in the glossary and not on your lists.

The other romanization checks start from the source (a Latin word that spells out an aligned Korean or Chinese
word) or from a list of known romanizations. This is the net underneath them, for the word nobody listed and that
the source cannot confirm: it reads the whole translation and reports each unknown word once, with its count, the
chapters and a few example lines. A miss costs more than a false alarm, so nothing with a reason is thrown away -
it is sorted:

* Everyday English is not listed: a word in the frequency list, or English by its form - a common word with a
  regular ending or prefix (impassively, fidgeted, unsheathed) or two common words joined (longsword).
* Sound effects (kwaaang, thwip, haah, kkh, plip-plop - see sfx.py) are listed once, in one note.
* Names - a capitalised word inside a sentence that is never written lower case (Neuschaften), and the names the
  romanization check found spelling out an aligned source word (Elmora ← 엘모라) - are listed once, in one note:
  "consider adding to the glossary". They are not romanizations.
* Every other unknown word is a candidate: an aggregated finding with its count and examples. Words that look
  Korean (kk, eo, eu ...) or like pinyin are medium, the rest low. Keep (the report button) puts a word on your
  romanization list as accepted, and it is not reported again - a rare English word, a coined term, a name.

Candidates wait for the AI keep/reject filter, or are listed apart as unverified; they are never counted as errors.
"""
from __future__ import annotations

import re

from .. import hangul, pinyin, rare_english, sfx
from ..english import english_by_form, stretched_english, zipf
from ..lexicon import ACCEPTED, ENGLISH_LOOKALIKES
from ..model import Issue, Project
from ..romanlist import norm
from ..text import is_sentence_start, snippet
from .common import Occurrences, TITLE_WORDS, build_index, pair_label
from .romanization import KOREAN_LOOKING, knowledge_of

CHECK = "romanization"
LANGUAGE = {"ko": "Korean", "zh": "Chinese", "ja": "Japanese"}
MAX_NAMES, MAX_EFFECTS = 120, 40
SEVERITY_RANK = {"medium": 0, "low": 1}


def _tokens(text: str):
    """(word, start, end) for the words of a paragraph: contractions are skipped, a possessive is cut off."""
    for m in sfx.WORD.finditer(text):
        word = re.sub(r"['’]s$", "", m.group(0))
        if "'" in word or "’" in word or len(word) < 3:
            continue
        yield word, m.start(), m.start() + len(word)


def run(project: Project) -> list[Issue]:
    if not any(ch.target for ch in project.chapters):
        return []
    kb = knowledge_of(project)
    index = build_index(project) if project.glossary else None
    approved = index.approved_words() if index else set()
    ignore = project.ignore
    carded = project.stats.get("carded") or {}               # word -> places a specific check reported it
    status_cache: dict[str, str] = {}
    by_form = 0

    def known(w: str) -> bool:
        return (w in approved or w in ACCEPTED or w in ENGLISH_LOOKALIKES or w in TITLE_WORDS or w in ignore or
                rare_english.is_known(w) or kb.status(w) is not None)

    def single(part: str) -> str:
        """known | english | sfx | unknown for one piece of a word (lower case, no hyphen)."""
        nonlocal by_form
        got = status_cache.get(part)
        if got is None:
            z = zipf(part)
            if known(part):
                got = "known"
            elif z is not None and z >= 2.0:
                got = "english"
            elif stretched_english(part):
                got = "english"
            elif english_by_form(part):
                got = "english"
                by_form += 1
            elif sfx.shape(part):
                got = "sfx"
            else:
                got = "unknown"
            status_cache[part] = got
        return got

    def word_status(w: str) -> str:
        if "-" not in w:
            return single(w)
        parts = [p for p in w.split("-") if p]
        states = [single(p) if len(p) >= 3 else "short" for p in parts]
        if all(s in ("known", "english", "short") for s in states):
            return "english"
        if sfx.hyphen_effect(parts, lambda p: single(p) in ("known", "english")) or \
                all(s in ("sfx", "short") for s in states):
            return "sfx"
        return "unknown"

    def is_english_word(w: str) -> bool:
        return word_status(w) in ("known", "english")

    seen = {}                                   # lower-case form -> its record
    for ch in project.chapters:
        pair_of = {j: k for k, (_si, ti) in enumerate(ch.pairs) for j in ti}
        for j, seg in enumerate(ch.target):
            if seg.kind == "hr" or not seg.text.strip():
                continue
            text = seg.text
            for word, start, end in _tokens(text):
                lw = re.sub(r"^([a-zà-ÿ])-\1", r"\1", word.lower().replace("’", "'"))     # H-Helgangi = Helgangi
                state = word_status(lw)
                if state in ("known", "english"):
                    continue
                k = pair_of.get(j)
                loc = pair_label(ch, k) if k is not None else f"¶{j + 1}"
                if (ch.name, loc) in carded.get(norm(lw), ()):
                    continue                                 # a more specific check has this word at this place
                rec = seen.setdefault(lw, {"n": 0, "lower": 0, "cap_mid": 0, "caps": 0, "alone": 0, "state": state,
                                           "chapters": set(), "occ": Occurrences(), "first": None})
                rec["n"] += 1
                rec["chapters"].add(ch.name)
                if word[0].islower():
                    rec["lower"] += 1
                elif word.isupper() and len(word) >= 3:
                    rec["caps"] += 1
                elif not is_sentence_start(text, start):
                    rec["cap_mid"] += 1
                if sfx.standalone(text, start, end, is_english_word):
                    rec["alone"] += 1
                src = " ".join(ch.source[i].text for i in ch.pairs[k][0]) if k is not None else ""
                if rec["first"] is None:
                    rec["first"] = (list(ch.pairs[k][0]), list(ch.pairs[k][1])) if k is not None else ([], [j])
                rec["occ"].add(ch.name, loc, snippet(src), snippet(text, word), [word])

    effects, names, candidates = [], [], []
    spelled = project.stats.get("spelled_names", {})        # names that spell an aligned source word (romanization)
    for lw, rec in seen.items():
        name_like = rec["lower"] == 0 and rec["caps"] == 0 and rec["cap_mid"] >= 1     # Boribori, Neuschaften
        if name_like:
            names.append((lw, rec))
        elif rec["state"] == "sfx" or rec["alone"] == rec["n"] or (rec["alone"] * 2 >= rec["n"] and
                                                                  rec["lower"] == 0):
            effects.append((lw, rec))
        else:
            candidates.append((lw, rec))

    listed = {lw for lw, _ in names}
    for lw, info in spelled.items():                       # one list: the names found by either check
        if lw in listed:
            continue
        hit = info["hit"]
        occ = Occurrences()
        occ.add(hit["chapter"], hit["loc"], hit["source"], hit["target"], [info["shown"]])
        names.append((lw, {"n": info["n"], "occ": occ}))
    sources = {lw: info["source"] for lw, info in spelled.items()}

    issues: list[Issue] = []
    zh = project.lang == "zh"
    for lw, rec in candidates:
        tags = []
        if KOREAN_LOOKING.search(lw) or (project.lang == "ko" and hangul.looks_like_rr(lw)):
            tags.append("Korean-looking spelling")
        if zh and pinyin.HAVE_PYPINYIN and pinyin.looks_like_pinyin(lw.replace("-", "")):
            tags.append("looks like pinyin")
        sev = "medium" if tags else "low"
        occ = rec["occ"]
        shown = occ.examples[0]["highlight"][0] if occ.examples and occ.examples[0]["highlight"] else lw
        issue = occ.to_issue(
            CHECK, "unknown-word", sev,
            f"“{shown}” is not an English word and is not in your glossary or lists ({rec['n']}× in "
            f"{len(rec['chapters'])} chapter{'s' if len(rec['chapters']) != 1 else ''})" +
            (f" - {', '.join(tags)}" if tags else "") + ".",
            suggestion="If it is a Korean/Chinese word, translate it. A name, a rare English word or a term you "
                       "keep: press Keep and it is not reported again.", highlight=[shown])
        issue.key = lw
        issue.bucket = "candidate"
        si, ti = rec["first"]                         # the AI filter judges the word in the place it first appears
        issue.anchor = {"s": si, "t": ti, "kind": "romanization",
                        "claim": f"“{shown}” is not an English word and is not in the glossary or the lists: a "
                                 f"{LANGUAGE.get(project.lang, 'source-language')} word left romanized, or a name, a "
                                 f"coined term or a rare English word?"}
        issues.append(issue)
    issues.sort(key=lambda i: (SEVERITY_RANK.get(i.severity, 2), -i.count, i.key))

    if names:
        names.sort(key=lambda x: (-x[1]["n"], x[0]))
        shown = ", ".join(f"{(r['occ'].examples[0]['highlight'] or [w])[0]} ({r['n']}×)" +
                          (f" ← {sources[w]}" if w in sources else "") for w, r in names[:MAX_NAMES])
        first = names[0][1]["occ"].examples[0]
        note = Issue(CHECK, "unlisted-names", "info",
                     f"{len(names)} names or terms are in the translation but not in the glossary - consider adding "
                     f"them (← the source word a name spells out): {shown}" + (" …" if len(names) > MAX_NAMES else ""),
                     chapter=first["chapter"], loc=first["loc"], source=first["source"], target=first["target"],
                     count=sum(r["n"] for _, r in names), key="unlisted-names",
                     suggestion="Add the ones you want fixed to the glossary so every spelling is checked.")
        note.bucket = "certain"
        issues.append(note)
    if effects:
        effects.sort(key=lambda x: (-x[1]["n"], x[0]))
        shown = ", ".join(f"{(r['occ'].examples[0]['highlight'] or [w])[0]} ({r['n']}×)" for w, r in effects[:MAX_EFFECTS])
        first = effects[0][1]["occ"].examples[0]
        note = Issue(CHECK, "sound-effects", "info",
                     f"{len(effects)} sound-effect spellings were sorted out, not reported as unknown words: {shown}" +
                     (" …" if len(effects) > MAX_EFFECTS else ""),
                     chapter=first["chapter"], loc=first["loc"], source=first["source"], target=first["target"],
                     count=sum(r["n"] for _, r in effects), key="sound-effects")
        note.bucket = "diagnostic"
        issues.append(note)
    project.stats["unknown_words"] = {
        "candidates": len(candidates), "names": len(names), "sound_effects": len(effects),
        "english_by_form": by_form, "words_checked": len(status_cache)}
    return issues
