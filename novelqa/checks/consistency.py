"""Terminology consistency inside the translation itself (works with or without a glossary).

* the same name spelled several ways (Katrin / Katrine / Katrinne), confirmed by the source word
* the same term written with different capitalisation or hyphenation (Origin Star / origin star,
  Sword Master / Swordmaster)
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import bisect

from .. import hangul, pinyin
from ..english import is_common_english, is_english
from ..model import Issue, Project
from ..text import KO_WORD_RE, is_sentence_start, ko_stems, snippet
from .romanization import _is_sound_effect
from .common import (HARD_MODES, STUTTER_RE, Occurrences, TITLE_WORDS, build_index, en_term_regex, head_tokens,
                     pair_label, proper_noun_stats, variant_key)

CHECK = "consistency"
ELONGATED_RE = re.compile(r"(.)\1\1|(?:ha|he|hi|ho|hu|ah|eh|oh|ee|ya|ka|ki|ku|pa|ba){2}")
# A hyphenated phrase followed by a word is a modifier of it (chicken-coop dormitory) - unless that word is a verb or
# an adverb (the hyphenated phrase is then the subject: "A Sword-Master bowed"), which is a real form difference.
MODIFIER_AFTER = re.compile(
    r"\s+(?!(?:was|were|is|are|am|be|been|had|has|have|did|does|do|said|says|asked|replied|answered|nodded|smiled|"
    r"laughed|looked|stood|came|went|ran|saw|took|gave|made|let|got|put|set|sat|fell|rose|will|would|could|should|"
    r"can|may|might|must|shall|and|or|but|of|in|on|at|to|for|with|from|by|as|than|then|who|that|which|"
    r"[a-z]+ed|[a-z]+ly|[a-z]+ing)\b)[A-Za-z]")       # lower-case only: a name like Alfred is no verb
# a word with its accents (Café, Zoë): the plain ASCII word regex would cut it short and report "Caf"
LETTER = "A-Za-zÀ-ÖØ-öø-ÿ"
EN_WORD_RE = re.compile(rf"[{LETTER}][{LETTER}'’\-]*[{LETTER}]|[{LETTER}]")


def run(project: Project) -> list[Issue]:
    issues = _name_variants(project)
    issues += _case_variants(project)
    return issues


def _top_links(links: Counter, n: int = 2) -> list[tuple[str, int]]:
    """The n source words a spelling is linked to most often; on a tie the longer word, then alphabetical (the
    same answer on every run - Counter.most_common leaves ties to the order of insertion)."""
    return sorted(links.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))[:n]


def _name_variants(project: Project) -> list[Issue]:
    mid, cap, low = proper_noun_stats(project, EN_WORD_RE)
    project.stats["_lower"] = low
    index = build_index(project) if project.glossary else None
    glossary_heads = defaultdict(set)              # surface -> raw terms whose translation uses it
    if index:
        for e in project.glossary:
            for h in head_tokens(e.target) or [e.target]:
                glossary_heads[h].add(e.raw)
    groups = defaultdict(set)
    for w, n in cap.items():
        # a name: capitalised mid-sentence at least once, or never written in lowercase at all
        if (mid.get(w, 0) < 1 and low.get(w.lower(), 0)) or len(w) < 3 or w.lower() in TITLE_WORDS \
                or w.lower() in project.ignore or w.isupper():
            continue
        if low.get(w.lower(), 0) > 0.2 * cap[w] or STUTTER_RE.match(w):
            continue                                # ordinary English word, or a stutter (Y-you)
        if is_common_english(w) and w not in glossary_heads:
            continue
        if ELONGATED_RE.search(w.lower()):
            continue                                # Fwaaash / Aaagh / Hahaha: drawn-out sounds vary freely
        groups[variant_key(w)].add(w)
    # a drawn-out call (Rickyy, Buchii) or a plural (Kaldeberns) is the same word, not another spelling
    for k2, v in groups.items():
        groups[k2] = {w for w in v if not (re.search(r"([aeiouyh])\1$", w) and w[:-1] in v) and
                      not (w.endswith("s") and w[:-1] in cap)}
    groups = {k: v for k, v in groups.items() if len(v) > 1 and len(k) >= 3}
    if project.lang == "zh":
        # "Chang" next to "Changge": the shorter form is only the first syllable(s) of the longer pinyin
        # name - a different word or a cut-off name, not another spelling of it
        for k, forms in groups.items():
            drop = {f for f in forms for g in forms
                    if len(g) > len(f) and g.lower().startswith(f.lower()) and pinyin.parse(g[len(f):])
                    and pinyin.parse(f)}
            groups[k] = forms - drop
        groups = {k: v for k, v in groups.items() if len(v) > 1}
    if not groups:
        return []
    wanted = {w for v in groups.values() for w in v}
    # stuttered names: "Chang... ge" is Changge broken up, not a different spelling
    endings = {w: [g[len(w):] for g in forms if len(g) > len(w) and g.lower().startswith(w.lower())]
               for forms in groups.values() for w in forms}

    occ = defaultdict(Occurrences)
    src_link = defaultdict(Counter)
    for ch in project.chapters:
        for k, (si, ti) in enumerate(ch.pairs or [([], [j]) for j in range(len(ch.target))]):
            tgt = " ".join(ch.target[j].text for j in ti)
            words = None
            for m in EN_WORD_RE.finditer(tgt):
                w = re.sub(r"['’]s$", "", m.group(0))
                if w not in wanted:
                    continue
                after = tgt[m.end():m.end() + 24]
                if any(re.match(r"[\s.…,\-—–~!?'\"“”’]{1,8}" + re.escape(e), after, re.I) for e in endings.get(w, ())):
                    continue
                src = " ".join(ch.source[i].text for i in si) if si else ""
                if words is None:
                    words = {s for tok in KO_WORD_RE.findall(src) for s in ko_stems(tok)} if src else set()
                key = hangul.latin_key(w)
                for sw in sorted(words):                  # a fixed order: ties below must not depend on hash seeds
                    if hangul.hangul_key(sw) == key or hangul.match_level(w, sw):
                        src_link[w][sw] += 1
                occ[w].add(ch.name, pair_label(ch, k) if ch.pairs else f"¶{ti[0] + 1}",
                           snippet(src), snippet(tgt, w), [w])

    issues = []
    for key, forms in groups.items():
        forms = sorted(forms, key=lambda f: (-occ[f].count, f))      # same order every run
        forms = [f for f in forms if occ[f].count]
        if len({f.lower() for f in forms}) < 2:
            continue                                # case-only differences are reported as term forms
        if len(forms) < 2:
            continue
        # separate names: each form has its own source word / its own glossary entry. A source word links a
        # spelling only when it has two or more syllables and explains a good share of its occurrences, so one
        # chance sound-alike (Wilter / 어렸을) does not make a form look like a different name
        tops = [set(w for w, n in _top_links(src_link[f]) if len(w) >= 2 and n >= max(2, 0.3 * occ[f].count)
                    or (n == occ[f].count and len(w) >= 2)) for f in forms]
        if all(tops) and not set.intersection(*tops):
            continue
        graws = [glossary_heads.get(f) for f in forms]
        if all(graws) and not set.intersection(*graws):
            continue
        shared_src = set.intersection(*tops) if all(tops) else set()
        if shared_src and all(_is_sound_effect(w) for w in shared_src):
            continue                                # spellings of one sound effect vary freely
        approved = [f for f in forms if f in glossary_heads]
        counts = ", ".join(f"“{f}” {occ[f].count}×" for f in forms)
        msg = f"Name spelled {len(forms)} ways: {counts}."
        if shared_src:
            best = max(shared_src, key=lambda w: (sum(src_link[f][w] for f in forms), -len(w), w))
            msg += f" All stand for the source word “{best}”."
        if approved:
            msg += f" Glossary uses “{approved[0]}”."
        main = approved[0] if approved else forms[0]
        # one issue per name, carrying the occurrences of every non-preferred spelling
        merged = Occurrences()
        for f in forms:
            if f == main:
                continue
            o = occ[f]
            merged.count += o.count
            merged.chapters.extend(o.chapters)
            merged.examples.extend(o.examples[: Occurrences.MAX_EXAMPLES // max(1, len(forms) - 1)])
        others = [f for f in forms if f != main]
        if len({re.sub(r"[\-'’]", "", f.lower()) for f in forms}) == 1:
            code, sev = "name-format", "low"            # Yu-rin / Yurin: same name, other hyphenation
            msg = f"Name written {len(forms)} ways: {counts} (hyphenation only)." + \
                (f" Glossary uses “{approved[0]}”." if approved else "")
        elif shared_src:
            code, sev = "name-variant", "high"          # same source word behind every spelling
        else:
            code, sev = "name-variant", "medium"        # no source word confirms they are one name
            msg += " The source does not show whether these are one name - check before changing."
        issue = merged.to_issue(CHECK, code, sev, msg, suggestion=f"Use “{main}” instead of " +
                                " / ".join(f"“{f}”" for f in others) + ".", highlight=others)
        issue.key = "|".join(sorted(f.lower() for f in forms))
        issues.append(issue)
    return issues


def _hard_terms(project: Project) -> set[str]:
    """Glossary translations that are names or mandated terms (hard), not descriptive ones the translator may
    word freely. Uses the glossary check's modes when it ran; else the glossary's own mode, else Title Case."""
    modes = project.stats.get("glossary_modes") or {}
    out = set()
    for e in project.glossary:
        if not e.target:
            continue
        mode = e.mode or modes.get(e.raw, "")
        if mode in HARD_MODES or mode == "hard":
            out.add(e.target)
        elif not mode and all(w[:1].isupper() for w in re.split(r"[\s\-]+", e.target) if w.lower() not in ("of", "the")):
            out.add(e.target)
    return out


def _case_variants(project: Project) -> list[Issue]:
    """Same term with different capitalisation / spacing / hyphenation."""
    terms = {}
    for e in project.glossary:
        if e.target and len(e.target) >= 4:
            terms[e.target] = True
    # frequent capitalised multi-word terms in the translation
    ngram = Counter()
    for ch in project.chapters:
        for seg in ch.target:
            t = seg.text
            for m in re.finditer(r"\b([A-Z][a-z]+(?:[ \-][A-Z][a-z]+){1,2})\b", t):
                if not is_sentence_start(t, m.start()):
                    words = re.split(r"[ \-]", m.group(1))
                    if not all(w.lower() in TITLE_WORDS for w in words):
                        ngram[m.group(1)] += 1
    for g, n in ngram.items():
        if n >= 3:
            terms.setdefault(g, False)
    if not terms:
        return []
    # one big text with segment offsets, so each term needs a single regex scan
    segs, starts, parts, pos = [], [], [], 0
    for ch in project.chapters:
        for j, seg in enumerate(ch.target):
            segs.append((ch, j, seg.text))
            starts.append(pos)
            parts.append(seg.text)
            pos += len(seg.text) + 1
    text = "\n".join(parts)
    lower = text.lower()
    word_pos = defaultdict(list)
    for m in re.finditer(r"[a-z0-9]+", lower):
        word_pos[m.group(0)].append(m.start())
    vocab = sorted(word_pos)
    issues = []
    reported = set()                      # the same pair can come from the glossary and from the text
    hard_terms = _hard_terms(project)
    for term, in_glossary in sorted(terms.items(), key=lambda kv: not kv[1]):
        words = [w for w in re.split(r"[\s\-]+", term) if w]
        multi = len(words) > 1
        content = [w for w in words if w.lower() not in ("the", "a", "an", "of")]
        if all(is_common_english(w) for w in content) and (not multi or term.lower().startswith("the ")):
            continue                     # Light / light, The one / the one: ordinary English
        rx = re.compile(en_term_regex(term).replace("(?<![A-Za-z])", "", 1), re.I)
        first = re.sub(r"[^a-z0-9]", "", words[0].lower().split("'")[0].split("’")[0])
        if not first:
            continue
        lo = bisect.bisect_left(vocab, first)
        cands = []
        while lo < len(vocab) and vocab[lo].startswith(first):
            cands.extend(word_pos[vocab[lo]])
            lo += 1
        if len(cands) < 2:
            continue
        forms = Counter()
        where = defaultdict(Occurrences)
        for m in (rx.match(text, p) for p in sorted(cands)):
            if not m:
                continue
            k = bisect.bisect_right(starts, m.start()) - 1
            ch, j, t = segs[k]
            s = m.group(0).replace("’", "'")
            if is_sentence_start(t, m.start() - starts[k]):
                # a capital at the start of a sentence says nothing; use the term's own case
                s = (s[0].upper() if term[0].isupper() else s[0].lower()) + s[1:]
            if "-" in s and "-" not in term:
                seps = re.findall(r"[\s\-]+", s)
                if MODIFIER_AFTER.match(t, m.end() - starts[k]) or (
                        len(seps) >= 2 and "-" in "".join(seps[:-1]) and "-" not in seps[-1]):
                    continue             # "chicken-coop dormitory", "a special-grade request": a hyphen joins a
                                         # modifier to its noun

            forms[s] += 1
            where[s].add(ch.name, f"target ¶{j + 1}", "", snippet(t, m.group(0)), [m.group(0)])
        if len(forms) < 2:
            continue
        main, n_main = forms.most_common(1)[0]
        for f, n in forms.items():
            if f == main:
                continue
            if f.lower() == main.lower():
                continue                 # only capitalisation differs: "demonic energy" mid-sentence is correct
                                         # English even when the glossary writes "Demonic Energy"
            if (f.lower(), main.lower()) in reported:
                continue
            if " " not in main and f.replace("-", "").lower() == main.replace("-", "").lower():
                continue                 # Bori-Bori / Boribori: a name's hyphenation is name-format
            if f[:1].isupper() and main[:1].islower():
                continue                 # "Battleaxe" (a clan's name) next to "battle axe"
            fl, ml = f.replace("-", " ").lower(), main.replace("-", " ").lower()
            if term not in hard_terms and all(is_english(w, 3.0) for w in re.split(r"[\s\-]+", fl + " " + ml) if w):
                continue                 # battle-axe / battle axe: both are ordinary English spellings
            reported.add((f.lower(), main.lower()))
            same_letters = fl == ml
            o = where[f]
            # a closed form against a spaced one (guildmaster / Guild Master) of a name or mandated term is the
            # one that deserves attention; hyphen or space differences alone are minor
            sev = "medium" if not same_letters and term in hard_terms else "low"
            note = " (glossary term)" if in_glossary else ""
            issue = o.to_issue(CHECK, "term-form", sev,
                               f"“{f}” ({n}×) vs “{main}” ({n_main}×){note} - same term written differently.",
                               suggestion=f"Write it as “{term if in_glossary else main}” everywhere.",
                               highlight=[o.examples[0]["highlight"][0]] if o.examples else [f])
            issue.key = f"{main.lower()}|{f.lower()}"
            issues.append(issue)
    return issues
