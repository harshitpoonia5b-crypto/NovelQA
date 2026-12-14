"""Checks on the glossary itself (no chapter text needed except for usage counts)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..english import is_common_english, is_english
from ..hangul import hangul_key, latin_key, match_level
from ..model import Issue, Project
from ..text import CJK_RE, KO_WORD_RE, ko_stems, levenshtein, num_words, ordinal_words
from .common import TITLE_WORDS, _word_forms, build_index, proper_noun_stats, variant_key

CHECK = "glossary"


def _number_pattern(s: str) -> str:
    s = s.lower().replace("-", " ")
    words = sorted({w for n in range(1, 101) for w in (num_words(n), ordinal_words(n))} |
                   {f"{n}{suf}" for n in range(1, 101) for suf in ("st", "nd", "rd", "th")},
                   key=len, reverse=True)
    s = re.sub(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", "#", s)
    s = re.sub(r"\d+", "#", s)
    return re.sub(r"\s+", " ", s).strip()


def _link_raw(token: str, raw: str) -> str | None:
    """The part of a raw (Hangul) name that the English token spells, e.g. Ban -> 반 in 반레기."""
    runs = re.findall(r"[가-힣]+", raw)
    best = None
    for run in runs:
        for i in range(len(run)):
            for j in range(i + 1, len(run) + 1):
                piece = run[i:j]
                if hangul_key(piece) == latin_key(token) or match_level(token, piece):
                    if best is None or len(piece) > len(best):
                        best = piece
    return best


def _raw_related(a: set, b: set) -> bool:
    """The same name only when the source spelling is the same. Names one letter apart in the source
    (천유린 / 천유림) are different people, however alike their English looks."""
    return bool(a & b)


def _typo_like(raw: str, word: str) -> bool:
    """Substitution, a missing syllable, or a doubled syllable (에클레레시아 vs 에클레시아)."""
    if len(raw) == len(word):
        return True
    if len(raw) + 1 == len(word):
        return True
    for i in range(len(raw)):
        if raw[:i] + raw[i + 1:] == word:
            return (i > 0 and raw[i - 1] == raw[i]) or (i + 1 < len(raw) and raw[i + 1] == raw[i]) or \
                (i > 1 and raw[i - 2:i] == raw[i:i + 2])
    return False


def run(project: Project) -> list[Issue]:
    g = project.glossary
    HAN_OR_NONE = lambda entries: project.lang != "ko"
    issues: list[Issue] = []
    # rows that are AI chatter or a broken extraction (glossary.sanitize): left out of every check, listed here
    for q in project.stats.get("glossary_quarantine", []):
        issues.append(Issue(CHECK, "glossary-contaminated", "info",
                            f"Possible contaminated glossary entry, left out of the checks: “{q['raw'][:60]}” = "
                            f"“{q['target'][:60]}” - {q['why']}.",
                            chapter="(glossary)", loc=f"glossary line {q['line']}" if q["line"] else "glossary",
                            source=q["raw"][:120], target=q["target"][:120],
                            suggestion="Delete the row from the glossary file."))
    if not g:
        return issues
    loc = lambda e: f"glossary line {e.line}" if e.line else "glossary"

    # 1. same raw term, different translations
    by_raw = defaultdict(list)
    for e in g:
        by_raw[e.raw].append(e)
    for raw, es in by_raw.items():
        trs = {e.target for e in es}
        if len(trs) > 1:
            issues.append(Issue(CHECK, "duplicate-raw", "high",
                                f"“{raw}” has {len(trs)} different translations: " +
                                " / ".join(f"“{t}”" for t in sorted(trs)),
                                chapter="(glossary)", loc=", ".join(loc(e) for e in es), source=raw,
                                suggestion="Keep one translation and delete the other entries."))

    # 2. broken translations
    for e in g:
        if not e.target.strip():
            issues.append(Issue(CHECK, "empty-translation", "high", f"“{e.raw}” has no translation.",
                                chapter="(glossary)", loc=loc(e), source=e.raw))
        elif CJK_RE.search(e.target):
            issues.append(Issue(CHECK, "untranslated-glossary", "high",
                                f"Translation of “{e.raw}” still contains Korean/Chinese characters: “{e.target}”",
                                chapter="(glossary)", loc=loc(e), source=e.raw, target=e.target))

    # 3. the same name spelled differently across translations and descriptions
    forms = defaultdict(Counter)            # variant key -> surface -> count
    where = defaultdict(list)               # surface -> [(entry, in_name)]
    raw_link = defaultdict(set)             # surface -> raw pieces it spells
    for e in g:
        for w in re.findall(r"\b[A-Z][a-z][A-Za-z'’]+\b", e.target):
            w = re.sub(r"['’]s$", "", w)
            if w.lower() in TITLE_WORDS:
                continue
            forms[variant_key(w)][w] += 1
            where[w].append((e, True))
            link = _link_raw(w, e.raw)
            # identity evidence only from a name of two or more syllables, or a one-syllable name written as
            # its own word (칼 in 칼 그리튼) - not a syllable inside a longer name (반 in 반레기)
            if link and (len(link) >= 2 or link in {x for tok in e.raw.split() for x in ko_stems(tok)}):
                raw_link[w].add(link)
        for w in re.findall(r"\b[A-Z][a-z][A-Za-z'’]+\b", e.description):
            w = re.sub(r"['’]s$", "", w)
            if w.lower() in TITLE_WORDS or len(w) < 3:
                continue
            forms[variant_key(w)][w] += 1
            where[w].append((e, False))
    lower_counts = project.stats.get("_lower")
    if lower_counts is None and project.chapters:
        _, _, lower_counts = proper_noun_stats(project)
        project.stats["_lower"] = lower_counts
    lower_counts = lower_counts or Counter()

    def is_name_form(s: str) -> bool:
        as_name = [e for e, in_name in where[s] if in_name]
        if as_name:
            # used as a translation: a name only if it spells (part of) the Hangul, otherwise it
            # is a meaning translation such as 사슴 -> Deer
            return bool(raw_link.get(s)) or HAN_OR_NONE(as_name)
        low = lower_counts.get(s.lower(), 0)
        return low < 2 or low < 0.3 * sum(c2[s] for c2 in [forms[variant_key(s)]])

    for key, c in forms.items():
        if len(c) < 2 or len(key) < 3:
            continue
        surfaces = [s for s in sorted(c, key=lambda s: -c[s]) if is_name_form(s)]
        if len(surfaces) < 2:
            continue
        # English spellings that look alike only nominate candidates. Report them when the source terms
        # behind them are the same (or one letter apart), or when a description spells a glossary name in a
        # way that is not an ordinary English word (Cal/Karl, War/Wall, Region/Legion are never merged).
        links = {x: raw_link.get(x, set()) for x in surfaces}
        named = [x for x in surfaces if links[x]]
        keep = set()
        for i, a in enumerate(named):
            for b in named[i + 1:]:
                if _raw_related(links[a], links[b]):
                    keep |= {a, b}
        if named:       # spelled only in descriptions, next to a glossary name: report unless an everyday word
            loose = [x for x in surfaces if not links[x] and not is_common_english(x)]
            if loose:
                keep |= set(loose) | {max(named, key=lambda x: c[x])}
        else:           # only in descriptions: stricter, both must not be English words
            loose = [x for x in surfaces if not is_english(x, 3.0)]
            if len(loose) > 1:
                keep |= set(loose)
        surfaces = [x for x in surfaces if x in keep]
        if len(surfaces) < 2:
            continue
        detail = []
        for s in surfaces:
            names = [e for e, in_name in where[s] if in_name]
            descs = [e for e, in_name in where[s] if not in_name]
            bits = []
            if names:
                bits.append("name of " + ", ".join(f"{e.raw}" for e in names[:4]) + ("…" if len(names) > 4 else ""))
            if descs:
                bits.append(f"{len(descs)} description(s)")
            detail.append(f"“{s}” ({'; '.join(bits)})")
        as_names = [s for s in surfaces if any(n for _, n in where[s])]
        canonical = max(surfaces, key=lambda s: (sum(1 for _, n in where[s] if n), c[s]))
        lines = sorted({x.line for s in surfaces for x, _ in where[s]})
        issues.append(Issue(CHECK, "name-spelling", "high" if len(as_names) > 1 else "medium",
                            "Same name spelled differently in the glossary: " + " vs ".join(detail),
                            chapter="(glossary)", loc="glossary lines " + ", ".join(map(str, lines[:12])) +
                            ("…" if len(lines) > 12 else ""),
                            highlight=surfaces,
                            suggestion=f"Pick one spelling (most used as a name: “{canonical}”) and fix the rest."))

    # 3b. look-alike names of different people: listed once, so the translation checks can watch them
    names = {}
    for e in g:
        if e.is_character and e.target and not CJK_RE.search(e.target):
            names.setdefault(e.target.strip(), e)
    pairs = []
    items = sorted(names.items())
    for n, (ta, ea) in enumerate(items):
        for tb, eb in items[n + 1:]:
            if ea.raw == eb.raw or len(ta) < 4:
                continue
            sa, sb = re.sub(r"[\s\-'’]", "", ta.lower()), re.sub(r"[\s\-'’]", "", tb.lower())
            if sa != sb and abs(len(sa) - len(sb)) <= 1 and levenshtein(sa, sb, 1) <= 1:
                pairs.append(f"{ea.raw} “{ta}” / {eb.raw} “{tb}”")
    if pairs:
        issues.append(Issue(CHECK, "confusable-names", "info",
                            f"{len(pairs)} pair(s) of different characters with almost the same English name: "
                            + "; ".join(pairs[:12]) + ("…" if len(pairs) > 12 else "") +
                            ". They are kept apart; the translation is checked for one being used for the other.",
                            chapter="(glossary)", loc="glossary", key="confusable"))

    # 4. numbered series that break the pattern (1성위 = First Star Rank ... 7성위 = Seventh Star)
    series = defaultdict(list)
    for e in g:
        if re.search(r"\d", e.raw):
            series[re.sub(r"\d+", "#", e.raw.strip())].append(e)
    for raw_pat, es in series.items():
        if len(es) < 3:
            continue
        pats = Counter(_number_pattern(e.target) for e in es)
        if len(pats) < 2:
            continue
        main, n_main = pats.most_common(1)[0]
        if n_main < 2:
            continue
        for e in es:
            p = _number_pattern(e.target)
            if p != main:
                example = next(x.target for x in es if _number_pattern(x.target) == main)
                issues.append(Issue(CHECK, "series-pattern", "medium",
                                    f"“{e.raw} = {e.target}” breaks the pattern used by {n_main} other "
                                    f"“{raw_pat.replace('#', 'N')}” entries (e.g. “{example}”).",
                                    chapter="(glossary)", loc=loc(e), source=e.raw, target=e.target,
                                    suggestion=f"Follow the pattern “{main.replace('#', 'N')}”."))

    # 5. raw terms that never occur in the text; a near-identical word that does is a likely typo
    if project.chapters and any(ch.source for ch in project.chapters):
        index = build_index(project)
        seen = Counter()
        vocab = Counter()
        for ch in project.chapters:
            for seg in ch.source:
                for raw, _, _ in index.find_source(seg.text):
                    seen[raw] += 1
                vocab.update(KO_WORD_RE.findall(seg.text) if project.lang == "ko" else ())
        project.stats["glossary_source_counts"] = seen
        deletes = defaultdict(set)
        for w, n in vocab.items():
            if n >= 3 and len(w) >= 3:
                for i in range(len(w)):
                    deletes[w[:i] + w[i + 1:]].add(w)
        all_src = None
        for e in g:
            if seen.get(e.raw) or not index._matchable(e.raw):
                continue
            if all_src is None:
                all_src = "\n".join(s.text for ch in project.chapters for s in ch.source)
            if e.raw in all_src:
                continue        # occurs, just never on a clean word boundary
            fix = None
            for run_ in KO_WORD_RE.findall(e.raw):
                if len(run_) < 4 or run_ in all_src:
                    continue
                cands = set(deletes.get(run_, ())) | {w for i in range(len(run_))
                                                      for w in deletes.get(run_[:i] + run_[i + 1:], ())}
                cands |= {run_[:i] + run_[i + 1:] for i in range(len(run_)) if vocab.get(run_[:i] + run_[i + 1:], 0) >= 3}
                cands = [w for w in cands if w != run_ and levenshtein(w, run_, 1) <= 1 and _typo_like(run_, w)]
                if cands:
                    best = max(cands, key=lambda w: vocab[w])
                    fix = (run_, best, vocab[best])
                    break
            if fix:
                issues.append(Issue(CHECK, "raw-typo", "medium",
                                    f"Raw term “{e.raw}” never appears in the source text, but “{fix[1]}” "
                                    f"appears {fix[2]}× - possible typo in the glossary (“{fix[0]}”).",
                                    chapter="(glossary)", loc=loc(e), source=e.raw, target=e.target,
                                    suggestion=f"Check whether “{fix[0]}” should be “{fix[1]}”."))
            else:
                issues.append(Issue(CHECK, "unused-entry", "info",
                                    f"“{e.raw} = {e.target}” never appears in these chapters.",
                                    chapter="(glossary)", loc=loc(e), source=e.raw, target=e.target))

    # 6. same English name with different genders
    genders = defaultdict(set)
    for e in g:
        if e.gender:
            genders[e.target.lower()].add(e.gender.lower())
    for name, gs in genders.items():
        if len(gs) > 1:
            issues.append(Issue(CHECK, "gender-conflict", "medium",
                                f"“{name}” is listed with different genders: {', '.join(sorted(gs))}",
                                chapter="(glossary)"))

    if not project.stats.get("options", {}).get("glossary_extras", True):
        return issues
    # 7. one-character source terms: they match inside many other words
    for e in g:
        if len(e.raw.strip()) == 1 and CJK_RE.match(e.raw.strip()):
            lines = sum(1 for ch in project.chapters for seg in ch.source if e.raw in seg.text)
            if lines >= 20:
                issues.append(Issue(CHECK, "short-key", "low",
                                    f"“{e.raw} = {e.target}” is one character long and appears in {lines} source "
                                    f"lines - also inside other words, so checks and the AI may apply it where it "
                                    f"is not meant.", chapter="(glossary)", loc=loc(e), source=e.raw,
                                    target=e.target, key=f"shortkey:{e.raw}",
                                    suggestion="Use a longer source form if one exists (the name with its title, "
                                               "or the full term)."))

    # 8. different source terms with the same English (two techniques or ranks collapsing into one)
    by_target = defaultdict(list)
    for e in g:
        if e.target and not e.is_character and not CJK_RE.search(e.target):
            by_target[e.target.strip().lower()].append(e)
    for target, es in by_target.items():
        raws = sorted({e.raw for e in es})
        distinct = [r for r in raws if not any(r != o and (r in o or o in r) for o in raws)]
        if len(distinct) >= 2:
            first = next(e for e in es if e.raw == distinct[0])
            issues.append(Issue(CHECK, "shared-translation", "low",
                                f"Different source terms share one English term “{first.target}”: "
                                f"{', '.join(distinct[:6])}. If they are different things (two techniques, ranks or "
                                f"realms), readers cannot tell them apart.", chapter="(glossary)", loc=loc(first),
                                source=" / ".join(distinct[:6]), target=first.target, key=f"shared:{target}",
                                suggestion="Give each its own English, unless they really are the same thing."))

    # 9. an entry that is a whole word inside another entry's source term (리키 in 절단의 리키) while the two
    # translations share no word: one thing named two ways, so the translation drifts between them
    issues.extend(_nested(g, loc))
    return issues


def _content_words(target: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z]+", target)
            if len(w) >= 2 and w.lower() not in TITLE_WORDS and w.lower() not in ("the", "of", "a", "an")]


def _shares_word(a: str, b: str) -> bool:
    """Some content word of translation a is also in translation b (singular or plural, or spelled alike)."""
    plain = [w for w in re.findall(r"[A-Za-z]+", a) if len(w) >= 3 and w.lower() not in ("the", "of", "and")]
    keys = {variant_key(f) for w in re.findall(r"[A-Za-z]+", b) for f in _word_forms(w)}
    return any(variant_key(f) in keys for w in plain for f in _word_forms(w))


def _nested(g, loc) -> list[Issue]:
    out: list[Issue] = []
    by_token = defaultdict(list)                    # source word -> entries whose raw is exactly that word
    for e in g:
        if e.target and len(e.raw.replace(" ", "")) >= 2 and not CJK_RE.search(e.target):
            by_token[e.raw.strip()].append(e)
    seen = set()
    for b in g:
        if not b.target or CJK_RE.search(b.target):
            continue
        tokens = b.raw.split()
        if len(tokens) < 2:
            continue
        for tok in dict.fromkeys(tokens):
            for a in by_token.get(tok, ()):
                if a.raw == b.raw or (a.raw, b.raw) in seen or not _content_words(a.target):
                    continue
                seen.add((a.raw, b.raw))
                if _shares_word(a.target, b.target):
                    continue
                out.append(Issue(
                    CHECK, "glossary-nested", "low",
                    f"“{a.raw} = {a.target}” is a word inside “{b.raw} = {b.target}”, but the two translations "
                    f"share no word - the same thing may be named two ways, and the translation will drift "
                    f"between them.", chapter="(glossary)", loc=loc(a), source=f"{a.raw} / {b.raw}",
                    target=f"{a.target} / {b.target}", key=f"nested:{a.raw}|{b.raw}",
                    suggestion=f"Make “{b.target}” contain “{a.target}”, or keep them apart on purpose."))
    return out
