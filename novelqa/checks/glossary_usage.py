"""Is the glossary followed in the chapters? Wrong spellings of a listed name, one character's name where the source
has another, and listed terms that may have been left out.

Who a pronoun is about and whether the right character is named are the entities checks (characters.py); this
module keeps the spelling and substitution checks that belong to the glossary itself.

Why glossary-missing is a candidate and not a finding: an exact-string miss is usually not an error. Translators
write plurals and possessives ("layered leather cuirasses"), render descriptive terms by meaning ("the perfect
unity of offense and defense"), and replace names by pronouns. So a miss is only reported for a HARD term (a proper
name, organisation, rank or mandated term - see common.glossary_modes), after the term is matched in its normalised
forms, only where the English near the line has no sign of the term at all, and then only as a candidate for the AI
keep/reject filter, one per occurrence. Soft terms and character names never produce it; entries whose listed
translation is almost never used get one glossary-level note instead, because that is a glossary problem.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from functools import lru_cache

from ..english import is_common_english, is_english
from ..entities import CharacterIndex
from ..hangul import hangul_key, latin_key, match_level
from ..model import Issue, Project
from ..text import EN_WORD_RE, KO_WORD_RE, is_sentence_start, ko_stems, levenshtein, snippet
from .common import (HARD_MODES, STUTTER_RE, Occurrences, _word_forms, build_index, glossary_modes, head_tokens,
                     pair_conf, pair_label, variant_key)

CHECK = "glossary"

# a Korean title after a term and the English word that may stand for the whole "term + title" (체스카 백작 -> "the count")
KO_TITLES = {"백작": "count", "공작": "duke", "후작": "marquis|marquess", "남작": "baron", "자작": "viscount",
             "왕": "king", "국왕": "king", "왕자": "prince", "황자": "prince", "공주": "princess",
             "황녀": "princess", "황제": "emperor", "단장": "commander|captain|leader|master", "경": "sir|lord",
             "영주": "lord", "가문": "family|house|clan"}
TITLE_AFTER = re.compile(r"\s?(" + "|".join(sorted(KO_TITLES, key=len, reverse=True)) + r")")
DEMONYM_ENDINGS = ("n", "ns", "an", "ans", "ian", "ians", "ese", "ish", "ite", "ites")
# the pairing of a line must be this sure before a missing term is blamed on the translator
SURE_PAIR = 0.9


def _name_token(t: str) -> str:
    return re.sub(r"['’]s$", "", t.lower())


def _distinctive(head: str) -> bool:
    """A name part that is not an ordinary word (Randolf, Senin, Yu-rin - not One, Dark, Dead, Tower)."""
    return len(head) >= 3 and (bool(re.fullmatch(r"[a-z]+-[a-z]+", head.lower())) or not is_english(head, 3.0))


def _other_character_named(tgt: str, chars_here, entries, head_owner, loose: bool = False) -> set[int]:
    """Glossary characters named in the English line other than those of the source line. loose: also name
    parts that are ordinary words when they are capitalised inside a sentence ("horrified Ban if he...")."""
    out = set()
    for run in _capital_runs(tgt):
        for t in run.split():
            tok = _name_token(t)
            if _shared(tok, chars_here, head_owner):
                continue
            if not _distinctive(tok) and not (loose and len(tok) >= 2 and _mid_sentence(tgt, t)):
                continue
            out |= {o for o in head_owner.get(tok, ()) if o not in chars_here and entries[o].is_character}
    return out


def _mid_sentence(text: str, word: str) -> bool:
    """The word appears capitalised after a lowercase word or a comma - a name, not a sentence start."""
    return bool(re.search(rf"(?:[a-z,;]\s+){re.escape(word)}(?![A-Za-z])", text))


def _shared(token: str, chars_here: list[int], head_owner) -> bool:
    """A name part that also belongs to a character of this line (the surname Cheon of Cheon Yu-rin)."""
    return bool(set(head_owner.get(token, ())) & set(chars_here))


def _capital_runs(text: str) -> list[str]:
    """Runs of up to three capitalised words (Cheon Yu-rin, Chun Yoo-rin, Namgoong Joo-hee)."""
    words = list(re.finditer(r"[A-Z][a-z]+(?:[-‐'’][A-Za-z]+)*", text))
    out = []
    for i in range(len(words)):
        for n in range(1, 4):
            if i + n > len(words):
                break
            group = words[i:i + n]
            if any(text[a.end():b.start()].strip() for a, b in zip(group, group[1:])):
                break
            out.append(text[group[0].start():group[-1].end()])
    return sorted(set(out), key=lambda run: (-len(run), run))      # a fixed order: the first matching run wins


def _name_keys(raw: str) -> set[str]:
    """Sound keys of a Korean name and of its given name (천유린 and 유린; 남궁주희 and 주희)."""
    r = raw.replace(" ", "")
    keys = {hangul_key(r)}
    if len(r) == 3:
        keys.add(hangul_key(r[1:]))
    elif len(r) == 4:
        keys.add(hangul_key(r[2:]))
    return {k for k in keys if len(k) >= 2}


def _soft(s: str) -> str:
    """For comparing spellings only: no case, spaces, hyphens or apostrophes (Cheon Yu-rin = Cheon Yurin)."""
    return re.sub(r"[\s\-‐'’]", "", s.lower())


def _style(s: str) -> str:
    """Spelling with the harmless differences removed: case, apostrophe style, and a space written as a hyphen
    between words (Seventh Star / Seventh-Star mage). What is left differs only inside a word (Yu-rin / Yurin)."""
    return re.sub(r"[\s\-‐]+", "-", s.lower().replace("’", "'")).strip("-")


# ---------------------------------------------------------------------------------------------
# Is an English word another spelling of the name, or something else?

def _base_form(w: str) -> str:
    """'R-Ricky' -> 'Ricky' (a stutter), 'Rickyy' / 'Marieee' -> 'Ricky' / 'Marie' (a drawn-out call): the same
    spelling with a delivery effect on it, not another spelling."""
    m = STUTTER_RE.match(w)
    if m:
        w = w[m.end() - len(m.group(1)):]
    return re.sub(r"([a-z])\1+$", r"\1", w) if re.search(r"([a-z])\1$", w) else w


def _derived(w: str, h: str) -> bool:
    """Sinatrian(s) from Sinatria: a demonym or adjective made from the name, not another spelling of it."""
    a, b = w.lower(), h.lower()
    stems = {b, b[:-1]} if b[-1:] in "aeiouy" else {b}
    return any(a == st + e for st in stems for e in DEMONYM_ENDINGS)


@lru_cache(maxsize=200_000)
def _stems_of(token: str) -> tuple:
    return tuple(st for st in ko_stems(token) if len(st) >= 3)


class _Stems:
    """Korean word stems of a source window with their sound keys, computed once and only when needed."""

    def __init__(self, src: str):
        self.src = src
        self._items = None

    def get(self) -> list[tuple[str, str]]:
        if self._items is None:
            seen, items = set(), []
            for tok in KO_WORD_RE.findall(self.src):
                for st in _stems_of(tok):
                    if len(st) >= 3 and st not in seen:
                        seen.add(st)
                        items.append((st, hangul_key(st)))
            self._items = items
        return self._items


@lru_cache(maxsize=200_000)
def _spells(word: str, stem: str) -> bool:
    return bool(match_level(word, stem))


def _accounted(w: str, stems: _Stems, raw: str) -> bool:
    """The English word spells another Korean word of the source window (Ricarn is 리카른, not Ricart): it is
    that word's name, not another spelling of the listed one."""
    key = latin_key(re.sub(r"[^A-Za-z]", "", w))
    if len(key) < 3:
        return False                    # a short key (Mari = MR) matches ordinary words (머리)
    r = raw.replace(" ", "")
    for st, sk in stems.get():
        if st in raw or r in st:
            continue
        if sk == key or (sk[:1] == key[:1] and abs(len(sk) - len(key)) <= 1 and _spells(w, st)):
            return True
    return False


# ---------------------------------------------------------------------------------------------

def run(project: Project) -> list[Issue]:
    if not project.glossary or not any(ch.source for ch in project.chapters):
        return []
    index = build_index(project)
    entries = project.glossary
    hits = defaultdict(int)
    total = defaultdict(int)
    # how the translation writes each term (capitalised mid-sentence, lower case): decides hard or soft
    evidence = defaultdict(lambda: [0, 0])
    unrendered = defaultdict(list)                      # raw -> [(chapter no, pair no)] with no sign of the term
    variants = defaultdict(Occurrences)                 # (kind, raw, expected, found, other) -> occurrences
    head_sets = {i: [h for h in (head_tokens(e.target) or [e.target]) if " " not in h]
                 for i, e in enumerate(entries)}
    head_owner = defaultdict(set)                       # lowercase name part -> glossary entries using it
    for i, heads in head_sets.items():
        for h in heads:
            head_owner[h.lower()].add(i)
    name_raws = {e.raw for e in entries if e.is_character}
    stem_cache: dict[str, set] = {}

    def same_entity(raw_a: str, raw_b: str) -> bool:
        """Hard identity: the same source name - identical, one inside the other, or a shared Korean word of
        two or more syllables (리벨 / 달의 리벨, 반레기 / 반레기 2세). 천유린 and 천유림 are different people."""
        if raw_a == raw_b:
            return True
        a, b = raw_a.replace(" ", ""), raw_b.replace(" ", "")
        if min(len(a), len(b)) >= 2 and (a in b or b in a):
            return True
        for r in (raw_a, raw_b):
            if r not in stem_cache:
                stem_cache[r] = {x for tok in KO_WORD_RE.findall(r) for x in ko_stems(tok) if len(x) >= 2}
        return bool(stem_cache[raw_a] & stem_cache[raw_b])

    def near(word: str, head: str) -> bool:
        """A spelling one letter away from the glossary name (Gise/Giseu, Daien/Dien, Yulia/Julia)."""
        a, b = word.lower(), head.lower()
        if a == b or len(b) < 4 or is_common_english(word):
            return False
        if a in (b + "s", b + "es", b + "'s", b[:-1] + "ies") or b in (a + "s", a + "es"):
            return False                                    # plural or possessive, not another spelling
        if a[0] != b[0] and {a[0], b[0]} != {"j", "y"}:
            return False
        limit = 2 if len(b) >= 8 else 1
        return levenshtein(a, b, limit) <= limit

    people = CharacterIndex(entries)

    def character_line(ch, k, si, ti, src, tgt, found, stems) -> set[str]:
        """Checks on a line that names a character: another romanization of the same Korean name, and a
        confusable name of another character. Returns the raws a spelling was reported for."""
        low_tgt = tgt.lower().replace("’", "'")
        chars_here = [i for raw in sorted(found) for i in index.by_raw[raw] if entries[i].is_character]
        for i in people.find(src, tgt):                  # given names too: 유린 is 천유린
            if i not in chars_here:
                chars_here.append(i)
        reported: set[str] = set()
        if not chars_here:
            return reported
        # named = the whole term, or a name part no other character has (Cheon alone is Yu-rin or Yu-rim)
        named = {i for i in chars_here if index.presence(i, tgt) == "full" or any(
            len(h) >= 2 and head_owner.get(h.lower(), set()) <= {i} and
            re.search(rf"(?<![a-z]){re.escape(h.lower())}(?![a-z])", low_tgt) for h in head_sets[i])}
        runs = _capital_runs(tgt)
        loc = pair_label(ch, k)
        # another romanization of the same Korean name: Chun Yoo-rin for 천유린 (Cheon Yu-rin)
        for i in chars_here:
            if index.presence(i, tgt) == "full":
                continue
            keys = _name_keys(entries[i].raw)
            own = {_soft(w) for w in entries[i].target.split()} | {_soft(h) for h in head_sets[i]}
            for run_ in runs:
                # the name, or a part of it - also as a possessive (Han-su's for Cheon Han-su): a character is
                # naturally called by the given name alone once established
                if _soft(run_) == _soft(entries[i].target) or \
                        all(_soft(re.sub(r"['’]s$", "", w)) in own for w in run_.split()) or any(
                        o != i and entries[o].is_character and not _shared(t, chars_here, head_owner)
                        for t in run_.lower().split() for o in head_owner.get(t, ())):
                    continue                    # the name itself or a part of it (Ye-jin, Mu-rim)
                if any(is_common_english(t) and t.lower() not in own for t in run_.split()):
                    continue                    # 'While Rickert', 'The Iron': an ordinary word in the run
                if any(o != i and not same_entity(entries[o].raw, entries[i].raw)
                       for t in run_.lower().split() for o in head_owner.get(_name_token(t), ())):
                    continue                    # another glossary entry's name (Adelun, Adelon)
                if _accounted(run_, stems, entries[i].raw):
                    continue
                run_ = _base_form(run_)
                lk = latin_key(re.sub(r"[\s\-‐'’]", "", run_))
                if len(lk) < 3 and not re.search(r"[-‐]", run_):
                    continue                    # a two-letter key matches too much ("Jang" for 예진)
                if lk in keys or (lk[:1] == "R" and lk[1:] in keys and entries[i].raw[:1] in "이임유윤류여양연용"):
                    variants[("variant", entries[i].raw, entries[i].target, run_, "")].add(
                        ch.name, loc, snippet(src, entries[i].raw), snippet(tgt, run_), [run_])
                    reported.add(entries[i].raw)
                    named.add(i)
                    break
        # a confusable name of another character instead of this one: Yu-rin (천유린) where the source has
        # 천유림 (Yu-rim) - also when other characters of the line are named correctly
        for i in chars_here:
            if i in named:
                continue
            for run_ in runs:
                for t in run_.split():
                    tok = _name_token(t)
                    owners = {o for o in head_owner.get(tok, ()) if o not in chars_here and
                              entries[o].is_character and entries[o].raw not in found and
                              not same_entity(entries[o].raw, entries[i].raw)}
                    h = next((h for h in head_sets[i] if near(tok, h)), None)
                    if owners and h and _distinctive(tok):
                        seen = re.sub(r"['’]s$", "", t)
                        variants[("substitution", entries[i].raw, h, seen, entries[min(owners)].raw)].add(
                            ch.name, loc, snippet(src, entries[i].raw), snippet(tgt, seen), [seen])
                        reported.add(entries[i].raw)
                        named.add(i)
        # the name of another character that is only one letter off this one's (Gise for Giseu), where the
        # source has this character: a substitution. (Names that are not alike are the entities checks' business.)
        if not named and len(si) == 1 and len(ti) == 1:
            others = {o for o in _other_character_named(tgt, chars_here, entries, head_owner)
                      if entries[o].raw not in found and
                      not any(same_entity(entries[o].raw, entries[i].raw) for i in chars_here)}
            for o in sorted(others):
                seen_head = next((h for h in head_sets[o] if h.lower() in low_tgt), None)
                if seen_head is None:
                    continue
                i = chars_here[0]
                h = next((h for h in head_sets[i] if near(seen_head, h)), None)
                if h is None:
                    continue
                variants[("substitution", entries[i].raw, h, seen_head, entries[o].raw)].add(
                    ch.name, loc, snippet(src, entries[i].raw), snippet(tgt, seen_head), [seen_head])
                reported.add(entries[i].raw)
        return reported

    for ci, ch in enumerate(project.chapters):
        for k, (si, ti) in enumerate(ch.pairs):
            if not si:
                continue
            src = " ".join(ch.source[i].text for i in si)
            found = {raw for raw, _, _ in index.find_source(src)}
            if not found:
                continue
            window_src, window = ch.window(k, 1)
            tgt = " ".join(ch.target[j].text for j in ti)
            stems = _Stems(window_src)
            window_words = None
            line_variants: set[str] = set()             # raws for which a spelling variant was found on this line
            unrendered_here: list[str] = []
            for raw in sorted(found):
                ids = index.by_raw[raw]
                total[raw] += 1
                pres = [index.presence_norm(i, window, reference=False) for i in ids]
                if any(pres):
                    hits[raw] += 1
                    if raw not in name_raws:
                        for i, pr in zip(ids, pres):
                            if pr == "full":
                                for m in index.norm_res[i].finditer(tgt):
                                    if not is_sentence_start(tgt, m.start()):
                                        evidence[raw][0 if m.group(0)[:1].isupper() else 1] += 1
                else:
                    unrendered_here.append(raw)
                if all(entries[i].mode == "allow" for i in ids):
                    continue                              # allowed as it is (Dao, yin/yang, kimchi): nothing to vary
                # variant spellings of each name part, even when another part matched
                if window_words is None:
                    window_words = {}
                    for m in EN_WORD_RE.finditer(window):
                        w = re.sub(r"['’]s$", "", m.group(0))
                        if w[:1].isupper():
                            window_words.setdefault(variant_key(w), set()).add(w)
                    capitals = {w for ws in window_words.values() for w in ws}
                    low_window = window.lower().replace("’", "'")
                for i in ids:
                    for h in head_sets[i]:
                        hl = h.lower().replace("’", "'")
                        if len(h) < 3 or re.search(rf"(?<![a-z]){re.escape(hl)}(?![a-z])", low_window):
                            continue
                        if len(entries[i].target.split()) > 1 and is_english(h, 3.0):
                            continue                      # Heavenly of Heavenly Dao: not a name to compare with Heavens
                        alts = {w for w in window_words.get(variant_key(h), ()) if w.lower() != h.lower()}
                        alts |= {w for w in capitals if near(w, h)}
                        folded = {}
                        for w in sorted(alts):
                            b = _base_form(w)
                            if b.lower() == h.lower() or _derived(b, h) or _accounted(b, stems, raw):
                                continue
                            folded.setdefault(b, w)
                        for w, shown in folded.items():
                            owners = {o for o in head_owner.get(w.lower(), ()) if entries[o].raw != raw}
                            same = sorted((o for o in owners if same_entity(raw, entries[o].raw)),
                                          key=lambda o: (not entries[o].raw.startswith(raw), len(entries[o].raw), o))
                            other = ""
                            if same:
                                # the glossary itself spells this name two ways (아델로른 and 아델로른 왕국)
                                kind, other = "conflict", entries[same[0]].raw
                            elif owners and variant_key(w) == variant_key(h):
                                kind = "variant"            # the same sound (반 = Ban / Van) spelled two ways
                            elif owners:
                                if any(entries[o].raw in found for o in owners):
                                    continue                # both characters are in this line
                                kind = "substitution"       # another character's name (천유린 for 천유림)
                                other = entries[min(owners)].raw
                            elif _soft(w) == _soft(h):
                                if _style(w) == _style(h):
                                    continue                # apostrophe style or a compound adjective only
                                kind = "format"             # Yurin / Yu-rin: same name, other hyphenation
                            else:
                                kind = "variant"
                            variants[(kind, raw, h, w, other)].add(
                                ch.name, pair_label(ch, k), snippet(src, raw),
                                snippet(window if shown not in tgt else tgt, shown), [shown])
                            line_variants.add(raw)
                    # the whole term is there, but hyphenated or spaced differently (Cheon Yurin / Cheon Yu-rin)
                    m = index.full_res[i].search(window) if i in index.full_res else None
                    target = entries[i].target
                    if m and _soft(m.group(0)) == _soft(target) and _style(m.group(0)) != _style(target):
                        variants[("format", raw, target, m.group(0), "")].add(
                            ch.name, pair_label(ch, k), snippet(src, raw), snippet(window, m.group(0)),
                            [m.group(0)])

            # ---- a character of this line spelled another way, or another character's name in its place
            if tgt:
                line_variants |= character_line(ch, k, si, ti, src, tgt, found, stems)
            for raw in unrendered_here:
                if raw not in line_variants:
                    unrendered[raw].append((ci, k))

    modes = glossary_modes(project, evidence)
    project.stats["glossary_usage"] = {raw: (hits[raw], total[raw]) for raw in total}
    issues: list[Issue] = []
    targets_of = defaultdict(list)
    for e in entries:
        targets_of[e.raw].append(e.target)

    # one correction per English span: a name part ("Do-hyeon") and the full name ("Un Do-hyeon") reported for the same
    # wrong spelling ("Do-hyon") are one finding. The correction has to fit the span it replaces - the same number of
    # words as the wrong spelling (Do-hyon -> Do-hyeon, never Un Do-hyeon, which would read "Un Un Do-hyeon") - and
    # among those the longest, most specific form wins
    groups = defaultdict(list)
    for key in variants:
        kind, raw, expected, found_, other = key
        groups[(kind, raw, found_.lower(), other)].append(key)
    for keys in groups.values():
        if len(keys) > 1:
            words = len(keys[0][3].split())
            keys.sort(key=lambda k: (len(k[2].split()) != words, -len(k[2]), k[2]))
            for loser in keys[1:]:
                del variants[loser]

    # a name that shows up next to the main spelling is another person (Reckard beside Rickert), not a misspelling
    main_form = {}
    for (kind, raw, expected, found_, _o), occ in variants.items():
        if kind == "variant" and occ.count > main_form.get(raw, ("", 0))[1]:
            main_form[raw] = (found_, occ.count)
    for key in list(variants):
        kind, raw, expected, found_, _o = key
        main = main_form.get(raw, ("", 0))[0]
        if kind != "variant" or not main or found_ == main:
            continue
        exs = variants[key].examples
        both = sum(1 for x in exs if re.search(rf"(?<![A-Za-z]){re.escape(main)}(?![a-z])", x["target"]))
        if exs and both * 2 >= len(exs):
            del variants[key]
    # spellings proven wrong (the same name spelled differently): the AI review fixes them in code, never by asking
    project.stats["glossary_variants"] = sorted({(raw, expected, found_) for (kind, raw, expected, found_, _o)
                                                 in variants if kind == "variant"})
    for (kind, raw, expected, found_, other), occ in variants.items():
        if kind == "substitution":
            issue = occ.to_issue(
                CHECK, "name-substitution", "high",
                f"Possible wrong character: the source names {raw} (glossary: “{expected}”), but the translation "
                f"says “{found_}” - the name of {other} (“{targets_of[other][0]}”), a different character.",
                suggestion=f"Use “{expected}” here, unless the line really is about {other}.", highlight=[found_])
        elif kind == "conflict":
            issue = occ.to_issue(
                CHECK, "glossary-conflict", "medium",
                f"Glossary disagrees with itself: {raw} = “{expected}”, but {other} = “{targets_of[other][0]}”; "
                f"the translation uses “{found_}” ({occ.count}×).",
                suggestion="Make the two entries spell the name the same way, then fix the text to match.",
                highlight=[found_])
        elif kind == "format":
            issue = occ.to_issue(
                CHECK, "glossary-format", "low",
                f"Glossary writes {raw} as “{expected}”; the translation writes “{found_}” (same name, different "
                f"hyphenation or spacing).",
                suggestion=f"Write it “{expected}” everywhere.", highlight=[found_])
        else:
            issue = occ.to_issue(
                CHECK, "glossary-variant", "high",
                f"Glossary says {raw} → “{expected}”, but the translation spells it “{found_}”.",
                suggestion=f"Replace “{found_}” with “{expected}” (or fix the glossary if “{found_}” is right).",
                highlight=[found_])
        issue.key = f"{kind}|{raw}|{found_.lower()}"
        issues.append(issue)

    spelled = {raw for (kind, raw, *_r) in variants}
    spellings = {key[3].lower() for key in variants}
    issues += _missing(project, index, modes, hits, total, unrendered, spelled, spellings)
    return issues


# ---------------------------------------------------------------------------------------------
# glossary-missing: hard terms with no sign of them in the English, and entries the translation does not follow

def _term_forms(index) -> dict[str, set[int]]:
    """Lower-case word forms of every glossary translation -> the entries using that word."""
    owner = defaultdict(set)
    for j, e in enumerate(index.entries):
        for w in re.split(r"[\s\-‐]+", re.sub(r"['’]s\b", "", e.target)):
            if len(w) >= 3:
                for f in _word_forms(w):
                    owner[f].add(j)
    return owner


def _only_a_reference(index, i, text, found_raws, owner) -> bool:
    """presence_norm said 'reference' (a word of a longer term): is that word really about another glossary term
    whose full translation is in the text and whose source is not in this line (Flame Knights written where the
    source says Steel Knights)? Then it is no sign of this term."""
    c = index.content_res.get(i)
    if c is None:
        return False
    words = {m.group(0).lower() for m in c.finditer(text)}
    for w in words:
        for j in owner.get(w, ()):
            if j != i and index.entries[j].raw not in found_raws and index.presence_norm(j, text, False) == "full":
                return True
    return False


def _stands_for(raw: str, src: str, window: str, index, entries, chars, lang: str) -> bool:
    """The source has the term but the English names it in another way that is fine: a title after it (체스카 백작 ->
    "the count") or an epithet before a character's name (강철팔의 란델 -> "Randel")."""
    for m in re.finditer(re.escape(raw), src):
        if lang == "ko":
            t = TITLE_AFTER.match(src, m.end())
            if t and re.search(rf"(?<![A-Za-z])(?:{KO_TITLES[t.group(1)]})s?(?![A-Za-z])", window, re.I):
                return True
        rest = src[m.end():m.end() + 12]
        for craw, ci in chars:
            if craw != raw and re.match(rf"(?:의)?\s?{re.escape(craw)}", rest) and index.presence_norm(ci, window):
                return True
    return False


def _unfollowed_note(project, index, raw, mode, hit, n, windows, spellings) -> Issue:
    ids = index.by_raw[raw]
    e = project.glossary[ids[0]]
    # the spelling the translation prefers instead, when there is one (a capitalised word that is not English and
    # not a way of spelling some other glossary name)
    approved = index.approved_words()
    known = {variant_key(h) for en in project.glossary for h in head_tokens(en.target)}
    seen = Counter()
    for w in windows:
        for m in EN_WORD_RE.finditer(w):
            t = re.sub(r"['’]s$", "", m.group(0))
            if t[:1].isupper() and len(t) >= 4 and not is_english(t, 3.0) and t.lower() not in approved \
                    and variant_key(t) not in known and t.lower() not in spellings \
                    and not is_sentence_start(w, m.start()):
                seen[t] += 1
    top = [t for t, c in seen.most_common(1) if c >= max(3, 0.4 * len(windows))]
    msg = (f"{raw} = “{e.target}” is used in {hit} of {n} lines; the translation renders it differently - "
           f"update the glossary or the text.")
    if top:
        msg += f" It mostly writes “{top[0]}”."
    issue = Issue(CHECK, "glossary-unfollowed", "info", msg, chapter="(glossary)",
                  loc=f"glossary line {e.line}" if e.line else "glossary", source=raw, target=e.target,
                  suggestion=(f"Change the glossary entry to “{top[0]}”, or fix the text." if top else
                              "Change the glossary entry to how the translation renders it, or fix the text."))
    issue.key = f"unfollowed|{raw}"
    return issue


UNFOLLOWED_EXAMPLES = 4        # candidates for a term the translation mostly renders another way


def _spread(spots: list, n: int) -> list:
    """Up to n of the places, from as many different chapters as possible, in reading order."""
    first, rest, seen = [], [], set()
    for ci, k in spots:
        if ci in seen:
            rest.append((ci, k))
        else:
            seen.add(ci)
            first.append((ci, k))
    return sorted((first + rest)[:n])


def _missing(project, index, modes, hits, total, unrendered, spelled, spellings) -> list[Issue]:
    entries = project.glossary
    owner = _term_forms(index)
    chars = [(e.raw, i) for i, e in enumerate(entries) if e.is_character]
    out: list[Issue] = []
    candidates: dict[str, list[Issue]] = {}
    for raw in sorted(unrendered):
        mode = modes.get(raw, "soft")
        n, hit = total[raw], hits[raw]
        spots = unrendered[raw]
        ids = index.by_raw[raw]
        if mode == "name":
            # names are routinely replaced by pronouns; only a name the translation almost never uses is a glossary
            # problem (and not when it is spelled another way: that is a variant finding)
            if n >= 5 and hit / n < 0.2 and raw not in spelled:
                out.append(_unfollowed_note(project, index, raw, mode, hit, n,
                                            [project.chapters[ci].window(k, 1)[1] for ci, k in spots], spellings))
            continue
        if mode not in HARD_MODES or len(raw.replace(" ", "")) < 2:
            continue                    # soft terms: no finding. One-syllable terms are mostly ordinary words/endings
        if n >= 4 and hit / n < 0.5:
            if raw in spelled:
                continue                # a spelling variant is reported for it
            out.append(_unfollowed_note(project, index, raw, mode, hit, n,
                                        [project.chapters[ci].window(k, 1)[1] for ci, k in spots], spellings))
            spots = _spread(spots, UNFOLLOWED_EXAMPLES)     # the glossary may be stale, or the term may be lost
                                                            # where it matters: a few places for the AI to judge
        for ci, k in spots:
            ch = project.chapters[ci]
            si, ti = ch.pairs[k]
            if ti and pair_conf(ch, k) < SURE_PAIR:
                continue                # an unsure pairing is no evidence; an unmatched source line is judged by
                                        # the English around it
            src = " ".join(ch.source[i].text for i in si)
            found_raws = {r for r, _, _ in index.find_source(src)}
            _, wide = ch.window(k, 2)
            present = False
            for i in ids:
                p = index.presence_norm(i, wide)
                if p and not (p == "reference" and _only_a_reference(index, i, wide, found_raws, owner)):
                    present = True
                    break
            if present or _stands_for(raw, src, wide, index, entries, chars, project.lang):
                continue
            tgt = " ".join(ch.target[j].text for j in ti)
            _, near_text = ch.window(k, 1)
            e = entries[ids[0]]
            loc = pair_label(ch, k)
            around = sorted({j for kk in range(max(0, k - 1), min(len(ch.pairs), k + 2)) for j in ch.pairs[kk][1]})
            candidates.setdefault(raw, []).append(Issue(
                CHECK, "glossary-missing", "low",
                f"{raw} → “{e.target}” (a name or fixed term, rendered as listed in {hit} of {n} lines) is not in "
                f"the translation of this line, and nothing in the English around it stands for it."
                + ("" if ti else " The source line has no English line matched to it."),
                chapter=ch.name, loc=loc, source=snippet(src, raw), target=snippet(tgt or near_text),
                suggestion="Check this line: the term may have been dropped or translated as something else.",
                bucket="candidate",
                anchor={"s": list(si), "t": around,
                        "claim": f"The glossary term {raw} (“{e.target}”) should appear in the English here, "
                                 f"but nothing in it stands for it.",
                        "kind": "glossary",
                        "evidence": {"raw": raw, "target": e.target, "mode": mode, "listed_in": hit, "of": n}}))
    for raw, found in candidates.items():
        if len(found) >= 3:
            for issue in found:
                issue.severity = "medium"           # the same term lost again and again
        out.extend(found)
    return out
