"""Who is a line about? Pronouns that contradict a character's glossary gender, and another character's name where
the source has this one.

Both checks start from the same fact - the source line is about one glossary character - and both used to fail the
same way: a pronoun or a name in the English line seemed wrong when it belonged to a second person the code could
not see (an unlisted woman beside the hero, the other end of a sentence, a speech tag that moved to the next line).
So the checks only report what the English line itself proves, and hand everything else on as a candidate:

* gender-pronoun, certain - a character who is male (or female) in the glossary and is written with the other
  gender's pronoun in a position that can only mean him: "Toma tilted her head", "Toma was alone, but she ...",
  "Toma himself" (strict_binding in entities.py). One finding per character, and only when at least two lines say
  so: one slip can be a typo, two are a habit.
* gender-pronoun, candidate - every other line where the Korean subject has one gender and the first English
  pronoun the other. Code removes the lines where someone else can be meant (another person named or described in
  the English, a person word of that gender in the source, a pronoun that comes before the name and points back to
  the previous line). What is left goes to the AI as one candidate per line.
* wrong-character, candidate - the source subject is a glossary character x, the English line does not name x but
  names another character o as the subject, and o is nowhere in the neighbouring source lines (by name, by any word
  of the name, or by sound), the source has no word that could stand for another person, and o is not x under
  another name. A candidate for the AI, never a finding by itself.

The translation's spellings (a glossary Rikart written Rickard) come from english_spellings(): the glossary spelling alone
never matches how the translator really writes the name."""
from __future__ import annotations

import re
from collections import defaultdict

from ..entities import (KO_FEMALE_PERSON, KO_MALE_PERSON, POSSESSIVE_HER, PRONOUN_GENDER, QUOTE_MARK,
                        PRONOUN_RE, aliases_from_descriptions, blocking_people, character_index, english_spellings,
                        gender_of, has_reference_word, named_as_subject, other_people, sound_match,
                        strict_binding)
from ..english import is_english
from ..hangul import hangul_key, latin_key
from ..model import Issue, Project
from ..text import levenshtein, snippet
from .common import Occurrences, pair_label

CHECK = "glossary"
SUBJECT_PRONOUN = re.compile(r"\b(?:he|she|his|her|himself|herself)\b", re.I)
SUBJECT_MALE = re.compile(r"\b(?:he|his|himself)\b", re.I)
SUBJECT_FEMALE = re.compile(r"\b(?:she|herself)\b", re.I)
CAPITAL = re.compile(r"\b[A-Z][a-z]+(?:[-'’][A-Za-z]+)*")
# a clause that starts with one of these has its own subject: "what she meant", "as if she weighed nothing"
COMPLEMENT = re.compile(r"\b(?:that|if|how|why|what|whether|as if|as though|than|who|whom|which)\s+(?:\w+\s+){0,2}$",
                        re.I)
# a sentence that opens with a subordinate clause has its own subject: "As he wavered, Toma stepped in"
SUBORDINATE_START = re.compile(r"(?:As|When|While|After|Before|Though|Although|Once|Since|Because|If|Until|Unless)\b")
MIN_STRICT_LINES = 2          # lines that must show a strict binding before a character is reported as certain
HIGH_STRICT_LINES = 3


def _gendered(text: str, g: str) -> bool:
    """A pronoun that clearly points at a person of gender g: he/his/himself, she/herself and possessive her (him
    and object 'her' are left out: they are often about someone the source does not name)."""
    if g == "m":
        return bool(SUBJECT_MALE.search(text))
    return bool(SUBJECT_FEMALE.search(text) or POSSESSIVE_HER.search(text))


class _Line:
    """One aligned pair with the characters its source names."""
    __slots__ = ("ch", "k", "si", "ti", "src", "tgt", "ids")

    def __init__(self, ch, k, si, ti, src, tgt, ids):
        self.ch, self.k, self.si, self.ti, self.src, self.tgt, self.ids = ch, k, si, ti, src, tgt, ids

    @property
    def loc(self) -> str:
        return pair_label(self.ch, self.k)

    def previous_target(self) -> str:
        if not self.k:
            return ""
        return " ".join(self.ch.target[j].text for j in self.ch.pairs[self.k - 1][1])


def _lines(project: Project, people) -> list[_Line]:
    out = []
    for ch in project.chapters:
        for k, (si, ti) in enumerate(ch.pairs):
            if not si or not ti:
                continue
            src = " ".join(ch.source[i].text for i in si)
            tgt = " ".join(ch.target[j].text for j in ti)
            out.append(_Line(ch, k, si, ti, src, tgt, people.find_checked(src, tgt)))
    return out


def _certain(entry, hits: list) -> Issue:
    """One finding for a character whose strict bindings contradict the glossary gender."""
    g = gender_of(entry)
    occ = Occurrences()
    words = []
    for line, (kind, word, _g) in hits:
        occ.add(line.ch.name, line.loc, snippet(line.src), snippet(line.tgt, word), [word])
        if word.lower() not in words:
            words.append(word.lower())
    shown = " / ".join(f"“{w}”" for w in words[:4])
    issue = occ.to_issue(
        CHECK, "gender-pronoun", "high" if len(hits) >= HIGH_STRICT_LINES else "medium",
        f"{entry.target} is {'male' if g == 'm' else 'female'} in the glossary, but the translation refers to "
        f"{'him' if g == 'm' else 'her'} as {shown} where the pronoun can only mean {entry.target}.",
        suggestion=f"Use {'he/his' if g == 'm' else 'she/her'} for {entry.target} (or fix the glossary gender if "
                   f"{entry.target} really is {'female' if g == 'm' else 'male'}).")
    issue.key = f"pronoun|{entry.raw}"
    issue.bucket = "certain"
    return issue


def _candidate_issue(line: _Line, entry, g: str, word: str, why: str) -> Issue:
    """One line to look at: g is the gender of the source subject (from the glossary, or from 그 / 그녀)."""
    gender = "male" if g == "m" else "female"
    if entry is not None:
        who = f"{entry.raw} (“{entry.target}”, {gender} in the glossary)"
        claim = f"“{word}” refers to {entry.target}, who is {gender}."
    else:
        who = f"a character the source calls {'그 (he)' if g == 'm' else '그녀 (she)'}"
        claim = f"“{word}” refers to the subject, whom the source calls {'그 (he)' if g == 'm' else '그녀 (she)'}."
    issue = Issue(
        CHECK, "gender-pronoun", "medium",
        f"The source line is about {who}, but the translation uses a "
        f"{'female' if g == 'm' else 'male'} pronoun (“{word}”) - {why}.",
        chapter=line.ch.name, loc=line.loc, source=snippet(line.src), target=snippet(line.tgt, word),
        highlight=[word],
        suggestion="Check who the pronoun is about; use the subject's gender if it is about the subject.",
        key=f"pronoun|{line.ch.name}|{line.loc}", bucket="candidate",
        anchor={"s": list(line.si), "t": list(line.ti), "claim": claim, "kind": "pronoun",
                "evidence": {"subject": entry.raw if entry is not None else "", "pronoun": word, "why": why}})
    return issue


def _spelling_pattern(names) -> re.Pattern | None:
    names = sorted(names, key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(map(re.escape, names)) + r")(?![A-Za-z])") if names else None


def run(project: Project) -> list[Issue]:
    entries = project.glossary
    if not entries or not any(ch.source for ch in project.chapters):
        return []
    people = character_index(entries)
    if people is None:
        return []
    lines = _lines(project, people)
    spell = english_spellings(people, ((ln.ids, ln.tgt) for ln in lines))
    project.stats["character_spellings"] = {
        entries[i].raw: sorted(s) for i, s in sorted(spell.items()) if s and len(s) > 1}
    owners: dict[str, set[int]] = defaultdict(set)         # English spelling -> characters that use it
    for i, names in spell.items():
        for n in names:
            owners[n].add(i)
    known = {}                                             # spelling -> gender, when only one gender uses it
    for n, ids in owners.items():
        genders = {gender_of(entries[i]) for i in ids}
        if len(genders) == 1 and None not in genders:
            known[n] = next(iter(genders))
    patterns = {i: _spelling_pattern(names) for i, names in spell.items()}
    aliases = aliases_from_descriptions(entries)

    issues: list[Issue] = []
    # ---- gender-pronoun, certain: a pronoun that can only mean the character, said at least twice
    strict: dict[int, list] = defaultdict(list)
    for ln in lines:
        if len(ln.ids) != 1 or ln.ids[0] not in spell:
            continue
        x = ln.ids[0]
        g = gender_of(entries[x])
        # only a name that is this character's alone (a shared family name could be a sister's)
        found = strict_binding(ln.tgt, {t for t in spell[x] if len(owners[t]) == 1}) if g else None
        if not found or found[2] == g:
            continue
        if (KO_FEMALE_PERSON if found[2] == "f" else KO_MALE_PERSON).search(ln.src):
            continue                                       # the source has a person of that gender too
        strict[x].append((ln, found))
    done: set[tuple[str, int]] = set()                      # lines already in a certain finding
    singles: list[tuple[_Line, int, tuple]] = []
    for x in sorted(strict):
        hits = strict[x]
        if len(hits) >= MIN_STRICT_LINES:
            issues.append(_certain(entries[x], hits))
            done |= {(ln.ch.name, ln.k) for ln, _ in hits}
        else:
            singles.extend((ln, x, found) for ln, found in hits)

    # ---- gender-pronoun, candidates: one per line
    for ln in lines:
        if (ln.ch.name, ln.k) in done:
            continue
        cand = _pronoun_candidate(ln, people, entries, spell, patterns, known)
        if cand:
            issues.append(cand)
    seen = {(i.chapter, i.loc) for i in issues if i.code == "gender-pronoun" and i.bucket == "candidate"}
    for ln, x, (kind, word, _g) in singles:                  # a lone strict line: certain enough for the AI only
        if (ln.ch.name, ln.loc) not in seen:
            issues.append(_candidate_issue(ln, entries[x], gender_of(entries[x]), word,
                                           f"the pronoun is tied to the name ({kind})"))

    # ---- wrong-character, candidates
    for ln in lines:
        issues.extend(_wrong_character(ln, people, entries, spell, patterns, owners, aliases))
    return issues


def _pronoun_candidate(ln: _Line, people, entries, spell, patterns, known) -> Issue | None:
    """The first English pronoun is of the other gender than the Korean subject's, and nobody else in the line
    (or the previous one) can be who it means."""
    g, subject_ids = people.subjects_checked(ln.src, ln.tgt)
    if not g:
        return None
    first = SUBJECT_PRONOUN.search(ln.tgt)
    if not first or _gendered(ln.tgt, g):
        return None
    word = first.group(0)
    if word.lower() == "her" and not POSSESSIVE_HER.match(ln.tgt, first.start()):
        return None                                        # object "her": often someone the source does not name
    pg = PRONOUN_GENDER[word.lower()]
    if pg == g:
        return None
    if any(gender_of(entries[i]) == pg for i in ln.ids):
        return None                                        # the source names a character of that gender
    if (KO_FEMALE_PERSON if pg == "f" else KO_MALE_PERSON).search(ln.src):
        return None                                        # 귀부인, 놈, 그녀 ...: a person of that gender
    before = ln.tgt[:first.start()]
    if len(QUOTE_MARK.findall(before)) % 2 or ":" in before:
        return None                                        # inside a quote, or a thought after a colon
    if word.lower() in ("he", "she") and COMPLEMENT.search(re.split(r"[,;:—–.!?]", before)[-1] + " "):
        return None                                        # "what she meant", "as if she weighed nothing"
    own = set().union(*(spell.get(i, set()) for i in subject_ids)) if subject_ids else set()
    # a source with only a pronoun as its subject (그는 ...): the names the English line shares with the source
    # line are the people the pronoun is about, not strangers - a candidate for the AI to settle
    skip = set() if subject_ids else {w for w in other_people(ln.tgt, own) if sound_match(w, ln.src)}
    if blocking_people(ln.tgt, own, pg, known, skip):
        return None                                        # the English names or describes someone else
    named = [m for t in sorted(own) for m in re.finditer(rf"(?<![A-Za-z]){re.escape(t)}(?:['’]s)?(?![A-Za-z])", ln.tgt)]
    if not named or min(m.start() for m in named) > first.start():
        # the pronoun comes before the subject's name (or the name is not there): it points back to the line before
        prev = ln.previous_target()
        if prev and (any(PRONOUN_GENDER[w.lower()] == pg for w in PRONOUN_RE.findall(prev)) or
                     (subject_ids and blocking_people(prev, own, pg, known))):
            return None
        if named:
            if prev and (QUOTE_MARK.match(prev) or QUOTE_MARK.match(prev[-1:])):
                return None                                 # "At her words, Toma ...": the speaker before
            if SUBORDINATE_START.match(re.split(r"[.!?…]\s+", before)[-1].lstrip()) or \
                    not any(named_as_subject(ln.tgt, t) for t in own):
                return None                                 # "As he wavered, Toma ...", "Her eyes caught Toma"
    else:
        last = max((m for m in named if m.start() < first.start()), key=lambda m: m.start())
        if last.group(0).endswith(("'s", "’s")) and re.search(r"[.!?…]", ln.tgt[last.end():first.start()]):
            return None                                     # "A smile tugged at Toma's lips. She ...": not him
    entry = entries[subject_ids[0]] if subject_ids else None
    why = ("several characters are named in the source line" if len(ln.ids) > 1 else
           "the subject is only a pronoun in the source" if entry is None else
           "nobody else in the line can be meant")
    return _candidate_issue(ln, entry, g, word, why)


def _wrong_character(ln: _Line, people, entries, spell, patterns, owners, aliases) -> list[Issue]:
    """Another character's name as the English subject where the source subject is character x."""
    g, subject_ids = people.subjects_checked(ln.src, ln.tgt)
    if not subject_ids or has_reference_word(ln.src):
        return []                                          # no clear subject, or a word that can mean anyone
    # the source around the line: this one and the one before (a name the translator pulled forward from the NEXT
    # line is exactly the case worth a look; a speech tag that moved is recognised by its verb)
    window_src = " ".join(ln.ch.source[i].text for pair in ln.ch.pairs[max(0, ln.k - 1):ln.k + 1] for i in pair[0])
    out = []
    names = sorted({re.sub(r"['’]s$", "", m.group(0)) for m in CAPITAL.finditer(ln.tgt)})
    for x in subject_ids:
        if x not in spell or (patterns.get(x) and patterns[x].search(ln.tgt)):
            continue                                       # x is named: nobody was put in their place
        keys = {k for k in (hangul_key(f) for f in people.forms_of(x)) if len(k) >= 3}
        if any(latin_key(n) in keys for n in names):
            continue                                       # x under a spelling the translation rarely uses
        for name in names:
            ids = owners.get(name, set())
            if len(ids) != 1 or is_english(name, 3.0):
                continue                                   # shared, or an ordinary word (Blade of Iron Blade)
            o = next(iter(ids))
            if o == x or o in aliases.get(x, ()) or x in aliases.get(o, ()):
                continue
            if name in spell[x] or not named_as_subject(ln.tgt, name):
                continue
            if people.present_in(o, window_src, name):
                continue                                   # o is in this source line or the one before
            if any(len(name) >= 4 and len(h) >= 4 and levenshtein(name.lower(), h.lower(), 1) <= 1
                   for h in spell[x]):
                continue                                   # a spelling of x one letter off: name-substitution
            out.append(Issue(
                CHECK, "wrong-character", "low",
                f"The source line is about {entries[x].raw} (“{entries[x].target}”), but the translation names "
                f"“{name}” - {entries[o].raw} (“{entries[o].target}”), who is not in this source line. Possibly "
                f"the wrong character.",
                chapter=ln.ch.name, loc=ln.loc, source=snippet(ln.src, entries[x].raw),
                target=snippet(ln.tgt, name), highlight=[name],
                suggestion=f"Check who this line is about; the source says {entries[x].raw}.",
                key=f"wrong-character|{ln.ch.name}|{ln.loc}|{name.lower()}", bucket="candidate",
                anchor={"s": list(ln.si), "t": list(ln.ti), "kind": "person",
                        "claim": f"The English says {name} does this, but the source is about "
                                 f"{entries[x].target}.",
                        "evidence": {"source_subject": entries[x].raw, "english_subject": entries[o].raw}}))
    return out
