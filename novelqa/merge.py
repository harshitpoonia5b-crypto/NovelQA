"""One card per problem: findings of different checks about the same line are merged.

The same error is often caught several ways - a wrong name by the glossary check, the name-substitution check
and the AI review; a lost number by the number check and the AI. Findings that stand for a single line are
merged when they are about the same line and (a) flag the same words, (b) one of them is the AI review of that
line, or (c) both come from the same family of checks (names, numbers, repeats). The most severe one stays as the
card; the others are listed on it as "also found by".

Unverified candidates (buckets.py) are not findings, so they never take part in that: a candidate is never the
card of a merge and never hides a finding. The one exception is the AI review of the same line: when it reports an
error where a candidate points, the review agrees with the candidate, which is listed on the review's card as "also
found by" and counts as confirmed (verdict "confirmed-by-review") with no extra request.
"""
from __future__ import annotations

import re

from . import buckets
from .model import Issue

SEV = {"high": 0, "medium": 1, "low": 2, "info": 3}
FAMILIES = [
    {"glossary-variant", "name-substitution", "wrong-character", "glossary-format", "glossary-missing",
     "glossary-conflict", "glossary-unfollowed", "glossary-nested",
     "name-variant", "name-format", "gender-pronoun", "ai-glossary", "ai-pronoun"},
    {"number-missing", "number-conflict", "time-unit", "relative-day", "ai-mistranslation", "opposite-meaning"},
    {"duplicate-paragraph", "duplicate-translation", "duplicate-passage", "repeated-sentence", "added-line"},
]
# AI review cards that say nothing about a line's wording
NOT_A_VERDICT = {"ai-unreviewed", "ai-chapter-skipped", "dismissed-by-ai"}


def _places(issue: Issue) -> set[tuple]:
    """The lines a finding is about: ("s", n) for source ¶n, ("t", n) for English ¶n."""
    loc, out = issue.loc or "", set()
    m = re.match(r"\s*¶(\d+)", loc)
    if m:
        out.add(("s", int(m.group(1))))
    for m in re.finditer(r"(?:EN|target)\s*¶(\d+)(?:\s*[–-]\s*¶?(\d+))?", loc):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        for n in range(a, min(b, a + 50) + 1):
            out.add(("t", n))
    return {(issue.chapter,) + p for p in out}


def _family(code: str) -> int | None:
    return next((n for n, fam in enumerate(FAMILIES) if code in fam), None)


def _codes(i: Issue) -> list[str]:
    return [i.code] + [a["code"] for a in i.also]


def _related(a: Issue, b: Issue) -> bool:
    ca, cb = _codes(a), _codes(b)
    if any(c.startswith("ai-") for c in ca + cb):
        return True                                 # the AI review of the line covers the whole line
    fa = {_family(c) for c in ca} - {None}
    if fa & ({_family(c) for c in cb} - {None}):
        return True
    ha = {h.lower() for h in a.highlight if h}
    hb = {h.lower() for h in b.highlight if h}
    return any(x in y or y in x for x in ha for y in hb)


def _unverified(i: Issue) -> bool:
    """A candidate nobody has confirmed yet."""
    return buckets.resolve(i) == buckets.CANDIDATE and i.verdict not in buckets.KEPT


def _candidate_places(i: Issue) -> set[tuple]:
    """Where a candidate points: its location, and the lines of its anchor (0-based there, 1-based in a loc)."""
    out = _places(i)
    for n in (i.anchor or {}).get("s", []):
        out.add((i.chapter, "s", n + 1))
    for n in (i.anchor or {}).get("t", []):
        out.add((i.chapter, "t", n + 1))
    return out


def _confirm_by_review(candidates: list[Issue], cards: list[Issue]) -> set[int]:
    """Candidates the AI review reports an error for, on the same line: they are listed on the review's card
    and become confirmed. Returns the ids of the candidates that were taken in."""
    reviews: dict[tuple, list[Issue]] = {}
    for card in cards:
        if card.code.startswith("ai-") and card.code not in NOT_A_VERDICT and card.severity != "info":
            for p in _places(card):
                reviews.setdefault(p, []).append(card)
    taken: set[int] = set()
    position = {id(c): n for n, c in enumerate(cards)}
    for cand in candidates:
        hits = [card for p in sorted(_candidate_places(cand)) for card in reviews.get(p, [])]
        if not hits:
            continue
        card = min(hits, key=lambda c: (SEV.get(c.severity, 9), position[id(c)]))
        card.also.append({"check": cand.check, "code": cand.code, "severity": cand.severity,
                          "message": cand.message, "suggestion": cand.suggestion,
                          "verdict": "confirmed-by-review"})
        cand.verdict = "confirmed-by-review"
        taken.add(id(cand))
    return taken


def _fold_glossary_variants(issues: list[Issue]) -> list[Issue]:
    """A glossary-variant card for a spelling that a name-variant card already lists next to the glossary's own
    ("Rena 167x, Lena 7x ... Glossary uses Rena") is the same problem seen twice: it moves onto that card."""
    named: dict[str, Issue] = {}
    for i in issues:
        if i.code == "name-variant" and i.key and "Glossary uses" in i.message:
            for form in i.key.split("|"):
                named.setdefault(form, i)
    if not named:
        return issues
    folded: set[int] = set()
    for g in issues:
        parts = g.key.split("|") if g.code == "glossary-variant" else []
        card = named.get(parts[2]) if len(parts) == 3 and parts[0] == "variant" else None
        if card is None:
            continue
        card.also.append({"check": g.check, "code": g.code, "severity": g.severity, "message": g.message,
                          "suggestion": g.suggestion})
        folded.add(id(g))
    return [i for i in issues if id(i) not in folded]


def merge_findings(issues: list[Issue]) -> list[Issue]:
    """The issues with findings about the same line merged into one card (see the module text). Unverified
    candidates stay where they are, unless the AI review confirms them."""
    issues = _fold_glossary_variants(issues)
    candidates = [i for i in issues if _unverified(i)]
    if candidates:
        rest = merge_findings([i for i in issues if not _unverified(i)])
        taken = _confirm_by_review(candidates, rest)
        keep = {id(i) for i in rest} | {id(i) for i in candidates if id(i) not in taken}
        return [i for i in issues if id(i) in keep]
    single = [i for i in issues if i.count <= 1 and not i.examples and _places(i)]
    if len(single) < 2:
        return issues
    by_place: dict[tuple, list[Issue]] = {}
    for i in single:
        for p in sorted(_places(i)):                  # a fixed order: the result must not depend on hash seeds
            by_place.setdefault(p, []).append(i)
    absorbed: set[int] = set()
    root: dict[int, Issue] = {}                      # an absorbed finding -> the card it now lives on

    def card_of(i: Issue) -> Issue:
        while id(i) in root:
            i = root[id(i)]
        return i

    for group in by_place.values():
        cards = []
        for i in group:
            c = card_of(i)
            if all(c is not x for x in cards):
                cards.append(c)
        if len(cards) < 2:
            continue
        # most severe first; on a tie the AI finding (it carries the corrected line), then the rule finding
        cards.sort(key=lambda i: (SEV.get(i.severity, 9), not i.code.startswith("ai-")))
        for n, primary in enumerate(cards):
            if id(primary) in absorbed:
                continue
            for other in cards[n + 1:]:
                if id(other) in absorbed or not _related(primary, other):
                    continue
                primary.also.append({"check": other.check, "code": other.code, "severity": other.severity,
                                     "message": other.message, "suggestion": other.suggestion})
                primary.also.extend(other.also)
                primary.highlight += [h for h in other.highlight if h not in primary.highlight]
                if other.diff and not primary.diff:          # keep the AI's corrected line on the card
                    primary.diff, primary.details = other.diff, other.details
                    primary.suggestion = other.suggestion or primary.suggestion
                if not primary.source and other.source:
                    primary.source = other.source
                absorbed.add(id(other))
                root[id(other)] = primary
    return [i for i in issues if id(i) not in absorbed]
