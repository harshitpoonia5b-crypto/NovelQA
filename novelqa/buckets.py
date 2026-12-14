"""Which findings are reported, which wait for the AI's keep/reject filter, and which are only diagnostics.

Line pairing (align.py) is an internal confidence layer, not evidence of an error: a source line being unmatched,
merged, moved, shorter or longer is not by itself a translation defect. So every finding belongs to a bucket:

* certain     reported directly. Only checks that are right almost always (target: 90 %+ of HIGH findings
              really need attention): exact duplicates, glossary spelling variants, name variants, glossary
              self-checks, leftover CJK, known honorifics, malformed quotes ...
* candidate   a possible problem the rules cannot prove (an omission, a number, a pronoun, a wrong character, a
              glossary term left out ...). Sent to the AI keep/reject filter (checks/ai_verify.py); kept ones are
              reported like certain findings, rejected ones are dropped. Without the AI they are listed apart as
              "unverified candidates" and never counted in the totals or as HIGH.
* diagnostic  information about the pairing and the lengths (merged or moved lines, length ratios ...). Kept in
              the statistics and the diagnostics export, never shown as a finding.

A check may set Issue.bucket itself (for example a number conflict at a sure pairing is certain, at an unsure one a
candidate); otherwise CODE_BUCKET decides, and codes not listed are certain.

Candidates are emitted one per occurrence (count 1, no examples) with an anchor the AI filter uses to build its
context block:
    anchor = {"s": [source paragraph indexes, 0-based], "t": [English paragraph indexes, 0-based],
              "claim": "<one short sentence: what the check claims>",
              "kind": FILTER_KIND value (optional; default from the code),
              "evidence": {...}  (optional, for the diagnostics export only)}
Severity is the severity the finding has once kept.
"""
from __future__ import annotations

CERTAIN, CANDIDATE, DIAGNOSTIC = "certain", "candidate", "diagnostic"

CODE_BUCKET = {
    # omissions and additions: the pairing cannot prove them (omissions sets "certain" itself for a lost chunk)
    "omitted-line": CANDIDATE, "omitted-passage": CANDIDATE,
    "added-line": DIAGNOSTIC,                   # a translator note with no source line is set certain by the check
    "moved-line": DIAGNOSTIC,
    # lengths
    "condensed": DIAGNOSTIC, "merged-lines": DIAGNOSTIC, "length-ratio": DIAGNOSTIC, "length-ratio-book": DIAGNOSTIC,
    # facts (number-conflict sets "certain" itself where the pairing is sure)
    "number-missing": CANDIDATE, "number-conflict": CANDIDATE, "opposite-meaning": CANDIDATE,
    # characters (gender-pronoun sets "certain" itself for strict bindings)
    "wrong-character": CANDIDATE, "gender-pronoun": CANDIDATE,
    # glossary and romanization
    "glossary-missing": CANDIDATE, "spelled-out-source": CANDIDATE, "romanized-sfx": CANDIDATE,
    "romanization-shape": CANDIDATE, "unknown-word": CANDIDATE, "glossary-textbook-romanization": DIAGNOSTIC,
    "glossary-contaminated": DIAGNOSTIC,        # a glossary row that is AI chatter: set aside, listed in diagnostics.csv
    # repeats: exact duplicates are certain, a second wording only possibly a repeat
    "duplicate-translation": CANDIDATE,
}

# no check emits these any more (kept so knowledge-file dismissals and old reports can be explained)
REMOVED = {"quantity-missing": "replaced by number-conflict (a count the English contradicts)",
           "duplicated-line": "covered by the exact duplicate check",
           "heading-format": "replaced by title-variant and title-spacing",
           "gender-mismatch": "part of gender-pronoun"}

# what the AI filter is asked about each candidate
FILTER_KIND = {
    "omitted-line": "omitted", "omitted-passage": "omitted", "added-line": "added",
    "number-missing": "number", "number-conflict": "number", "opposite-meaning": "meaning",
    "wrong-character": "person", "gender-pronoun": "pronoun", "glossary-missing": "glossary",
    "spelled-out-source": "romanization", "romanized-sfx": "romanization", "romanization-shape": "romanization",
    "unknown-word": "romanization",
    "duplicate-translation": "duplicate",
    # certain findings the command line moves to the candidates where the line pairing is unsure (cli._route_uncertain)
    "name-substitution": "person", "time-unit": "number", "relative-day": "number",
}

KEPT = ("kept", "confirmed-by-review")      # verdicts that make a candidate a finding


def resolve(issue) -> str:
    """The bucket of a finding: its own, else the code's default, else certain."""
    return issue.bucket or CODE_BUCKET.get(issue.code, CERTAIN)


def fill(issues) -> None:
    """Write the default bucket into every finding that has none, so later steps can read issue.bucket."""
    for i in issues:
        i.bucket = resolve(i)


def kind_of(issue) -> str:
    return (issue.anchor or {}).get("kind") or FILTER_KIND.get(issue.code, "other")


def split(issues) -> dict[str, list]:
    """{"findings": certain + kept candidates, "candidates": unverified, "rejected": rejected by the AI,
    "diagnostics": diagnostics}, each in the given order. A candidate is a finding only once it is kept (by the AI
    filter) or confirmed by the AI review of the same line."""
    out = {"findings": [], "candidates": [], "rejected": [], "diagnostics": []}
    for i in issues:
        b = resolve(i)
        if b == DIAGNOSTIC:
            out["diagnostics"].append(i)
        elif b == CANDIDATE and i.verdict == "rejected":
            out["rejected"].append(i)
        elif b == CANDIDATE and i.verdict not in KEPT:
            out["candidates"].append(i)
        else:
            out["findings"].append(i)
    return out
