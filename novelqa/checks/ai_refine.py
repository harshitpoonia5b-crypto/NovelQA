"""AI refining pass via the OpenAI API (or any OpenAI-compatible /chat/completions endpoint).

Since 1.1 the default review reports only material translation errors (--ai-answers issues): see ai_material.py,
which run() hands over to. This module keeps the shared parts (settings, HTTP client with fallbacks and caching,
answer parsing) and the earlier "every change" review (--ai-answers compact / full), described below.

Careful mode (default) reviews every line of the translation:

1. By passage (default): the source passage and the English passage (12 aligned lines by default, plus a few
   context lines on each side) are sent as two numbered blocks. The AI pairs them itself, so sentences that
   moved to a neighbouring line or a misaligned SDLXLIFF segment are not reported as missing. It returns a
   verdict for every English line (with the source lines it translates) and a list of source content that is
   not translated anywhere. By line (--ai-unit line): one aligned source/English pair at a time.
2. Every glossary entry whose source term occurs in the passage is sent (longest term first), with the lines
   it occurs in. The model must list every change separately (exact original words -> replacement, with a
   reason) plus the full corrected line. Lines it skips are asked again; anything still missing is reported.
3. The program checks the glossary itself: a line whose source has a glossary term while neither the line nor
   its neighbours use the glossary translation goes to the second check, which must fix it or say why not.
4. A second, independent pass accepts or rejects each proposed change against the source and glossary.
   Fixes that would remove a glossary term are rejected automatically.
5. Every reviewed line (also the ones that were fine) is kept for the line-by-line review export.

Fast mode uses big batches, little context and no second pass. Responses are cached on disk, so re-runs
only pay for text that changed. Uses only the standard library (no `openai` package needed).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from .. import progress, prompts
from ..entities import CharacterIndex, gender_conflict
from ..model import Issue, Project
from ..copies import chapter_copies
from ..providers import PROVIDERS, is_local, preset_for
from ..tokens import EXACT as TOKENS_EXACT, MESSAGE_OVERHEAD, count_tokens, request_tokens
from .common import build_index, pair_conf, pair_label

CHECK = "refine"
LANG_NAMES = {"ko": "Korean", "zh": "Chinese", "ja": "Japanese"}
TYPES = ("mistranslation", "omission", "compression", "addition", "glossary", "romanization", "pronoun",
         "tense", "grammar", "spelling", "punctuation", "fluency", "consistency", "style")
SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
SERVICE_TIERS = ("auto", "default", "flex", "priority", "scale")
# daily caps (free tiers) and exhausted credit: retrying does not help, stop with a clear message
DAILY_LIMIT_RE = re.compile(r"per[ _-]?day|daily|insufficient_quota|free-models-per-day|\brpd\b", re.I)
# the provider refused the content (usage policies, safety filters)
POLICY_RE = re.compile(r"content[_ -]?(?:policy|filter|management)|usage polic|safety|flagged|moderation|"
                       r"prohibited|violat|invalid_prompt|blocked|harmful|not permitted", re.I)
# an answer that is a refusal instead of the JSON that was asked for
REFUSAL_RE = re.compile(r"^\W*(?:I(?:'m| am|’m) (?:sorry|unable|not able)|I can(?:'|’)?not (?:help|assist|comply|"
                        r"continue|provide|do)|I can(?:'|’)t (?:help|assist|comply|continue|provide|do)|Sorry,? (?:but )?I|"
                        r"I won(?:'|’)t)", re.I)


class AIFailure(Exception):
    """A request that failed on one key/model. kind: refused | limit | auth | rate | timeout | rejected"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class Endpoint:
    """One key + model the requests can go to: the main one, then the fallbacks in order."""
    label: str
    base_url: str
    api_key: str
    model: str
    tier: str | None
    timeout: int
    limiter: object
    api: str = "chat"
    dropped: set = field(default_factory=set)
    disabled: str = ""                     # why this one is out for the rest of the run
    cool_until: float = 0.0                # rate limited: skipped until then
    failures: int = 0                      # consecutive timeouts / server errors


@dataclass
class AIConfig:
    model: str = "gpt-6-luna"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    chapters: set[int] | None = None        # chapter numbers to review; None = all
    focus: str = "all"                     # all | flagged
    mode: str = "careful"                  # careful | fast
    input_tokens: int | None = None        # input-token budget per request; batches are filled up to it
    output_tokens: int | None = None       # cap on each answer (max_completion_tokens)
    batch_lines: int | None = None         # lines per request (careful 12 by passage / 8 by line, fast 40;
                                           # no cap with input_tokens)
    unit: str = "passage"                  # passage: source and English as two blocks (handles moved lines)
                                           # line: one aligned source/English pair at a time
    context_lines: int | None = None       # read-only lines shown before/after (passage 3/2, line 2/0)
    max_chars: int | None = None           # source+target characters per request (careful 3500, fast 6000)
    verify: bool | None = None             # second pass on every proposed change (careful: on)
    recall: bool = False                   # high-recall mode for a report that is checked again by someone else: the
                                           # doubtful but materially plausible findings stay in the report (marked
                                           # unsure) instead of going to the second check, which only looks at
                                           # sentences the review says are missing
    max_requests: int | None = None
    workers: int | None = None             # requests in flight at the same time (default 4)
    rpm: int | None = None                 # requests per minute, shared by all parallel requests
    tpm: int | None = None                 # input tokens per minute, shared by all parallel requests
    delay: float = 0.0                     # pause after each API call, per worker
    service_tier: str | None = None        # auto | default | flex | priority | scale
    flex_fallback: bool = False            # after repeated flex "resource unavailable", use the default tier
    temperature: float | None = None       # careful: 0 unless the endpoint refuses it
    reasoning_effort: str | None = None    # reasoning models: none | minimal | low | medium | high | xhigh | max
    api: str = "auto"                      # chat | responses | auto (chat, switch to responses if refused)
    style_guide: str = ""
    reference: object | None = None        # reference.Reference: a better translation shown to the AI review
    review_copies: bool = False            # also review the second copy of chapters that contain themselves twice
    review_doubtful: bool = False          # also review chapters whose line pairing is mostly uncertain
    prompts_dir: Path | None = None        # edited prompts (default: data/prompts next to the program)
    cache_dir: Path | None = None
    dry_run: bool = False
    timeout: int | None = None             # seconds per request (default 240, flex 900)
    retry_base: float = 4.0                # first back-off wait in seconds (doubles each retry)
    answers: str = "issues"                # issues: material errors only, problems-only answers (ai_material.py);
                                           # compact / full: the earlier review of every change (answers with
                                           # only the changes / every line written out)
    fallbacks: list = field(default_factory=list)   # [{"name", "base_url", "api_key", "model"}]: tried in order
                                           # when a request is refused, hits a limit, times out or fails
    stats: dict = field(default_factory=dict)
    records: list[dict] = field(default_factory=list)   # one per reviewed line

    @property
    def material(self) -> bool:
        """The review of material errors only (the default) rather than the earlier review of every change."""
        return self.answers not in ("compact", "full")

    def resolve(self) -> "AIConfig":
        careful = self.mode != "fast"
        if self.material:
            self.answers = "issues"
            if self.input_tokens is None and self.batch_lines is None and self.max_chars is None:
                # whole request, instructions included; by chapter: whole chapters up to this size
                self.input_tokens = 24000 if self.unit == "chapter" else 6000 if careful else 7500
        budget = self.input_tokens is not None      # token budget decides batch size instead of lines/chars
        if self.unit not in ("passage", "line", "chapter") or (self.unit == "chapter" and not self.material):
            self.unit = "passage"                   # review by chapter is part of the review of material errors
        passage = self.unit in ("passage", "chapter")
        preset = preset_for(self.base_url)
        defaults = dict(batch_lines=(80 if self.material else 10**6) if budget else
                        ((12 if passage else 8) if careful else 40),
                        context_lines=3 if self.material else
                        (3 if careful else 2) if passage else (2 if careful else 0),
                        max_chars=10**9 if budget else (3500 if careful else 6000), verify=careful,
                        workers=1 if preset.get("local") else 4, rpm=preset.get("rpm"),
                        timeout=900 if self.service_tier == "flex" or preset.get("local") else 240)
        for k, v in defaults.items():
            if getattr(self, k) is None:
                setattr(self, k, v)
        # reasoning models (o-series, GPT-5/6) refuse temperature unless reasoning is switched off
        if careful and self.temperature is None and (not is_reasoning_model(self.model) or
                                                     self.reasoning_effort == "none"):
            self.temperature = 0.0
        return self


def require_key(cfg: "AIConfig") -> None:
    """Hosted providers need a key; models running on this PC (Ollama, LM Studio) do not."""
    if not cfg.api_key and not is_local(cfg.base_url):
        raise RuntimeError("No API key: choose a saved key (Manage keys…) or set the API key environment "
                           "variable (see --ai-key-env).")


def is_reasoning_model(model: str) -> bool:
    return bool(re.search(r"(?:^|/)(?:o\d|gpt-5|gpt-6)", model.lower()))


def chapter_number(name: str, position: int) -> int:
    nums = re.findall(r"\d+", name)
    return int(nums[-1]) if nums else position


def parse_ranges(spec: str) -> set[int]:
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


# ---------------------------------------------------------------------------------------------
# Prompts

REVIEW_FORMAT = """Layout of this request: each line to review is shown as [id] with its source line and its English
line (EN). Lines under "Context" are not reviewed.

Reply with JSON only:
{{"lines": [{{"id": "<id>", "verdict": "ok" or "fix",
  "changes": [{{"type": "<one of: {types}>", "severity": "high|medium|low",
               "original": "<exact words from the English line>", "replacement": "<new words>",
               "reason": "<short reason, referring to the source>"}}],
  "corrected": "<the full corrected English line, or the unchanged line if ok>"}}]}}
Return exactly one entry for every id under "Lines to review", in order.""".format(types=", ".join(TYPES))

PASSAGE_FORMAT = """Layout of this request: the source passage has numbered lines [S…] and the English translation has
numbered lines [T…]. Lines marked "· context" lie outside the part under review: use them to understand the
scene and to find content that moved, but do not review them. The line pairing of the two passages is not
given and may be off - work it out yourself.

Reply with JSON only:
{{"lines": [{{"id": "T<n>", "source": ["S<n>", ...], "verdict": "ok" or "fix",
  "changes": [{{"type": "<one of: {types}>", "severity": "high|medium|low",
               "original": "<exact words from this English line>", "replacement": "<new words>",
               "reason": "<short reason, referring to the source>"}}],
  "corrected": "<the full corrected English line, or the unchanged line if ok>"}}],
 "missing": [{{"source": "S<n>", "text": "<the source words that are not translated>",
              "translation": "<English for them>", "after": "T<n> (the English line it belongs after)",
              "severity": "high|medium|low", "reason": "<short>"}}]}}
"lines": exactly one entry for every English line not marked context, in order; "source" lists the source
lines that English line translates (empty if none). If a missing piece belongs inside an existing English line,
fix that line with an "omission" change instead. "missing" is only for source content that has no translation
anywhere in the English passage (context lines included) and no line to fit into; use [] when nothing is
missing. Content that only moved to a neighbouring English line is NOT missing.""".format(types=", ".join(TYPES))

_CHANGE = ('{{"type": "<one of: {types}>", "severity": "high|medium|low", '
           '"original": "<exact words from the English line>", "replacement": "<new words>", '
           '"reason": "<a few words, referring to the source>"}}').format(types=", ".join(TYPES))
REVIEW_FORMAT_COMPACT = """Layout of this request: each line to review is shown as [id] with its source line and its English
line (EN). Lines under "Context" are not reviewed.

Reply with JSON only - short, to keep the answer cheap:
{"ok": ["<id>", ...],
 "lines": [{"id": "<id>", "changes": [CHANGE, ...]}]}
"ok" lists every id that needs no change. "lines" has only the ids that need changes, with each change as
original -> replacement; never write out a whole line (the program applies the changes). Every id under
"Lines to review" is in exactly one of the two.""".replace("CHANGE", _CHANGE)

PASSAGE_FORMAT_COMPACT = """Layout of this request: the source passage has numbered lines [S…] and the English translation has
numbered lines [T…]. Lines marked "· context" lie outside the part under review: use them to understand the
scene and to find content that moved, but do not review them. The line pairing of the two passages is not
given and may be off - work it out yourself.

Reply with JSON only - short, to keep the answer cheap:
{"ok": ["T<n>", ...],
 "lines": [{"id": "T<n>", "source": ["S<n>", ...], "changes": [CHANGE, ...]}],
 "missing": [{"source": "S<n>", "text": "<the source words that are not translated>",
              "translation": "<English for them>", "after": "T<n> (the English line it belongs after)",
              "severity": "high|medium|low", "reason": "<short>"}]}
"ok" lists every English line (not marked context) that needs no change. "lines" has only the lines that need
changes: the source lines they translate and each change as original -> replacement; never write out a whole
line (the program applies the changes). Every English line not marked context is in exactly one of the two.
If a missing piece belongs inside an existing English line, fix that line with an "omission" change instead.
"missing" is only for source content that has no translation anywhere in the English passage (context lines
included) and no line to fit into; use [] when nothing is missing. Content that only moved to a neighbouring
English line is NOT missing.""".replace("CHANGE", _CHANGE)

SECOND_CHECK_FORMAT_COMPACT = """Reply with JSON only - short, to keep the answer cheap:
{"lines": [{"id": "<id>", "decisions": [{"n": <change number>, "accept": true or false, "reason": "<a few words>"}],
  "glossary": [{"original": "<exact words in the English line>",
                "replacement": "<the glossary translation, fitted to the sentence>", "reason": "<short>"}]}]}
Return one entry for every id under "To check"; do not write out the final line (the program applies the
accepted changes). "glossary" lists the extra changes needed for what the program flagged: the glossary
translation of a term, or a fact its checks found (a number, unit, name, gender or opposite meaning); use []
when the line is right as it is (for example the term is not really part of this line's source, a pronoun or
short form stands for it, or the program's check is wrong). For an id starting with M (content reported
missing) give one decision with "n": 1 and, if accepted, put the English to add in "final"."""

SECOND_CHECK_FORMAT = """Reply with JSON only:
{"lines": [{"id": "<id>", "decisions": [{"n": <change number>, "accept": true or false, "reason": "<short>"}],
  "glossary": [{"original": "<exact words in the English line>",
                "replacement": "<the glossary translation, fitted to the sentence>", "reason": "<short>"}],
  "final": "<final English line>"}]}
Return one entry for every id under "To check". "glossary" lists the extra changes needed for what the program
flagged: the glossary translation of a term, or a fact its checks found (a number, unit, name, gender or
opposite meaning); use [] when the line is right as it is (for example the term is not really part of this
line's source, a pronoun or short form stands for it, or the program's check is wrong). For an id starting
with M (content reported missing) give one decision with "n": 1 and, if accepted, put the English to add in
"final"."""

GLOSSARY_RULE = ("Glossary - use exactly these translations (fitted to the sentence: plural, possessive, lowercase "
                 "mid-sentence for ordinary terms). Where terms overlap, the longest one wins. A gender in brackets "
                 "is a fact about that character: pronouns for them must match it, even when the English around "
                 "it says otherwise - and a pronoun that matches it is correct. Characters with similar names are "
                 "different people (only the source name decides who is meant)")


# typical hidden thinking per request (billed as output) of reasoning models, by reasoning setting
THINKING = {"none": (0, 0), "minimal": (0, 300), "low": (400, 1500), "medium": (2000, 6000), "high": (5000, 15000),
            "xhigh": (8000, 25000), "max": (10000, 30000)}


def output_forecast(cfg: "AIConfig", lines: int, requests: int, target_tokens: int) -> str:
    """A rough forecast of the output tokens of the AI review, the part of the bill that grows fastest."""
    share_fixed = 0.25                                     # lines that typically get a change
    verify = int(requests * (0.05 if cfg.recall else 0.6)) if cfg.verify else 0   # batches with changes get a second-check request
    compact = int(lines * 6 + lines * share_fixed * 70 + verify * 8 * 40)
    full = int(target_tokens + lines * 45 + lines * share_fixed * 70 + verify * 8 * 80)
    shown = compact if cfg.answers != "full" else full
    text = (f"output forecast: answers ~{shown:,} tokens ({'compact' if cfg.answers != 'full' else 'full lines'}"
            + (f"; full lines would be ~{full:,}" if cfg.answers != "full" else f"; compact would be ~{compact:,}")
            + ")")
    if is_reasoning_model(cfg.model) and cfg.reasoning_effort != "none":
        calls = requests + verify
        level = cfg.reasoning_effort or "medium"
        lo, hi = THINKING.get(level, THINKING["medium"])
        low_lo, low_hi = THINKING["low"]
        text += (f" + hidden thinking (billed as output) at reasoning “{cfg.reasoning_effort or 'model default'}”: "
                 f"~{calls * lo / 1e6:.1f}–{calls * hi / 1e6:.1f}M tokens for ~{calls:,} requests"
                 + (f"; at “low” ~{calls * low_lo / 1e6:.1f}–{calls * low_hi / 1e6:.1f}M, at “minimal” almost none"
                    if level not in ("low", "minimal") else ""))
    return text


def review_system(lang: str, style: str, prompts_dir=None, unit: str = "line", answers: str = "compact") -> str:
    """answers: issues (material errors only - see ai_material.py), compact (every change, only the changes come
    back) or full (every change, every line written out again)."""
    if answers not in ("compact", "full"):
        from . import ai_material
        return ai_material.review_system(lang, style, prompts_dir)
    if answers == "full":
        fmt = PASSAGE_FORMAT if unit == "passage" else REVIEW_FORMAT
    else:
        fmt = PASSAGE_FORMAT_COMPACT if unit == "passage" else REVIEW_FORMAT_COMPACT
    return prompts.render("review", lang, style, prompts_dir, legacy=True) + "\n\n" + fmt


def verify_system(lang: str, style: str, prompts_dir=None, answers: str = "compact") -> str:
    if answers not in ("compact", "full"):
        from . import ai_material
        return ai_material.verify_system(lang, style, prompts_dir)
    fmt = SECOND_CHECK_FORMAT if answers == "full" else SECOND_CHECK_FORMAT_COMPACT
    return prompts.render("second_check", lang, style, prompts_dir, legacy=True) + "\n\n" + fmt


def _code(lang: str) -> str:
    return {"ko": "KO", "zh": "ZH", "ja": "JA"}.get(lang, "SRC")


def item_block(lang: str, it: dict) -> str:
    block = f"[{it['id']}]\n{_code(lang)}: {it['src']}\nEN: {it['tgt']}"
    if it.get("hints"):
        block += "\nAutomated checks flagged: " + " | ".join(it["hints"])
    return block


def context_block(lang: str, src: str, tgt: str) -> str:
    return f"{_code(lang)}: {src}\nEN: {tgt}"


REFERENCE_NOTE = ("Better translation by another translator (a rough match for this passage). Use it only to "
                  "check the meaning and to notice skipped content: the source decides, the glossary decides names "
                  "and terms, and never copy its wording or style")


def _reference_part(reference_lines) -> list[str]:
    return [REFERENCE_NOTE + ":\n" + "\n".join(f"[R{n}] {t}" for n, t in enumerate(reference_lines, 1))] \
        if reference_lines else []


def _glossary_part(glossary_lines) -> list[str]:
    return [GLOSSARY_RULE + ":\n" + "\n".join(glossary_lines)] if glossary_lines else []


def review_user(lang, glossary_lines, before, items, after, reference_lines=None) -> str:
    parts = _glossary_part(glossary_lines)
    if before:
        parts.append("Context before (do not review):\n" + "\n".join(context_block(lang, s, t) for s, t in before))
    parts.append("Lines to review:\n" + "\n\n".join(item_block(lang, it) for it in items))
    if after:
        parts.append("Context after (do not review):\n" + "\n".join(context_block(lang, s, t) for s, t in after))
    parts += _reference_part(reference_lines)
    return "\n\n".join(parts)


def _row(rid: str, text: str, context: bool) -> str:
    return f"[{rid}{' · context' if context else ''}] {text}"


def _context_pairs(ks, n_pairs, radius):
    """Context around every selected region, without repeating shared rows."""
    selected = set(ks)
    return sorted({x for k in ks for x in range(max(0, k - radius), min(n_pairs, k + radius + 1))
                   if x not in selected})


def passage_user(lang, glossary_lines, src_rows, tgt_rows, review_ids, reference_lines=None) -> str:
    """src_rows: [(id, text, context)], tgt_rows: [(id, text, context, hints)]; review_ids: T ids to review now."""
    name = LANG_NAMES.get(lang, "source")
    parts = _glossary_part(glossary_lines)
    if any(int(b[0][1:]) > int(a[0][1:]) + 1 for rows in (src_rows, tgt_rows) for a, b in zip(rows, rows[1:])):
        parts.append("These are separate excerpts from the same chapter. Paragraph IDs retain their original "
                     "positions. Gaps between IDs are text not included in this request, not missing "
                     "translations. Assess each excerpt using its own nearby context; do not join separate "
                     "excerpts into a continuous scene or report the gaps as omissions.")
    parts.append(f"Source passage ({name}):\n" + "\n".join(_row(r, t, c) for r, t, c in src_rows))
    lines = []
    for rid, text, _context, hints in tgt_rows:
        lines.append(_row(rid, text, rid not in review_ids))
        if hints and rid in review_ids:
            lines.append("    Automated checks flagged: " + " | ".join(hints))
    parts.append("English translation (review every line not marked context):\n" + "\n".join(lines))
    parts += _reference_part(reference_lines)
    return "\n\n".join(parts)


def _changes_text(it: dict) -> str:
    out = []
    if it["changes"]:
        out.append("Proposed changes:\n" + "\n".join(
            f"{n}. ({x['type']}) “{x['original']}” → “{x['replacement']}” - {x['reason']}"
            for n, x in enumerate(it["changes"], 1)))
    else:
        out.append("Proposed changes: none")
    for g in it.get("gaps", []):
        out.append(f"Glossary check by the program: the source has {g['raw']} (glossary: “{g['target']}”), but "
                   f"this line does not use “{g['target']}”. Fix it if {g['raw']} here is that term; if it means "
                   f"something else here (same spelling, different word), leave the line.")
    for f in it.get("facts", []):
        out.append(f"Fact check by the program: {f} If the source really says so and the proposed line still "
                   f"gets it wrong, fix it (under \"glossary\"); if the check is wrong, leave the line.")
    return "\n".join(out)


def verify_user(lang, glossary_lines, items) -> str:
    c = _code(lang)
    parts = _glossary_part(glossary_lines)
    blocks = [f"[{it['id']}]\n{c}: {it['src']}\nEN: {it['tgt']}\n{_changes_text(it)}" for it in items]
    parts.append("To check:\n" + "\n\n".join(blocks))
    return "\n\n".join(parts)


def passage_verify_user(lang, glossary_lines, src_rows, tgt_rows, items) -> str:
    name = LANG_NAMES.get(lang, "source")
    checked = {it["id"] for it in items}
    parts = _glossary_part(glossary_lines)
    parts.append(f"Source ({name}):\n" + "\n".join(f"[{r}] {t}" for r, t, _ in src_rows))
    parts.append("English (lines marked context are not being checked):\n" +
                 "\n".join(_row(r, t, r not in checked) for r, t, _c, _h in tgt_rows))
    blocks = []
    for it in items:
        if it["id"].startswith("M"):
            where = f" after {it['after']}" if it.get("after") else ""
            blocks.append(f"[{it['id']}] The first editor says {it['sid']} is not translated anywhere: "
                          f"“{it['text']}” → add “{it['translation']}”{where} - {it['reason']}")
        else:
            blocks.append(f"[{it['id']}] {it['tgt']}\n{_changes_text(it)}")
    parts.append("To check:\n" + "\n\n".join(blocks))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------------------------
# HTTP

class _RateLimiter:
    """Shared by all parallel requests: at most `rpm` requests and `tpm` input tokens per 60 seconds."""

    def __init__(self, rpm: int | None, tpm: int | None):
        self.rpm, self.tpm = rpm, tpm
        self.events: deque = deque()          # (time, tokens)
        self.lock = threading.Lock()

    def acquire(self, tokens: int) -> None:
        if not self.rpm and not self.tpm:
            return
        while True:
            with self.lock:
                now = time.monotonic()
                while self.events and now - self.events[0][0] >= 60:
                    self.events.popleft()
                used = sum(t for _, t in self.events)
                if (not self.rpm or len(self.events) < self.rpm) and \
                        (not self.tpm or not self.events or used + tokens <= self.tpm):
                    self.events.append((now, tokens))
                    return
                wait = 60 - (now - self.events[0][0]) + 0.05
            progress.wait(max(0.05, min(wait, 5.0)))


class _Client:
    """Sends requests and reads answers. With fallbacks, a request that is refused (content rules), hits a
    rate or daily limit, times out, or fails on the main key/model is sent to the next one in the list:

    * refused content            -> the next key/model for this request only (the next request starts again
                                    with the main one)
    * daily limit / no credit /   -> that key is left out for the rest of the run
      invalid key / unknown model
    * rate limited (after retries)-> that key rests for a minute
    * timeouts, server errors     -> the next one for this request; three in a row and that key rests 5 minutes
    Answers are cached under the request, whichever key answered, so a later run reuses them."""

    COOL_RATE, COOL_ERRORS = 60.0, 300.0

    def __init__(self, cfg: AIConfig):
        self.cfg = cfg
        self.lock = threading.Lock()
        self._local = threading.local()      # per request thread: the thinking tokens of the last answer
        self.stopped: str | None = None      # set when no key can be used any more: no further requests
        main = Endpoint("main", cfg.base_url, cfg.api_key, cfg.model, cfg.service_tier, cfg.timeout,
                        _RateLimiter(cfg.rpm, cfg.tpm), api="responses" if cfg.api == "responses" else "chat")
        self.endpoints = [main]
        for n, fb in enumerate(cfg.fallbacks or [], 1):
            base = (fb.get("base_url") or cfg.base_url).rstrip("/")
            preset = preset_for(base)
            same = base == cfg.base_url.rstrip("/")
            self.endpoints.append(Endpoint(
                fb.get("name") or f"fallback {n}", base, fb.get("api_key", cfg.api_key if same else ""),
                fb.get("model") or cfg.model, cfg.service_tier if same and "api.openai.com" in base else None,
                900 if preset.get("local") else (cfg.timeout or 240),
                main.limiter if same and fb.get("api_key", cfg.api_key) == cfg.api_key else
                _RateLimiter(preset.get("rpm"), None)))
        # kept for callers that read them
        self.limiter = main.limiter
        self.dropped = main.dropped

    @property
    def api(self) -> str:
        return self.endpoints[0].api

    def _count(self, key: str, n: int = 1) -> None:
        with self.lock:
            self.cfg.stats[key] = self.cfg.stats.get(key, 0) + n

    def _cache_file(self, system: str, user: str) -> Path | None:
        cfg = self.cfg
        key = hashlib.sha256(f"{cfg.model}\n{cfg.reasoning_effort}\n{system}\n{user}".encode("utf-8")).hexdigest()
        return cfg.cache_dir / f"{key}.json" if cfg.cache_dir else None

    def forget(self, system: str, user: str) -> None:
        """Drop the cached answer to this request (it could not be used), so asking again really asks."""
        cached = self._cache_file(system, user)
        try:
            if cached is not None:
                cached.unlink()
        except OSError:
            pass

    def chat(self, system: str, user: str, what: str = "") -> tuple[str, str]:
        """(content, finish_reason). Cached answers come back with finish_reason 'cached'.
        what: the kind of request for the call log (review, second check ...)."""
        cfg = self.cfg
        progress.check()
        cached = self._cache_file(system, user)
        if cached and cached.exists():
            self._count("cached")
            self._count("cached_tokens_est", request_tokens(system, user))
            return cached.read_text(encoding="utf-8"), "cached"
        est = request_tokens(system, user)
        self._count(f"requests_{what or 'other'}".replace(" ", "_"))
        errors = []
        for n, ep in enumerate(self._order()):
            if self.stopped:
                raise RuntimeError(self.stopped)
            if n:
                self._count("fallback_requests")
            try:
                content, finish = self._post(ep, system, user, est, what)
                if finish == "content_filter" or _refusal(content):
                    raise AIFailure("refused", "the model refused to answer")
            except AIFailure as f:
                errors.append(f"{ep.label} / {ep.model}: {f}")
                self._failed(ep, f)
                if len(self.endpoints) > 1:
                    nxt = self._next_after(ep)
                    print(f"  AI: {ep.label} / {ep.model} {self._why(f)}" +
                          (f" - trying {nxt.label} / {nxt.model}" if nxt else ""), file=sys.stderr, flush=True)
                continue
            with self.lock:
                ep.failures = 0
            self._count(f"served_by::{ep.label} / {ep.model}")
            if cached and finish != "length":          # never cache a cut-off answer
                cached.parent.mkdir(parents=True, exist_ok=True)
                tmp = cached.with_name(cached.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(content, encoding="utf-8")
                os.replace(tmp, cached)                 # never a half-written answer, even if stopped now
            if cfg.delay:
                progress.wait(cfg.delay)
            return content, finish
        if all(e.disabled for e in self.endpoints):
            with self.lock:
                self.stopped = self.stopped or (
                    "No API key can be used any more (" + "; ".join(f"{e.label}: {e.disabled}" for e in self.endpoints)
                    + "). Answers received so far are cached, so the next run continues from here.")
            raise RuntimeError(self.stopped)
        raise RuntimeError("AI request failed" + (" on every key" if len(self.endpoints) > 1 else "") + ": " +
                           " | ".join(errors))

    def _log_http(self, n, code, detail, ep, what, t0, tier, retry) -> None:
        status, kind = _http_kind(code, detail, tier)
        will_retry = retry and kind in ("rate", "timeout", "server", "flex_busy")
        self._call(n, status, ep, what, t0, kind, note=(retry if will_retry else _short(detail)))

    @staticmethod
    def _why(f: AIFailure) -> str:
        return {"refused": "refused the content", "limit": "hit its daily limit / credit",
                "auth": "was not accepted (key or model)", "rate": "is rate limited",
                "timeout": "timed out / had server errors"}.get(f.kind, f"failed ({f})")

    def _order(self) -> list[Endpoint]:
        """Usable keys/models, main first; resting ones only when nothing else is left."""
        now = time.monotonic()
        with self.lock:
            live = [e for e in self.endpoints if not e.disabled]
        ready = [e for e in live if e.cool_until <= now]
        return ready + [e for e in live if e.cool_until > now]

    def _next_after(self, ep: Endpoint) -> Endpoint | None:
        order = self._order()
        if ep in order:
            later = order[order.index(ep) + 1:]
            return later[0] if later else None
        return order[0] if order else None

    def _failed(self, ep: Endpoint, f: AIFailure) -> None:
        with self.lock:
            self.cfg.stats[f"fallback_{f.kind}"] = self.cfg.stats.get(f"fallback_{f.kind}", 0) + 1
            if f.kind in ("limit", "auth"):
                ep.disabled = str(f)[:160]
            elif f.kind == "rate":
                ep.cool_until = time.monotonic() + self.COOL_RATE
            elif f.kind in ("timeout", "rejected"):
                ep.failures += 1
                if ep.failures >= 3:
                    ep.cool_until = time.monotonic() + self.COOL_ERRORS
                    ep.failures = 0

    def _request(self, ep: Endpoint, system: str, user: str, tier: str | None) -> tuple[str, dict, dict]:
        """(url, body, optional parameters) for the API in use."""
        cfg = self.cfg
        base = ep.base_url.rstrip("/")
        reasoning = cfg.reasoning_effort if ep.model == cfg.model or is_reasoning_model(ep.model) else None
        temperature = cfg.temperature if ep.model == cfg.model or not is_reasoning_model(ep.model) else None
        if ep.api == "responses":
            body = {"model": ep.model, "instructions": system, "input": user}
            optional = {"text": {"format": {"type": "json_object"}}, "temperature": temperature,
                        "reasoning": {"effort": reasoning} if reasoning else None,
                        "service_tier": tier, "max_output_tokens": cfg.output_tokens,
                        "prompt_cache_key": self._cache_key(ep, system)}
            url = base + "/responses"
        else:
            body = {"model": ep.model, "messages": [{"role": "system", "content": system},
                                                    {"role": "user", "content": user}]}
            optional = {"response_format": {"type": "json_object"}, "temperature": temperature,
                        "reasoning_effort": reasoning, "service_tier": tier,
                        "max_completion_tokens": cfg.output_tokens, "prompt_cache_key": self._cache_key(ep, system)}
            url = base + "/chat/completions"
        for name, value in optional.items():
            if value is not None and name not in ep.dropped:
                body[name] = value
        return url, body, optional

    def _cache_key(self, ep: Endpoint, system: str) -> str | None:
        """Same key for every request sharing these instructions, so OpenAI can reuse its prompt cache
        (repeated instruction tokens are billed at a discount). Only sent to OpenAI itself."""
        if "api.openai.com" not in ep.base_url:
            return None
        return "novelqa-" + hashlib.sha256(f"{ep.model}\n{system}".encode("utf-8")).hexdigest()[:24]

    def _read(self, ep: Endpoint, data: dict) -> tuple[str, str, int, int]:
        """(content, finish reason, input tokens, output tokens) from either API's response."""
        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        if details.get("cached_tokens"):
            self._count("cached_prompt_tokens", details["cached_tokens"])
        out_details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        self._local.thinking = int(out_details.get("reasoning_tokens") or 0)   # billed as output, never shown
        if self._local.thinking:
            self._count("reasoning_tokens", self._local.thinking)
        if ep.api == "responses":
            parts = [c.get("text", "") for item in data.get("output") or [] if item.get("type") == "message"
                     for c in item.get("content") or [] if c.get("type") in ("output_text", "text")]
            content = "".join(parts) or data.get("output_text") or ""
            incomplete = (data.get("incomplete_details") or {}).get("reason")
            finish = "length" if data.get("status") == "incomplete" and incomplete == "max_output_tokens" else \
                "content_filter" if incomplete == "content_filter" else "stop"
            return content, finish, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        finish = choice.get("finish_reason") or ""
        if message.get("refusal") and not message.get("content"):
            finish = "content_filter"
        return (message.get("content") or "", finish,
                usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    def _call(self, n: int, status: str, ep: Endpoint, what: str, t0: float, kind: str,
              tokens=None, note: str = "") -> None:
        """Count the call by result and write its line in the log."""
        self._count(f"calls_{kind}")
        thinking = getattr(self._local, "thinking", 0) if tokens else 0
        self._local.thinking = 0
        if thinking:
            note = f"{thinking:,} of the output was thinking" + (f" · {note}" if note else "")
        model = ep.model if len(self.endpoints) == 1 else f"{ep.label} / {ep.model}"
        progress.log_call(n, status, model, what, time.monotonic() - t0, tokens, note, problem=kind != "ok")

    def _post(self, ep: Endpoint, system: str, user: str, est_tokens: int, what: str = "") -> tuple[str, str]:
        cfg = self.cfg
        tier = ep.tier
        delay, flex_misses, attempt = cfg.retry_base, 0, 0
        # with somewhere to fall back to, give up on this key sooner
        tries = 3 if len(self.endpoints) > 1 else 8
        while True:
            attempt += 1
            if self.stopped:
                raise RuntimeError(self.stopped)
            progress.check()
            url, body, optional = self._request(ep, system, user, tier)
            headers = {"Content-Type": "application/json"}
            if ep.api_key:
                headers["Authorization"] = f"Bearer {ep.api_key}"
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers=headers)
            ep.limiter.acquire(est_tokens)
            n, t0 = progress.next_call(), time.monotonic()
            retry = f"try {attempt + 1}/{tries} in {min(delay, 120):.0f}s" if attempt < tries else ""
            try:
                with urllib.request.urlopen(req, timeout=ep.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content, finish, p_tok, c_tok = self._read(ep, data)
                if finish == "content_filter" or _refusal(content):
                    self._call(n, "REFUSED (content filter / prohibited content)", ep, what, t0, "refused",
                               (p_tok, c_tok))
                elif finish == "length":
                    self._call(n, "CUT OFF (answer hit the length limit)", ep, what, t0, "cut_off", (p_tok, c_tok))
                else:
                    self._call(n, "ok", ep, what, t0, "ok", (p_tok, c_tok))
                self._count("requests_sent")
                self._count("est_prompt_tokens", est_tokens)
                self._count("prompt_tokens", p_tok)
                self._count("completion_tokens", c_tok)
                self._count(f"tier_{data.get('service_tier') or 'unreported'}")
                if finish == "length":
                    self._count("cut_off_answers")
                return content, finish
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:600]
                low = detail.lower()
                self._log_http(n, e.code, detail, ep, what, t0, tier, retry)
                if e.code in (400, 404) and ep.api == "chat" and cfg.api == "auto" and "responses" in low \
                        and ("not supported" in low or "only supported" in low or "unsupported" in low
                             or e.code == 404):
                    with self.lock:                     # model only works through the Responses API
                        ep.api = "responses"
                    self._count("switched_to_responses_api")
                    continue
                if e.code == 400:
                    refused = [p for p in optional if p in body and p not in ep.dropped
                               and re.search(rf"\b{re.escape(p)}\b", detail)]
                    if refused:                         # endpoint/model without that option: retry without
                        ep.dropped.update(refused)
                        self._count("dropped_" + "_".join(refused))
                        continue
                if e.code in (400, 403, 422) and POLICY_RE.search(detail):
                    raise AIFailure("refused", f"content refused ({e.code}): {detail[:200]}") from None
                if e.code == 402 or (e.code == 429 and DAILY_LIMIT_RE.search(detail)):
                    if len(self.endpoints) == 1:
                        with self.lock:
                            self.stopped = ("The provider's daily limit (or your credit) is used up - try again "
                                            "later or use another key (or add a fallback key). Answers received so "
                                            f"far are cached, so the next run continues from here. ({detail[:200]})")
                        raise RuntimeError(self.stopped)
                    raise AIFailure("limit", f"daily limit / credit used up ({e.code})") from None
                if e.code in (401, 403) or (e.code == 404 and "model" in low):
                    if len(self.endpoints) == 1:
                        raise RuntimeError(f"AI request failed ({e.code}): {detail}") from None
                    raise AIFailure("auth", f"not accepted ({e.code}): {detail[:160]}") from None
                if e.code == 429 and tier == "flex" and "rate limit" not in low:
                    # Flex capacity is temporarily unavailable (not billed): wait and try again
                    flex_misses += 1
                    self._count("flex_unavailable")
                    if cfg.flex_fallback and flex_misses >= 3:
                        tier = "default"
                        self._count("flex_fallbacks")
                        continue
                    if flex_misses <= 12:
                        progress.wait(min(delay, 120))
                        delay *= 2
                        continue
                if e.code in (408, 409, 429, 500, 502, 503, 504) and attempt < tries:
                    wait = e.headers.get("Retry-After") if e.headers else None
                    try:
                        wait_s = float(wait) if wait else delay
                    except ValueError:
                        wait_s = delay
                    progress.wait(min(wait_s, 120))
                    delay *= 2
                    continue
                if len(self.endpoints) == 1:
                    raise RuntimeError(f"AI request failed ({e.code}): {detail}") from None
                kind = "rate" if e.code == 429 else "timeout" if e.code >= 500 or e.code == 408 else "rejected"
                raise AIFailure(kind, f"{e.code}: {detail[:160]}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                timed_out = isinstance(e, TimeoutError) or "timed out" in str(e).lower()
                self._call(n, f"TIMEOUT after {ep.timeout}s" if timed_out else f"CONNECTION FAILED ({e})"[:120],
                           ep, what, t0, "timeout" if timed_out else "connection", note=retry)
                if attempt < tries:
                    progress.wait(min(delay, 120))
                    delay *= 2
                    continue
                if len(self.endpoints) == 1:
                    raise RuntimeError(f"AI request failed: {e}") from None
                raise AIFailure("timeout", str(e)) from None


def _refusal(content: str) -> bool:
    return bool(REFUSAL_RE.search(content or "")) and "{" not in (content or "")


HTTP_LABELS = {400: "BAD REQUEST", 401: "KEY NOT ACCEPTED", 402: "NO CREDIT", 403: "FORBIDDEN", 404: "NOT FOUND",
               408: "TIMEOUT", 409: "CONFLICT", 413: "TOO LARGE", 422: "REJECTED", 429: "RATE LIMITED",
               500: "SERVER ERROR", 502: "BAD GATEWAY", 503: "UNAVAILABLE", 504: "GATEWAY TIMEOUT"}


def _http_kind(code: int, detail: str, tier) -> tuple[str, str]:
    """(status text, counter) for a failed call."""
    low = detail.lower()
    if code in (400, 403, 422) and POLICY_RE.search(detail):
        return f"REFUSED ({code}, prohibited content)", "refused"
    if code == 402 or (code == 429 and DAILY_LIMIT_RE.search(detail)):
        return f"DAILY LIMIT / NO CREDIT ({code})", "limit"
    if code == 429 and tier == "flex" and "rate limit" not in low:
        return "FLEX BUSY (429)", "flex_busy"
    if code == 429:
        return "RATE LIMITED (429)", "rate"
    if code in (408, 504):
        return f"TIMEOUT ({code})", "timeout"
    if code >= 500:
        return f"{HTTP_LABELS.get(code, 'SERVER ERROR')} ({code})", "server"
    return f"{HTTP_LABELS.get(code, 'FAILED')} ({code})", "error"


def _short(detail: str) -> str:
    try:
        data = json.loads(detail)
        msg = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else data.get("error")
        detail = str(msg or detail)
    except (ValueError, AttributeError):
        pass
    return re.sub(r"\s+", " ", detail).strip()[:140]


def _parse_obj(content: str):
    """The JSON object (or list) in an answer, tolerating code fences and text around it."""
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _rows(data, keys) -> list[dict]:
    if isinstance(data, dict):
        data = next((data[k] for k in keys if isinstance(data.get(k), list)), [])
    elif keys == ("missing",):
        return []
    return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []


def _parse(content: str) -> list[dict]:
    return _rows(_parse_obj(content), ("lines", "issues", "entries", "findings"))


# ---------------------------------------------------------------------------------------------
# Helpers

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')).strip()


def find_span(original: str, line: str) -> str | None:
    """The exact text in `line` that `original` refers to (tolerates quote/space differences)."""
    if not original:
        return None
    if original in line:
        return original
    no, nl = _norm(original).lower(), _norm(line).lower()
    i = nl.find(no)
    if i < 0:
        return None
    # map back by searching the same letters in the original line
    pattern = r"\s*".join(re.escape(ch) if ch not in "'\"" else "['’‘\"“”]" for ch in _norm(original) if ch != " ")
    m = re.search(pattern, line, re.I)
    return m.group(0) if m else None


def word_diff(old: str, new: str) -> list[list[str]]:
    """[["=", text], ["-", removed], ["+", added]] at word level."""
    a = re.findall(r"\s+|[\w'’]+|[^\w\s]", old)
    b = re.findall(r"\s+|[\w'’]+|[^\w\s]", new)
    out: list[list[str]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(["=", "".join(a[i1:i2])])
        else:
            if i2 > i1:
                out.append(["-", "".join(a[i1:i2])])
            if j2 > j1:
                out.append(["+", "".join(b[j1:j2])])
    return out


_LATIN = re.compile(r"[A-Za-z0-9À-ÿ]")


def _fit(left: str, old: str, new: str, right: str) -> tuple[str, bool]:
    """The replacement as it must be written where it meets the text around it, and whether the space before the
    span has to go. A word that now touches another word was a boundary the old span supplied (a CJK character glued to
    an English word, an em dash): several口诀 -> several oral formulas, throne—collided -> throne collided; never
    severaloral formulas / thronecollided. A deleted word does not leave two spaces or a space before a comma."""
    if new:
        if left and _LATIN.match(left) and _LATIN.match(new[0]) and not (old and _LATIN.match(old[0])):
            new = " " + new
        if right and _LATIN.match(right) and _LATIN.match(new[-1]) and not (old and _LATIN.match(old[-1])):
            new = new + " "
        return new, False
    return new, left == " " and (right == " " or right in ",.;:!?)]”’\"'")


def apply_changes(line: str, changes: list[dict]) -> str:
    """The line with each change made. A change whose words occur more than once in the line is not made (it is
    not clear which one the reviewer meant: "strawberry jam ... to drive away jam"); the program's own spelling
    fixes (origin program) go through the line one occurrence at a time, so repeats are fine for them. The
    replacement is fitted to the text around it (_fit): no words glued together, no doubled space."""
    for c in changes:
        span = c.get("span")
        if not span or span not in line:
            continue
        if c.get("origin") != "program" and line.count(span) > 1:
            continue
        i = line.find(span)
        j = i + len(span)
        new, drop_space = _fit(line[i - 1] if i else "", span, c["replacement"], line[j] if j < len(line) else "")
        start = i - 1 if drop_space else i
        line = line[:start] + new + line[j:]
        if not new and start and line[start - 1:start + 1] in (",,", ";;", "::"):
            line = line[:start] + line[start + 1:]              # tired, very, and old -> tired, and old
    return line


def _clean_changes(raw, tgt: str) -> list[dict]:
    out = []
    for c in raw if isinstance(raw, list) else []:
        if not isinstance(c, dict):
            continue
        original = str(c.get("original", "")).strip()
        replacement = str(c.get("replacement", "")).strip()
        if original == replacement:
            continue
        typ = str(c.get("type", "style")).lower().strip()
        sev = str(c.get("severity", "low")).lower().strip()
        out.append({"type": typ if typ in TYPES else "style",
                    "severity": sev if sev in SEVERITY_RANK else "low",
                    "original": original, "replacement": replacement,
                    "reason": str(c.get("reason", "")).strip(),
                    "span": find_span(original, tgt)})
    return out


def _rid(value) -> str:
    """'T44' from 'T44', '[T44]', 'T44 · context' ..."""
    return re.sub(r"\s.*", "", str(value or "").strip().strip("[]").strip())


def _ids_of(value) -> list[str]:
    """['S43', 'S44', 'S45'] from ["S43", "S44"], "S43, S44", "S43-S45" ..."""
    text = " ".join(map(str, value)) if isinstance(value, list) else str(value or "")
    out = []
    for m in re.finditer(r"\b([STM])(\d+)(?:\s*[-–]\s*\1?(\d+))?", text):
        a = int(m.group(2))
        b = int(m.group(3)) if m.group(3) else a
        out += [f"{m.group(1)}{n}" for n in range(a, b + 1 if a <= b <= a + 50 else a + 1)]
    return list(dict.fromkeys(out))


def _accepted(decisions) -> tuple[set[int], dict[int, str]]:
    accepted, reasons = set(), {}
    for x in decisions if isinstance(decisions, list) else []:
        if not isinstance(x, dict):
            continue
        try:
            n = int(x.get("n"))
        except (TypeError, ValueError):
            continue
        reasons[n] = str(x.get("reason", ""))
        if x.get("accept") is True or str(x.get("accept")).lower() == "true":
            accepted.add(n)
    return accepted, reasons


def _span_label(idxs) -> str:
    idxs = sorted(idxs)
    return f"¶{idxs[0] + 1}" + (f"–{idxs[-1] + 1}" if len(idxs) > 1 else "") if idxs else ""


def ask_ids(client: "_Client", system: str, build, todo: list[dict], depth: int = 0, what: str = ""
            ) -> tuple[dict[str, dict], list[dict]]:
    """(answers by id for `todo`, extra 'missing' entries). build(items) makes the request text. Re-asks
    skipped ids and halves the batch if the answer was cut off."""
    results: dict[str, dict] = {}
    missing: list[dict] = []
    pending = todo
    for _attempt in range(3):
        content, finish = client.chat(system, build(pending), what)
        data = _parse_obj(content)
        wanted = {it["id"] for it in pending}
        if isinstance(data, dict) and isinstance(data.get("ok"), list):     # compact answers: ids only
            for rid in map(_rid, data["ok"]):
                rid = rid if rid in wanted or "T" + rid not in wanted else "T" + rid
                if rid in wanted and rid not in results:
                    results[rid] = {"id": rid, "verdict": "ok", "changes": []}
        for r in _rows(data, ("lines", "issues", "entries", "findings")):
            rid = _rid(r.get("id"))
            if rid not in wanted and "T" + rid in wanted:
                rid = "T" + rid                     # "44" for "T44"
            if rid in wanted and rid not in results:
                results[rid] = r
        missing += _rows(data, ("missing",))
        pending = [it for it in todo if it["id"] not in results]
        if not pending:
            break
        if finish == "length" and len(pending) > 1 and depth < 6:
            half = len(pending) // 2
            for part in (pending[:half], pending[half:]):
                more, more_missing = ask_ids(client, system, build, part, depth + 1, what)
                results.update(more)
                missing += more_missing
            break
    return results, missing


# ---------------------------------------------------------------------------------------------

def run(project: Project, cfg: AIConfig, hints: dict | None = None, facts: dict | None = None) -> list[Issue]:
    """hints: {(chapter name, pair index): [short notes from the rule-based checks]}
    facts: the same for findings the checks are sure about (numbers, units, names, gender ...): they also go to
    the second check, which can add the fix when the first review missed it."""
    cfg.resolve()
    if cfg.material:
        from . import ai_material
        return ai_material.run(project, cfg, hints, facts)
    hints = hints or {}
    facts = facts or {}
    passage = cfg.unit == "passage"
    chapters = [ch for n, ch in enumerate(project.chapters, 1)
                if ch.source and ch.pairs and (cfg.chapters is None or chapter_number(ch.name, n) in cfg.chapters)]
    index = build_index(project) if project.glossary else None
    entries = project.glossary
    people = CharacterIndex(entries) if entries else None
    lang = project.lang

    def pair_text(ch, k):
        si, ti = ch.pairs[k]
        return (" ".join(ch.source[i].text for i in si), " ".join(ch.target[j].text for j in ti))

    r_system = review_system(lang, cfg.style_guide, cfg.prompts_dir, cfg.unit, cfg.answers)
    v_system = verify_system(lang, cfg.style_guide, cfg.prompts_dir, cfg.answers)
    sys_tokens = count_tokens(r_system) + MESSAGE_OVERHEAD + 40      # + section headers

    def gl_line(i, where=()) -> str:
        e = entries[i]
        return f"- {e.raw} = {e.target}" + (f" ({e.gender})" if e.gender else "") + \
            (f"   [in {', '.join(where[:6])}]" if where else "")

    gl_tok_cache: dict[int, int] = {}

    def gl_tokens(ids) -> int:
        total = 0
        for i in ids:
            if i not in gl_tok_cache:
                gl_tok_cache[i] = count_tokens(gl_line(i)) + (6 if passage else 1)
            total += gl_tok_cache[i]
        return total

    def glossary_for(texts_with_ids) -> list[str]:
        """Every glossary entry whose source term occurs in the texts - longest term first, no cap. Characters
        named by their given name only (서하 for 진서하) are listed too, so the AI never has to guess who it is."""
        if not index:
            return []
        where: dict[int, list[str]] = {}
        short: dict[int, set[str]] = {}
        full: set[int] = set()
        for rid, text in texts_with_ids:
            found = set(index.source_ids(text))
            full |= found
            for i in found:
                where.setdefault(i, [])
                if rid and rid not in where[i]:
                    where[i].append(rid)
            for m in (people.regex.finditer(text) if people and people.regex else ()):
                ids = people.by_form.get(m.group(0), set())
                if len(ids) == 1 and m.group(0) != entries[next(iter(ids))].raw:
                    i = next(iter(ids))
                    where.setdefault(i, [])
                    if rid and rid not in where[i]:
                        where[i].append(rid)
                    short.setdefault(i, set()).add(m.group(0))
        order = sorted(where, key=lambda i: (-len(entries[i].raw), entries[i].raw, i))
        return [gl_line(i, where[i] if passage else ()) +
                (f"   (written {' / '.join(sorted(short[i]))} in this text)" if i in short and i not in full else "")
                for i in order]

    def rows_of(ch, k, context: bool, with_hints: bool = True):
        si, ti = ch.pairs[k]
        src = [(f"S{i + 1}", ch.source[i].text, context) for i in si]
        notes = hints.get((ch.name, k), [])[:4] if with_hints and not context else []
        tgt = [(f"T{j + 1}", ch.target[j].text, context, notes if n == 0 else []) for n, j in enumerate(ti)]
        return src, tgt

    def pair_tokens(ch, k, context: bool) -> int:
        if passage:
            src, tgt = rows_of(ch, k, context)
            return sum(count_tokens(_row(r, t, c)) + 1 for r, t, c in src) + \
                sum(count_tokens(_row(r, t, c)) + 1 + (count_tokens(" | ".join(h)) + 6 if h else 0)
                    for r, t, c, h in tgt)
        if context:
            return count_tokens(context_block(lang, *pair_text(ch, k))) + 1
        return count_tokens(item_block(lang, make_item(ch, k))) + 2

    def reference_for(ch, ks) -> list[str]:
        if cfg.reference is None:
            return []
        targets = [j for k in ks for j in ch.pairs[k][1]]
        return cfg.reference.lines_for(ch.name, targets)

    def make_item(ch, k) -> dict:
        src, tgt = pair_text(ch, k)
        return {"id": str(k + 1), "k": k, "j": 0, "targets": list(ch.pairs[k][1]), "src": src,
                "src_idx": list(ch.pairs[k][0]),
                "tgt": tgt or "(missing - no translation)", "hints": hints.get((ch.name, k), [])[:4],
                "loc": pair_label(ch, k)}

    # ---- batches: consecutive reviewable lines, filled up to the line/char/token limits; flagged passage review
    # packs separate regions of one chapter into the same request
    pack_regions = cfg.focus == "flagged" and passage
    batches = []          # (chapter, [pair indexes], estimated input tokens of the review request)
    over_budget = 0
    copies = {} if cfg.review_copies else chapter_copies(project)
    skipped_copies = 0
    for ch in chapters:
        reviewable = []
        cut_src, cut_tgt = copies.get(ch.name, (None, None))
        for k, (si, ti) in enumerate(ch.pairs):
            if (cut_tgt is not None and ti and min(ti) >= cut_tgt) or \
                    (cut_tgt is not None and not ti and cut_src is not None and si and min(si) >= cut_src):
                skipped_copies += 1
                continue                               # the chapter's second copy: not worth reviewing twice
            src, tgt = pair_text(ch, k)
            if not src.strip() and not tgt.strip():
                continue
            if si and {ch.source[i].kind for i in si} == {"hr"}:
                continue
            reviewable.append(k)
        if cfg.focus == "flagged":
            hot = {k for (name, k) in hints if name == ch.name}
            keep = {x for k in hot for x in (k - 1, k, k + 1)}
            reviewable = [k for k in reviewable if k in keep]

        def estimate(ks, ids_, item_tok_, ch=ch):
            ctx = _context_pairs(ks, len(ch.pairs), cfg.context_lines)
            ctx_ids = set()
            if passage and index:
                for k in ctx:
                    ctx_ids |= index.source_ids(pair_text(ch, k)[0])
            ref_tok = sum(count_tokens(t) + 4 for t in reference_for(ch, sorted(set(ks) | set(ctx))))
            return sys_tokens + (100 if pack_regions else 0) + item_tok_ + gl_tokens(ids_ | ctx_ids) + ref_tok + \
                sum(pair_tokens(ch, k, True) for k in ctx)

        cur, size, ids, item_tok = [], 0, set(), 0
        for k in reviewable:
            src, tgt = pair_text(ch, k)
            n = len(src) + len(tgt)
            t_item = pair_tokens(ch, k, False)
            k_ids = set(index.source_ids(src)) if index else set()
            if cur:
                full = len(cur) >= cfg.batch_lines or size + n > cfg.max_chars or \
                    (not pack_regions and k != cur[-1] + 1)
                if not full and cfg.input_tokens:
                    full = estimate(cur + [k], ids | k_ids, item_tok + t_item) > cfg.input_tokens
                if full:
                    batches.append((ch, cur, estimate(cur, ids, item_tok)))
                    cur, size, ids, item_tok = [], 0, set(), 0
            cur.append(k)
            size += n
            ids |= k_ids
            item_tok += t_item
        if cur:
            batches.append((ch, cur, estimate(cur, ids, item_tok)))
    if cfg.input_tokens:
        over_budget = sum(1 for _, _, t in batches if t > cfg.input_tokens)
    if cfg.max_requests is not None:
        batches = batches[: cfg.max_requests]

    n_lines = sum(len(b) for _, b, _ in batches)
    toks = [t for _, _, t in batches]
    cfg.stats.update(lines=n_lines, review_requests=len(batches), chapters=len({c.name for c, _, _ in batches}),
                     est_review_tokens=sum(toks), mode=cfg.mode, unit=cfg.unit)
    method = "counted with tiktoken" if TOKENS_EXACT else "estimated; pip install tiktoken for exact counts"
    print(f"AI refine ({cfg.mode}, by {cfg.unit}): {n_lines:,} lines in {len(batches):,} review requests from "
          f"{cfg.stats['chapters']} chapter(s), model {cfg.model}"
          f"{', tier ' + cfg.service_tier if cfg.service_tier else ''}, up to {cfg.workers} at once.", file=sys.stderr)
    if toks:
        print(f"  input tokens per review request ({method}): avg {sum(toks) // len(toks):,}, max {max(toks):,}"
              f"{f', budget {cfg.input_tokens:,}' if cfg.input_tokens else ''}; review total ~{sum(toks):,}"
              f"{' + a second-check request for each batch with proposed changes' if cfg.verify else ''}.",
              file=sys.stderr)
    if toks:
        tgt_tokens = sum(len(ch.target[j].text) for ch, ks, _ in batches for k in ks for j in ch.pairs[k][1]) // 4
        print("  " + output_forecast(cfg, n_lines, len(batches), tgt_tokens), file=sys.stderr)
    if skipped_copies:
        print(f"  skipped {skipped_copies:,} lines in the second copy of {len(copies)} chapter(s) that contain the "
              f"chapter twice (the fixed EPUB removes these copies).", file=sys.stderr)
    if over_budget:
        print(f"  note: {over_budget} request(s) exceed the budget on their own (one very long line, or the "
              f"instructions/glossary/context alone) and are sent as small as possible.", file=sys.stderr)
    if cfg.dry_run or not batches:
        return []
    require_key(cfg)

    client = _Client(cfg)

    def ask(system: str, build, todo: list[dict]) -> tuple[dict[str, dict], list[dict]]:
        return ask_ids(client, system, build, todo, what="review" if system == r_system else "second check")

    def gaps_of(src_text: str, line: str, neighbours: list[str]) -> list[dict]:
        """Glossary terms in the source whose translation is in neither the line nor its neighbours."""
        if not index or not src_text:
            return []
        out = []
        for i in sorted(index.source_ids(src_text), key=lambda i: -len(entries[i].raw)):
            e = entries[i]
            if lang == "ko" and len(e.raw) < 2:
                continue                                # one-syllable terms match too much
            if index.presence(i, line) or any(index.presence(i, nb) for nb in neighbours if nb):
                continue
            out.append({"id": i, "raw": e.raw, "target": e.target})
        return out[:4]

    def apply_verdicts(items, decisions):
        for it in items:
            d = decisions.get(it["id"])
            if d is None:
                it["verify_missing"] = True        # keep the proposal, but say it was not double-checked
                continue
            accepted, reasons = _accepted(d.get("decisions"))
            keep, rej = [], []
            for n, c in enumerate(it["changes"], 1):
                (keep if n in accepted else rej).append(dict(c, verdict_reason=reasons.get(n, "")))
            added = []
            for c in _clean_changes(d.get("glossary"), it["tgt"]):
                gap = next((g for g in it.get("gaps", []) if g["target"].lower() in c["replacement"].lower()), None)
                if gap or not it.get("facts"):
                    added.append(dict(c, type="glossary", severity="medium",
                                      reason=c["reason"] or (f"glossary: {gap['raw']} = {gap['target']}" if gap else
                                                             "glossary"),
                                      verdict_reason="added by the second check (glossary)"))
                else:
                    added.append(dict(c, type="mistranslation", severity="high",
                                      reason=c["reason"] or "the program's fact check",
                                      verdict_reason="added by the second check (fact check)"))
            it["changes"], it["rejected"] = keep + added, rej
            final = str(d.get("final", "")).strip()
            it["corrected"] = final if it["changes"] else it["tgt"]

    def safeguard(it):
        """Deterministic checks on the final line; returns nothing, updates the item."""
        if not it["changes"]:
            it["corrected"] = it["tgt"]
            return
        fixed = it["corrected"] or apply_changes(it["tgt"], it["changes"])
        if fixed == it["tgt"]:
            fixed = apply_changes(it["tgt"], it["changes"])
        note = []
        if index:
            for i in index.source_ids(it["src"]):
                before_ok = index.presence(i, it["tgt"]) == "full"
                if before_ok and index.presence(i, fixed) != "full":
                    note.append(f"the fix would drop the glossary term “{entries[i].target}”")
        if note:
            it["rejected"] += [dict(c, verdict_reason="; ".join(note)) for c in it["changes"]]
            it["changes"], fixed = [], it["tgt"]
        # a pronoun change against the glossary gender of the line's subject is never made
        bad = [(c, why) for c in it["changes"] for why in [gender_conflict(it["src"], c["original"],
                                                                           c["replacement"], people)] if why]
        if bad:
            it["rejected"] += [dict(c, verdict_reason=why) for c, why in bad]
            it["changes"] = [c for c in it["changes"] if all(c is not b for b, _ in bad)]
            fixed = apply_changes(it["tgt"], it["changes"]) if it["changes"] else it["tgt"]
        it["corrected"] = fixed

    def take_review(it, r):
        it["reviewed"] = r is not None
        it["changes"] = _clean_changes(r.get("changes"), it["tgt"]) if r else []
        it["corrected"] = str(r.get("corrected", "")).strip() if r else ""
        it["rejected"] = []

    def current(it) -> str:
        if not it.get("changes"):
            return it["tgt"]
        return it.get("corrected") or apply_changes(it["tgt"], it["changes"])

    # ---- line by line: each aligned pair is one item
    def work_lines(batch):
        ch, ks, _ = batch
        progress.set_label(f"{ch.name} EN {_span_label([j for k in ks for j in ch.pairs[k][1]])}")
        items = [make_item(ch, k) for k in ks]
        before = [pair_text(ch, k) for k in range(max(0, ks[0] - cfg.context_lines), ks[0])]
        after = [pair_text(ch, k) for k in range(ks[-1] + 1, min(len(ch.pairs), ks[-1] + 1 + cfg.context_lines))]
        gl = glossary_for([(it["id"], it["src"]) for it in items])

        ref_lines = reference_for(ch, list(range(max(0, ks[0] - cfg.context_lines),
                                                 min(len(ch.pairs), ks[-1] + 1 + cfg.context_lines))))
        results, _ = ask(r_system, lambda todo: review_user(lang, gl, before, todo, after, ref_lines), items)
        for it in items:
            take_review(it, results.get(it["id"]))
        for it in items:
            if it["reviewed"] and it["tgt"] != "(missing - no translation)":
                k = it["k"]
                nbs = [pair_text(ch, x)[1] for x in (k - 1, k + 1) if 0 <= x < len(ch.pairs)]
                it["gaps"] = gaps_of(it["src"], current(it), nbs)
                it["facts"] = facts.get((ch.name, k), [])[:3]
        to_verify = [it for it in items if it["changes"] or it.get("gaps") or it.get("facts")]
        if cfg.verify and to_verify:
            decisions, _ = ask(v_system, lambda todo: verify_user(lang, gl, todo), to_verify)
            apply_verdicts(to_verify, decisions)
        for it in items:
            safeguard(it)
        return ch, items, []

    # ---- by passage: the AI sees the source and the English passage as two blocks and pairs them itself
    def work_passage(batch):
        ch, ks, _ = batch
        progress.set_label(f"{ch.name} EN {_span_label([j for k in ks for j in ch.pairs[k][1]])}")
        in_batch = set(ks)
        included = sorted(in_batch | set(_context_pairs(ks, len(ch.pairs), cfg.context_lines)))
        src_rows, tgt_rows, items = [], [], []
        for k in included:
            s_rows, t_rows = rows_of(ch, k, k not in in_batch)
            src_rows += s_rows
            tgt_rows += t_rows
            if k in in_batch:
                si, ti = ch.pairs[k]
                for n, j in enumerate(ti):
                    items.append({"id": f"T{j + 1}", "k": k, "j": j, "targets": [j], "tgt": ch.target[j].text,
                                  "aligned": list(si), "hints": t_rows[n][3]})
        s_index = {r: int(r[1:]) - 1 for r, _, _ in src_rows}
        s_context = {r for r, _, c in src_rows if c}
        gl = glossary_for([(r, t) for r, t, _ in src_rows])

        ref_lines = reference_for(ch, included)

        def build(todo):
            return passage_user(lang, gl, src_rows, tgt_rows, {it["id"] for it in todo}, ref_lines)

        results, missing_raw = ask(r_system, build, items)
        for it in items:
            r = results.get(it["id"])
            take_review(it, r)
            refs = [s_index[x] for x in _ids_of(r.get("source")) if x in s_index] if r else []
            it["src_idx"] = sorted(set(refs)) or it["aligned"]
            it["pair_conf"] = 1.0 if refs else pair_conf(ch, it["k"])     # the AI paired this line itself
            it["src"] = " ".join(ch.source[i].text for i in it["src_idx"])
            label = _span_label(it["src_idx"])
            it["loc"] = f"{label} (EN ¶{it['j'] + 1})" if label else f"(target ¶{it['j'] + 1})"
        for it in items:
            if it["reviewed"]:
                nbs = [ch.target[x].text for x in (it["j"] - 1, it["j"] + 1) if 0 <= x < len(ch.target)]
                it["gaps"] = gaps_of(it["src"], current(it), nbs)
                it["facts"] = [f for x in sorted({it["k"]} | {kk for kk in ks if set(ch.pairs[kk][0]) &
                                                               set(it["src_idx"])})
                               for f in facts.get((ch.name, x), [])][:3]

        # content reported as not translated anywhere in the passage
        missing, seen = [], set()
        t_rows = {r for r, *_ in tgt_rows}
        for m in missing_raw:
            sids = [x for x in _ids_of(m.get("source")) if x in s_index and x not in s_context]
            translation = str(m.get("translation", "")).strip()
            if not sids or not translation or tuple(sids) in seen:
                continue
            seen.add(tuple(sids))
            after_id = next((x for x in _ids_of(m.get("after")) if x.startswith("T") and x in t_rows), "")
            sev = str(m.get("severity", "medium")).lower()
            src_idx = sorted(s_index[x] for x in sids)
            k = next((x for x in ks if set(ch.pairs[x][0]) & set(src_idx)), ks[0])
            # the line it goes after: any English line of the request, context lines too; else the English
            # line just before this source position (never the start of the chapter by accident)
            anchor_j = int(after_id[1:]) - 1 if after_id else english_before(ch, k)
            missing.append({
                "id": f"M{len(missing) + 1}", "k": k, "sid": ", ".join(sids), "src_idx": src_idx,
                "src": " ".join(ch.source[i].text for i in src_idx),
                "text": str(m.get("text", "")).strip(), "translation": translation, "after": after_id,
                "after_text": ch.target[anchor_j].text if 0 <= anchor_j < len(ch.target) else "",
                "j": anchor_j + 0.5,
                "severity": sev if sev in SEVERITY_RANK else "medium",
                "reason": str(m.get("reason", "")).strip(), "accepted": True, "reviewed": True})

        to_verify = [it for it in items if it["changes"] or it.get("gaps") or it.get("facts")] + missing
        if cfg.verify and to_verify:
            want_s, want_t = set(), set()
            for it in to_verify:
                for i in it["src_idx"]:
                    want_s.update((i - 1, i, i + 1))
                if it["id"].startswith("T"):
                    want_t.update((it["j"] - 1, it["j"], it["j"] + 1))
                elif it.get("after"):
                    j = int(it["after"][1:]) - 1
                    want_t.update((j, j + 1))
            v_src = [row for row in src_rows if s_index[row[0]] in want_s]
            v_tgt = [row for row in tgt_rows if int(row[0][1:]) - 1 in want_t]
            v_gl = glossary_for([(r, t) for r, t, _ in v_src])
            decisions, _ = ask(v_system, lambda todo: passage_verify_user(lang, v_gl, v_src, v_tgt, todo),
                               to_verify)
            apply_verdicts([it for it in to_verify if it["id"].startswith("T")], decisions)
            for m in missing:
                d = decisions.get(m["id"])
                if d is None:
                    m["verify_missing"] = True
                    continue
                accepted, reasons = _accepted(d.get("decisions"))
                if d.get("accept") is True or str(d.get("accept")).lower() == "true":
                    accepted.add(1)
                m["accepted"] = 1 in accepted
                m["verdict_reason"] = reasons.get(1, str(d.get("reason", "")))
                final = str(d.get("final", "")).strip()
                if m["accepted"] and final:
                    m["translation"] = final
        for it in items:
            safeguard(it)
        return ch, items, missing

    work = work_passage if passage else work_lines
    pos = {ch.name: n for n, ch in enumerate(project.chapters)}
    found: list[tuple[int, int, float, Issue]] = []
    done = 0
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        futures = {pool.submit(work, b): b for b in batches}
        started = time.monotonic()
        progress.report("AI review", 0, len(batches))
        for fut in as_completed(futures):
            ch, ks, _ = futures[fut]
            if progress.stop_requested():
                for other in futures:
                    other.cancel()                      # batches not started yet are never sent
            try:
                ch, items, missing = fut.result()
            except (RuntimeError, CancelledError) as e:
                errors.append(str(e) or "stopped")
                missing = []
                items = [dict(make_item(ch, k), tgt=pair_text(ch, k)[1], reviewed=False, changes=[], rejected=[],
                              corrected="") for k in ks]
            done += 1
            progress.report("AI review", done, len(batches))
            for it in items:
                issue = _record(cfg, ch, it, pos[ch.name])
                if issue:
                    found.append((pos[ch.name], it["k"], it["j"], issue))
            for m in missing:
                issue = _record_missing(cfg, ch, m, pos[ch.name])
                if issue:
                    found.append((pos[ch.name], m["k"], m["j"], issue))
            if (done % 10 == 0 or done == len(batches)) and not progress.stop_requested():
                spent = time.monotonic() - started
                eta = spent / done * (len(batches) - done)
                print(f"  AI refine: {done}/{len(batches)} batches, {spent / 60:.1f} min"
                      f"{f', ~{eta / 60:.0f} min left' if done < len(batches) else ''}", file=sys.stderr, flush=True)

    cfg.records.sort(key=lambda r: (r.pop("chapter_pos"), r["k"], r["j"]))
    issues = [i for *_, i in sorted(found, key=lambda x: (x[0], x[1], x[2]))]
    unreviewed = [r for r in cfg.records if not r["reviewed"]]
    if unreviewed:
        issues.append(Issue(CHECK, "ai-unreviewed", "info",
                            f"{len(unreviewed)} line(s) could not be reviewed by the AI (no answer for them).",
                            chapter=unreviewed[0]["chapter"], loc=", ".join(r["loc"] for r in unreviewed[:15]),
                            suggestion="Run again (cached lines are free) or lower --ai-batch-lines."))
    if progress.stop_requested():
        print(f"AI refine: stopped by you after {done - len(errors)} of {len(batches)} batches; the report has the "
              f"lines reviewed so far.", file=sys.stderr)
        cfg.stats["stopped"] = True
    elif errors:
        print(f"AI refine: {len(errors)} batch(es) failed, first error: {errors[0]}", file=sys.stderr)
        cfg.stats["errors"] = len(errors)
    return issues


def english_before(ch, k: int) -> int:
    """The last English line at or before aligned pair k (-1 when there is none): where text that translates
    pair k's source goes when nothing better is known."""
    return max((j for x in range(min(k, len(ch.pairs) - 1) + 1) for j in ch.pairs[x][1]), default=-1)


def _strip(changes) -> list[dict]:
    return [{k: v for k, v in c.items() if k != "span"} for c in changes]


def _record(cfg: AIConfig, ch, it: dict, chapter_pos: int) -> Issue | None:
    """Store the line-by-line record; return an Issue when the line needs changes."""
    changes = it["changes"]
    verdict = "unreviewed" if not it["reviewed"] else ("fix" if changes else "ok")
    stats = cfg.stats
    stats[f"lines_{verdict}"] = stats.get(f"lines_{verdict}", 0) + 1
    stats["changes_accepted"] = stats.get("changes_accepted", 0) + len(changes)
    stats["changes_rejected"] = stats.get("changes_rejected", 0) + len(it.get("rejected", []))
    loc = it.get("loc") or pair_label(ch, it["k"])
    src = it.get("src", "")
    cfg.records.append({
        "chapter": ch.name, "chapter_pos": chapter_pos, "k": it["k"], "j": it.get("j", 0), "loc": loc,
        "source": src, "translation": it["tgt"], "verdict": verdict, "corrected": it["corrected"] if changes else "",
        "changes": _strip(changes), "rejected": _strip(it.get("rejected", [])),
        "reviewed": it["reviewed"], "double_checked": bool(changes) and not it.get("verify_missing"),
        "glossary_gaps": [f"{g['raw']} = {g['target']}" for g in it.get("gaps", [])],
        "targets": it.get("targets", []), "pair_conf": it.get("pair_conf", pair_conf(ch, it["k"])),
    })
    if not changes:
        return None
    changes = sorted(changes, key=lambda c: SEVERITY_RANK[c["severity"]])
    top = changes[0]
    msg = f"{len(changes)} change{'s' if len(changes) > 1 else ''}: " + \
          "; ".join(f"{c['type']} - {c['reason'] or c['replacement']}" for c in changes)
    if it.get("verify_missing"):
        msg += " (not double-checked)"
    return Issue(
        CHECK, f"ai-{top['type']}", top["severity"], msg, chapter=ch.name, loc=loc, source=src,
        target=it["tgt"], highlight=[c["span"] for c in changes if c.get("span")], suggestion=it["corrected"],
        details=[{k: c[k] for k in ("type", "severity", "original", "replacement", "reason")} for c in changes],
        diff=word_diff(it["tgt"], it["corrected"]))


def _record_missing(cfg: AIConfig, ch, m: dict, chapter_pos: int) -> Issue | None:
    """Source content the AI found untranslated anywhere in the passage."""
    stats = cfg.stats
    loc = _span_label(m["src_idx"]) + (f" (after EN ¶{m['after'][1:]})" if m.get("after") else "")
    change = {"type": "omission", "severity": m["severity"], "original": m["text"], "replacement": m["translation"],
              "reason": m["reason"] or "not translated anywhere in the passage"}
    if not m["accepted"]:
        stats["changes_rejected"] = stats.get("changes_rejected", 0) + 1
    else:
        stats["lines_missing"] = stats.get("lines_missing", 0) + 1
        stats["changes_accepted"] = stats.get("changes_accepted", 0) + 1
    cfg.records.append({
        "chapter": ch.name, "chapter_pos": chapter_pos, "k": m["k"], "j": m["j"], "loc": loc, "source": m["src"],
        "translation": "", "verdict": "missing" if m["accepted"] else "ok",
        "corrected": m["translation"] if m["accepted"] else "",
        "changes": [change] if m["accepted"] else [],
        "rejected": [] if m["accepted"] else [dict(change, verdict_reason=m.get("verdict_reason", ""))],
        "reviewed": True, "double_checked": not m.get("verify_missing"), "glossary_gaps": [],
        "targets": [], "insert_after": int(m["j"] - 0.5), "after_text": m.get("after_text", ""),
    })
    if not m["accepted"]:
        return None
    msg = "Not translated anywhere in the passage" + (f": {m['reason']}" if m["reason"] else "")
    if m.get("verify_missing"):
        msg += " (not double-checked)"
    return Issue(CHECK, "ai-omission", m["severity"], msg, chapter=ch.name, loc=loc, source=m["src"],
                 target=m.get("after_text", ""), highlight=[], suggestion=m["translation"],
                 details=[{k: change[k] for k in ("type", "severity", "original", "replacement", "reason")}])


def list_models(base_url: str, api_key: str, contains: str = "", timeout: int = 60) -> list[str]:
    """Model ids offered by an OpenAI-compatible endpoint (GET /models), optionally filtered."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"listing models failed ({e.code}): {e.read().decode('utf-8', 'replace')[:300]}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"listing models failed: {e}") from None
    items = data.get("data", data) if isinstance(data, dict) else data
    ids = sorted({str(m.get("id") if isinstance(m, dict) else m) for m in items or []})
    return [m for m in ids if contains.lower() in m.lower()]


def config_from_env(**overrides) -> AIConfig:
    cfg = AIConfig()
    cfg.api_key = os.environ.get("OPENAI_API_KEY", "")
    cfg.base_url = os.environ.get("OPENAI_BASE_URL", cfg.base_url)
    cfg.model = os.environ.get("NOVELQA_AI_MODEL", cfg.model)
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg
