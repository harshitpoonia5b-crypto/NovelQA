"""AI keep/reject filter for the candidates the rule checks could not prove.

The rule checks see words and line pairs, not meaning. Where they cannot be sure (a source line that may have no
English, a number that may be missing, a pronoun that may not fit, a glossary term that may be left out ...) they
report a candidate (novelqa/buckets.py) instead of a finding. This module asks the AI one thing about each
candidate: keep it or reject it. It never rewrites, never explains and never changes a candidate.

* Context, not snippets. A candidate is judged in its passage: the aligned lines around the place the check points
  at (5 pairs each side for an omission or an addition, because the English often says it a few lines away; 3
  before and 2 after for the rest) with the glossary entries of those lines. Windows of one chapter that are close
  together share one passage, so every line is sent once however many candidates it holds.
* Few, full requests. Passages of all chapters are packed in reading order into requests of about 6,000 input
  tokens (--ai-input-tokens). Each request renumbers its lines S1.. and T1.., lists its candidates [C1]..[Cn]
  under their passage and gets {"keep": [...], "reject": [...]} back, so the answer is a few tokens.
* Nothing is dropped by accident. An id the model skips is asked once more, an id in both lists, an unusable
  answer, a stop or a failed request leave the candidate unverified: it stays in the report's candidate list.
* Verdicts are remembered per candidate (candidate_verdicts.sqlite next to the AI cache), keyed by what the model
  saw: the kind, the claim, its own window text and glossary lines - not by how candidates happened to be packed.
  A second run costs nothing, and a run without the AI still applies the earlier verdicts.
* A rejection is not written to the knowledge file: a model's mistake must not hide a finding for ever.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import re
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .. import buckets, progress, prompts
from ..entities import CharacterIndex
from ..model import Issue, Project
from ..tokens import MESSAGE_OVERHEAD, count_tokens
from . import ai_refine as base
from .common import build_index, pair_label

POLICY_VERSION = "filter-2"        # change it when the question or the way context is built changes
WINDOW = {"omitted": (5, 5), "added": (5, 5)}   # pairs before / after; the English moves, so look wider
DEFAULT_WINDOW = (3, 2)            # pronoun antecedents sit before the line
MERGE_GAP = 4                      # windows of a chapter at most this many pairs apart share one passage
PASSAGE_TOKENS = 2500              # context is trimmed (never the pairs a candidate points at) above this
REQUEST_TOKENS = 6000              # input tokens per request, the instructions included
GLOSSARY_LOOKBACK = 20             # characters named in this many earlier pairs are listed with their gender

FORMAT = """Reply with JSON only and nothing else, in this exact shape:
{"keep": ["C<n>", ...], "reject": ["C<n>", ...]}
Every candidate id of the request appears in exactly one of the two lists. Do not add reasons, corrections or other
keys. When in doubt, reject - except for an omitted candidate, a unit of measure or time, and a sound effect: when
in doubt about those, keep."""


def system_prompt(lang: str, style: str = "", prompts_dir=None) -> str:
    """The instructions: the (editable) filter prompt plus the answer format, which code adds so that editing the
    prompt cannot break the parsing. Identical for every request of a run, so the provider can cache it."""
    return prompts.render("verify_findings", lang, style, prompts_dir) + "\n\n" + FORMAT


# ---------------------------------------------------------------------------------------------
# Verdict cache

class VerdictCache:
    """The filter's verdict per candidate, remembered between runs (like ai_material.LineCache)."""

    def __init__(self, directory: Path | None):
        self.lock = threading.Lock()
        self.db = None
        if directory is not None:
            try:
                Path(directory).mkdir(parents=True, exist_ok=True)
                self.db = sqlite3.connect(str(Path(directory) / "candidate_verdicts.sqlite"),
                                          check_same_thread=False, timeout=30)
                self.db.execute("CREATE TABLE IF NOT EXISTS verdicts (content_key TEXT NOT NULL, "
                                "policy_key TEXT NOT NULL, verdict TEXT NOT NULL, model TEXT NOT NULL, "
                                "date TEXT NOT NULL, PRIMARY KEY (content_key, policy_key))")
                self.db.commit()
            except sqlite3.Error:
                self.db = None

    def get(self, content_key: str, policy_key: str) -> tuple[str, str] | None:
        """(verdict, model) decided under exactly this question and model, else None."""
        if self.db is None:
            return None
        with self.lock:
            row = self.db.execute("SELECT verdict, model FROM verdicts WHERE content_key = ? AND policy_key = ?",
                                  (content_key, policy_key)).fetchone()
        return (row[0], row[1]) if row else None

    def latest(self, content_key: str) -> tuple[str, str] | None:
        """(verdict, model) of the most recent answer to this candidate, whatever model gave it."""
        if self.db is None:
            return None
        with self.lock:
            row = self.db.execute("SELECT verdict, model FROM verdicts WHERE content_key = ? "
                                  "ORDER BY date DESC, rowid DESC LIMIT 1", (content_key,)).fetchone()
        return (row[0], row[1]) if row else None

    def put(self, rows: list[tuple[str, str, str, str]]) -> None:
        """rows: (content_key, policy_key, verdict, model)."""
        if self.db is None or not rows:
            return
        today = date.today().isoformat()
        with self.lock:
            self.db.executemany("INSERT OR REPLACE INTO verdicts (content_key, policy_key, verdict, model, date) "
                                "VALUES (?, ?, ?, ?, ?)", [(*r, today) for r in rows])
            self.db.commit()

    def close(self) -> None:
        if self.db is not None:
            with self.lock:
                self.db.close()
                self.db = None


# ---------------------------------------------------------------------------------------------
# Where a candidate is, and what the model gets to see

@dataclass(eq=False)
class Cand:
    issue: Issue
    kind: str
    chapter: object
    order: int                          # position of the chapter in the project
    ks: list[int]                       # pairs the candidate points at
    ranges: list[tuple[int, int]]       # its window: pair ranges (first, end) - more than one when it points far apart
    claim: str
    key: str = ""                       # what the model sees, hashed (the cache key)
    answer: str = ""                    # keep | reject | "" (not decided)
    model: str = ""                     # who decided it when it came from the cache
    cached: bool = False


@dataclass(eq=False)
class Passage:
    """The lines of one place in one chapter and the candidates about them."""
    cands: list[Cand]
    pairs: list[int]                    # the pairs sent, in order (context trimmed to fit)
    hot: set[int]                       # pairs the candidates point at: the rest is context
    gloss: list[int] = field(default_factory=list)   # glossary entries (indexes) of these lines
    tokens: int = 0

    @property
    def chapter(self):
        return self.cands[0].chapter


class Glossary:
    """Glossary lines for a stretch of text: every entry whose term occurs, plus the characters named in the pairs
    before it (their gender decides a pronoun)."""

    def __init__(self, project: Project):
        self.entries = project.glossary
        self.index = build_index(project) if self.entries else None
        self.people = CharacterIndex(self.entries) if self.entries else None

    def ids_in(self, text: str, characters_only: bool = False) -> set[int]:
        found: set[int] = set()
        if self.index:
            found |= set(self.index.source_ids(text))
        if self.people and self.people.regex:
            for m in self.people.regex.finditer(text):
                ids = self.people.by_form.get(m.group(0), set())
                if len(ids) == 1:
                    found |= ids
        if characters_only:
            found = {i for i in found if self.entries[i].is_character}
        return found

    def line(self, i: int) -> str:
        e = self.entries[i]
        return f"- {e.raw} = {e.target}" + (f" ({e.gender})" if e.gender else "")

    def lines(self, ids) -> list[str]:
        order = sorted(set(ids), key=lambda i: (-len(self.entries[i].raw), self.entries[i].raw, i))
        return [self.line(i) for i in order]


def _pair_text(ch, k: int) -> tuple[list[str], list[str]]:
    si, ti = ch.pairs[k]
    return ([ch.source[i].text for i in si if ch.source[i].text.strip()],
            [ch.target[j].text for j in ti if ch.target[j].text.strip()])


def _glossary_ids(ch, pairs: list[int], gl: Glossary) -> list[int]:
    """Entries for the source lines of these pairs, and the characters of the GLOSSARY_LOOKBACK pairs before."""
    ids: set[int] = set()
    for k in pairs:
        for text in _pair_text(ch, k)[0]:
            ids |= gl.ids_in(text)
    if pairs:
        for k in range(max(0, pairs[0] - GLOSSARY_LOOKBACK), pairs[0]):
            for text in _pair_text(ch, k)[0]:
                ids |= gl.ids_in(text, characters_only=True)
    return sorted(ids)


def _locate(project: Project, issues: list[Issue], gl: Glossary) -> tuple[list[Cand], list[Issue]]:
    """Cand for each candidate whose place can be found, and the candidates whose place cannot (they stay
    unverified: without lines there is nothing to judge)."""
    chapters = {ch.name: (n, ch) for n, ch in enumerate(project.chapters)}
    maps: dict[str, tuple[dict, dict, dict]] = {}

    def maps_of(ch):
        if ch.name not in maps:
            s_at, t_at, label = {}, {}, {}
            for k, (si, ti) in enumerate(ch.pairs):
                for i in si:
                    s_at.setdefault(i, k)
                for j in ti:
                    t_at.setdefault(j, k)
                label.setdefault(pair_label(ch, k), k)
            maps[ch.name] = (s_at, t_at, label)
        return maps[ch.name]

    cands, lost = [], []
    for issue in issues:
        order, ch = chapters.get(issue.chapter, (None, None))
        if ch is None or not ch.pairs:
            lost.append(issue)
            continue
        s_at, t_at, label = maps_of(ch)
        anchor = issue.anchor or {}
        ks = {s_at[i] for i in anchor.get("s", []) if i in s_at} | {t_at[j] for j in anchor.get("t", []) if j in t_at}
        if not ks and issue.loc in label:
            ks = {label[issue.loc]}
        if not ks:
            lost.append(issue)
            continue
        kind = buckets.kind_of(issue)
        before, after = WINDOW.get(kind, DEFAULT_WINDOW)
        n = len(ch.pairs)
        ranges: list[list[int]] = []
        for k in sorted(ks):
            lo, hi = max(0, k - before), min(n, k + after + 1)
            if ranges and lo <= ranges[-1][1] + MERGE_GAP:
                ranges[-1][1] = max(ranges[-1][1], hi)
            else:
                ranges.append([lo, hi])
        claim = re.sub(r"\s+", " ", str(anchor.get("claim") or issue.message)).strip()[:240]
        c = Cand(issue, kind, ch, order, sorted(ks), [(a, b) for a, b in ranges], claim)
        c.key = _content_key(c, gl)
        cands.append(c)
    return cands, lost


def _content_key(c: Cand, gl: Glossary) -> str:
    """What the model is shown about this candidate, hashed: the kind, the claim, the lines of its own window and
    their glossary entries. Independent of the other candidates it is packed with."""
    pairs = [k for lo, hi in c.ranges for k in range(lo, hi)]
    lines = [[*_pair_text(c.chapter, k)] for k in pairs]
    ids = _glossary_ids(c.chapter, pairs, gl) if gl.entries else []
    payload = [c.kind, c.claim, [k - pairs[0] for k in c.ks], lines, gl.lines(ids)]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def _policy_key(cfg, system: str) -> str:
    return hashlib.sha256("\n".join([POLICY_VERSION, cfg.model, str(cfg.reasoning_effort), system])
                          .encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------
# Passages and requests

def _pair_tokens(ch, k: int, memo: dict) -> int:
    key = (ch.name, k)
    if key not in memo:
        s, t = _pair_text(ch, k)
        memo[key] = sum(count_tokens(x) + 8 for x in s + t)
    return memo[key]


def _passages(cands: list[Cand], gl: Glossary, memo: dict) -> list[Passage]:
    """Group candidates into passages: windows of one chapter that touch or lie MERGE_GAP pairs apart become one
    passage; a candidate that points at places far apart ties those passages together."""
    out: list[Passage] = []
    by_chapter: dict[int, list[Cand]] = {}
    for c in cands:
        by_chapter.setdefault(c.order, []).append(c)
    for order in sorted(by_chapter):
        group = by_chapter[order]
        ranges = sorted({r for c in group for r in c.ranges})
        sections: list[list[int]] = []
        for lo, hi in ranges:
            if sections and lo <= sections[-1][1] + MERGE_GAP:
                sections[-1][1] = max(sections[-1][1], hi)
            else:
                sections.append([lo, hi])
        parent = list(range(len(sections)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def section_of(lo):
            return next(n for n, (a, b) in enumerate(sections) if a <= lo < b)

        for c in group:
            first = find(section_of(c.ranges[0][0]))
            for lo, _hi in c.ranges[1:]:
                parent[find(section_of(lo))] = first
        comps: dict[int, list[int]] = {}
        for n in range(len(sections)):
            comps.setdefault(find(n), []).append(n)
        for root in sorted(comps, key=lambda r: min(comps[r])):
            members = comps[root]
            pairs = [k for n in members for k in range(*sections[n])]
            mine = [c for c in group if section_of(c.ranges[0][0]) in members]
            mine.sort(key=lambda c: (c.ks[0], c.issue.code, c.claim))
            p = Passage(mine, pairs, {k for c in mine for k in c.ks})
            ch = p.chapter
            p.gloss = _glossary_ids(ch, pairs, gl) if gl.entries else []
            p.tokens = _passage_tokens(p, gl, memo)
            _trim(p, gl, memo)
            out.append(p)
    return out


def _passage_tokens(p: Passage, gl: Glossary, memo: dict) -> int:
    ch = p.chapter
    return (sum(_pair_tokens(ch, k, memo) for k in p.pairs) +
            (count_tokens("\n".join(gl.lines(p.gloss))) if p.gloss else 0) +
            sum(count_tokens(c.claim) + 24 for c in p.cands) + 40)


def _trim(p: Passage, gl: Glossary, memo: dict) -> None:
    """Over PASSAGE_TOKENS: drop context pairs, the ones farthest from the candidates first (so symmetrically),
    never the pairs the candidates point at."""
    ch = p.chapter
    hot = sorted(p.hot)
    while p.tokens > PASSAGE_TOKENS:
        spare = [k for k in p.pairs if k not in p.hot]
        if not spare:
            return

        def distance(k):
            at = bisect.bisect_left(hot, k)
            return min(abs(k - hot[j]) for j in (at - 1, at) if 0 <= j < len(hot))

        worst = max(spare, key=lambda k: (distance(k), k))
        p.pairs.remove(worst)
        p.tokens -= _pair_tokens(ch, worst, memo)


def _spans(ids: list[str]) -> str:
    """'S4–S6, S9' from ['S4', 'S5', 'S6', 'S9']."""
    out: list[str] = []
    n = 0
    while n < len(ids):
        m = n
        while m + 1 < len(ids) and int(ids[m + 1][1:]) == int(ids[m][1:]) + 1:
            m += 1
        out.append(ids[n] if m == n else f"{ids[n]}–{ids[m]}")
        n = m + 1
    return ", ".join(out)


def render(passages: list[Passage], lang: str, gl: Glossary) -> tuple[str, dict[str, Cand]]:
    """The request text and {candidate id: candidate}. Lines are numbered S1.. and T1.. through the whole
    request, candidates C1.. in reading order; the numbers mean nothing outside this request."""
    name = base.LANG_NAMES.get(lang, "source")
    ids: dict[str, Cand] = {}
    s_no = t_no = 0
    blocks = []
    gloss = sorted({i for p in passages for i in p.gloss})
    for n, p in enumerate(passages, 1):
        ch = p.chapter
        src, tgt = [], []
        s_at: dict[int, str] = {}
        t_at: dict[int, str] = {}
        previous = None
        for k in p.pairs:
            if previous is not None and k != previous + 1:
                src.append("[…]")
                tgt.append("[…]")
            previous = k
            marker = "" if k in p.hot else " · context"
            si, ti = ch.pairs[k]
            for i in si:
                if ch.source[i].text.strip():
                    s_no += 1
                    s_at[i] = f"S{s_no}"
                    src.append(f"[S{s_no}{marker}] {ch.source[i].text}")
            for j in ti:
                if ch.target[j].text.strip():
                    t_no += 1
                    t_at[j] = f"T{t_no}"
                    tgt.append(f"[T{t_no}{marker}] {ch.target[j].text}")
        lines = []
        for c in p.cands:
            cid = f"C{len(ids) + 1}"
            ids[cid] = c
            anchor = c.issue.anchor or {}
            where = [x for x in (_spans([s_at[i] for i in sorted(anchor.get("s", [])) if i in s_at]),
                                 _spans([t_at[j] for j in sorted(anchor.get("t", [])) if j in t_at])) if x]
            lines.append(f"[{cid}] {c.kind}" + (f" ({' / '.join(where)})" if where else "") + f": {c.claim}")
        blocks.append(f"— Passage {n} —\nSource ({name}):\n" + "\n".join(src or ["(none)"]) +
                      "\nEnglish:\n" + "\n".join(tgt or ["(none)"]) + "\nCandidates:\n" + "\n".join(lines))
    head = ["Glossary:\n" + "\n".join(gl.lines(gloss))] if gloss else []
    return "\n\n".join(head + blocks), ids


@dataclass
class Plan:
    cands: list[Cand]
    lost: list[Issue]                   # candidates whose place was not found
    todo: list[Cand]                    # still to ask
    requests: list[list[Passage]]
    tokens: list[int]                   # estimated input tokens of each request
    system_tokens: int
    budget: int
    passages: int = 0
    chapters: int = 0
    cut: int = 0                        # candidates left out by --ai-max-requests

    def summary(self, model: str, workers: int) -> str:
        kinds = Counter(c.kind for c in self.cands)
        sent = sum(len(p.cands) for r in self.requests for p in r)
        cached = sum(1 for c in self.cands if c.cached)
        text = (f"AI keep/reject filter: {len(self.cands) + len(self.lost)} candidates ("
                + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items(), key=lambda x: (-x[1], x[0]))) +
                f") in {self.passages} passages from {self.chapters} chapters; {cached} decided earlier (cache, "
                f"free); {sent} to send in {len(self.requests)} request(s) (budget {self.budget:,} input tokens), "
                f"model {model}, up to {max(1, workers)} at once.")
        if self.tokens:
            text += (f" Input tokens (estimated): avg {sum(self.tokens) // len(self.tokens):,}, max "
                     f"{max(self.tokens):,}, total ~{sum(self.tokens):,}; instructions {self.system_tokens:,} tokens "
                     f"(one stable prefix, cacheable by OpenAI). Answers: ids only, ~40 visible tokens per request "
                     f"+ hidden reasoning (Reasoning low is cheapest).")
        if self.lost:
            text += f" {len(self.lost)} candidate(s) have no findable place and stay unverified."
        if self.cut:
            text += f" {self.cut} candidate(s) are left out by the request cap."
        return text


def plan(project: Project, candidates: list[Issue], lang: str, system: str, budget: int,
         gl: Glossary | None = None, located: tuple | None = None) -> Plan:
    gl = gl or Glossary(project)
    cands, lost = located or _locate(project, candidates, gl)
    todo = [c for c in cands if not c.answer]
    memo: dict = {}
    passages = _passages(todo, gl, memo)
    sys_tokens = count_tokens(system) + MESSAGE_OVERHEAD
    requests: list[list[Passage]] = []
    tokens: list[int] = []
    for p in passages:
        if requests and tokens[-1] + p.tokens <= budget:
            requests[-1].append(p)
            tokens[-1] += p.tokens
        else:
            requests.append([p])
            tokens.append(sys_tokens + p.tokens)
    return Plan(cands, lost, todo, requests, tokens, sys_tokens, budget, passages=len(passages),
                chapters=len({p.chapter.name for p in passages}))


# ---------------------------------------------------------------------------------------------
# Asking

def _cid(value) -> str:
    m = re.search(r"(\d+)", str(value))
    return f"C{int(m.group(1))}" if m else ""


def read_answer(content: str, wanted: set[str]) -> dict[str, str] | None:
    """{id: keep | reject | both | missing} from the model's answer, or None when it cannot be used at all."""
    data = base._parse_obj(content)
    if not isinstance(data, dict) or not (isinstance(data.get("keep"), list) or isinstance(data.get("reject"), list)):
        return None
    keep = {_cid(x) for x in data.get("keep") or [] if _cid(x) in wanted}
    reject = {_cid(x) for x in data.get("reject") or [] if _cid(x) in wanted}
    return {cid: ("both" if cid in keep and cid in reject else "keep" if cid in keep else "reject" if cid in reject
                  else "missing") for cid in wanted}


class _Run:
    """One filter run: sends the requests (several at once), re-asks what is missing, remembers the verdicts."""

    def __init__(self, project: Project, cfg, system: str, gl: Glossary, store: VerdictCache, policy: str):
        self.project, self.cfg, self.system, self.gl = project, cfg, system, gl
        self.store, self.policy = store, policy
        self.client = base._Client(cfg)
        self.lock = threading.Lock()

    def count(self, key: str, n: int = 1) -> None:
        with self.lock:
            self.cfg.stats[key] = self.cfg.stats.get(key, 0) + n

    def settle(self, answers: dict[str, str], ids: dict[str, Cand]) -> None:
        """Take the decided answers (keep / reject) and remember them."""
        rows = []
        for cid, verdict in answers.items():
            if verdict in ("keep", "reject"):
                c = ids[cid]
                c.answer, c.model = verdict, self.cfg.model
                rows.append((c.key, self.policy, verdict, self.cfg.model))
        self.store.put(rows)

    def ask(self, passages: list[Passage], depth: int = 0, again: bool = False) -> None:
        progress.check()
        user, ids = render(passages, self.project.lang, self.gl)
        self.count("filter_requests")
        content, _finish = self.client.chat(self.system, user, "filter")
        answers = read_answer(content, set(ids))
        if answers is None:                         # not an answer: forget it, split the request, ask again
            self.client.forget(self.system, user)
            self.count("filter_unusable")
            if len(passages) > 1 and depth < 3:
                half = len(passages) // 2
                self.ask(passages[:half], depth + 1)
                self.ask(passages[half:], depth + 1)
            elif not again:
                self.ask(passages, depth, again=True)
            return
        both = [cid for cid, v in answers.items() if v == "both"]
        missing = sorted((cid for cid, v in answers.items() if v == "missing"), key=lambda x: int(x[1:]))
        self.settle(answers, ids)
        if both:
            self.count("filter_conflicting", len(both))
        if missing and not again:                   # skipped ids: once more, with only their passages
            self.count("filter_reasked", len(missing))
            left = {id(ids[x]) for x in missing}
            sub = []
            for p in passages:
                mine = [c for c in p.cands if id(c) in left]
                if mine:
                    sub.append(Passage(mine, list(p.pairs), {k for c in mine for k in c.ks}, list(p.gloss), p.tokens))
            if sub:
                self.ask(sub, depth, again=True)


def _stat_line(stats: dict) -> str:
    return (f"{stats.get('filter_kept', 0)} kept, {stats.get('filter_rejected', 0)} rejected, "
            f"{stats.get('filter_unverified', 0)} unverified ({stats.get('filter_cached', 0)} decided earlier, "
            f"free; {stats.get('filter_requests', 0)} request(s))")


def run(project: Project, candidates: list[Issue], cfg, send: bool = True
        ) -> tuple[list[Issue], list[Issue], list[Issue]]:
    """Apply the keep/reject filter to the candidates: (kept, rejected, unverified), each in the given order.
    Kept and rejected ones get verdict "kept" / "rejected"; unverified ones are left as they are.
    send=False only applies earlier verdicts from the cache (the most recent answer to each candidate, whichever
    model gave it); cfg.dry_run prints the plan and sends nothing. Raises RuntimeError without an API key (only
    when something would be sent)."""
    stats = cfg.stats
    asked = cfg.input_tokens                         # before resolve() fills in the review's own default
    cfg.resolve()
    budget = asked or REQUEST_TOKENS
    for key in ("filter_candidates", "filter_cached", "filter_requests", "filter_kept", "filter_rejected",
                "filter_unverified"):
        stats.setdefault(key, 0)
    system = system_prompt(project.lang, cfg.style_guide, cfg.prompts_dir)
    policy = _policy_key(cfg, system)
    store = VerdictCache(cfg.cache_dir)
    gl = Glossary(project)
    try:
        located = _locate(project, candidates, gl)
        if cfg.chapters is not None:                 # --ai-chapters: the other chapters' candidates are not asked
            located = ([c for c in located[0] if base.chapter_number(c.chapter.name, c.order + 1) in cfg.chapters],
                       located[1])
        cands = located[0]
        stats["filter_candidates"] += len(candidates)
        for c in cands:                              # earlier verdicts, free
            hit = store.get(c.key, policy) if send else store.latest(c.key)
            if hit:
                c.answer, c.model, c.cached = hit[0], hit[1], True
        stats["filter_cached"] += sum(1 for c in cands if c.cached)
        pl = plan(project, candidates, project.lang, system, budget, gl, located)
        if cfg.max_requests is not None and len(pl.requests) > cfg.max_requests:
            pl.cut = sum(len(p.cands) for r in pl.requests[cfg.max_requests:] for p in r)
            pl.requests = pl.requests[:cfg.max_requests]
            pl.tokens = pl.tokens[:cfg.max_requests]
        if cfg.dry_run or (send and pl.requests):
            print(pl.summary(cfg.model, cfg.workers), file=sys.stderr, flush=True)
        if not cfg.dry_run and send and pl.requests and not progress.stop_requested():
            base.require_key(cfg)
            _send(project, cfg, pl, system, gl, store, policy)
    finally:
        store.close()
    kept, rejected, unverified = [], [], []
    by_issue = {id(c.issue): c for c in cands}
    for issue in candidates:
        c = by_issue.get(id(issue))
        if c is not None and c.answer:
            issue.verdict = "kept" if c.answer == "keep" else "rejected"
            issue.anchor = dict(issue.anchor or {}, filter={"verdict": c.answer, "model": c.model,
                                                            "cached": c.cached})
            (kept if c.answer == "keep" else rejected).append(issue)
        else:
            unverified.append(issue)
    stats["filter_kept"] += len(kept)
    stats["filter_rejected"] += len(rejected)
    stats["filter_unverified"] += len(unverified)
    for kind, n in sorted(Counter(c.kind for c in cands).items()):
        stats[f"filter_kind_{kind}"] = stats.get(f"filter_kind_{kind}", 0) + n
    return kept, rejected, unverified


def _send(project: Project, cfg, pl: Plan, system: str, gl: Glossary, store: VerdictCache, policy: str) -> None:
    job = _Run(project, cfg, system, gl, store, policy)
    stopped = ""
    total = len(pl.requests)
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        futures = [pool.submit(job.ask, passages) for passages in pl.requests]
        started, done = time.monotonic(), 0
        progress.report("AI keep/reject filter", 0, total)
        for fut in as_completed(futures):
            if progress.stop_requested():
                for other in futures:
                    other.cancel()                      # requests not sent yet are never sent
            try:
                fut.result()
            except (RuntimeError, CancelledError) as e:
                stopped = stopped or str(e) or "stopped"
            done += 1
            progress.report("AI keep/reject filter", done, total)
            if (done % 10 == 0 or done == total) and not progress.stop_requested():
                spent = time.monotonic() - started
                left = spent / done * (total - done)
                print(f"  AI keep/reject filter: {done}/{total}, {spent / 60:.1f} min"
                      f"{f', ~{left / 60:.0f} min left' if done < total else ''}", file=sys.stderr, flush=True)
    if stopped:
        print(f"  AI keep/reject filter stopped ({stopped}): candidates not answered stay unverified",
              file=sys.stderr, flush=True)
