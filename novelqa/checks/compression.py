"""Omissions: source lines whose content the English does not carry.

Line pairing (align.py) is an internal confidence layer, not evidence of an error. A source line without an English
partner, or paired together with its neighbour while the English is short, is usually merged, condensed or moved by
the translator, not left out: measured on a real novel, about 4 in 5 of the "omitted lines" the pairing alone
suggested were in the English. So every such line is first checked against the English around it
(novelqa/coverage.py) and sorted into a bucket (novelqa/buckets.py):

* not missing (diagnostic, never a finding): its words, names or numbers are in the English next to it and the
  other source lines there do not explain them (covered); a single line that fits into the neighbouring pair
  almost as well as being missing (absorbable); a short line, speech tag or sound effect on its own (minor); a line
  of a merged pair whose content the English carries, or whose pairing is sure (merge_covered).
* candidate (for the AI keep/reject filter; listed apart as unverified without it): one per occurrence - a run of
  two or more substantive unpaired lines is one omitted-passage, a single one an omitted-line, and a line of a
  merged pair whose words are all absent from that English while the pairing is unsure an omitted-line.
* certain: only a lost chunk - six or more substantive lines in a row (250+ letters) with no English and almost
  none of their words anywhere near (a translation chunk that never came back).

Lengths, merged lines and numbers are not judged here any more (checks/lengths.py and checks/facts.py); the
novel's length model stays here (length_model) because both use it. Unpaired English lines are diagnostics too,
except a translator's note, which is reported (low). Author's notes in the raw (votes, thanks, site text) are not
omissions and are listed once.
"""
from __future__ import annotations

import math
import re
import statistics

from ..align import UNCERTAIN
from ..coverage import ABSORB_MIN, Evidence, learn_word_list, letters_of
from ..model import Issue, Project
from ..text import letters, number_present, snippet, source_numbers
from .common import pair_conf

CHECK = "compression"
NOTE_RE = re.compile(r"\b(?:T/?N|TL ?note|translator'?s? note|note:)", re.I)
# a speech tag on its own line ("리카르트가 말했다."): the English folds it into the dialogue line
SPEECH_TAG = re.compile(r"(?:말했다|물었다|대답했다|답했다|외쳤다|소리쳤다|중얼거렸다|되물었다|입을 열었다|덧붙였다|"
                        r"말을 이었다|속삭였다|说道|问道|喊道)[.!…。！]*[”\"]?$")
MINOR_LETTERS = 15                 # shorter lines alone are not candidates (they may still be part of a passage)
LOST_CHUNK_LINES, LOST_CHUNK_LETTERS, LOST_CHUNK_SHARE = 6, 250, 0.1
EXAMPLES = 40                      # examples kept per kind in the statistics


def length_model(chapters) -> dict:
    """This novel's normal English/source length ratio, from its own 1-1 pairs of 8+ letters: the median and
    spread of log(English letters / source letters). have_model: enough pairs (20) to trust it."""
    logs = []
    for ch in chapters:
        for si, ti in ch.pairs:
            if len(si) == 1 and len(ti) == 1:
                ls, lt = letters(ch.source[si[0]].text), letters(ch.target[ti[0]].text)
                if ls >= 8 and lt > 0:
                    logs.append(math.log(lt / ls))
    med = statistics.median(logs) if logs else 0.0
    mad = (statistics.median(abs(x - med) for x in logs) * 1.4826 if logs else 0.0) or 0.25
    return {"med": med, "mad": mad, "ratio": math.exp(med), "have_model": len(logs) >= 20}


def _chunk_note(ch, k: int) -> str:
    """Mention a translation-chunk boundary (Glossarion) next to pair k, a common place for losses."""
    def chunk_at(pk):
        if 0 <= pk < len(ch.pairs):
            ti = ch.pairs[pk][1]
            if ti:
                return ch.target[ti[0]].chunk
        return None
    before = next((c for c in (chunk_at(k - d) for d in range(1, 4)) if c is not None), None)
    after = next((c for c in (chunk_at(k + d) for d in range(0, 4)) if c is not None), None)
    if before is not None and after is not None and before != after:
        return f" It sits at the boundary between translation chunks {before} and {after}."
    return ""


def _dropped_in_merge(ch, si, lt, med, mad, window) -> int | None:
    """In a many-to-one pair, the source line the length of the English fits least (if any). Only a pre-filter:
    this translator-independent length test alone was wrong almost every time (condensed merges are normal)."""
    sizes = {i: letters(ch.source[i].text) for i in si}
    total = sum(sizes.values())
    z_all = (math.log(lt / total) - med) / mad
    best, best_fit = None, None
    for i in si:
        if sizes[i] < 3 or ch.source[i].kind == "hr" or total - sizes[i] <= 0:
            continue
        z_rest = (math.log(lt / (total - sizes[i])) - med) / mad
        nums = source_numbers(ch.source[i].text)
        lost_number = bool(nums) and all(v and not number_present(v, window) for _, v in nums)
        if (z_all < -1.5 and abs(z_rest) <= 1.0) or (lost_number and z_all < -0.5):
            if best_fit is None or abs(z_rest) < best_fit:
                best, best_fit = i, abs(z_rest)
    return best


def minor_kind(text: str) -> str | None:
    """Lines a translation normally folds into the line next to them: short ones, speech tags, sound effects."""
    t = text.strip()
    n = letters(t)
    if n < MINOR_LETTERS:
        return "short"
    if n < 40 and SPEECH_TAG.search(t):
        return "speech tag"
    syllables = {c for c in t if c.isalnum()}
    if " " not in t and len(syllables) <= 3:
        return "sound"                                     # 으아아아아아아아아악! / 콰아아아아아앙!
    return None


def _others(ch, js, exclude) -> list[int]:
    """Source lines paired into English lines js (the lines that explain what js says), without `exclude`."""
    js = set(js)
    return sorted({i for si, ti in ch.pairs if js.intersection(ti) for i in si if i not in exclude})


def _loc(lines) -> str:
    return f"¶{lines[0] + 1}" if len(lines) == 1 else f"¶{lines[0] + 1}–¶{lines[-1] + 1}"


def _context(ch, prev_j: int, next_j: int) -> str:
    m = len(ch.target)
    prev_t = ch.target[prev_j].text if 0 <= prev_j < m else ""
    next_t = ch.target[next_j].text if 0 <= next_j < m else ""
    return f"…{snippet(prev_t, width=120)} ⟨missing⟩ {snippet(next_t, width=120)}…"


def _evidence_note(e: dict) -> str:
    what = [f"“{w}”" for w in e.get("words", [])[:3]]
    if e.get("glossary"):
        what.append("a glossary term or name")
    if e.get("numbers"):
        what.append("its number")
    return ", ".join(what)


def _anchor_evidence(e: dict, **more) -> dict:
    out = {k: e[k] for k in ("known", "hits", "exclusive", "glossary", "numbers", "weight") if k in e}
    out.update({k: (round(v, 2) if isinstance(v, float) else v) for k, v in more.items()})
    return out


class _Diagnostics:
    """Lines that are not missing after all: one diagnostic Issue each, and counts + examples in the stats."""

    def __init__(self):
        self.issues: list[Issue] = []
        self.kinds: dict[str, dict] = {}

    def add(self, kind: str, ch, lines, message: str, target: str, t_lines, evidence: dict) -> None:
        src = " ".join(ch.source[i].text for i in lines)
        self.issues.append(Issue(CHECK, "omitted-line", "low", message, chapter=ch.name, loc=_loc(lines),
                                 source=src, target=target, bucket="diagnostic",
                                 anchor={"s": list(lines), "t": list(t_lines), "evidence": dict(evidence, why=kind)}))
        k = self.kinds.setdefault(kind, {"count": 0, "examples": []})
        k["count"] += len(lines)
        if len(k["examples"]) < EXAMPLES:
            k["examples"].append({"chapter": ch.name, "loc": _loc(lines), "source": snippet(src),
                                  "target": snippet(target), "evidence": evidence})


def run(project: Project) -> list[Issue]:
    chapters = [ch for ch in project.chapters if ch.source and ch.pairs]
    if not chapters:
        return []
    model = length_model(chapters)
    if model["have_model"]:
        project.stats["length_ratio"] = model["ratio"]
        project.stats["length_ratio_spread"] = model["mad"]
    wl, source = project.word_list, "pairing"
    if wl is None:
        wl, source = learn_word_list(chapters), "learned"
        if wl is None:
            source = "none"                 # glossary terms, names and numbers only
        project.word_list = wl
    ev = Evidence(project, wl)

    from ..authornotes import note_lines
    issues: list[Issue] = []
    diag = _Diagnostics()
    notes = []                          # author's notes / site text the translation leaves out (normal)
    unpaired_target = []
    counts = {"unpaired_source_lines": 0, "merged_lines_checked": 0}
    for ch in chapters:
        author = note_lines(ch)
        m = len(ch.target)
        norm = lambda t: re.sub(r"\W+", "", t)
        headings = {norm(seg.text) for seg in ch.source if seg.kind == "h"}
        cands: list[dict] = []
        for k, (si, ti) in enumerate(ch.pairs):
            if si and not ti:
                for i in si:
                    seg = ch.source[i]
                    if seg.kind == "hr" or letters(seg.text) < 3:
                        continue
                    if i in author:
                        notes.append({"chapter": ch.name, "loc": f"¶{i + 1}", "source": snippet(seg.text),
                                      "target": ""})
                        continue
                    n = norm(seg.text)
                    recent = {norm(ch.source[x].text) for x in range(max(0, i - 3), i)}
                    if seg.kind == "h" or (n and (n in headings or n in recent)):
                        continue                  # a repeated title or line: the translation keeps one copy
                    prev_j = next((j for p in reversed(ch.pairs[:k]) for j in reversed(p[1])), -1)
                    next_j = next((j for p in ch.pairs[k + 1:] for j in p[1]), m)
                    counts["unpaired_source_lines"] += 1
                    cands.append({"i": i, "kind": "gap", "k": k, "prev_j": prev_j, "next_j": next_j,
                                  "js": list(range(max(0, prev_j - 2), min(m - 1, next_j + 2) + 1))})
                continue
            if ti and not si:
                tgt = " ".join(ch.target[j].text for j in ti)
                if letters(tgt) < 15 or {ch.target[j].kind for j in ti} == {"hr"}:
                    continue
                if NOTE_RE.search(tgt):
                    issues.append(Issue(CHECK, "added-line", "low", "Translator note with no source line.",
                                        chapter=ch.name, loc=f"(target ¶{ti[0] + 1})", target=tgt, bucket="certain",
                                        suggestion="Check that the note belongs in the translation."))
                    continue
                unpaired_target.append({"chapter": ch.name, "loc": f"target ¶{ti[0] + 1}", "target": snippet(tgt)})
                issues.append(Issue(CHECK, "added-line", "low",
                                    "English line with no source line of its own. Usually one source line split in "
                                    "two, or a line the pairing could not place; not counted as added text.",
                                    chapter=ch.name, loc=f"(target ¶{ti[0] + 1})", target=tgt, bucket="diagnostic",
                                    anchor={"s": [], "t": list(ti)}))
                continue
            if len(si) < 2 or not ti or not model["have_model"] or {ch.source[i].kind for i in si} == {"hr"}:
                continue
            lt = letters(" ".join(ch.target[j].text for j in ti))
            if lt <= 0:
                continue
            counts["merged_lines_checked"] += len(si)
            dropped = _dropped_in_merge(ch, si, lt, model["med"], model["mad"], ch.window(k, 1)[1])
            if dropped is None:
                continue
            if dropped in author:
                notes.append({"chapter": ch.name, "loc": f"¶{dropped + 1}",
                              "source": snippet(ch.source[dropped].text),
                              "target": snippet(" ".join(ch.target[j].text for j in ti))})
                continue
            cands.append({"i": dropped, "kind": "merge", "k": k, "own": list(ti),
                          "js": list(range(max(0, ti[0] - 2), min(m - 1, ti[-1] + 2) + 1))})
        issues.extend(_classify(ch, cands, ev, diag))

    issues.extend(diag.issues)
    if notes:
        chapters_with = len({n["chapter"] for n in notes})
        first = notes[0]
        issues.append(Issue(CHECK, "author-note", "low",
                            f"Author's note, not translated: {len(notes)} line(s) in {chapters_with} chapter(s) of "
                            f"the raw are the author talking to readers or site text (votes, tickets, thanks for "
                            f"tips, update notices, PS, 작가의 말, 선작/추천 …) and have no English. That is normal - "
                            f"they are not counted as omissions.",
                            chapter=first["chapter"], loc=first["loc"], source=first["source"], target=first["target"],
                            count=len(notes), examples=notes[1:], key="author-notes",
                            suggestion="Nothing to do, unless you want them translated."))
    project.stats["author_notes"] = len(notes)
    project.stats["omission_diagnostics"] = diag.kinds
    project.stats["unpaired_target_lines"] = {"count": len(unpaired_target), "examples": unpaired_target[:EXAMPLES]}
    found = [i for i in issues if i.code in ("omitted-line", "omitted-passage") and i.bucket != "diagnostic"]
    project.stats["omissions"] = dict(counts, word_list=source, words=len(wl.fwd) if wl else 0,
                                      candidates=sum(1 for i in found if i.bucket == "candidate"),
                                      certain=sum(1 for i in found if i.bucket == "certain"),
                                      not_missing={k: v["count"] for k, v in sorted(diag.kinds.items())})
    return issues


def _classify(ch, cands: list[dict], ev: Evidence, diag: _Diagnostics) -> list[Issue]:
    """Sort one chapter's possible omissions into not missing (diagnostics), candidates and lost chunks."""
    out: list[Issue] = []
    if not cands:
        return out
    m = len(ch.target)
    involved = {c["i"] for c in cands}
    for c in cands:
        text = ch.source[c["i"]].text
        c["ev"] = ev.of(ch, [c["i"]], c["js"], _others(ch, c["js"], involved))
        c["minor"] = minor_kind(text)
        c["covered"] = Evidence.covered(c["ev"])

    # unpaired lines: runs of neighbouring lines; a covered line is not missing and splits the run
    gaps = sorted((c for c in cands if c["kind"] == "gap"), key=lambda c: c["i"])
    runs, cur = [], []
    for c in gaps:
        if c["covered"]:
            diag.add("covered", ch, [c["i"]],
                     f"Not counted as missing: source ¶{c['i'] + 1} has no English line of its own, but the English "
                     f"next to it carries its content ({_evidence_note(c['ev'])}).",
                     _context(ch, c["prev_j"], c["next_j"]), c["js"], _anchor_evidence(c["ev"]))
            if cur:
                runs.append(cur)
            cur = []
            continue
        if cur and c["i"] != cur[-1]["i"] + 1:
            runs.append(cur)
            cur = []
        cur.append(c)
    if cur:
        runs.append(cur)
    for run in runs:
        lines = [c["i"] for c in run]
        substantive = [c for c in run if not c["minor"]]
        t_lo, t_hi = max(run[0]["prev_j"], 0), min(run[-1]["next_j"], m - 1)
        t_lines = list(range(t_lo, t_hi + 1))
        context = _context(ch, run[0]["prev_j"], run[-1]["next_j"])
        known = sum(c["ev"]["known"] for c in run)
        hits = sum(c["ev"]["hits"] for c in run)
        evidence = {"known": known, "hits": hits, "exclusive": sum(c["ev"]["exclusive"] for c in run)}
        if not substantive:
            for c in run:
                diag.add("minor", ch, [c["i"]],
                         f"Not counted as missing: source ¶{c['i'] + 1} ({c['minor']}) has no English line of its "
                         f"own; translations usually fold such lines into the line next to them.",
                         _context(ch, c["prev_j"], c["next_j"]), c["js"], _anchor_evidence(c["ev"]))
            continue
        src = " / ".join(f"¶{c['i'] + 1} {ch.source[c['i']].text}" for c in run) if len(run) > 1 else \
            ch.source[run[0]["i"]].text
        note = _chunk_note(ch, run[0]["k"])
        size = letters_of(ch, lines)
        if len(substantive) >= 2:
            share = hits / known if known else 0.0
            lost = (len(substantive) >= LOST_CHUNK_LINES and size >= LOST_CHUNK_LETTERS
                    and share <= LOST_CHUNK_SHARE)
            if lost:
                message = (f"Missing passage: {len(lines)} source lines in a row (¶{lines[0] + 1}–¶{lines[-1] + 1}, "
                           f"{size:,} letters) have no English, and the English around them carries almost none of "
                           f"their words." + note)
            else:
                message = (f"Passage ¶{lines[0] + 1}–¶{lines[-1] + 1} may be missing: {len(lines)} source lines in a "
                           f"row have no English line, and the English around them does not carry their content."
                           + note)
            out.append(Issue(CHECK, "omitted-passage", "high", message, chapter=ch.name, loc=_loc(lines),
                             source=src, target=context, bucket="certain" if lost else "candidate",
                             suggestion="Translate the missing passage (or check whether it was moved elsewhere).",
                             anchor={"s": lines, "t": t_lines, "kind": "omitted",
                                     "claim": f"The content of source ¶{lines[0] + 1}–¶{lines[-1] + 1} is missing "
                                              f"from the English.",
                                     "evidence": dict(evidence, letters=size, lost_chunk=lost)}))
            continue
        cost = ev.absorb(ch, lines[0], lines[-1])
        if cost is not None and cost < ABSORB_MIN:
            diag.add("absorbable", ch, lines,
                     f"Not counted as missing: source {_loc(lines)} has no English line of its own, but it fits into "
                     f"the neighbouring English line almost as well (the translation probably merged it there).",
                     context, t_lines, _anchor_evidence(substantive[0]["ev"], absorb_cost=cost))
            continue
        main = substantive[0]["i"]
        out.append(Issue(CHECK, "omitted-line", "medium",
                         f"Source ¶{main + 1} may be missing: it has no English line, and the English around it does "
                         f"not carry its content." + note,
                         chapter=ch.name, loc=_loc(lines), source=src, target=context, bucket="candidate",
                         suggestion="Translate the missing line (or check whether a neighbouring line already "
                                    "covers it).",
                         anchor={"s": lines, "t": t_lines, "kind": "omitted",
                                 "claim": f"The content of source ¶{main + 1} is missing from the English.",
                                 "evidence": _anchor_evidence(substantive[0]["ev"], absorb_cost=cost)}))

    # a line of a merged pair the length test singled out
    for c in (c for c in cands if c["kind"] == "merge"):
        i, k = c["i"], c["k"]
        own = ev.of(ch, [i], c["own"], [])
        conf = pair_conf(ch, k)
        target = " ".join(ch.target[j].text for j in c["own"])
        why = ("its content is in the English nearby" if c["covered"] else
               f"it is a {c['minor']} line" if c["minor"] else
               "some of its words are in that English line" if own["hits"] else
               "too few of its words are known to tell" if c["ev"]["known"] < 3 else
               "the pairing is sure" if conf >= UNCERTAIN else None)
        evidence = _anchor_evidence(c["ev"], own_hits=own["hits"], pair_conf=conf)
        if why:
            diag.add("merge_covered", ch, [i],
                     f"Not counted as missing: source ¶{i + 1} was paired together with its neighbour and the English "
                     f"is shorter than usual, but {why}.", target, c["own"], evidence)
            continue
        out.append(Issue(CHECK, "omitted-line", "medium",
                         f"Source ¶{i + 1} may be missing: it was paired together with its neighbour, but none of its "
                         f"words are in that English line or the lines around it." + _chunk_note(ch, k),
                         chapter=ch.name, loc=f"¶{i + 1}", source=ch.source[i].text, target=target,
                         bucket="candidate",
                         suggestion="Translate the missing line (or check whether a neighbouring line already "
                                    "covers it).",
                         anchor={"s": [i], "t": list(c["own"]), "kind": "omitted",
                                 "claim": f"The content of source ¶{i + 1} is missing from the English.",
                                 "evidence": evidence}))
    out.sort(key=lambda x: x.anchor["s"][0])
    return out
