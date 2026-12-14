"""Lengths and line structure: notes for the Chapter Lengths tab, never findings.

How long an English line is next to its source line, whether three source lines became one paragraph, how long a
whole chapter is: these describe the translator's style and the line pairing, not a defect. Sampled on a real
novel, 0 of 39 merged paragraphs and 3 of 40 "much shorter than usual" lines lost anything the reader would miss
(and no length rule told those three apart), so every code here is a diagnostic: it reaches the statistics and the
diagnostics export, never the report's findings. Omissions are judged by checks/compression.py from the content of
the lines, not from their length.

* condensed          one pair whose English is far shorter than this novel's usual ratio (z < -3 and 25+ letters)
* merged-lines       three or more source lines in one English paragraph
* length-ratio       a chapter much shorter or longer than the novel's usual ratio (unchanged thresholds)
* length-ratio-book  the whole novel does not fit the configured expected ratio (a setting note)

project.stats["chapter_lengths"] keeps one row per chapter (the Chapter Lengths tab and chapter_lengths.csv) with
counters for the pairing: condensed, merged, unmatched_source, unmatched_target, uncertain_pairs and
low_coverage. Where a whole stretch of a chapter is much shorter than the rest, coverage_spans() finds it: a
passage at about half its usual length is context for the omission candidates inside it (length_budget() gives the
same number for one place), but it is never a finding of its own - it also fits a terse stretch that is complete.
"""
from __future__ import annotations

import math
import statistics

from ..align import UNCERTAIN
from ..copies import chapter_copies
from ..model import Issue, Project
from ..text import chapter_chars, chinese_script, letters
from .common import pair_conf, pair_label
from .compression import length_model

CHECK = "compression"
DIAGNOSTIC = "diagnostic"
DEFAULT_RATIOS = {"ko": 229, "zh-hans": 250, "zh-hant": 250, "ja": None}     # translated/raw characters, %
CONDENSED_Z, CONDENSED_SHORT_BY, CONDENSED_MIN_LETTERS = -3.0, 25, 12
SPAN_WINDOW, SPAN_SHARE, SPAN_MIN_LETTERS = 12, 0.55, 300      # a passage this much shorter than usual: see below


def _pair_letters(ch):
    """Source and English letters of every pair of the chapter (an unmatched side counts 0)."""
    src = [sum(letters(ch.source[i].text) for i in si) for si, _ in ch.pairs]
    tgt = [sum(letters(ch.target[j].text) for j in ti) for _, ti in ch.pairs]
    return src, tgt


def coverage_spans(ch, med: float, window: int = SPAN_WINDOW, threshold: float = SPAN_SHARE,
                   min_letters: int = SPAN_MIN_LETTERS) -> list[dict]:
    """Stretches of a chapter whose English is much shorter than this novel's usual for the source there.

    A window of `window` pairs counts when its English is at most `threshold` of the expected length
    (exp(med) x source letters) and its source has `min_letters`+ letters; overlapping windows are merged.
    Returns [{"first": a, "last": b, "ratio": r, "pairs": (k0, k1)}] with 0-based source paragraph numbers, r =
    English / expected over the whole span."""
    src, tgt = _pair_letters(ch)
    n = len(ch.pairs)
    if n < window:
        return []
    usual = math.exp(med)
    flag = [False] * n
    for k in range(n - window + 1):
        ls, lt = sum(src[k:k + window]), sum(tgt[k:k + window])
        if ls >= min_letters and lt / (ls * usual) <= threshold:
            for q in range(k, k + window):
                flag[q] = True
    out, k = [], 0
    while k < n:
        if not flag[k]:
            k += 1
            continue
        e = k
        while e + 1 < n and flag[e + 1]:
            e += 1
        lines = [i for si, _ in ch.pairs[k:e + 1] for i in si]
        ls, lt = sum(src[k:e + 1]), sum(tgt[k:e + 1])
        if lines and ls:
            out.append({"first": min(lines), "last": max(lines), "ratio": round(lt / (ls * usual), 2),
                        "pairs": (k, e)})
        k = e + 1
    return out


def length_budget(ch, s_lo: int, s_hi: int, med: float, radius: int = 2) -> float | None:
    """English length / expected length around source paragraphs s_lo..s_hi (0-based, inclusive): the pairs that
    hold them plus `radius` pairs on each side. About 0.8 and more means the English is as long as the source
    asks for (a line that looks missing is probably said somewhere near); 0.5 and less means a real stretch is
    missing. Evidence for the omission checks, not a verdict. None when the lines are not in any pair."""
    ks = [k for k, (si, _) in enumerate(ch.pairs) if any(s_lo <= i <= s_hi for i in si)]
    if not ks:
        return None
    lo, hi = max(0, min(ks) - radius), min(len(ch.pairs), max(ks) + radius + 1)
    src, tgt = _pair_letters(ch)
    ls, lt = sum(src[lo:hi]), sum(tgt[lo:hi])
    return lt / (ls * math.exp(med)) if ls else None


def _span_text(span: dict) -> str:
    a, b = span["first"] + 1, span["last"] + 1
    return f"¶{a}" if a == b else f"¶{a}–¶{b}"


def _length_ratios(project: Project, chapters, extra: dict | None = None) -> list[Issue]:
    """Each chapter's translated/raw character ratio against the expected ratio for the source language.
    extra: {chapter name: counters added to that chapter's row}."""
    lang = project.lang
    if lang == "zh":
        lang = "zh-" + chinese_script(s.text for ch in chapters[:20] for s in ch.source[:200])
    ratios = dict(DEFAULT_RATIOS, **(project.stats.get("expected_ratios") or {}))
    expected = ratios.get(lang)
    tol = float(project.stats.get("ratio_tolerance", 20))
    copies = chapter_copies(project)
    measured = []
    for ch in chapters:
        src, tgt = chapter_chars(ch.source), chapter_chars(ch.target)
        if src:
            measured.append((ch, src, tgt, 100 * tgt / src))
    # the book's own typical ratio and spread (chapters with a copy on one side only are left out)
    usable = [r for ch, _, _, r in measured if (copies.get(ch.name, (None, None))[0] is None) ==
              (copies.get(ch.name, (None, None))[1] is None)]
    book = statistics.median(usable) if usable else None
    spread = (statistics.median(abs(r - book) for r in usable) * 1.4826 if usable and len(usable) >= 5 else 0.0)
    reference = expected
    rows, issues = [], []
    if expected and book is not None and len(usable) >= 5 and \
            not expected * (1 - tol / 100) <= book <= expected * (1 + tol / 100):
        reference = round(book)
        issues.append(Issue(CHECK, "length-ratio-book", "medium",
                            f"The whole novel is {book:.0f}% of the raw (median of {len(usable)} chapters), not the "
                            f"expected {expected}% ±{tol:g}%. Chapters are compared with the novel's own {book:.0f}% "
                            f"instead. If this novel should be near {expected}%, check that the raw and translated "
                            f"files are the right ones and the expected ratio is set for this language.",
                            chapter="(novel)", loc="all chapters", key="book:ratio", bucket=DIAGNOSTIC,
                            suggestion="Check the expected-length setting, or the raw file if text is missing in it."))
    counters = {"condensed": 0, "merged": 0, "unmatched_source": 0, "unmatched_target": 0, "uncertain_pairs": 0,
                "low_coverage": ""}
    for ch, src, tgt, ratio in measured:
        words = sum(len(t.text.split()) for t in ch.target if t.kind != "hr")
        status = "ok"
        if reference:
            low, high = reference * (1 - tol / 100), reference * (1 + tol / 100)
            outlier = book is None or spread == 0 or abs(ratio - book) > 3 * spread
            if outlier:                                     # natural chapter-to-chapter variation is fine
                status = "low" if ratio < low else ("high" if ratio > high else "ok")
        rows.append({"chapter": ch.name, "source_chars": src, "target_chars": tgt, "target_words": words,
                     "ratio": round(ratio, 1), "expected": reference, "status": status,
                     **counters, **((extra or {}).get(ch.name) or {})})
        if status == "ok":
            continue
        diff = round(100 * (ratio / reference - 1))
        counts = f"raw {src:,} characters, translation {tgt:,} characters ({words:,} words)"
        if status == "low":
            sev = "high" if ratio < reference * (1 - 2 * tol / 100) else "medium"
            issues.append(Issue(CHECK, "length-ratio", sev,
                                f"Translation is {ratio:.0f}% of the raw chapter (expected {reference}% ±{tol:g}%): "
                                f"{-diff}% shorter than expected - look for summarised or missing passages. {counts}.",
                                chapter=ch.name, loc="chapter", key=f"{ch.name}:low", bucket=DIAGNOSTIC,
                                suggestion="Compare the chapter with the raw text; restore what was left out."))
        else:
            issues.append(Issue(CHECK, "length-ratio", "low",
                                f"Translation is {ratio:.0f}% of the raw chapter (expected {reference}% ±{tol:g}%): "
                                f"{diff}% longer than expected - look for added text, notes or repetition. {counts}.",
                                chapter=ch.name, loc="chapter", key=f"{ch.name}:high", bucket=DIAGNOSTIC,
                                suggestion="Check for additions that are not in the source."))
    project.stats["chapter_lengths"] = rows
    project.stats["length_expected"] = reference or ""
    project.stats["length_configured"] = expected or ""
    project.stats["length_book"] = round(book, 1) if book is not None else ""
    project.stats["length_language"] = {"ko": "Korean", "zh-hans": "Chinese", "zh-hant": "Chinese (Traditional)",
                                        "ja": "Japanese"}.get(lang, lang)
    return issues


def _pair_notes(ch, model: dict, author: set[int]) -> tuple[list[Issue], dict]:
    """The condensed and merged-lines diagnostics of one chapter and its pairing counters."""
    med, mad, ratio, have = model["med"], model["mad"], model["ratio"], model["have_model"]
    issues: list[Issue] = []
    count = {"condensed": 0, "merged": 0, "unmatched_source": 0, "unmatched_target": 0, "uncertain_pairs": 0}
    for k, (si, ti) in enumerate(ch.pairs):
        kinds_s = {ch.source[i].kind for i in si}
        if si and not ti:
            if kinds_s != {"hr"} and not all(i in author for i in si) and \
                    sum(letters(ch.source[i].text) for i in si) >= 3:
                count["unmatched_source"] += 1
            continue
        if ti and not si:
            if {ch.target[j].kind for j in ti} != {"hr"} and sum(letters(ch.target[j].text) for j in ti) >= 15:
                count["unmatched_target"] += 1
            continue
        if not si or not ti or kinds_s == {"hr"}:
            continue
        if pair_conf(ch, k) < UNCERTAIN:
            count["uncertain_pairs"] += 1
        src = " ".join(ch.source[i].text for i in si)
        tgt = " ".join(ch.target[j].text for j in ti)
        ls, lt = letters(src), letters(tgt)
        loc = pair_label(ch, k)
        anchor = {"s": list(si), "t": list(ti)}
        if len(si) >= 2:
            count["merged"] += 1
        if have and ls >= CONDENSED_MIN_LETTERS and lt > 0:
            expected = ratio * ls
            z = (math.log(lt / ls) - med) / mad
            if z < CONDENSED_Z and expected - lt >= CONDENSED_SHORT_BY:
                count["condensed"] += 1
                what = (f"{len(si)} source lines were merged and are short in English" if len(si) > 1 else
                        "The translation is much shorter than usual for this novel")
                issues.append(Issue(CHECK, "condensed", "high" if lt < 0.4 * expected else "medium",
                                    f"{what}: {lt} letters where ~{round(expected)} are typical "
                                    f"({round(100 * lt / expected)}% of expected). A length note only - this "
                                    f"translator condenses, and the content is usually all there.",
                                    chapter=ch.name, loc=loc, source=src, target=tgt, bucket=DIAGNOSTIC,
                                    anchor=dict(anchor, claim="much shorter than this novel's usual length",
                                                evidence={"z": round(z, 1), "letters": lt,
                                                          "expected": round(expected)}),
                                    suggestion="Nothing to do unless a detail you care about is gone."))
        if len(si) >= 3:
            issues.append(Issue(CHECK, "merged-lines", "low",
                                f"{len(si)} source lines were merged into one paragraph. A formatting choice, "
                                f"not a translation defect.",
                                chapter=ch.name, loc=loc, source=src, target=tgt, bucket=DIAGNOSTIC,
                                anchor=dict(anchor, claim="several source lines in one English paragraph"),
                                suggestion="Split it back up if the original line breaks matter."))
    return issues, count


def run(project: Project) -> list[Issue]:
    chapters = [ch for ch in project.chapters if ch.source and ch.pairs]
    if not chapters:
        return []
    model = length_model(chapters)
    if model["have_model"]:          # enough aligned lines to know this novel's normal length ratio
        project.stats["length_ratio"] = model["ratio"]
        project.stats["length_ratio_spread"] = model["mad"]
    from ..authornotes import note_lines
    issues: list[Issue] = []
    extra: dict[str, dict] = {}
    spans_found = []
    for ch in chapters:
        found, counters = _pair_notes(ch, model, note_lines(ch))
        issues.extend(found)
        spans = coverage_spans(ch, model["med"]) if model["have_model"] else []
        counters["low_coverage"] = "; ".join(f"{_span_text(s)} ({round(100 * s['ratio'])}%)" for s in spans)
        spans_found += [dict(s, chapter=ch.name) for s in spans]
        extra[ch.name] = counters
    project.stats["coverage_spans"] = spans_found
    issues.extend(_length_ratios(project, chapters, extra))
    return issues
