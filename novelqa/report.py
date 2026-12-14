"""Write the results: a self-contained HTML report plus CSV and JSON for spreadsheets/scripts.

Only findings are counted: certain ones and candidates the AI filter kept (or the AI review confirmed). Candidates
nobody has confirmed are listed apart as "Candidates - unverified" (they may be false alarms: the English says it in
another way or a few lines away), candidates the AI rejected are listed collapsed for audit, the AI review's own
findings that were not reported (the second check rejected them, or the rules dropped them) are listed collapsed
with the reason, and diagnostics (merged or moved lines, length ratios, glossary notes ...) have a tab and
diagnostics.csv. None of them is a HIGH finding. The report is complete on its own: a reader who has only
report.html (another AI, for instance) sees everything the program saw, and meta.guide says what each part is."""
from __future__ import annotations

import csv
import html
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import buckets
from .model import SEVERITIES, Issue, Project

CHECK_LABELS = {
    "romanization": "Romanization",
    "glossary": "Glossary",
    "consistency": "Terminology",
    "compression": "Compression",
    "facts": "Facts",
    "refine": "Refining",
    "artifacts": "AI Artifacts",
    "reference": "Better Translation",
    "structure": "Structure",
}
SEV_ORDER = {s: i for i, s in enumerate(SEVERITIES)}


def sort_issues(issues: list[Issue]) -> list[Issue]:
    return sorted(issues, key=lambda i: (SEV_ORDER.get(i.severity, 9), i.check, -i.count, i.chapter, i.loc))


def verdict_of(i: Issue) -> str:
    """What is known about a finding: certain, kept (by the AI filter), confirmed-by-review, rejected (by the AI
    filter) or unverified (a candidate nobody has judged)."""
    if buckets.resolve(i) == buckets.CANDIDATE:
        return i.verdict or "unverified"
    return i.verdict or "certain"


def write_csv(issues: list[Issue], path: Path, expand: bool = False) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["severity", "check", "code", "chapter", "location", "message", "source", "translation",
                    "suggestion", "occurrences", "bucket", "verdict"])
        for i in issues:
            also = f" (also found by: {', '.join(a['code'] for a in i.also)})" if i.also else ""
            tail = [buckets.resolve(i), verdict_of(i)]
            w.writerow([i.severity, CHECK_LABELS.get(i.check, i.check), i.code, i.chapter, i.loc, i.message + also,
                        i.source, i.target, i.suggestion, i.count, *tail])
            if expand:
                for ex in i.examples:
                    w.writerow([i.severity, CHECK_LABELS.get(i.check, i.check), i.code, ex.get("chapter", ""),
                                ex.get("loc", ""), i.message, ex.get("source", ""), ex.get("target", ""),
                                i.suggestion, "", *tail])


def write_candidates_csv(items: list[Issue], path: Path) -> None:
    """Candidates the rules could not prove: unverified and rejected by the AI, one row per occurrence."""
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["verdict", "kind", "severity if kept", "check", "code", "chapter", "location", "claim", "source",
                    "translation", "decided by"])
        for i in items:
            anchor = i.anchor or {}
            by = (anchor.get("filter") or {}).get("model", "")
            w.writerow([verdict_of(i), buckets.kind_of(i), i.severity, CHECK_LABELS.get(i.check, i.check), i.code,
                        i.chapter, i.loc, anchor.get("claim") or i.message, i.source, i.target, by])


# counters the length check keeps for each chapter (never findings): key in the row, column heading
LENGTH_NOTES = [("condensed", "condensed lines"), ("merged", "merged paragraphs"),
                ("unmatched_source", "raw lines without English"), ("unmatched_target", "English lines without raw"),
                ("uncertain_pairs", "unsure pairs"), ("low_coverage", "much shorter than usual")]


DIAGNOSTIC_HELP = {
    "omitted-line": "A source line the rules judged not missing after all: its content is in a neighbouring English "
                    "line, it is a minor detail, or it was merged. Listed so the call can be checked.",
    "added-line": "An English line with no source line of its own: usually one source line split in two, or a line "
                  "the pairing could not place. Not counted as added text.",
    "condensed": "The translation is much shorter than usual for this novel. A length note, not a finding.",
    "merged-lines": "Three or more source lines merged into one English paragraph. A formatting choice.",
    "moved-line": "A line that sits a line or two away from where the source has it.",
    "length-ratio": "A chapter much shorter or longer than the novel's usual length ratio.",
    "length-ratio-book": "The whole novel is far from the expected length ratio.",
    "glossary-textbook-romanization": "A glossary name that is exactly the textbook romanization of its source. Fine "
                                      "for Korean names; worth a look for Western-style names.",
    "glossary-contaminated": "A glossary row that looks like AI chatter or a broken extraction. It was left out of "
                             "every check.",
    "count-not-literal": "Counts the translation leaves out or turns into a pronoun (두 사람 = they, the pair).",
    "number-normalised": "Numbers the translation writes another way (a century, the twenties, a quarter).",
    "sound-effects": "Sound-effect spellings that were sorted out instead of being reported as unknown words.",
}
# what each part of the report data is - for a reader who has only report.html
READER_GUIDE = {
    "issues": "The findings: certain ones, candidates the AI kept, and the AI review's findings. Each has the source "
              "line, the translation line, the problem and a suggestion. A finding marked (unsure) was kept without "
              "the reviewer being sure; a candidate with verdict kept or confirmed-by-review was checked by the AI.",
    "candidates": "Places the rules suspect but could not prove: unverified, not counted as findings.",
    "rejected": "Candidates the AI keep/reject filter rejected, listed so the call can be checked.",
    "dropped": "Findings the AI review raised that were NOT reported, each with the reason (verdict dropped, field "
               "why): the second check found no material difference, or the program's rules dropped it as style, "
               "wording, form only, or a glossary spelling the program fixes itself. Listed so nothing the AI saw "
               "is hidden.",
    "diagnostics": "Notes about line pairing, lengths and the glossary: not findings. meta.diagnostic_help says what "
                   "each code means.",
    "glossary": "Every glossary entry with how often its term is in the source and how often the listed translation "
                "is in the matching English.",
    "lengths": "Chapter lengths against the novel's usual ratio.",
}


def _clip(text, n: int = 600) -> str:
    text = str(text or "")
    return text if len(text) <= n else text[:n - 1] + "…"


def diagnostic_rows(project: Project, diagnostics: list[Issue]) -> list[dict]:
    """Rows of diagnostics.csv (and of the report's Diagnostics tab): the diagnostic findings, then any rows checks
    kept in project.stats. The source and translation text is only used by the report."""
    rows = [{"code": i.code, "chapter": i.chapter, "location": i.loc, "occurrences": i.count, "message": i.message,
             "source": i.source, "target": i.target} for i in diagnostics]
    for r in project.stats.get("diagnostic_rows") or []:
        if isinstance(r, dict):
            rows.append({"code": r.get("code", ""), "chapter": r.get("chapter", ""),
                         "location": r.get("loc", r.get("location", "")), "occurrences": r.get("count", 1),
                         "message": r.get("message", ""), "source": r.get("source", ""), "target": r.get("target", "")})
    return rows


def diagnostic_report_rows(project: Project, diagnostics: list[Issue]) -> list[dict]:
    """The diagnostics for the report: every row, long texts clipped, in a fixed order."""
    rows = [dict(r, message=_clip(r["message"], 500), source=_clip(r.get("source")), target=_clip(r.get("target")))
            for r in diagnostic_rows(project, diagnostics)]
    return sorted(rows, key=lambda r: (r["code"], r["chapter"], str(r["location"])))


def dropped_cards(records) -> list[dict]:
    """The AI review's findings that were raised and not reported: the second check rejected them, or the program's
    rules dropped them (style, wording, a glossary spelling it fixes itself, form only ...). One card per finding
    with the reason, so a reader who has only the report sees everything the AI saw."""
    from .checks.ai_material import LABELS
    from .checks.ai_refine import apply_changes, find_span, word_diff
    out = []
    for r in records or []:
        for c in r.get("rejected") or []:
            original, replacement = c.get("original", ""), c.get("replacement", "")
            tgt = r.get("translation", "")
            missing = not tgt                       # a whole sentence the AI says is not translated (no English line)
            span = find_span(original, tgt) if original and tgt else None
            corrected = ""
            if missing:
                corrected = replacement
            elif span and replacement != original:
                corrected = apply_changes(tgt, [dict(c, span=span)])
            why = c.get("verdict_reason") or "dropped"
            typ = c.get("type") or "other"
            label = LABELS.get(str(c.get("error", "")).lstrip("?"), typ)
            reason = c.get("reason") or replacement
            sev = c.get("severity") if c.get("severity") in ("high", "medium", "low") else "low"
            out.append({
                "check": "refine", "code": f"ai-{typ}", "severity": sev,
                "message": f"{label} - {reason}" + (" (the AI was not sure)" if c.get("sure") is False else ""),
                "chapter": r.get("chapter", ""), "loc": r.get("loc", ""), "source": _clip(r.get("source"), 900),
                "target": _clip(r.get("after_text", "") if missing else tgt, 900), "highlight": [span] if span else [],
                "suggestion": _clip(corrected, 900), "count": 1, "examples": [],
                "details": [{k: c.get(k, "") for k in ("type", "severity", "original", "replacement", "reason", "error")}],
                "diff": word_diff(tgt, corrected) if corrected and tgt and not missing else [],
                "key": "", "also": [], "first_loc": "", "bucket": "candidate", "anchor": {},
                "verdict": "dropped", "kind": why, "why": why})
    return sorted(out, key=lambda d: (SEV_ORDER.get(d["severity"], 9), d["kind"], d["chapter"], d["loc"]))


def diagnostic_counts(project: Project, diagnostics: list[Issue]) -> dict[str, int]:
    """Diagnostics per code: one per note (the occurrences column of diagnostics.csv counts the places each note
    stands for - 2,000 uses of a name is still one note about that name)."""
    counts: Counter = Counter()
    for r in diagnostic_rows(project, diagnostics):
        counts[r["code"]] += 1
    for code, n in (project.stats.get("diagnostic_counts") or {}).items():
        if isinstance(n, (int, float)):
            counts[code] += int(n)
    return dict(sorted(counts.items(), key=lambda x: (-x[1], x[0])))


def write_diagnostics_csv(project: Project, diagnostics: list[Issue], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["code", "chapter", "location", "occurrences", "message"])
        for r in diagnostic_rows(project, diagnostics):
            w.writerow([r["code"], r["chapter"], r["location"], r["occurrences"], r["message"]])


def glossary_rows(project: Project) -> list[dict]:
    usage = project.stats.get("glossary_usage", {})
    src_counts = project.stats.get("glossary_source_counts", {})
    rows = []
    for e in project.glossary:
        hit, tot = usage.get(e.raw, (0, src_counts.get(e.raw, 0)))
        rows.append({"raw": e.raw, "target": e.target, "gender": e.gender, "section": e.section,
                     "line": e.line, "seen": tot, "as_listed": hit,
                     "pct": round(100 * hit / tot) if tot else None})
    return rows


def write_json(project: Project, issues: list[Issue], path: Path, candidates: list[Issue] = (),
               rejected: list[Issue] = (), diagnostics: list[Issue] = (), ai_records=()) -> None:
    data = {"novel": project.name, "language": project.lang, "chapters": len(project.chapters),
            "stats": {k: v for k, v in project.stats.items() if not k.startswith("_") and
                      isinstance(v, (int, float, str))},
            "issues": [i.as_dict() for i in issues],
            "candidates": [i.as_dict() for i in candidates], "rejected": [i.as_dict() for i in rejected],
            "dropped": dropped_cards(ai_records),
            "diagnostics": diagnostic_counts(project, list(diagnostics)), "glossary": glossary_rows(project)}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _card_dict(i: Issue) -> dict:
    d = i.as_dict()
    d["kind"] = buckets.kind_of(i)
    d["verdict"] = verdict_of(i)
    d["bucket"] = buckets.resolve(i)
    return d


def write_html(project: Project, issues: list[Issue], path: Path, ai_stats: dict | None = None,
               candidates: list[Issue] = (), rejected: list[Issue] = (), diagnostics: list[Issue] = (),
               ai_records=()) -> None:
    counts = Counter((i.check, i.severity) for i in issues)
    dropped = dropped_cards(ai_records)
    diag_rows = diagnostic_report_rows(project, list(diagnostics))
    diag_counts = diagnostic_counts(project, list(diagnostics))
    waiting = Counter(i.check for i in candidates)
    meta = {
        "novel": project.name, "lang": {"ko": "Korean", "zh": "Chinese", "ja": "Japanese"}.get(project.lang,
                                                                                           project.lang),
        "lang_code": project.lang,
        "chapters": len(project.chapters), "glossary": len(project.glossary),
        "ratio": round(project.stats.get("length_ratio", 0), 2),
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "ai": ai_stats or {},
        "length_expected": project.stats.get("length_expected", ""),
        "length_tolerance": project.stats.get("ratio_tolerance", 20),
        "length_language": project.stats.get("length_language", ""),
        "labels": CHECK_LABELS,
        "score": project.stats.get("score_summary") or {},
        "fixed": project.stats.get("fixed_summary") or {},
        "counts": {f"{c}|{s}": n for (c, s), n in counts.items()},
        "waiting": dict(waiting),
        "found": {"total": len(issues), "ai_confirmed": sum(1 for i in issues if i.verdict in buckets.KEPT),
                  "candidates": len(candidates), "rejected": len(rejected), "dropped": len(dropped),
                  "diagnostics": diag_counts},
        "guide": READER_GUIDE,
        "diagnostic_help": {c: DIAGNOSTIC_HELP[c] for c in diag_counts if c in DIAGNOSTIC_HELP},
    }
    payload = json.dumps({"meta": meta, "issues": [_card_dict(i) for i in issues],
                          "candidates": [_card_dict(i) for i in candidates],
                          "rejected": [_card_dict(i) for i in rejected],
                          "dropped": dropped, "diagnostics": diag_rows,
                          "glossary": glossary_rows(project), "lengths": project.stats.get("chapter_lengths", []),
                          "reference": project.stats.get("reference_rows", [])},
                         ensure_ascii=False)
    payload = payload.replace("</", "<\\/")
    title = html.escape(f"{project.name} QA report")
    path.write_text(TEMPLATE.replace("{{TITLE}}", title).replace("{{DATA}}", payload), encoding="utf-8")


def write_ai_review(records: list[dict], csv_path: Path, jsonl_path: Path) -> None:
    """Every line the AI reviewed, in reading order: verdict, corrected line and each change."""
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["chapter", "location", "verdict", "source", "translation", "corrected", "changes",
                    "rejected by second check"])
        for r in records:
            fmt = lambda cs: "\n".join(f"[{c['type']}/{c['severity']}] “{c['original']}” → “{c['replacement']}”"
                                        f" ({c['reason']})" for c in cs)
            w.writerow([r["chapter"], r["loc"], r["verdict"], r["source"], r["translation"], r["corrected"],
                        fmt(r["changes"]), fmt(r["rejected"])])
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_all(project: Project, issues: list[Issue], out_dir: Path, ai_stats: dict | None = None,
              ai_records: list[dict] | None = None, candidates: list[Issue] = (), rejected: list[Issue] = (),
              diagnostics: list[Issue] = ()) -> dict:
    """issues: the findings (certain, kept by the AI filter, confirmed by the AI review) - the only ones counted.
    candidates: unverified; rejected: rejected by the AI filter; diagnostics: never counted as findings (they have
    a tab in the report). ai_records: the AI review's line records, whose rejected changes become the report's
    "Dropped AI findings"."""
    out_dir.mkdir(parents=True, exist_ok=True)
    issues = sort_issues(issues)
    candidates, rejected, diagnostics = sort_issues(list(candidates)), sort_issues(list(rejected)), list(diagnostics)
    paths = {"html": out_dir / "report.html", "csv": out_dir / "issues.csv",
             "csv_all": out_dir / "issues_all_occurrences.csv", "json": out_dir / "issues.json"}
    write_html(project, issues, paths["html"], ai_stats, candidates, rejected, diagnostics, ai_records or ())
    write_csv(issues, paths["csv"])
    write_csv(issues, paths["csv_all"], expand=True)
    write_json(project, issues, paths["json"], candidates, rejected, diagnostics, ai_records or ())
    if candidates or rejected:
        paths["candidates"] = out_dir / "candidates.csv"
        write_candidates_csv(candidates + rejected, paths["candidates"])
    if diagnostic_rows(project, diagnostics) or project.stats.get("diagnostic_counts"):
        paths["diagnostics"] = out_dir / "diagnostics.csv"
        write_diagnostics_csv(project, diagnostics, paths["diagnostics"])
    rows = project.stats.get("chapter_lengths")
    if rows:
        paths["lengths"] = out_dir / "chapter_lengths.csv"
        with paths["lengths"].open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["chapter", "raw characters", "translated characters", "translated words", "ratio %",
                        "expected %", "status"] + [label for _, label in LENGTH_NOTES])
            for r in rows:
                w.writerow([r["chapter"], r["source_chars"], r["target_chars"], r["target_words"], r["ratio"],
                            r["expected"] or "", r["status"]] + [r.get(key, "") for key, _ in LENGTH_NOTES])
    ref_rows = project.stats.get("reference_rows")
    if ref_rows:
        paths["reference"] = out_dir / "reference_comparison.csv"
        with paths["reference"].open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["chapter", "your words", "better translation words", "ratio %", "difference",
                        "places with missing text"])
            for r in ref_rows:
                w.writerow([r["chapter"], r["words"], r["reference_words"], r["ratio"], r["difference"], r["gaps"]])
    if ai_records:
        paths["ai_csv"], paths["ai_jsonl"] = out_dir / "ai_review.csv", out_dir / "ai_review.jsonl"
        write_ai_review(ai_records, paths["ai_csv"], paths["ai_jsonl"])
    return paths


TEMPLATE = r"""<!doctype html>
<html lang="en" data-theme="dark"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{TITLE}}</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#e3e1dc;--accent:#3d5afe;
--high:#c62828;--medium:#d17a00;--low:#2e7d32;--info:#607d8b;--mark:#fff1a8;--src:#f1efe9}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#2b2b2b;--card:#333333;--ink:#d6d6d6;
--muted:#9a9a9a;--line:#454545;--accent:#8fa6d4;--high:#e57373;--medium:#e0a458;--low:#8bbf8d;--info:#9aa9b1;
--mark:#5a4c1c;--src:#3a3a3a}}
:root[data-theme="dark"]{--bg:#2b2b2b;--card:#333333;--ink:#d6d6d6;--muted:#9a9a9a;--line:#454545;--accent:#8fa6d4;
--high:#e57373;--medium:#e0a458;--low:#8bbf8d;--info:#9aa9b1;--mark:#5a4c1c;--src:#3a3a3a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI","Apple SD Gothic Neo","Noto Sans KR","Noto Sans SC",sans-serif}
header{padding:24px 16px 8px;max-width:1100px;margin:auto}h1{margin:0 0 4px;font-size:24px}
.sub{color:var(--muted);font-size:13px}
main{max-width:1100px;margin:auto;padding:0 16px 60px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:10px;margin:16px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;cursor:pointer}
.card.on{outline:2px solid var(--accent)}.card h3{margin:0 0 6px;font-size:14px}
.card .n{font-size:22px;font-weight:650}.pills{display:flex;gap:6px;flex-wrap:wrap;margin-top:4px}
.pill{font-size:11px;border-radius:99px;padding:1px 7px;border:1px solid currentColor}
.also{margin:6px 0;display:flex;gap:6px;flex-wrap:wrap;align-items:center}.also details{flex-basis:100%}
.sev-high{color:var(--high)}.sev-medium{color:var(--medium)}.sev-low{color:var(--low)}.sev-info{color:var(--info)}
.pill.muted,.tag{color:var(--muted)}.tag{font-size:11px;border:1px solid var(--muted);border-radius:99px;padding:0 7px}
.tag.ok{color:var(--accent);border-color:var(--accent)}
.issue.cand{border-left-color:var(--muted);border-left-style:dashed}.issue.cand .msg{font-weight:450}
.banner{background:var(--card);border:1px dashed var(--muted);border-radius:8px;padding:8px 12px;margin:8px 0;color:var(--muted);font-size:13px}
.grp{margin:18px 0 4px;font-size:14px;color:var(--muted);text-transform:capitalize}
details.rej{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 12px;margin:6px 0}
details.rej>summary{color:var(--muted);margin:0}details.rej .issue{border:0;border-left:0;padding:6px 0;margin:0;background:none}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;background:var(--card);border:1px solid var(--line);
border-radius:10px;padding:10px;position:sticky;top:0;z-index:2}
.bar input[type=search],.bar select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:7px;
background:var(--bg);color:var(--ink);min-width:0}.bar input[type=search]{flex:1 1 200px}
.bar label{font-size:13px;white-space:nowrap}
.tabs{display:flex;gap:6px;margin:14px 0 6px;flex-wrap:wrap}
.tab{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:8px;padding:6px 12px;
cursor:pointer;font:inherit}.tab.on{background:var(--accent);color:var(--bg);border-color:var(--accent)}
.issue{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--info);border-radius:8px;
padding:10px 12px;margin:8px 0}
.issue.high{border-left-color:var(--high)}.issue.medium{border-left-color:var(--medium)}
.issue.low{border-left-color:var(--low)}
.top{display:flex;gap:8px;flex-wrap:wrap;align-items:baseline;font-size:12px;color:var(--muted)}
.top b{color:var(--ink);font-size:12px}.msg{margin:4px 0;font-weight:520}
.txt{background:var(--src);border-radius:6px;padding:6px 8px;margin:4px 0;font-size:14px;white-space:pre-wrap;
overflow-wrap:anywhere}.txt small{color:var(--muted);display:block;font-size:11px}
mark{background:var(--mark);color:inherit;border-radius:3px;padding:0 1px}
.fix{border-left:3px solid var(--accent);padding:4px 8px;margin:4px 0;font-size:14px;overflow-wrap:anywhere}
details summary{cursor:pointer;color:var(--accent);font-size:13px;margin-top:4px}
.diff del{background:color-mix(in srgb,var(--high) 22%,transparent);text-decoration:line-through;border-radius:3px}
.diff ins{background:color-mix(in srgb,var(--low) 25%,transparent);text-decoration:none;border-radius:3px}
.changes{margin:4px 0 0 0;padding-left:18px;font-size:13px}.changes li{margin:2px 0}
.changes code{font:inherit;background:var(--src);border-radius:4px;padding:0 3px}
.more{display:block;margin:16px auto;font:inherit;padding:8px 18px;border-radius:8px;border:1px solid var(--line);
background:var(--card);color:var(--ink);cursor:pointer}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--card);cursor:pointer}
.tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px}
.empty{color:var(--muted);padding:30px;text-align:center}
.keep{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-top:8px;padding-top:8px;border-top:1px dashed var(--line)}
.keep button,.keepbar button{font:inherit;font-size:12px;padding:4px 10px;border-radius:7px;border:1px solid var(--line);
background:var(--bg);color:var(--ink);cursor:pointer}.keep button:hover,.keepbar button:hover{border-color:var(--accent)}
.keep input{font:inherit;font-size:12px;padding:4px 8px;border-radius:7px;border:1px solid var(--line);background:var(--bg);
color:var(--ink);min-width:160px}.keep .kmsg{font-size:12px;color:var(--muted)}.keep.done .kmsg{color:var(--accent)}
body{padding-bottom:64px}.keepbar{position:fixed;left:0;right:0;bottom:0;display:none;gap:10px;align-items:center;justify-content:center;
flex-wrap:wrap;padding:10px 16px;background:var(--card);border-top:1px solid var(--line);font-size:13px;z-index:5}
.theme{float:right;font:inherit;font-size:12px;border:1px solid var(--line);background:var(--card);color:var(--ink);
border-radius:7px;padding:4px 8px;cursor:pointer}
</style></head><body>
<header><button class="theme" id="theme">◐ Theme</button><h1 id="title"></h1><div class="sub" id="sub"></div></header>
<main>
<div class="cards" id="cards"></div>
<div class="tabs" id="tabs"></div>
<div class="bar" id="bar">
<input type="search" id="q" placeholder="Search message, text, term…">
<select id="chap"><option value="">All Chapters</option></select>
<label><input type="checkbox" class="sev" value="high" checked> High</label>
<label><input type="checkbox" class="sev" value="medium" checked> Medium</label>
<label><input type="checkbox" class="sev" value="low" checked> Low</label>
<label><input type="checkbox" class="sev" value="info"> Info</label>
<span class="sub" id="shown"></span>
</div>
<div id="list"></div>
</main>
<div class="keepbar" id="keepbar"><span id="keepn"></span><button id="keepdl">Download Keep List</button>
<button id="keepclear">Clear</button><span class="sub">then in NovelQA: Check tab → “Add a Keep List…”</span></div>
<script id="data" type="application/json">{{DATA}}</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const M=D.meta, L=M.labels;
D.candidates=D.candidates||[];D.rejected=D.rejected||[];D.dropped=D.dropped||[];D.diagnostics=D.diagnostics||[];
const ALL=D.issues.concat(D.candidates,D.rejected,D.dropped);ALL.forEach((x,n)=>x._n=n);
const $=s=>document.querySelector(s);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function hl(text,marks){let t=esc(text);(marks||[]).filter(Boolean).sort((a,b)=>b.length-a.length).forEach(m=>{
 const e=esc(m).replace(/[.*+?^${}()|[\]\\]/g,'\\$&');try{t=t.replace(new RegExp(e,'g'),x=>'<mark>'+x+'</mark>')}catch(_){}});return t}
try{const th=localStorage.getItem('qa-theme');if(th)document.documentElement.dataset.theme=th}catch(_){}
$('#theme').onclick=()=>{const r=document.documentElement;const cur=r.dataset.theme||'dark';
 r.dataset.theme=cur==='dark'?'light':'dark';try{localStorage.setItem('qa-theme',r.dataset.theme)}catch(_){}};
$('#title').textContent=M.novel+' — Translation QA';
let sub=`${M.lang} → English · ${M.chapters} chapters · ${M.glossary} glossary entries`;
if(M.ratio)sub+=` · typical length ratio ${M.ratio}× (calibrated on this novel)`;
if(M.ai&&M.ai.lines&&M.ai.answers==='issues'){const a=M.ai,n=v=>(v||0).toLocaleString();sub+=` · AI review of material errors (${a.mode||''}, ${a.model}): ${n((a.lines_ok||0)+(a.lines_fix||0))} lines reviewed (${n(a.line_cache_hits)} from the review cache), ${n(a.lines_fix)} with a material error`+
 (a.lines_unreviewed?`, ${n(a.lines_unreviewed)} unreviewed`:'')+(a.lines_missing?`, ${n(a.lines_missing)} untranslated sentence(s)`:'')+
 `; ${n(a.candidates)} findings proposed, ${n(a.screened_out)} dropped by the program's rules, ${n(a.sent_to_check)} sent to the second check (${n(a.check_kept)} kept)`+
 (a.program_glossary_fixes?`; ${n(a.program_glossary_fixes)} glossary spellings fixed by the program`:'')+
 (a.requests_sent?`; ${n(a.requests_sent)} requests, tokens ${n(a.prompt_tokens)} in (${n(a.cached_prompt_tokens)} cached) / ${n(a.completion_tokens)} out (${n(a.reasoning_tokens)} thinking)`:'')}
else if(M.ai&&M.ai.lines){const a=M.ai;sub+=` · AI ${a.mode||''} review${a.unit?' by '+a.unit:''} (${a.model}): ${a.lines_ok||0} lines ok, ${a.lines_fix||0} with changes`+
 (a.lines_unreviewed?`, ${a.lines_unreviewed} unreviewed`:'')+(a.lines_missing?`, ${a.lines_missing} untranslated passage(s)`:'')+`, ${a.changes_accepted||0} changes kept / ${a.changes_rejected||0} rejected by the second check`}
if(M.score&&M.score.score!=null)sub+=` · quality score ${Math.round(M.score.score)}/100 (${M.score.grade}, see score.html)`;
if(M.fixed&&M.fixed.epub)sub+=` · fixed EPUB written: ${M.fixed.applied} fixes applied, ${M.fixed.review||0} waiting for your review, ${M.fixed.dropped} dropped after thinking again`;
{const f=M.found||{},n=v=>(v||0).toLocaleString(),diag=Object.values(f.diagnostics||{}).reduce((a,b)=>a+b,0);
 sub+=` · findings ${n(f.total)}`+(f.ai_confirmed?` (${n(f.ai_confirmed)} confirmed by the AI)`:'')+(f.candidates?` · ${n(f.candidates)} candidates unverified, not counted`:'')+
 (f.rejected?` · ${n(f.rejected)} rejected by the AI`:'')+(f.dropped?` · ${n(f.dropped)} AI findings not reported (Dropped AI Findings tab)`:'')+
(diag?` · ${n(diag)} diagnostics, not findings (Diagnostics tab and diagnostics.csv)`:'')}
$('#sub').textContent=sub+` · generated ${M.generated}`;
let tab='all',page=150,shown=page;
const checks=Object.keys(L);
function cnt(c,s){return M.counts[c+'|'+s]||0}
function renderCards(){$('#cards').innerHTML=checks.map(c=>{const n=['high','medium','low','info'].reduce((a,s)=>a+cnt(c,s),0),w=(M.waiting||{})[c]||0;
 return `<div class="card ${tab===c?'on':''}" data-c="${c}"><h3>${L[c]}</h3><div class="n">${n}</div><div class="pills">`+
 ['high','medium','low','info'].filter(s=>cnt(c,s)).map(s=>`<span class="pill sev-${s}">${cnt(c,s)} ${s[0].toUpperCase()+s.slice(1)}</span>`).join('')+
 (w?`<span class="pill muted" title="not counted: see the Candidates tab">${w} candidate${w>1?'s':''}</span>`:'')+`</div></div>`}).join('');
 document.querySelectorAll('.card').forEach(el=>el.onclick=()=>{tab=tab===el.dataset.c?'all':el.dataset.c;shown=page;render()})}
function renderTabs(){const t=[['all','All Findings']].concat(D.candidates.length?[['cand','Candidates – Unverified ('+D.candidates.length+')']]:[]).concat(D.rejected.length?[['rej','Rejected by AI ('+D.rejected.length+')']]:[]).concat(D.dropped.length?[['drop','Dropped AI Findings ('+D.dropped.length+')']]:[]).concat(D.diagnostics.length?[['diag','Diagnostics ('+D.diagnostics.length+')']]:[]).concat(checks.map(c=>[c,L[c]])).concat([['glossary-table','Glossary Usage']]).concat(D.lengths&&D.lengths.length?[['lengths-table','Chapter Lengths']]:[]).concat(D.reference&&D.reference.length?[['reference-table','Better Translation Words']]:[]);
 $('#tabs').innerHTML=t.map(([k,v])=>`<button class="tab ${tab===k?'on':''}" data-t="${k}">${v}</button>`).join('');
 document.querySelectorAll('.tab').forEach(el=>el.onclick=()=>{tab=el.dataset.t;shown=page;render()})}
const chs=[...new Set(ALL.concat(D.diagnostics).map(i=>i.chapter).filter(Boolean))].sort();
$('#chap').innerHTML+=chs.map(c=>`<option>${esc(c)}</option>`).join('');
function filtered(){const q=$('#q').value.toLowerCase(),ch=$('#chap').value;
 const sev=[...document.querySelectorAll('.sev:checked')].map(x=>x.value);
 const src=tab==='cand'?D.candidates:tab==='rej'?D.rejected:tab==='drop'?D.dropped:D.issues;
 return src.filter(i=>(tab==='all'||tab==='cand'||tab==='rej'||tab==='drop'||i.check===tab)&&sev.includes(i.severity)&&
  (!ch||i.chapter===ch||(i.examples||[]).some(e=>e.chapter===ch))&&
  (!q||[i.message,i.source,i.target,i.suggestion,i.code,i.chapter,...(i.also||[]).map(a=>a.code+' '+a.message)].join(' ').toLowerCase().includes(q)))}
function ex(e,i){return `<div class="txt"><small>${esc(e.chapter)} ${esc(e.loc)}</small>${e.source?esc(e.source)+'<br>':''}${hl(e.target,e.highlight||i.highlight)}</div>`}
const KEEP_KEY='qa-keep-'+M.novel;let K={};try{K=JSON.parse(localStorage.getItem(KEEP_KEY)||'{}')}catch(_){}
const saved={};
function keepWord(i){return (i.check==='romanization'&&!/honorific/.test(i.code)&&(i.highlight||[]).find(Boolean))||''}
function keepBox(i){const w=keepWord(i);if(!w)return '';const st=saved[w.toLowerCase()]||(K[w.toLowerCase()]&&'listed');
 return `<div class="keep${st?' done':''}" data-n="${i._n}"><button data-a="skip" title="Never report “${esc(w)}” again: added to your romanization list with policy skip">Keep “${esc(w)}” Romanized</button>
<input placeholder="English to use instead" aria-label="English to use instead of ${esc(w)}"><button data-a="translate" title="Added to your romanization list: reported with this English from now on">Always Translate As This</button>
<span class="kmsg">${st==='listed'?'✓ In your keep list (download it below)':st?'✓ '+esc(st):''}</span></div>`}
function keepRow(i,policy,english){return {word:keepWord(i),policy,english,source:i.chapter==='(glossary)'?i.source:'',
 language:M.lang_code||'',note:'from the QA report '+M.generated}}
function renderKeepBar(){const n=Object.keys(K).length;$('#keepbar').style.display=n?'flex':'none';
 $('#keepn').textContent=`${n} word${n===1?'':'s'} in your keep list`}
function saveK(){try{localStorage.setItem(KEEP_KEY,JSON.stringify(K))}catch(_){};renderKeepBar()}
const csvCell=v=>/[",\n]/.test(v)?'"'+String(v).replace(/"/g,'""')+'"':String(v);
$('#keepdl').onclick=()=>{const rows=[['romanization','variants','language','source','english','policy','note']].concat(
 Object.values(K).map(r=>[r.word,'',r.language,r.source,r.english,r.policy,r.note]));
 const blob=new Blob(['\ufeff'+rows.map(r=>r.map(csvCell).join(',')).join('\r\n')+'\r\n'],{type:'text/csv'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='novelqa_keep_list.csv';a.click()};
$('#keepclear').onclick=()=>{K={};saveK();render()};
document.getElementById('list').addEventListener('click',async e=>{const b=e.target.closest('.keep button');if(!b)return;
 const box=b.closest('.keep'),i=ALL[+box.dataset.n],msg=box.querySelector('.kmsg'),policy=b.dataset.a;
 const english=policy==='translate'?box.querySelector('input').value.trim():'';
 if(policy==='translate'&&!english){msg.textContent='Type the English to use first.';box.querySelector('input').focus();return}
 const row=keepRow(i,policy,english);
 if(window.NOVELQA_API){try{const r=await fetch(window.NOVELQA_API,{method:'POST',headers:{'Content-Type':'text/plain'},
   body:JSON.stringify(row)});const j=await r.json();msg.textContent=(j.ok?'✓ ':'')+j.message;
   if(j.ok){saved[row.word.toLowerCase()]=j.message;box.classList.add('done')}return}catch(_){}}
 K[row.word.toLowerCase()]=row;saveK();box.classList.add('done');
 msg.textContent='✓ Added to your keep list - download it at the bottom of the page'});
function changesList(i){return `<ol class="changes">`+i.details.map(c=>`<li><b class="sev-${c.severity}">${esc(c.type)}</b> `+
 `<code>${esc(c.original)}</code> → <code>${esc(c.replacement)}</code> — ${esc(c.reason)}</li>`).join('')+`</ol>`}
function card(i){const open=i.bucket==='candidate'&&i.verdict==='unverified',rej=i.verdict==='rejected',drop=i.verdict==='dropped',who=(i.anchor&&i.anchor.filter&&i.anchor.filter.model)||'';
 const sev=drop?`<b class="tag">AI rated ${i.severity.toUpperCase()}</b><b class="tag">NOT REPORTED</b>`:open||rej?`<b class="tag">would be ${i.severity.toUpperCase()}</b><b class="tag">${rej?'REJECTED BY AI'+(who?' ('+esc(who)+')':''):'UNVERIFIED'}</b>`:
  `<b class="sev-${i.severity}">${i.severity.toUpperCase()}</b>`+(i.verdict==='kept'||i.verdict==='confirmed-by-review'?'<b class="tag ok">AI-confirmed</b>':'');
 let h=`<div class="issue ${open||rej||drop?'cand':i.severity}"><div class="top">${sev}
<span>${esc(L[i.check]||i.check)} · ${esc(i.code)}</span><span>${esc(i.chapter)} ${esc(i.loc)}</span></div>
<div class="msg">${esc(i.message)}</div>`;
 if(drop)h+=`<div class="fix">Not reported because: ${esc(i.why)}</div>`;
 if(i.also&&i.also.length)h+=`<div class="also"><small>also found by</small> `+i.also.map(a=>`<span class="pill sev-${a.severity}" title="${esc(a.message)}">${esc(L[a.check]||a.check)} · ${esc(a.code)}</span>`).join(' ')+
   `<details><summary>what they say</summary>`+i.also.map(a=>`<div class="txt"><b class="sev-${a.severity}">${esc(a.code)}</b> ${esc(a.message)}${a.suggestion?' — 💡 '+esc(a.suggestion):''}</div>`).join('')+`</details></div>`;
 if(i.source)h+=`<div class="txt"><small>source</small>${esc(i.source)}</div>`;
 if(i.target)h+=`<div class="txt"><small>translation</small>${hl(i.target,i.highlight)}</div>`;
 if(i.diff&&i.diff.length){h+=`<div class="txt diff"><small>suggested line (changes marked)</small>`+i.diff.map(([op,t])=>
   op==='='?esc(t):op==='-'?`<del>${esc(t)}</del>`:`<ins>${esc(t)}</ins>`).join('')+`</div>`;
   if(i.details&&i.details.length)h+=changesList(i)}
 else{if(i.suggestion)h+=`<div class="fix">💡 ${esc(i.suggestion)}</div>`;
  if(drop&&i.details&&i.details.length)h+=changesList(i)}
 if(i.examples&&i.examples.length)h+=`<details><summary>${i.examples.length} more example${i.examples.length>1?'s':''}${i.count>i.examples.length+1?' (of '+i.count+')':''}</summary>${i.examples.map(e=>ex(e,i)).join('')}</details>`;
 h+=keepBox(i)+'</div>';
 return rej||drop?`<details class="rej"><summary>${esc(i.code)} · ${esc(i.chapter)} ${esc(i.loc)} — ${esc(i.message)}</summary>${h}</details>`:h}
let dsort='code',ddir=1;
function diagTable(){const q=$('#q').value.toLowerCase(),ch=$('#chap').value,help=M.diagnostic_help||{};
 let rows=D.diagnostics.filter(r=>(!ch||r.chapter===ch)&&(!q||[r.code,r.chapter,r.location,r.message,r.source,r.target].join(' ').toLowerCase().includes(q)));
 rows.sort((a,b)=>{const x=a[dsort]??'',y=b[dsort]??'';return (x>y?1:x<y?-1:0)*ddir});
 const codes={};rows.forEach(r=>codes[r.code]=(codes[r.code]||0)+1);
 const cols=[['code','Code'],['chapter','Chapter'],['location','Location'],['occurrences','×'],['message','Note'],['source','Source'],['target','Translation']];
 $('#shown').textContent=rows.length+' diagnostic'+(rows.length===1?'':'s');
 return `<div class="banner">Notes about the line pairing, the lengths and the glossary. They are not findings and are not counted: each is a place where a check saw something and the rules judged it covered, minor or unprovable. They are listed so nothing is hidden.</div>`+
 `<ul class="changes">`+Object.entries(codes).sort((a,b)=>b[1]-a[1]).map(([c,n])=>`<li><code>${esc(c)}</code> (${n}) ${esc(help[c]||'')}</li>`).join('')+`</ul>`+
 `<div class="tablewrap"><table><thead><tr>${cols.map(([k,v])=>`<th data-d="${k}">${v}${dsort===k?(ddir>0?' ▲':' ▼'):''}</th>`).join('')}</tr></thead><tbody>`+
 rows.map(r=>`<tr><td>${esc(r.code)}</td><td>${esc(r.chapter)}</td><td>${esc(r.location)}</td><td>${r.occurrences>1?r.occurrences:''}</td><td>${esc(r.message)}</td><td>${esc(r.source||'')}</td><td>${esc(r.target||'')}</td></tr>`).join('')+'</tbody></table></div>'}
let gsort='raw',gdir=1;
function glossaryTable(){const q=$('#q').value.toLowerCase();let rows=D.glossary.filter(r=>!q||(r.raw+' '+r.target).toLowerCase().includes(q));
 rows.sort((a,b)=>{const x=a[gsort]??-1,y=b[gsort]??-1;return (x>y?1:x<y?-1:0)*gdir});
 const cols=[['raw','Source'],['target','Translation'],['section','Type'],['gender','Gender'],['seen','Lines with Term'],['pct','Rendered as Listed %']];
 return `<p class="sub">How often each glossary term appears in the source, and how often its listed translation was found in the matching English lines. Low percentages point to drift (or to pronouns replacing names).</p>
<div class="tablewrap"><table><thead><tr>${cols.map(([k,v])=>`<th data-k="${k}">${v}${gsort===k?(gdir>0?' ▲':' ▼'):''}</th>`).join('')}</tr></thead><tbody>`+
 rows.map(r=>`<tr><td>${esc(r.raw)}</td><td>${esc(r.target)}</td><td>${esc(r.section)}</td><td>${esc(r.gender)}</td><td>${r.seen||0}</td><td class="${r.pct!=null&&r.pct<50?'sev-high':''}">${r.pct==null?'–':r.pct+'%'}</td></tr>`).join('')+'</tbody></table></div>'}
let lsort='chapter',ldir=1;
function lengthsTable(){const q=$('#q').value.toLowerCase();let rows=D.lengths.filter(r=>!q||r.chapter.toLowerCase().includes(q));
 rows.sort((a,b)=>{const x=a[lsort],y=b[lsort];return (x>y?1:x<y?-1:0)*ldir});
 const exp=M.length_expected;const notes=rows.length&&rows[0].condensed!==undefined?[['condensed','Condensed Lines'],['merged','Merged Paragraphs'],['unmatched_source','Raw Lines Without English'],['unmatched_target','English Lines Without Raw'],['uncertain_pairs','Unsure Pairs'],['low_coverage','Much Shorter Than Usual']]:[];const cols=[['chapter','Chapter'],['source_chars','Raw Characters'],['target_chars','Translated Characters'],['target_words','Translated Words'],['ratio','Ratio %'],['status','Status']].concat(notes);
 const n={low:rows.filter(r=>r.status==='low').length,high:rows.filter(r=>r.status==='high').length};
 return `<p class="sub">Translated characters ÷ raw characters (spaces included) for each chapter${exp?`, expected ${exp}% ±${M.length_tolerance}% for ${esc(M.length_language)}`:''}. ${n.low} chapter(s) shorter and ${n.high} longer than expected.${notes.length?' The other columns are notes about the line pairing, not findings: lines the translator condensed or merged, lines left without a partner, pairs the program is unsure of, and stretches much shorter than the rest of the chapter.':''}</p>
<div class="tablewrap"><table><thead><tr>${cols.map(([k,v])=>`<th data-l="${k}">${v}${lsort===k?(ldir>0?' ▲':' ▼'):''}</th>`).join('')}</tr></thead><tbody>`+
 rows.map(r=>`<tr><td>${esc(r.chapter)}</td><td>${r.source_chars.toLocaleString()}</td><td>${r.target_chars.toLocaleString()}</td><td>${r.target_words.toLocaleString()}</td><td class="${r.status==='low'?'sev-high':r.status==='high'?'sev-medium':''}">${r.ratio}%</td><td class="${r.status==='low'?'sev-high':r.status==='high'?'sev-medium':''}">${r.status==='low'?'shorter':r.status==='high'?'longer':'ok'}</td>${notes.map(([k])=>`<td>${r[k]===undefined||r[k]===0||r[k]===''?'':esc(String(r[k]))}</td>`).join('')}</tr>`).join('')+'</tbody></table></div>'}
let rsort='chapter',rdir=1;
function referenceTable(){const q=$('#q').value.toLowerCase();let rows=D.reference.filter(r=>!q||r.chapter.toLowerCase().includes(q));
 rows.sort((a,b)=>{const x=a[rsort],y=b[rsort];return (x>y?1:x<y?-1:0)*rdir});
 const cols=[['chapter','Chapter'],['words','Your Words'],['reference_words','Better Translation Words'],['ratio','Ratio %'],['difference','Difference'],['gaps','Places with Missing Text']];
 const tw=rows.reduce((a,r)=>a+r.words,0),rw=rows.reduce((a,r)=>a+r.reference_words,0);
 return `<p class="sub">English words in your translation and in the better translation, chapter by chapter. Overall ${tw.toLocaleString()} against ${rw.toLocaleString()} (${rw?Math.round(100*tw/rw):0}%). The places are listed as “Better translation” findings.</p>
<div class="tablewrap"><table><thead><tr>${cols.map(([k,v])=>`<th data-r="${k}">${v}${rsort===k?(rdir>0?' ▲':' ▼'):''}</th>`).join('')}</tr></thead><tbody>`+
 rows.map(r=>`<tr><td>${esc(r.chapter)}</td><td>${r.words.toLocaleString()}</td><td>${r.reference_words.toLocaleString()}</td><td class="${r.ratio<85?'sev-high':r.ratio<95?'sev-medium':''}">${r.ratio}%</td><td>${r.difference.toLocaleString()}</td><td>${r.gaps||''}</td></tr>`).join('')+'</tbody></table></div>'}
function render(){renderCards();renderTabs();
 if(tab==='reference-table'){$('#list').innerHTML=referenceTable();$('#shown').textContent='';
  document.querySelectorAll('th[data-r]').forEach(th=>th.onclick=()=>{rdir=rsort===th.dataset.r?-rdir:1;rsort=th.dataset.r;render()});return}
 if(tab==='lengths-table'){$('#list').innerHTML=lengthsTable();$('#shown').textContent='';
  document.querySelectorAll('th[data-l]').forEach(th=>th.onclick=()=>{ldir=lsort===th.dataset.l?-ldir:1;lsort=th.dataset.l;render()});return}
 if(tab==='diag'){$('#list').innerHTML=diagTable();
  document.querySelectorAll('th[data-d]').forEach(th=>th.onclick=()=>{ddir=dsort===th.dataset.d?-ddir:1;dsort=th.dataset.d;render()});return}
 const bar=$('#bar');
 if(tab==='glossary-table'){$('#list').innerHTML=glossaryTable();$('#shown').textContent='';
  document.querySelectorAll('th').forEach(th=>th.onclick=()=>{gdir=gsort===th.dataset.k?-gdir:1;gsort=th.dataset.k;render()});return}
 const f=filtered();$('#shown').textContent=`${f.length} ${tab==='cand'?'candidate':tab==='rej'?'rejected candidate':tab==='drop'?'dropped AI finding':'finding'}${f.length===1?'':'s'}`;
 if(!f.length){$('#list').innerHTML='<div class="empty">Nothing here with the current filters.</div>';return}
 let top='',last=null;
 if(tab==='cand')top=`<div class="banner">Places the rules could not confirm. Most are false alarms: the English says it differently, or on a neighbouring line. They are not counted as findings. Tick “Let AI confirm uncertain findings” and run again to filter them, or skim them yourself.</div>`;
 if(tab==='rej')top=`<div class="banner">The AI looked at these candidates and rejected them. Listed for checking only; they are not findings.</div>`;
 if(tab==='drop')top=`<div class="banner">Findings the AI review raised that were not reported, each with the reason: the second check found no material difference, or the program's rules dropped it as style, wording, a change of form only, or a glossary spelling the program fixes itself. Listed so nothing the AI saw is hidden; they are not findings.</div>`;
 if(tab==='cand'||tab==='rej'||tab==='drop')f.sort((a,b)=>(a.kind>b.kind)-(a.kind<b.kind));
 $('#list').innerHTML=top+f.slice(0,shown).map(i=>{const head=(tab==='cand'||tab==='rej'||tab==='drop')&&i.kind!==last?`<h3 class="grp">${esc(i.kind)} (${f.filter(x=>x.kind===i.kind).length})</h3>`:'';last=i.kind;return head+card(i)}).join('')+(f.length>shown?`<button class="more" id="more">Show more (${f.length-shown} left)</button>`:'');
 const m=$('#more');if(m)m.onclick=()=>{shown+=page;render()}}
['#q','#chap'].forEach(s=>$(s).addEventListener('input',()=>{shown=page;render()}));
document.querySelectorAll('.sev').forEach(x=>x.onchange=()=>{shown=page;render()});
render();renderKeepBar();
</script></body></html>
"""
