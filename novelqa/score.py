"""Translation quality score.

The AI rates passages picked at random from the whole story - 5% of the text by default, one passage from each
equal slice of the book, so beginning, middle and end are all covered. With the raw text the AI compares
against the source (accuracy, completeness ...); with only the translation (for example an external novel you
are not checking or refining) it judges the English alone. The same novel gets the same passages every time
(the choice is seeded by its name), so scores are comparable between runs and cached answers are reused.

Output: score.html, score.json and score.txt in the report folder.
"""
from __future__ import annotations

import hashlib
import html
import json
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import prompts
from .checks.ai_refine import AIConfig, LANG_NAMES, _Client, _parse_obj, require_key
from .tokens import count_tokens

CRITERIA_WITH_SOURCE = [
    ("accuracy", "Accuracy (meaning matches the source)", 3),
    ("completeness", "Completeness (nothing skipped or compressed)", 2),
    ("fluency", "Fluency and natural English", 2),
    ("grammar", "Grammar, spelling and punctuation", 1),
    ("consistency", "Names and terms (consistent, translated)", 1),
    ("style", "Style and voice", 1),
]
CRITERIA_ENGLISH_ONLY = [
    ("fluency", "Fluency and natural English", 3),
    ("grammar", "Grammar, spelling and punctuation", 2),
    ("clarity", "Clarity and coherence", 2),
    ("consistency", "Names and terms (consistent, translated)", 1),
    ("style", "Style and voice", 1),
    ("clean", "Clean text (no notes, artifacts or romanizations)", 1),
]
GRADES = [(90, "Excellent"), (80, "Very good"), (70, "Good"), (60, "Fair"), (50, "Poor"), (0, "Very poor")]


def grade(score: float) -> str:
    return next(label for limit, label in GRADES if score >= limit)


def score_format(criteria) -> str:
    keys = ", ".join(f'"{k}": <0-10>' for k, _, _ in criteria)
    names = "\n".join(f"- {k}: {label}" for k, label, _ in criteria)
    return f"""Criteria:
{names}

Reply with JSON only:
{{"scores": {{{keys}}},
 "summary": "<one or two sentences on this passage's translation quality>",
 "problems": [{{"type": "<criterion>", "quote": "<exact words from the English>", "note": "<what is wrong>"}}]}}
List at most 5 problems, the most important first; [] if there are none."""


# ---------------------------------------------------------------------------------------------
# Choosing passages

def seed_for(name: str) -> int:
    return int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:8], 16)


def sample_passages(chapters, percent: float = 5.0, seed: int = 0, passage_chars: int = 1500) -> list[dict]:
    """[{chapter, targets: [paragraph indexes]}] covering about `percent` % of the translated characters."""
    flat = [(ci, j, len(seg.text)) for ci, ch in enumerate(chapters) for j, seg in enumerate(ch.target)
            if seg.kind != "hr" and seg.text.strip()]
    total = sum(n for _, _, n in flat)
    if not flat or total == 0:
        return []
    want = total * max(0.1, min(100.0, percent)) / 100
    count = max(1, round(want / passage_chars))
    size = want / count                                         # characters per passage
    rng = random.Random(seed)
    out, start = [], 0
    for s in range(count):
        end = round(len(flat) * (s + 1) / count)
        stratum = flat[start:end] or flat[-1:]
        start = end
        ci, j0, _ = stratum[rng.randrange(len(stratum))]
        ch = chapters[ci]
        js, chars, j = [], 0, j0
        while j < len(ch.target) and chars < size:
            seg = ch.target[j]
            if seg.kind != "hr" and seg.text.strip():
                js.append(j)
                chars += len(seg.text)
            j += 1
        if chars < size * 0.6:                                   # near the end of a chapter: extend backwards
            j = j0 - 1
            while j >= 0 and chars < size:
                seg = ch.target[j]
                if seg.kind != "hr" and seg.text.strip():
                    js.insert(0, j)
                    chars += len(seg.text)
                j -= 1
        out.append({"chapter": ci, "targets": js, "chars": chars})
    return out


def _source_for(ch, targets: list[int]) -> list[str]:
    want = set(targets)
    idx = sorted({i for si, ti in ch.pairs if want & set(ti) for i in si})
    return [ch.source[i].text for i in idx]


# ---------------------------------------------------------------------------------------------

def run(project, cfg: AIConfig, percent: float = 5.0, seed: int | None = None, log=None) -> dict:
    """Score the translation. Returns the result (also written by write())."""
    log = log or (lambda m: print(m, file=sys.stderr))
    cfg.resolve()
    chapters = [ch for ch in project.chapters if ch.target]
    with_source = any(ch.source and ch.pairs for ch in chapters)
    criteria = CRITERIA_WITH_SOURCE if with_source else CRITERIA_ENGLISH_ONLY
    seed = seed_for(project.name) if seed is None else seed
    passages = sample_passages(chapters, percent, seed)
    lang = LANG_NAMES.get(project.lang, "source-language")
    system = prompts.render("score", project.lang, cfg.style_guide, cfg.prompts_dir) + "\n\n" + score_format(criteria)
    total_chars = sum(len(s.text) for ch in chapters for s in ch.target)
    sampled = sum(p["chars"] for p in passages)

    def build(n: int, p: dict) -> str:
        ch = chapters[p["chapter"]]
        parts = [f"Passage {n} of {len(passages)} ({ch.name})"]
        src = _source_for(ch, p["targets"]) if with_source and ch.pairs else []
        if src:
            parts.append(f"Source ({lang}):\n" + "\n".join(src))
        elif with_source:
            parts.append("Source: (not available for this passage - judge the English only)")
        parts.append("English translation:\n" + "\n".join(ch.target[j].text for j in p["targets"]))
        return "\n\n".join(parts)

    requests = [build(n, p) for n, p in enumerate(passages, 1)]
    est = sum(count_tokens(system) + count_tokens(r) + 20 for r in requests)
    log(f"Quality score: {len(passages)} random passages, {sampled:,} of {total_chars:,} characters "
        f"({sampled / max(1, total_chars):.1%}), {'compared with the source' if with_source else 'English only'}; "
        f"~{est:,} input tokens, model {cfg.model}.")
    result = {"novel": project.name, "model": cfg.model, "with_source": with_source, "percent": percent,
              "seed": seed, "passages_total": len(passages), "sampled_chars": sampled, "total_chars": total_chars,
              "criteria": [{"key": k, "label": label, "weight": w} for k, label, w in criteria],
              "date": datetime.now().strftime("%Y-%m-%d %H:%M")}
    if cfg.dry_run or not passages:
        result["dry_run"] = cfg.dry_run
        return result
    require_key(cfg)
    client = _Client(cfg)
    keys = [k for k, _, _ in criteria]

    from . import progress

    def ask(n: int):
        progress.set_label(f"passage {n + 1}/{len(passages)} ({chapters[passages[n]['chapter']].name})")
        for _attempt in range(2):
            content, _finish = client.chat(system, requests[n], "score")
            data = _parse_obj(content)
            scores = data.get("scores") if isinstance(data, dict) else None
            if isinstance(scores, dict):
                clean = {}
                for k in keys:
                    try:
                        clean[k] = max(0.0, min(10.0, float(scores.get(k))))
                    except (TypeError, ValueError):
                        continue
                if clean:
                    probs = [x for x in data.get("problems", []) if isinstance(x, dict)][:5]
                    return {"scores": clean, "summary": str(data.get("summary", "")).strip(), "problems": probs}
        return None

    answers: list = [None] * len(passages)
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
        futures = {pool.submit(ask, n): n for n in range(len(passages))}
        progress.report("Quality score", 0, len(passages))
        for done, (fut, n) in enumerate(futures.items(), 1):
            try:
                answers[n] = fut.result()
            except RuntimeError as e:
                errors.append(str(e))
            progress.report("Quality score", done, len(passages))
    rows = []
    for p, a in zip(passages, answers):
        ch = chapters[p["chapter"]]
        if not a:
            continue
        weights = {k: w for k, _, w in criteria if k in a["scores"]}
        overall = 10 * sum(a["scores"][k] * w for k, w in weights.items()) / sum(weights.values())
        rows.append({"chapter": ch.name, "paragraphs": f"¶{p['targets'][0] + 1}–{p['targets'][-1] + 1}",
                     "chars": p["chars"], "score": round(overall, 1), "scores": a["scores"],
                     "summary": a["summary"], "problems": a["problems"],
                     "excerpt": " ".join(ch.target[j].text for j in p["targets"])[:300]})
    if errors:
        result["errors"] = len(errors)
        log(f"Quality score: {len(errors)} request(s) failed, first error: {errors[0]}")
    result["passages_scored"] = len(rows)
    if not rows:
        return result
    wsum = sum(r["chars"] for r in rows)
    per = {}
    for k, label, w in criteria:
        vals = [(r["scores"][k], r["chars"]) for r in rows if k in r["scores"]]
        if vals:
            per[k] = round(sum(v * c for v, c in vals) / sum(c for _, c in vals), 2)
    overall = 10 * sum(per[k] * w for k, _, w in criteria if k in per) / sum(w for k, _, w in criteria if k in per)
    spread = statistics.pstdev([r["score"] for r in rows]) if len(rows) > 1 else 0.0
    result.update(score=round(overall, 1), grade=grade(overall), per_criterion=per, spread=round(spread, 1),
                  lowest=min(rows, key=lambda r: r["score"]), highest=max(rows, key=lambda r: r["score"]),
                  passages=rows, weighted_chars=wsum)
    log(f"Quality score: {result['score']:.0f}/100 ({result['grade']}) from {len(rows)} passages "
        f"(passages vary ±{spread:.0f}).")
    return result


# ---------------------------------------------------------------------------------------------
# Output

def write(result: dict, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": out_dir / "score.json", "txt": out_dir / "score.txt", "html": out_dir / "score.html"}
    paths["json"].write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    labels = {c["key"]: c["label"] for c in result["criteria"]}
    lines = [f"Translation quality score - {result['novel']}", f"{result['date']}, model {result['model']}",
             f"{result.get('passages_scored', 0)} random passages ({result['sampled_chars']:,} of "
             f"{result['total_chars']:,} characters), "
             + ("compared with the source" if result["with_source"] else "English only (no source)"), ""]
    if "score" in result:
        lines += [f"SCORE: {result['score']:.0f}/100 - {result['grade']}  (passages vary ±{result['spread']:.0f})", ""]
        lines += [f"  {labels[k]:<48} {v:4.1f}/10" for k, v in result["per_criterion"].items()]
        lines += ["", "Lowest passage: " + f"{result['lowest']['chapter']} {result['lowest']['paragraphs']} "
                  f"({result['lowest']['score']:.0f}) - {result['lowest']['summary']}", ""]
        for r in result["passages"]:
            lines.append(f"{r['chapter']} {r['paragraphs']}: {r['score']:.0f}/100 - {r['summary']}")
            for pr in r["problems"]:
                lines.append(f"    [{pr.get('type', '')}] “{pr.get('quote', '')}” - {pr.get('note', '')}")
    else:
        lines.append("No score (dry run or no answers).")
    paths["txt"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths["html"].write_text(score_html(result), encoding="utf-8")
    return paths


def score_html(r: dict) -> str:
    e = lambda s: html.escape(str(s))
    labels = {c["key"]: c["label"] for c in r["criteria"]}
    if "score" in r:
        bars = "".join(f'<div class="crit"><span>{e(labels[k])}</span><div class="bar"><i style="width:{v * 10:.0f}%">'
                       f'</i></div><b>{v:.1f}</b></div>' for k, v in r["per_criterion"].items())
        rows = "".join(
            f'<details class="p"><summary><b>{p["score"]:.0f}</b> {e(p["chapter"])} {e(p["paragraphs"])} - '
            f'{e(p["summary"])}</summary><p class="ex">{e(p["excerpt"])}…</p>' +
            "".join(f'<p class="pr"><span>{e(x.get("type", ""))}</span> “{e(x.get("quote", ""))}” - '
                    f'{e(x.get("note", ""))}</p>' for x in p["problems"]) + "</details>"
            for p in sorted(r["passages"], key=lambda p: p["score"]))
        head = (f'<div class="big">{r["score"]:.0f}<small>/100</small></div><div class="grade">{e(r["grade"])}</div>'
                f'<p class="sub">passages vary ±{r["spread"]:.0f}</p>')
    else:
        bars, rows, head = "", "", '<div class="grade">No score yet (dry run)</div>'
    how = "compared with the source" if r["with_source"] else "English only - no source"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Quality score - {e(r['novel'])}</title>
<style>:root{{--bg:#2b2b2b;--card:#333;--ink:#d6d6d6;--muted:#9a9a9a;--line:#454545;--accent:#8fa6d4}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,"Segoe UI",sans-serif}}
main{{max-width:900px;margin:0 auto;padding:24px 16px}}h1{{font-size:20px;margin:0}}.sub{{color:var(--muted);font-size:13px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:14px 0}}
.big{{font-size:56px;font-weight:700;line-height:1}}.big small{{font-size:18px;color:var(--muted)}}
.grade{{font-size:18px;color:var(--accent);margin-top:4px}}.crit{{display:flex;gap:10px;align-items:center;margin:6px 0}}
.crit span{{flex:0 0 300px;font-size:14px}}.bar{{flex:1;height:8px;background:#3a3a3a;border-radius:4px}}
.bar i{{display:block;height:100%;background:var(--accent);border-radius:4px}}.p{{border-top:1px solid var(--line);padding:8px 0}}
summary{{cursor:pointer}}.ex{{color:var(--muted);font-size:13px}}.pr{{font-size:13px;margin:4px 0}}
.pr span{{background:#3a3a3a;border-radius:4px;padding:0 5px;font-size:11px}}
@media (max-width:600px){{.crit span{{flex-basis:150px}}}}</style></head><body><main>
<h1>Translation quality - {e(r['novel'])}</h1>
<p class="sub">{e(r['date'])} · model {e(r['model'])} · {r.get('passages_scored', 0)} random passages
({r['sampled_chars']:,} of {r['total_chars']:,} characters) · {how}</p>
<div class="card">{head}</div><div class="card">{bars}</div>
<div class="card"><b>Passages</b> (lowest first)<br>{rows}</div></main></body></html>"""
