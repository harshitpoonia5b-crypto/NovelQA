"""Command line: python -m novelqa <SDLXLIFF zip/folder/file> --glossary glossary.csv [options]"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

from . import buckets, loaders
from .align import ALIGN_MODES, ALIGN_VERSION, UNCERTAIN, align_chapters
from .cache import Cache, text_key
from .checks import RULE_CHECKS, ai_refine, ai_verify, glossary_fix
from .keys import KeyStore
from .knowledge import Knowledge, finding_key
from .paths import report_dir_for
from .checks.common import build_index, note_carded, pair_label
from .glossary import load_glossary
from .model import Project
from .report import CHECK_LABELS, write_all
from .text import detect_lang


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="novelqa",
        description="Find romanizations, glossary/terminology drift, unnecessary compression and polish "
                    "issues in translated web novels.")
    p.add_argument("input", nargs="?", help="SDLXLIFF/XLIFF file, a folder of them, or a .zip")
    p.add_argument("--version", action="store_true", help="show the version and which optional parts are available")
    p.add_argument("--source", help="source text instead of XLIFF (EPUB, .txt/.html file or folder)")
    p.add_argument("--target", help="translation that goes with --source (EPUB, .txt/.html file or folder)")
    p.add_argument("-g", "--glossary", help="glossary file (Glossarion txt/CSV, CSV/TSV, JSON)")
    gl = p.add_argument_group("Glossarion (optional; nothing in its folder is changed unless you ask)")
    gl.add_argument("--glossarion", metavar="FOLDER",
                    help="read a Glossarion output folder (translation_progress.json, chapters_full.json and the "
                         "translated files) instead of --source/--target or an SDLXLIFF; read only")
    gl.add_argument("--glossarion-mark", nargs="?", const="", metavar="FOLDER",
                    help="mark chapters with serious problems qa_failed in the folder's translation_progress.json "
                         "so Glossarion retranslates them (backs the file up first; only completed chapters are "
                         "changed). FOLDER defaults to --glossarion. Close Glossarion first")
    gl.add_argument("--glossarion-mark-level", choices=["high", "medium"], default="high",
                    help="which findings mark a chapter: high only (default) or high and medium")
    gl.add_argument("--glossarion-unmark", metavar="FOLDER",
                    help="undo: put the chapters NovelQA marked back the way they were, then exit")
    gl.add_argument("--library", nargs="?", const="", metavar="FOLDER",
                    help="list the novel folders of your Glossarion folder (default: Documents\\Glossarion) with "
                         "the English title of the translated EPUB inside each, then exit; the window's Library "
                         "button shows the same list")
    gf = p.add_argument_group("glossary fixer (before the novel is translated; no raw or translated book needed)")
    gf.add_argument("--fix-glossary-file", metavar="GLOSSARY",
                    help="translate the romanized entries of this glossary (terms first, and the titles of characters "
                         "such as Geomma = Sword Demon; people's names stay) and write <glossary>_fixed, "
                         "glossary_proposals.json and glossary_changes.csv to -o; then exit. Uses the --ai-* settings")
    gf.add_argument("--glossary-detect", nargs="?", const="candidates", choices=["candidates", "all"],
                    help="with --fix-glossary-file: only DETECT problems with the AI (no fixes) and write glossary_detect.csv "
                         "and glossary_detect.md to -o. candidates (default): the entries the scanner flags; all: every entry")
    gf.add_argument("--glossary-passes", type=int, default=1, metavar="N",
                    help="with --glossary-detect: read the glossary N times, each time in a different order (a cheap model "
                         "run twice or three times finds more than once; the report counts the passes that flagged an entry)")
    gf.add_argument("--glossary-meaning", action="store_true",
                    help="with --glossary-detect: ALSO ask the AI about mistranslations, wrong entry types and inconsistent "
                         "wording (needs the Hanja to be reliable, costs more); the default detects romanizations only")
    gf.add_argument("--glossary-raw", metavar="RAW",
                    help="with --fix-glossary-file: the raw novel (EPUB, TXT or a folder). The AI is shown up to two short "
                         "pieces of it around each entry and how often the entry appears, so it can tell a name from a "
                         "title or an ordinary word even without the Hanja. Costs a little more input; the raw is only read")
    gf.add_argument("--glossary-learn", action="store_true",
                    help="with --glossary-detect: add the romanizations it found to your known list (romanizations.csv), "
                         "so the next glossary and the Romanization check catch them too")
    gf.add_argument("--glossary-scope", choices=["romanized", "thorough"], default="thorough",
                    help="romanized: only entries that clearly romanize the source; thorough (default): every entry "
                         "with a word that is not English")
    gf.add_argument("--glossary-places", choices=["keep", "translate"], default="translate",
                    help="translate (default): place names are translated by meaning; keep: the name of a specific place stays and "
                         "only its generic word (County, Mountain) is translated")
    gf.add_argument("--glossary-people", choices=["titles", "none"], default="titles",
                    help="titles: character entries that look like titles or epithets are translated too; none: "
                         "character entries are left out")
    p.add_argument("--lang", default="auto", choices=["auto", "ko", "zh", "ja"], help="source language")
    p.add_argument("--name", help="novel name shown in the report")
    p.add_argument("-o", "--out", help="output folder (default: reports/<novel name> next to the program)")
    p.add_argument("--ignore", help="file with words/terms never to flag, one per line")
    p.add_argument("--checks", default=",".join(RULE_CHECKS),
                   help=f"comma-separated subset of: {', '.join(RULE_CHECKS)} (or none)")
    p.add_argument("--chapters", help="only check these chapter numbers, e.g. 1-20,25")
    lg = p.add_argument_group("chapter length check (translated characters / raw characters, spaces included)")
    lg.add_argument("--ratio-korean", type=float, default=229, metavar="PCT", help="expected ratio for Korean (229)")
    lg.add_argument("--ratio-chinese", type=float, default=250, metavar="PCT",
                    help="expected ratio for Simplified Chinese (250)")
    lg.add_argument("--ratio-chinese-traditional", type=float, default=250, metavar="PCT",
                    help="expected ratio for Traditional Chinese (250)")
    lg.add_argument("--ratio-japanese", type=float, metavar="PCT", help="expected ratio for Japanese (off)")
    lg.add_argument("--ratio-tolerance", type=float, default=20, metavar="PCT",
                    help="how far a chapter may be from the expected ratio before it is reported (20)")
    p.add_argument("--align", choices=ALIGN_MODES, default="content",
                   help="how source and English lines are paired: content (names, terms and a word list learned "
                        "from the novel; finds omitted and added paragraphs and stays in step after them) or "
                        "length (legacy: lengths and simple anchors only)")
    adv = p.add_argument_group("advanced: new safety steps (on by default) and the old behaviour")
    adv.add_argument("--no-pairing-safety", action="store_true",
                     help="old behaviour: fixes on lines whose pairing is uncertain are made like any other, and "
                          "name/pronoun/number findings there are not moved to the candidates")
    adv.add_argument("--all-findings", action="store_true",
                     help="old behaviour: show the uncertain candidates and the diagnostics (merged, moved, longer "
                          "or shorter lines ...) as ordinary findings, counted like the rest; nothing is split off "
                          "and the AI keep/reject filter does not run")
    adv.add_argument("--no-fix-check", action="store_true",
                     help="do not check the fixed EPUB after Fix & export (package, new problems, fixes present)")
    adv.add_argument("--review-medium-mistranslations", action="store_true",
                     help="only high-severity mistranslation/compression fixes are made on their own (medium ones "
                          "wait for your review)")
    adv.add_argument("--no-glossary-extras", action="store_true",
                     help="skip the newer glossary self-checks (one-character keys, terms sharing one English)")
    p.add_argument("--knowledge", metavar="FILE",
                   help="romanization knowledge file (default: %%APPDATA%%/NovelQA/knowledge.json); remembers "
                        "accepted words, words to translate and dismissed findings")
    p.add_argument("--no-learn", action="store_true", help="do not add anything to the knowledge file")
    p.add_argument("--emoticons", metavar="FILE",
                   help="emoticons never reported as untranslated text (default data/emoticons.txt; Glossarion's "
                        "whitelist)")
    p.add_argument("--no-emoticon-whitelist", action="store_true", help="report emoticons such as ㅋㅋ too")
    p.add_argument("--add-romanizations", metavar="CSV",
                   help="add the words of a keep list (downloaded from a report) to your romanization list, then exit")
    p.add_argument("--romanizations", metavar="FILE",
                   help="your list of known romanizations, Korean and pinyin (default: data/romanizations.csv next "
                        "to the program; created with examples the first time)")
    p.add_argument("--cache-dir", metavar="DIR", help="cache for alignments and AI answers "
                                                     "(default: %%APPDATA%%/NovelQA/cache)")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the cache")

    rf = p.add_argument_group("comparison with a better translation of the same novel")
    rf.add_argument("--reference", metavar="FILE", help="the better translation (EPUB, .txt/.html file or folder): "
                                                        "word counts per chapter and places where yours is shorter")
    rf.add_argument("--reference-tolerance", type=float, default=15, metavar="PCT",
                    help="report chapters more than this many %% shorter than the better translation (15)")
    rf.add_argument("--ai-use-reference", action="store_true",
                    help="show the AI review the matching part of the better translation (meaning and omissions "
                         "only; its wording is never copied)")
    fx = p.add_argument_group("fixed EPUB (second system: apply the AI review's fixes)")
    fx.add_argument("--apply-fixes", nargs="?", const="", metavar="REVIEW",
                    help="apply the AI review's fixes and write <name>_fixed.epub and <name>_changes.txt; uses this "
                         "run's review, or REVIEW (ai_review.jsonl or its report folder; default: the report folder)")
    fx.add_argument("--no-rethink", action="store_true",
                    help="apply the fixes as proposed instead of letting the AI think again about each one")
    fx.add_argument("--apply-review-fixes", action="store_true",
                    help="also make the review changes (style, fluency, tense, consistency, removed paragraphs, "
                         "pronoun changes the source does not back up); by default they are only listed")
    fx.add_argument("--export-epub", action="store_true", help="write the clean EPUB even without fixes")
    fx.add_argument("--epub-from", metavar="FILE",
                    help="translated EPUB to put the fixes into (default: the translated input)")
    fx.add_argument("--epub-css", metavar="FILE", help="CSS file to embed (default: a built-in style)")
    fx.add_argument("--no-lexend", action="store_true", help="do not embed the Lexend font")
    fx.add_argument("--no-cover-image", action="store_true",
                    help="also drop the cover image (the cover page is always removed)")
    fx.add_argument("--keep-copies", action="store_true",
                    help="keep the second copy of chapters that contain the chapter twice (removed by default)")
    fx.add_argument("--credit", metavar="NAME",
                    help="translator credit: “Translation: NAME” at the start of every chapter (blank = none)")
    fx.add_argument("--epub-title", help="book title (default: the original title or the novel name)")
    hz = p.add_argument_group("humanizer (its own step: less stiff, less machine-like English; nothing else runs)")
    hz.add_argument("--humanize-scan", action="store_true",
                    help="free scan only: em dashes, repeated gestures and words, tense, stock phrases "
                         "(humanize.html, humanize_scan.csv)")
    hz.add_argument("--humanize", action="store_true",
                    help="scan, swap repeats from your synonym list, then let the AI rewrite the flagged lines; "
                         "writes <novel>_humanized.epub and <novel>_humanize_changes.txt")
    hz.add_argument("--humanize-fix", default="dashes,repeats,tense,style", metavar="KINDS",
                    help="what to work on: dashes, repeats, tense, style (default all)")
    hz.add_argument("--humanize-lines", choices=["flagged", "all"], default="flagged",
                    help="lines the AI sees: only the ones the scan flagged (default, cheaper) or every line")
    hz.add_argument("--humanize-no-ai", action="store_true", help="only the free swaps from your synonym list")
    hz.add_argument("--no-synonym-swap", action="store_true", help="do not swap words from your synonym list")
    hz.add_argument("--synonyms", metavar="FILE", help="your synonym list (default data/synonyms.csv)")
    hz.add_argument("--word-bank", metavar="FILE", help="words the AI may use for variety (default data/word_bank.txt)")
    hz.add_argument("--no-word-bank", action="store_true", help="do not offer the word list to the AI")
    sc = p.add_argument_group("translation quality score")
    sc.add_argument("--score", action="store_true", help="also rate the translation quality with the AI")
    sc.add_argument("--score-only", action="store_true",
                    help="only rate the quality (no checks) - works for any novel, with or without the raw text")
    sc.add_argument("--score-percent", type=float, default=5, metavar="PCT",
                    help="share of the story to rate, in random passages (5)")
    sc.add_argument("--score-seed", type=int, metavar="N", help="pick other random passages (default: fixed per novel)")

    ai = p.add_argument_group("AI refining (OpenAI, NanoGPT or any OpenAI-compatible API)")
    ai.add_argument("--ai", action="store_true",
                    help="also run the AI review of the translation (by passage; see --ai-unit)")
    ai.add_argument("--ai-verify-findings", action=argparse.BooleanOptionalAction, default=None,
                    help="the AI keep/reject filter for the candidates (places the rules cannot prove, such as a "
                         "line that may be omitted): it only answers keep or reject, never rewrites. Default: on "
                         "whenever --ai runs, off otherwise (so a run without --ai never sends anything); given "
                         "alone it runs only the filter. --no-ai-verify-findings switches it off. Verdicts are "
                         "remembered, so a second run costs nothing")
    ai.add_argument("--fix-glossary", action="store_true",
                    help="use the AI to replace romanized glossary terms with English (names are kept); writes "
                         "<glossary>_fixed and glossary_changes.csv and lists every line using the old form")
    ai.add_argument("--ai-provider", choices=list(ai_refine.PROVIDERS), default="openai",
                    help="openai (default), nanogpt, or a free one: openrouter (models ending in :free), gemini, "
                         "groq, cerebras, mistral, ollama / lmstudio (run on your PC, no key); sets the base URL "
                         "and the key variable")
    ai.add_argument("--ai-key-profile", metavar="NAME",
                    help="use a key saved in the key manager (data/keys.json): sets the provider, the key and the "
                         "key's default model, e.g. one key for normal novels and another for 19+ novels")
    ai.add_argument("--ai-fallback", action="append", default=[], metavar="KEY[=MODEL]",
                    help="if a request is refused (content rules), hits a rate or daily limit, times out or fails, "
                         "try this saved key next (with its default model, or =MODEL); =MODEL alone uses the main "
                         "key with another model. Repeat for more, tried in order, e.g. --ai-fallback \"NanoGPT 19+\" "
                         "--ai-fallback =gpt-4.1-mini")
    ai.add_argument("--keys-file", metavar="FILE", help="saved keys file (default: data/keys.json)")
    ai.add_argument("--ai-list-keys", action="store_true", help="list the saved keys (names only) and exit")
    ai.add_argument("--ai-list-models", nargs="?", const="", metavar="FILTER",
                    help="list the provider's models (optionally only names containing FILTER, e.g. nano) and exit")
    ai.add_argument("--ai-mode", choices=["careful", "fast"], default="careful",
                    help="careful (default): small batches, a verdict for every line, every change listed and "
                         "double-checked by a second pass. fast: big batches, single pass")
    ai.add_argument("--ai-unit", choices=["passage", "chapter", "line"], default="passage",
                    help="passage (default): the AI compares the source passage and the English passage as two "
                         "blocks and pairs the lines itself, so moved or misaligned lines are not reported as "
                         "missing; requests of about 6,000 tokens. chapter: whole chapters per request (default "
                         "budget 24,000 tokens, long chapters split at a scene break) - with --ai-focus flagged "
                         "the flagged lines are judged with the whole chapter as context. line: one aligned "
                         "source/English pair at a time (the older review only)")
    ai.add_argument("--ai-model", help="model name (default: $NOVELQA_AI_MODEL or gpt-6-luna), "
                                       "e.g. gpt-6-luna, gpt-4.1-nano, gpt-5-nano")
    ai.add_argument("--ai-api", choices=["auto", "chat", "responses"], default="auto",
                    help="OpenAI endpoint: chat completions, responses, or auto (chat, switching to responses "
                         "if the model requires it)")
    ai.add_argument("--ai-base-url", help="API base URL (overrides --ai-provider; or set $OPENAI_BASE_URL)")
    ai.add_argument("--ai-key-env", help="environment variable holding the API key "
                                         "(default: OPENAI_API_KEY, or NANOGPT_API_KEY for nanogpt)")
    ai.add_argument("--ai-chapters", help="chapter numbers to review, e.g. 1-5,9 (default: all checked chapters)")
    ai.add_argument("--ai-focus", choices=["all", "flagged"], default="all",
                    help="'flagged' only reviews lines the rule checks flagged (plus neighbours) - much cheaper")
    ai.add_argument("--ai-input-tokens", type=int, metavar="N",
                    help="input-token budget per request (instructions + glossary + context + lines); batches "
                         "are filled with as many lines as fit")
    ai.add_argument("--ai-output-tokens", type=int, metavar="N", help="cap on each answer's length")
    ai.add_argument("--ai-batch-lines", type=int, help="max lines per request (careful 12 by passage or 8 by "
                                                       "line, fast 40; no limit when --ai-input-tokens is set)")
    ai.add_argument("--ai-context-lines", type=int,
                    help="read-only lines shown before/after each batch (careful: 3 by passage, 2 by line)")
    ai.add_argument("--ai-no-verify", action="store_true", help="skip the second check of proposed changes")
    ai.add_argument("--ai-high-recall", action=argparse.BooleanOptionalAction, default=False,
                    help="for a report that someone checks again afterwards: keep the doubtful but materially "
                         "plausible findings (marked unsure) instead of sending them to the second check; the full "
                         "semantic review still runs, style and wording are still not reported, and a sentence the "
                         "review calls missing still gets its second check")
    ai.add_argument("--ai-review-copies", action="store_true",
                    help="also review the second copy of chapters that contain the chapter twice (skipped by default)")
    ai.add_argument("--ai-review-doubtful-chapters", action="store_true",
                    help="also review chapters whose line pairing is mostly uncertain (skipped by default: their raw "
                         "and translation usually do not match, and the AI would report everything as missing)")
    ai.add_argument("--ai-concurrency", "--ai-workers", dest="ai_workers", type=int, metavar="N",
                    help="how many API calls run at the same time (default 4)")
    ai.add_argument("--ai-rpm", type=int, metavar="N", help="max requests per minute across all parallel calls")
    ai.add_argument("--ai-tpm", type=int, metavar="N", help="max input tokens per minute across all parallel calls")
    ai.add_argument("--ai-delay", type=float, default=0.0, help="seconds to pause after each request")
    ai.add_argument("--ai-answers", choices=["issues", "compact", "full"], default="issues",
                    help="issues: report only material translation errors - wrong person, meaning, negation, "
                         "missing or invented content - with problems-only answers, glossary spellings fixed by "
                         "the program, a second check only for doubtful findings and a per-line review cache "
                         "(default); compact / full: the earlier review that proposes every change (answers with "
                         "only the changes / with every line written out)")
    ai.add_argument("--ai-benchmark", nargs="?", const="low,medium", metavar="LEVELS",
                    help="run the built-in regression cases (real errors that must be found, literary choices "
                         "that must not be reported) against your model at these reasoning levels (default "
                         "low,medium) and print what each level found and cost; needs no novel")
    ai.add_argument("--ai-log", choices=["calls", "problems"], default="calls",
                    help="calls: one log line per API call (default); problems: only failed calls")
    ai.add_argument("--ai-service-tier", choices=ai_refine.SERVICE_TIERS,
                    help="OpenAI processing tier (default with --ai-provider openai: flex, or $NOVELQA_AI_TIER). "
                         "flex = about half price but slower, priority = faster, default = standard")
    ai.add_argument("--ai-flex", action="store_true", help="shortcut for --ai-service-tier flex")
    ai.add_argument("--ai-flex-fallback", action="store_true",
                    help="if flex capacity stays unavailable, send that request on the default tier instead "
                         "of waiting")
    ai.add_argument("--ai-timeout", type=int, metavar="SECONDS",
                    help="per-request timeout (default 240, or 900 with flex)")
    ai.add_argument("--ai-reasoning", choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"],
                    help="reasoning effort for reasoning models such as gpt-6-luna (ignored by models without it)")
    ai.add_argument("--ai-style", help="text file with your house style rules, added to the prompt")
    ai.add_argument("--prompts-dir", metavar="DIR",
                    help="folder with your edited prompts (default: data/prompts next to the program)")
    ai.add_argument("--export-prompts", action="store_true",
                    help="write the default prompts into the prompts folder for editing, then exit")
    ai.add_argument("--ai-max-requests", type=int, help="hard cap on the number of review requests")
    ai.add_argument("--ai-chars", type=int, help="max source+translation characters per request")
    ai.add_argument("--ai-temperature", type=float, help="sampling temperature (careful mode uses 0)")
    ai.add_argument("--ai-dry-run", action="store_true",
                    help="only print how many lines, requests and input tokens would be sent")
    return p


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _key_profile(args):
    """The saved key named by --ai-key-profile (None without it)."""
    if not getattr(args, "ai_key_profile", None):
        return None
    store = KeyStore(args.keys_file)
    profile = store.get(args.ai_key_profile)
    if profile is None:
        names = ", ".join(store.names()) or "none saved yet"
        raise SystemExit(f"No saved key called “{args.ai_key_profile}” (saved keys: {names}).")
    if not profile.key and profile.needs_key():
        raise SystemExit(f"The saved key “{profile.name}” is empty or was saved on another Windows account or "
                         f"computer - enter it again in the key manager.")
    return profile


def _provider(args) -> tuple[str, str]:
    """(base URL, API key) from --ai-key-profile, or --ai-provider / --ai-base-url / --ai-key-env."""
    import os
    profile = _key_profile(args)
    if profile:
        if profile.provider in ai_refine.PROVIDERS:
            args.ai_provider = profile.provider
        return args.ai_base_url or profile.endpoint(), profile.key
    preset = ai_refine.PROVIDERS[args.ai_provider]
    base = args.ai_base_url or (os.environ.get("OPENAI_BASE_URL") if args.ai_provider == "openai" else None) \
        or preset["base_url"]
    key_env = args.ai_key_env or preset["key_env"]
    return base, os.environ.get(key_env, "")


def _service_tier(args, base_url: str) -> str | None:
    """--ai-flex / --ai-service-tier / $NOVELQA_AI_TIER; OpenAI itself defaults to flex."""
    import os
    if args.ai_flex:
        return "flex"
    if args.ai_service_tier:
        return args.ai_service_tier
    if os.environ.get("NOVELQA_AI_TIER"):
        return os.environ["NOVELQA_AI_TIER"]
    return "flex" if "api.openai.com" in base_url else None


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):          # Windows consoles without UTF-8: never crash on Hangul
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    t0 = time.time()
    from . import progress
    progress.reset()
    progress.call_log = args.ai_log == "calls"
    if args.version:
        from . import __version__, english, pinyin, tokens
        print(f"novelqa {__version__}\n  English word frequencies (wordfreq): {'yes' if english.HAVE_WORDFREQ else 'no'}"
              f"\n  exact token counts (tiktoken): {'yes' if tokens.EXACT else 'no (estimates)'}"
              f"\n  Chinese pinyin (pypinyin): {'yes' if pinyin.HAVE_PYPINYIN else 'no'}")
        return 0
    if args.export_prompts:
        from . import prompts
        written = prompts.export_defaults(args.prompts_dir)
        folder = prompts.prompts_dir(args.prompts_dir)
        print(f"Prompts folder: {folder}" + (f" ({len(written)} default prompt file(s) written)" if written
                                               else " (all prompt files already exist)"))
        return 0
    if args.ai_list_keys:
        store = KeyStore(args.keys_file)
        for name in store.names():
            novels = [n for n, pn in store.novels.items() if pn == name]
            print(f"{name}  ({store.get(name).label()})" + (f"  novels: {', '.join(novels)}" if novels else ""))
        if not store.names():
            print(f"(no saved keys in {store.path})")
        return 0
    if args.ai_benchmark:
        from . import benchmark
        cfg = _ai_config(args, Cache(args.cache_dir, enabled=not args.no_cache))
        levels = [x.strip().lower() for x in args.ai_benchmark.split(",") if x.strip()]
        try:
            code = benchmark.main(cfg, levels, _log)
        except RuntimeError as e:
            _log(f"Benchmark stopped: {e}")
            return 1
        _served(cfg.stats)
        return code
    if args.ai_list_models is not None:
        base, key = _provider(args)
        try:
            models = ai_refine.list_models(base, key, args.ai_list_models)
        except RuntimeError as e:
            _log(str(e))
            return 1
        print("\n".join(models) if models else "(no matching models)")
        return 0
    if args.add_romanizations:
        from .romanlist import RomanList
        rl = RomanList(args.romanizations)
        added, updated = rl.merge_file(args.add_romanizations)
        print(f"{rl.path}: {added} word(s) added, {updated} changed.")
        return 0
    if args.glossarion_unmark:
        from . import glossarion
        if not glossarion.progress_path(args.glossarion_unmark).is_file():
            _log(f"No {glossarion.PROGRESS} in {args.glossarion_unmark}")
            return 1
        glossarion.unmark(args.glossarion_unmark, log=_log)
        return 0
    if args.fix_glossary_file:
        from . import glossary_fixer
        gpath = Path(args.fix_glossary_file)
        if not gpath.is_file():
            _log(f"Glossary not found: {gpath}")
            return 1
        cfg = _ai_config(args, Cache(args.cache_dir, enabled=not args.no_cache))
        out = Path(args.out) if args.out else report_dir_for(gpath.stem + " glossary")
        context = None
        if args.glossary_raw and not cfg.dry_run:
            from .rawcontext import RawContext
            try:
                context = RawContext.load(args.glossary_raw)
            except (OSError, ValueError) as e:
                _log(f"Cannot read the raw novel {args.glossary_raw}: {e}")
                return 1
            if not context:
                _log(f"No text found in the raw novel {args.glossary_raw}")
                return 1
            _log(f"Raw novel for context: {context.chapters} chapter(s), {len(context.text):,} characters")
        code = glossary_fixer.run_file(gpath, cfg, glossary_fixer.Options(args.glossary_scope, args.glossary_places,
                                                                         args.glossary_people, context), out, args.lang,
                                        detect_only=args.glossary_detect or "", passes=args.glossary_passes,
                                        learn=args.glossary_learn, meaning=args.glossary_meaning)
        _served(cfg.stats)
        return code
    if args.library is not None:
        from . import library
        root = Path(args.library) if args.library else library.default_root()
        if not root.is_dir():
            _log(f"Not a folder: {root} - give your Glossarion folder: --library FOLDER")
            return 1
        entries = library.scan(root)
        print(library.table(entries))
        print(f"\n{len(entries)} novel folder(s) in {root}")
        return 0
    if args.input and not args.glossarion and not (args.source or args.target):
        from . import glossarion
        if glossarion.is_glossarion_folder(args.input):
            args.glossarion, args.input = args.input, None
    gl_info = None
    if args.glossarion:
        from . import glossarion
        if not glossarion.is_glossarion_folder(args.glossarion):
            _log(f"Not a Glossarion output folder (no {glossarion.PROGRESS}): {args.glossarion}")
            return 2
        if args.source or args.target or args.input:
            _log("A Glossarion folder was given: the other input files are not used.")
        chapters, gl_info = glossarion.load_folder(args.glossarion, log=_log)
        models = Counter(gl_info["models"].values())
        if models:
            _log("  translated by: " + ", ".join(f"{m} ({n} ch.)" for m, n in models.most_common(5)))
        if not args.glossary and gl_info["glossary"]:
            args.glossary = str(gl_info["glossary"])
            _log(f"  using the glossary in the Glossarion folder: {gl_info['glossary'].name}")
        default_name = Path(args.glossarion).resolve().name
    elif args.source or args.target:
        if not (args.source and args.target):
            _log("--source and --target must be given together")
            return 2
        chapters = loaders.load_pair(args.source, args.target, log=_log)
        default_name = Path(args.target).stem
    elif args.input:
        inp = Path(args.input)
        if inp.suffix.lower() in (".epub", ".txt", ".html", ".xhtml") or \
                (inp.is_dir() and not any(f.suffix.lower() in loaders.XLIFF_EXT for f in inp.rglob("*"))):
            chapters = loaders.load_target_only(inp)
            _log("No source text found: running translation-only checks.")
        else:
            chapters = loaders.load_bilingual(inp)
        default_name = inp.stem
    else:
        build_parser().print_usage(sys.stderr)
        return 2
    if args.chapters:
        wanted = ai_refine.parse_ranges(args.chapters)
        chapters = [c for n, c in enumerate(chapters, 1) if ai_refine.chapter_number(c.name, n) in wanted]
    if not chapters:
        _log("No chapters found in the input.")
        return 1

    chapters = _preflight(chapters, args)
    if chapters is None:
        return 2
    glossary = load_glossary(args.glossary) if args.glossary else []
    lang = args.lang
    if lang == "auto":
        src_texts = [s.text for c in chapters for s in c.source[:50]] or [e.raw for e in glossary[:300]]
        lang = detect_lang(src_texts) if src_texts else "ko"
    ignore = set()
    if args.ignore:
        for line in Path(args.ignore).read_text(encoding="utf-8-sig").splitlines():
            line = line.split("#", 1)[0].strip().lower()
            if line:
                ignore.add(line)
    name = args.name or default_name
    from .romanlist import RomanList
    roman_list = RomanList(args.romanizations, lang=lang)
    project = Project(name=name, lang=lang, chapters=chapters, glossary=glossary, ignore=ignore,
                      knowledge=Knowledge(args.knowledge, learn=not args.no_learn), romanizations=roman_list)
    project.knowledge.roman_list = roman_list
    from .emoticons import Emoticons
    project.emoticons = Emoticons(args.emoticons, enabled=not args.no_emoticon_whitelist)
    cache = Cache(args.cache_dir, enabled=not args.no_cache)
    project.stats["expected_ratios"] = {"ko": args.ratio_korean, "zh-hans": args.ratio_chinese,
                                        "zh-hant": args.ratio_chinese_traditional, "ja": args.ratio_japanese}
    project.stats["ratio_tolerance"] = args.ratio_tolerance
    project.stats["options"] = {"glossary_extras": not args.no_glossary_extras}
    quarantined = getattr(glossary, "quarantined", [])
    project.stats["glossary_quarantine"] = [{"raw": e.raw, "target": e.target, "line": e.line, "why": why}
                                            for e, why in quarantined]
    if quarantined:
        _log(f"  {len(quarantined)} glossary row(s) look like AI chatter or a broken extraction, not terms: they are "
             f"left out of every check and listed in diagnostics.csv (glossary-contaminated)")
    _log(f"{name}: {len(chapters)} chapters, language {lang}, {len(glossary)} glossary entries, "
         f"{len(roman_list)} known romanizations ({roman_list.builtin_count} built in, "
         f"{roman_list.user_count} in {roman_list.path.name})")

    if args.humanize or args.humanize_scan:
        return _humanize(args, project, cache, Path(args.out) if args.out else report_dir_for(name))
    index = build_index(project)
    _align(project, index, cache, args.align)

    selected = [c.strip() for c in args.checks.split(",") if c.strip() and c.strip().lower() != "none"]
    if args.score_only:
        selected = []
    issues = []
    mods = [mod for key in selected for mod in RULE_CHECKS.get(key, ())]
    for n, mod in enumerate(mods):
        progress.check()
        progress.report("Rule checks", n, len(mods))
        t = time.time()
        found = mod.run(project)
        issues.extend(found)
        # words a specific check already reports (spelled-out-source, known-romanization ...), and where: the
        # later romanization checks leave those places alone
        note_carded(project, found)
        _log(f"  {mod.__name__.rsplit('.', 1)[-1]}: {len(found)} findings ({time.time() - t:.1f}s)")
    buckets.fill(issues)
    if args.all_findings:
        for i in issues:
            i.bucket = buckets.CERTAIN
    elif not args.no_pairing_safety:
        _route_uncertain(project, issues)
    kb = project.knowledge
    before = len(issues)
    issues = [i for i in issues if not kb.is_dismissed(i.code, finding_key(i))]
    if before != len(issues):
        _log(f"  {before - len(issues)} finding(s) skipped: dismissed earlier (knowledge file)")
    # certain findings are reported; candidates wait for the AI keep/reject filter (listed apart and never counted
    # until it keeps them); diagnostics are statistics only
    parts = buckets.split(issues)
    issues, candidates, rejected, diagnostics = (parts["findings"], parts["candidates"], parts["rejected"],
                                                 parts["diagnostics"])
    if candidates or diagnostics:
        _log(f"  {len(issues)} findings; {len(candidates)} candidates (places the rules could not prove) and "
             f"{len(diagnostics)} diagnostics are kept apart")

    ai_stats, ai_records = None, None
    out_dir = Path(args.out) if args.out else report_dir_for(name)
    ref = None
    if args.reference:
        from . import reference
        t = time.time()
        ref = reference.build(project, args.reference, _log, cache)
        rows, found = reference.compare(project, ref, args.reference_tolerance)
        project.stats["reference_rows"] = rows
        issues.extend(found)
        mine, theirs = sum(r["words"] for r in rows), sum(r["reference_words"] for r in rows)
        _log(f"  better translation: {mine:,} words against {theirs:,} ({100 * mine / max(1, theirs):.0f}%), "
             f"{sum(1 for i in found if i.code == 'reference-shorter')} chapter(s) clearly shorter, "
             f"{sum(1 for i in found if i.code == 'reference-gap')} place(s) with missing text "
             f"({time.time() - t:.0f}s)")
    elif args.ai_use_reference:
        _log("--ai-use-reference needs --reference (the better translation)")
    if args.score_only:
        return _score(args, project, cache, out_dir)
    if args.fix_glossary:
        if not args.glossary:
            _log("--fix-glossary needs --glossary")
        else:
            cfg = _ai_config(args, cache)
            try:
                changes, found = glossary_fix.run(project, cfg)
            except RuntimeError as e:
                _log(f"Glossary fix stopped: {e}")
                changes, found = [], []
            issues.extend(found)
            if changes:
                out_dir.mkdir(parents=True, exist_ok=True)
                fixed, log = glossary_fix.write_fixed(args.glossary, changes, out_dir)
                print(f"Fixed glossary: {fixed}  ({len(changes)} entries changed, see {log.name})")
            elif not cfg.dry_run:
                _log("  glossary fix: no entries needed changing")
            _served(cfg.stats)
    verify = args.ai_verify_findings if args.ai_verify_findings is not None else bool(args.ai)
    if candidates and not args.all_findings and verify and not progress.stop_requested():
        cfg = _ai_config(args, cache)
        try:
            kept, rejected_now, candidates = ai_verify.run(project, candidates, cfg)
            issues.extend(kept)
            rejected.extend(rejected_now)
            if not cfg.dry_run:
                _log(f"  AI keep/reject filter: {len(kept)} candidates kept as findings, {len(rejected_now)} "
                     f"rejected, {len(candidates)} left unverified")
        except RuntimeError as e:
            _log(f"AI keep/reject filter stopped: {e}")
        _served(cfg.stats)
        project.stats["filter"] = {k[7:]: v for k, v in cfg.stats.items() if k.startswith("filter_")}
    elif candidates and not args.all_findings:      # no AI this run: verdicts from earlier runs still apply
        cfg = ai_refine.AIConfig(cache_dir=cache.dir("ai"), prompts_dir=args.prompts_dir)
        kept, rejected_now, candidates = ai_verify.run(project, candidates, cfg, send=False)
        issues.extend(kept)
        rejected.extend(rejected_now)
        if kept or rejected_now:
            _log(f"  earlier AI verdicts (cache): {len(kept)} candidates kept, {len(rejected_now)} rejected")
    if progress.stop_requested():
        pass                                         # stopped: no further AI steps, write what is done
    elif args.ai or (args.ai_dry_run and not (args.fix_glossary or args.ai_verify_findings or args.apply_fixes
                                            is not None or args.score)):
        cfg = _ai_config(args, cache)
        if ref is not None and args.ai_use_reference:
            cfg.reference = ref
        try:
            # the review sees notes from findings only (certain, or kept by the filter): never from candidates
            # or diagnostics, which are guesses
            if cfg.material:                         # notes about meaning only: code already proves the rest
                found = ai_refine.run(project, cfg, _hints(project, issues, _hint_codes(), sure_only=True))
            else:
                found = ai_refine.run(project, cfg, _hints(project, issues),
                                      _hints(project, issues, PROMOTED, sure_only=not args.no_pairing_safety))
        except RuntimeError as e:
            _log(f"AI refine stopped: {e}")
            found = []
        issues.extend(found)
        ai_stats = dict(cfg.stats, model=cfg.model)
        ai_records = cfg.records
        if not cfg.dry_run and cfg.material:
            _material_summary(cfg.stats)
            _served(cfg.stats)
        elif not cfg.dry_run:
            st = cfg.stats
            _log(f"  ai_refine: {st.get('lines_ok', 0)} lines ok, {st.get('lines_fix', 0)} need changes, "
                 f"{st.get('lines_unreviewed', 0)} unreviewed"
                 f"{', untranslated passages ' + str(st['lines_missing']) if st.get('lines_missing') else ''}"
                 f"; changes kept {st.get('changes_accepted', 0)}, "
                 f"rejected by second check {st.get('changes_rejected', 0)}; tokens in/out "
                 f"{st.get('prompt_tokens', 0):,}/{st.get('completion_tokens', 0):,}"
                 f"{', cached requests ' + str(st['cached']) if st.get('cached') else ''}")
            if st.get("prompt_tokens") and st.get("est_prompt_tokens") and not st.get("stopped"):
                _log(f"  input tokens: estimated {st['est_prompt_tokens']:,}, billed {st['prompt_tokens']:,} "
                     f"(ratio {st['prompt_tokens'] / st['est_prompt_tokens']:.2f} - scale --ai-input-tokens by "
                     f"this if you want to fill the budget exactly)")
            _served(st)
            tiers = {k[5:]: v for k, v in st.items() if k.startswith("tier_")}
            if tiers:
                _log("  served on tier: " + ", ".join(f"{k} {v}" for k, v in sorted(tiers.items())) +
                     (f"; flex unavailable {st['flex_unavailable']}×" if st.get("flex_unavailable") else "") +
                     (f", fell back to default {st['flex_fallbacks']}×" if st.get("flex_fallbacks") else ""))
            if st.get("cached_prompt_tokens"):
                _log(f"  OpenAI prompt cache: {st['cached_prompt_tokens']:,} input tokens served from cache "
                     f"(billed at a discount)")

    if (args.apply_fixes is not None or args.export_epub) and not progress.stop_requested():
        _export(args, project, cache, out_dir, ai_records, ref, index)
    if args.score and not progress.stop_requested():
        _score(args, project, cache, out_dir, write_report=False)
    saved = kb.save()
    if saved:
        _log(f"Knowledge file updated: {saved}")
    if not (selected or args.ai or args.ai_verify_findings or args.fix_glossary or args.reference):
        _log(f"Finished in {time.time() - t0:.0f}s (no checks were run, so the report was not rewritten)")
        return 0
    from .merge import merge_findings
    merged, asked = len(issues) + len(candidates), list(candidates)
    parts = buckets.split(merge_findings(issues + candidates))      # the AI review may confirm a candidate
    issues, candidates = parts["findings"], parts["candidates"]
    confirmed = sum(1 for c in asked if c.verdict == "confirmed-by-review")
    project.stats["confirmed_by_review"] = confirmed
    if merged != len(issues) + len(candidates):
        _log(f"  {merged - len(issues) - len(candidates)} finding(s) merged into the card of the same problem "
             f"found by another check" + (f" ({confirmed} candidate(s) confirmed by the AI review of the same line)"
                                         if confirmed else ""))
    progress.report("Writing the report")
    paths = write_all(project, issues, out_dir, ai_stats, ai_records, candidates=candidates, rejected=rejected,
                      diagnostics=diagnostics)
    if progress.stop_requested():
        _log("Stopped by you: the report has what was done before the stop (Glossarion marks were not changed).")
    else:
        _glossarion_marks(args, project, issues, out_dir)
    _print_summary(issues, candidates, diagnostics,
                   sum(len(r.get("rejected") or []) for r in (ai_records or [])))
    print(f"\nReport: {paths['html']}\nCSV:    {paths['csv']}  (every occurrence: {paths['csv_all'].name})")
    if "candidates" in paths:
        print(f"Candidates (not counted): {paths['candidates']}")
    if "ai_csv" in paths:
        print(f"AI review, every line: {paths['ai_csv']}")
    _log(f"Finished in {time.time() - t0:.0f}s")
    return 0


def _align(project: Project, index, cache: Cache, mode: str = "content") -> None:
    """Pair the source and English lines of every chapter (cached for the whole novel: with --align content
    every chapter's pairing depends on the word list learned from all of them)."""
    from .entities import CharacterIndex
    chapters = [ch for ch in project.chapters if ch.source and not ch.pairs]
    if not chapters:
        return
    t = time.time()
    gkey = text_key(*(f"{e.raw}={e.target}" for e in project.glossary))
    keys = [text_key(*(f"{x.kind}:{x.text}" for x in ch.source), "||", *(f"{x.kind}:{x.text}" for x in ch.target))
            for ch in chapters]
    key = text_key(ALIGN_VERSION, mode, project.lang, gkey, *keys)
    cached = cache.get("align-novel", key)
    if isinstance(cached, dict) and len(cached.get("pairs", [])) == len(chapters):
        for ch, pairs, conf in zip(chapters, cached["pairs"], cached.get("conf") or [[]] * len(chapters)):
            ch.pairs = [(list(a), list(b)) for a, b in pairs]
            ch.pair_conf = list(conf) if len(conf) == len(ch.pairs) else [1.0] * len(ch.pairs)
        _restore_word_list(project, cached.get("words"))
        _log(f"Line pairing ({mode}): {len(chapters)} chapters from the cache")
        _structure(chapters)
        return
    people = CharacterIndex(project.glossary) if project.glossary else None

    def src_terms(ch):
        return [index.source_ids(s.text) | frozenset(people.find(s.text) if people else ()) for s in ch.source]

    def tgt_terms(ch):
        return [index.target_ids(s.text) for s in ch.target]

    stats = align_chapters(chapters, src_terms, tgt_terms, mode, log=_log)
    words = stats.pop("_word_list", None)            # the word list learned while pairing (checks reuse it)
    project.word_list = words
    entry = {"pairs": [ch.pairs for ch in chapters], "conf": [ch.pair_conf for ch in chapters]}
    if words is not None and hasattr(words, "to_dict"):
        entry["words"] = words.to_dict()
    cache.put("align-novel", key, entry)
    project.stats["alignment"] = stats
    _structure(chapters)
    extra = sum(1 for ch in chapters for si, ti in ch.pairs if ti and not si)
    unsure = sum(1 for ch in chapters for c in ch.pair_conf if c < UNCERTAIN)
    _log(f"Line pairing ({mode}) done in {time.time() - t:.0f}s: {_gap_summary(chapters)}, "
         f"{extra} English line(s) with no source, {unsure} pair(s) uncertain (fixes there are review-only)" +
         (f"; word list of {stats['words']:,} words learned from {stats['pairs_learned_from']:,} line pairs"
          if stats.get("second_pass") else ""))


def _structure(chapters) -> None:
    """Chapters whose raw and translation have the same number of paragraphs keep that structure: see
    align.structural_repair (done after the cache, so the cached pairing stays what the content alone said)."""
    from .align import apply_structure
    n = apply_structure(chapters)
    if n:
        _log(f"  {n} chapter(s) have as many paragraphs in the raw as in the translation: their line pairing "
             f"follows that structure where the content alone was unsure")


def _gap_summary(chapters) -> str:
    """Source lines with no English, by kind: author's notes, at the end of a chapter, elsewhere - and the
    chapters with the most (many in one chapter usually means its raw and translation do not match)."""
    from collections import Counter
    from .authornotes import note_lines
    notes = end = other = 0
    per_chapter = Counter()
    for ch in chapters:
        gaps = [si[0] for si, ti in ch.pairs if len(si) == 1 and not ti and ch.source[si[0]].kind != "hr"
                and ch.source[si[0]].text.strip()]
        if not gaps:
            continue
        marked = note_lines(ch)
        last_paired = max((i for si, ti in ch.pairs if ti for i in si), default=-1)
        for i in gaps:
            if i in marked:
                notes += 1
            elif i > last_paired:
                end += 1
            else:
                other += 1
                per_chapter[ch.name] += 1
    total = notes + end + other
    if not total:
        return "every source line has English"
    parts = [f"{notes} author's note(s) / site text" if notes else "",
             f"{end} more at chapter ends" if end else "", f"{other} inside chapters" if other else ""]
    worst = [(name, n) for name, n in per_chapter.most_common(3) if n >= 5]
    return (f"{total} source line(s) with no English (" + ", ".join(x for x in parts if x) + ")" +
            ("; most in " + ", ".join(f"{name} ({n})" for name, n in worst) +
             " - check that raw and translation of these chapters match" if worst else ""))


def _preflight(chapters, args=None):
    """Check that the raw side is Korean/Chinese/Japanese and the translation English before anything else runs.
    Swapped files are turned round (also in args, so the fixes go into the English book); files that cannot be
    right stop the run. Returns the chapters or None."""
    from .model import Chapter
    from .text import describe_script, script_profile
    has_source = any(c.source for c in chapters)
    src = script_profile(s.text for c in chapters[:40] for s in c.source[:300])
    tgt = script_profile(s.text for c in chapters[:40] for s in c.target[:300])
    if not has_source:
        if tgt["letters"] and tgt["cjk"] > 0.5:
            _log(f"The translated file looks like raw text ({describe_script(tgt)}). Choose the English translation "
                 "as the translated file, and put the raw file in the raw box.")
            return None
        return chapters
    if tgt["cjk"] > 0.5 and src["latin"] > 0.5:
        _log(f"The raw and translated files were the wrong way round: the “translated” side is {describe_script(tgt)}, "
             f"the “raw” side {describe_script(src)}. They were swapped automatically.")
        swapped = []
        for c in chapters:
            pairs = [(list(t), list(s_)) for s_, t in c.pairs] if c.prealigned else []
            swapped.append(Chapter(c.name, c.target, c.source, pairs, c.prealigned, dict(c.meta)))
        if args is not None and getattr(args, "source", None) and getattr(args, "target", None):
            args.source, args.target = args.target, args.source
        return swapped
    if src["letters"] and src["cjk"] < 0.3 and tgt["cjk"] < 0.3:
        _log(f"Neither file looks like Korean, Chinese or Japanese raw text (raw: {describe_script(src)}; "
             f"translated: {describe_script(tgt)}). Check that the raw file is the original novel.")
        return None
    if src["cjk"] > 0.5 and tgt["cjk"] > 0.5:
        _log(f"Both files look like raw text (raw: {describe_script(src)}; translated: {describe_script(tgt)}). "
             "Choose the English translation as the translated file.")
        return None
    _log(f"Raw text: {describe_script(src)}; translation: {describe_script(tgt)}.")
    return chapters


def _glossarion_marks(args, project: Project, issues, out_dir: Path) -> None:
    """With a Glossarion folder: list the chapters worth a retranslation (glossarion_marks.txt), and mark them
    qa_failed in its translation_progress.json only when --glossarion-mark was given."""
    from . import glossarion
    folder = args.glossarion_mark or args.glossarion
    if args.glossarion_mark is not None and not folder:
        _log("--glossarion-mark needs the Glossarion folder (--glossarion FOLDER or --glossarion-mark FOLDER)")
        return
    if not folder:
        return
    if not glossarion.progress_path(folder).is_file():
        _log(f"Glossarion: no {glossarion.PROGRESS} in {folder} - nothing marked")
        return
    rows = glossarion.plan(folder, project.chapters, issues, args.glossarion_mark_level)
    marked = 0
    if args.glossarion_mark is not None:
        marked, _backup = glossarion.apply(folder, rows, log=_log)
    preview = glossarion.write_preview(rows, out_dir, folder, applied=args.glossarion_mark is not None)
    todo = sum(1 for r in rows if r["action"] == "mark")
    if args.glossarion_mark is None:
        _log(f"Glossarion: {todo} chapter(s) would be marked for retranslation (nothing changed; see "
             f"{preview.name})")
    elif not marked:
        _log(f"Glossarion: no chapter needed marking (see {preview.name})")


def _book_for(args, project: Project):
    """The translated book the fixes go into."""
    from . import epub_out
    if args.glossarion and not args.epub_from:
        from . import glossarion
        return glossarion.book(args.glossarion, project.chapters, project.name), "the Glossarion folder"
    for candidate in (args.epub_from, args.target, args.input):
        if not candidate:
            continue
        p = Path(candidate)
        if p.suffix.lower() == ".epub" or (p.suffix.lower() in (".txt", ".html", ".xhtml") and p.is_file()) or \
                (p.is_dir() and not any(f.suffix.lower() in loaders.XLIFF_EXT for f in p.rglob("*"))):
            return epub_out.read_book(p), p.name
    return epub_out.book_from_segments(project.chapters, project.name), "the SDLXLIFF translation"


def _export(args, project: Project, cache: Cache, out_dir: Path, ai_records, ref, index) -> None:
    """Second system: apply the review's fixes (after the AI thinks again) and write the clean EPUB."""
    from . import fixer
    book, where = _book_for(args, project)
    records = None
    if args.apply_fixes is not None:
        if args.apply_fixes:
            records = args.apply_fixes
        elif ai_records:
            records = ai_records
        else:
            records = out_dir
        try:
            records = fixer.load_records(records)
        except FileNotFoundError as e:
            _log(str(e))
            records = []
    _log(f"Fixed EPUB: {len(book.chapters)} chapters from {where}" +
         (f", {sum(1 for r in records if r.get('verdict') in ('fix', 'missing'))} fixes from the AI review"
          if records is not None else " (no fixes, clean EPUB only)"))
    cfg = None if args.no_rethink or not records else _ai_config(args, cache)
    reference_fn = None
    if ref is not None and args.ai_use_reference:
        reference_fn = lambda f: " ".join(ref.lines_for(f.chapter, f.targets or (
            [f.insert_after] if f.insert_after is not None and f.insert_after >= 0 else [])))
    css = Path(args.epub_css).read_text(encoding="utf-8-sig") if args.epub_css else None
    try:
        result = fixer.run_export(book, records, out_dir, project.name, project.lang, cfg, rethink=cfg is not None,
                                  index=index, entries=project.glossary, qa_chapters=project.chapters,
                                  reference=reference_fn, css_text=css, embed_lexend=not args.no_lexend,
                                  credit=args.credit or "", keep_cover_image=not args.no_cover_image,
                                  drop_copies=not args.keep_copies, apply_review=args.apply_review_fixes,
                                  log=_log, emoticons=project.emoticons, keep_words=_kept_words(project),
                                  pairing_safety=not args.no_pairing_safety,
                                  auto_medium=not args.review_medium_mistranslations,
                                  check_epub=not args.no_fix_check)
    except RuntimeError as e:
        _log(f"Fixed EPUB stopped: {e}")
        return
    finally:
        if cfg is not None:
            _served(cfg.stats)
    if not result.get("dry_run"):
        project.stats["fixed_summary"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in result.items()}


def _humanize(args, project: Project, cache: Cache, out_dir: Path) -> int:
    """Humanizer: the free scan, then (with --humanize) swaps from your synonym list and the AI rewrite."""
    from . import epub_out, humanize
    from .paths import safe_name
    from .text import CJK_RE
    kinds = {k.strip().lower() for k in args.humanize_fix.split(",") if k.strip()}
    if not kinds or kinds - set(humanize.KINDS):
        _log(f"--humanize-fix takes {', '.join(humanize.KINDS)} (got {args.humanize_fix})")
        return 2
    t = time.time()
    book, where = _book_for(args, project)
    protect = {e.target for e in project.glossary if e.target and not CJK_RE.search(e.target)}
    bank = [] if args.no_word_bank else humanize.load_word_bank(args.word_bank)
    synonyms = humanize.SynonymList(args.synonyms)
    sc = humanize.scan(book, protect, bank, synonyms)
    close = sum(x["close"] for x in sc["expressions"])
    _log(f"Humanizer scan of {where}: {sc['words']:,} words; {len(sc['flagged']):,} of {sc['paragraphs']:,} "
         f"paragraphs flagged; em dashes {sc['dashes']:,} ({sc['dashes_per_1000']} per 1,000 words); "
         f"expressions repeated close together {close:,}; past perfect {sc['past_perfect_per_1000']} per 1,000 "
         f"words; possible tense slips {sc['tense_slips']:,} ({time.time() - t:.0f}s)")
    top = [x for x in sc["expressions"] if x["close"]][:6]
    if top:
        _log("  repeated most: " + ", ".join(f"{x['name']} {x['count']}× ({x['close']} close)" for x in top))
    if len(synonyms):
        _log(f"  your synonym list: {len(synonyms)} word(s) in {synonyms.path.name}")
    changes, model = [], ""
    if args.humanize:
        chapters = None
        if args.ai_chapters:
            wanted = ai_refine.parse_ranges(args.ai_chapters)
            chapters = {ci for ci, ch in enumerate(book.chapters)
                        if ai_refine.chapter_number(ch.name, ci + 1) in wanted}
        if not args.no_synonym_swap:
            swapped = humanize.swap(book, sc, synonyms, chapters)
            changes += swapped
            if swapped:
                _log(f"  swapped from your synonym list (no AI): {len(swapped):,} line(s)")
        if not args.humanize_no_ai:
            cfg = _ai_config(args, cache)
            model = cfg.model
            try:
                found = humanize.rewrite(book, cfg, sc, kinds, protect, bank, project.lang,
                                         flagged_only=args.humanize_lines == "flagged", chapters=chapters,
                                         synonyms=synonyms, log=_log)
            except RuntimeError as e:
                _log(f"Humanizer stopped: {e}")
                found = []
            finally:
                _served(cfg.stats)
            humanize.apply(book, found)
            changes += found
            if found:
                _log(f"  AI rewrite: {sum(c.used for c in found):,} line(s) rewritten, "
                     f"{sum(not c.used for c in found):,} proposal(s) not used (they changed a name, number, "
                     f"term or dialogue)")
    after = humanize.scan(book, protect, bank, synonyms) if any(c.used for c in changes) else None
    paths = humanize.write_scan(sc, out_dir, project.name, changes, after, model)
    if after:
        stem = safe_name(project.name)
        css = Path(args.epub_css).read_text(encoding="utf-8-sig") if args.epub_css else None
        epub = epub_out.write_epub(book, out_dir / f"{stem}_humanized.epub", css, embed_lexend=not args.no_lexend,
                                   credit=args.credit or "", keep_cover_image=not args.no_cover_image,
                                   title=args.epub_title)
        log = humanize.write_changes(changes, out_dir / f"{stem}_humanize_changes.txt", project.name, model, sc,
                                     after)
        _log(f"  after: em dashes {sc['dashes_per_1000']} → {after['dashes_per_1000']} per 1,000 words, flagged "
             f"paragraphs {len(sc['flagged']):,} → {len(after['flagged']):,}")
        print(f"\nHumanized EPUB: {epub}\nChanges:        {log}")
    elif args.humanize:
        _log("  nothing was changed" + (" (dry run)" if args.ai_dry_run else ""))
    print(f"Humanizer report: {paths['html']}\nFlagged lines:    {paths['csv']}")
    _log(f"Finished in {time.time() - t:.0f}s")
    return 0


def _kept_words(project: Project) -> set[str]:
    """Words your romanization list keeps (policy skip): the AI's fixes never translate them on their own."""
    rl = project.romanizations
    return {x for e in (rl.entries if rl else []) if e.policy == "skip"
            for x in [e.romanization, *e.variants] if x.strip()}


def _score(args, project: Project, cache: Cache, out_dir: Path, write_report: bool = True) -> int:
    from . import score
    cfg = _ai_config(args, cache)
    try:
        result = score.run(project, cfg, args.score_percent, args.score_seed, log=_log)
    except RuntimeError as e:
        _log(f"Quality score stopped: {e}")
        return 1
    finally:
        _served(cfg.stats)
    if result.get("dry_run"):
        return 0
    paths = score.write(result, out_dir)
    if "score" in result:
        project.stats["score_summary"] = {"score": result["score"], "grade": result["grade"]}
        print(f"\nQuality score: {result['score']:.0f}/100 ({result['grade']})\nScore report: {paths['html']}")
    return 0


def _ai_config(args, cache: Cache) -> "ai_refine.AIConfig":
    """AI settings shared by the AI review, the glossary fix and the keep/reject filter of candidates."""
    style = Path(args.ai_style).read_text(encoding="utf-8") if args.ai_style else ""
    base_url, api_key = _provider(args)
    profile = _key_profile(args)
    cfg = ai_refine.config_from_env(
        model=args.ai_model or (profile.model if profile and profile.model else None), base_url=base_url, mode=args.ai_mode, unit=args.ai_unit, workers=args.ai_workers,
        max_chars=args.ai_chars, batch_lines=args.ai_batch_lines, context_lines=args.ai_context_lines,
        input_tokens=args.ai_input_tokens, output_tokens=args.ai_output_tokens,
        rpm=args.ai_rpm, tpm=args.ai_tpm, timeout=args.ai_timeout,
        service_tier=_service_tier(args, base_url), flex_fallback=args.ai_flex_fallback, api=args.ai_api,
        verify=False if args.ai_no_verify else None, recall=bool(args.ai_high_recall), delay=args.ai_delay,
        reasoning_effort=args.ai_reasoning,
        max_requests=args.ai_max_requests, focus=args.ai_focus, style_guide=style, prompts_dir=args.prompts_dir,
        temperature=args.ai_temperature, dry_run=args.ai_dry_run, cache_dir=cache.dir("ai"),
        review_copies=args.ai_review_copies, answers=args.ai_answers,
        review_doubtful=args.ai_review_doubtful_chapters)
    cfg.api_key = api_key
    cfg.fallbacks = _fallbacks(args, cfg)
    if args.ai_chapters:
        cfg.chapters = ai_refine.parse_ranges(args.ai_chapters)
    return cfg


def _fallbacks(args, cfg) -> list[dict]:
    """--ai-fallback "KEY", "KEY=MODEL" or "=MODEL" (the main key, another model), in order."""
    out = []
    store = None
    for spec in getattr(args, "ai_fallback", None) or []:
        name, _, model = spec.partition("=")
        name, model = name.strip(), model.strip()
        if not name:
            if not model:
                continue
            out.append({"name": "main key", "base_url": cfg.base_url, "api_key": cfg.api_key, "model": model})
            continue
        store = store or KeyStore(args.keys_file)
        profile = store.get(name)
        if profile is None:
            raise SystemExit(f"Fallback key “{name}” is not saved (saved keys: {', '.join(store.names()) or 'none'}).")
        if not profile.key and profile.needs_key():
            raise SystemExit(f"The saved fallback key “{name}” is empty or was saved on another Windows account or "
                             f"computer - enter it again in the key manager.")
        out.append({"name": profile.name, "base_url": profile.endpoint(), "api_key": profile.key,
                    "model": model or profile.model or cfg.model})
    return out


def _material_summary(st: dict) -> None:
    """What the review of material errors did and cost (also shown in the report header)."""
    reviewed = st.get("lines_ok", 0) + st.get("lines_fix", 0)
    _log(f"  AI review: {reviewed:,} lines reviewed ({st.get('line_cache_hits', 0):,} from the review cache, free), "
         f"{st.get('lines_fix', 0):,} with a material error, {st.get('lines_unreviewed', 0):,} unreviewed"
         + (f", {st['lines_missing']} untranslated sentence(s)" if st.get("lines_missing") else ""))
    _log(f"  findings: {st.get('candidates', 0):,} proposed by the model, {st.get('screened_out', 0):,} dropped by "
         f"the program's rules, {st.get('sent_to_check', 0):,} sent to the second check "
         f"({st.get('check_kept', 0):,} kept, {st.get('check_rejected', 0):,} rejected); "
         f"{st.get('changes_accepted', 0):,} in the report")
    if st.get("program_glossary_fixes"):
        _log(f"  glossary spellings fixed by the program (no AI): {st['program_glossary_fixes']:,} in "
             f"{st.get('lines_program_fix', 0):,} lines")
    calls = st.get("requests_sent", 0)
    chapters = max(1, st.get("chapters", 0))
    if calls:
        _log(f"  requests: {st.get('requests_review', 0):,} review + {st.get('requests_second_check', 0):,} second "
             f"check = {calls:,} sent ({calls / chapters:.1f} per chapter); tokens in {st.get('prompt_tokens', 0):,}"
             f" (cached by the provider {st.get('cached_prompt_tokens', 0):,}), out {st.get('completion_tokens', 0):,}"
             f" (thinking {st.get('reasoning_tokens', 0):,}); "
             f"{st.get('prompt_tokens', 0) // max(1, st.get('lines_sent', 0)):,} input tokens per line sent")
    if st.get("cached"):
        _log(f"  {st['cached']:,} request(s) answered from the answer cache "
             f"(~{st.get('cached_tokens_est', 0):,} input tokens not sent)")
    if st.get("instruction_tokens", 0) < 1024:
        _log(f"  note: the instructions are {st.get('instruction_tokens', 0):,} tokens - OpenAI caches only prompts "
             f"whose shared start is at least 1,024 tokens")


CALL_KINDS = [("ok", "ok"), ("timeout", "timed out"), ("refused", "refused (content)"), ("rate", "rate limited"),
              ("flex_busy", "flex busy"), ("limit", "daily limit / no credit"), ("server", "server errors"),
              ("connection", "connection failed"), ("cut_off", "cut off"), ("error", "other errors")]


def _served(stats: dict) -> None:
    """API calls by result, and which key/model answered when fallbacks were used."""
    calls = {k: stats.get(f"calls_{k}", 0) for k, _ in CALL_KINDS}
    if sum(calls.values()) or stats.get("cached"):
        _log(f"  API calls: {sum(calls.values())} sent" +
             "".join(f", {n} {label}" for (k, label), n in zip(CALL_KINDS, calls.values()) if n) +
             (f"; {stats['cached']} answered from the cache (free)" if stats.get("cached") else ""))
    if stats.get("completion_tokens"):
        thinking = stats.get("reasoning_tokens", 0)
        _log(f"  tokens: {stats.get('prompt_tokens', 0):,} in, {stats['completion_tokens']:,} out" +
             (f" - {thinking:,} of the output ({100 * thinking / stats['completion_tokens']:.0f}%) was the model's "
              f"hidden thinking, billed as output (lower Reasoning on the AI settings tab to cut it)"
              if thinking else ""))
    served = {k.split("::", 1)[1]: v for k, v in stats.items() if k.startswith("served_by::")}
    if len(served) > 1 or stats.get("fallback_requests"):
        why = {k[9:]: v for k, v in stats.items() if k.startswith("fallback_") and k != "fallback_requests"}
        _log("  answered by: " + ", ".join(f"{k} {v}×" for k, v in sorted(served.items(), key=lambda x: -x[1])) +
             ("; fell back because of: " + ", ".join(f"{k} {v}×" for k, v in sorted(why.items())) if why else ""))


# findings the rules are sure about: also given to the AI's second check, which adds the fix if the review missed it
PROMOTED = {"number-conflict", "time-unit", "relative-day", "opposite-meaning", "number-missing",
            "name-substitution", "gender-pronoun", "chapter-number"}


def _hint_codes() -> set[str]:
    """Findings worth showing the AI review as notes: the review's own list of questions of meaning, with the
    numbers check's current code (and without the one that no longer exists)."""
    from .checks.ai_material import SEMANTIC_HINTS
    return (set(SEMANTIC_HINTS) - set(buckets.REMOVED)) | {"number-conflict"}



def _hints(project: Project, issues, codes=None, sure_only: bool = True) -> dict[tuple[str, int], list[str]]:
    """Rule-based findings per aligned line, passed to the AI as hints (and used by --ai-focus flagged).
    codes: only findings with these codes - facts for the second check, so only where the pairing is sure."""
    from .checks.common import pair_conf
    labels = {}
    for ch in project.chapters:
        for k in range(len(ch.pairs)):
            if codes is None or not sure_only or pair_conf(ch, k) >= UNCERTAIN:
                labels[(ch.name, pair_label(ch, k))] = k
    out: dict[tuple[str, int], list[str]] = {}
    for i in issues:
        if i.chapter == "(glossary)" or (codes is not None and i.code not in codes):
            continue
        note = i.message if len(i.message) <= 160 else i.message[:157] + "…"
        first = (i.chapter, i.first_loc or i.loc)            # aggregated findings: loc is a summary
        for chap, loc in [first] + [(e.get("chapter"), e.get("loc")) for e in i.examples]:
            k = labels.get((chap, loc))
            if k is not None and note not in out.setdefault((chap, k), []):
                out[(chap, k)].append(note)
    return out


# findings that compare an English line with "its" source line: wrong where the pairing is a guess
# (who and how many: measured on the benchmarks, softening length findings hid real problems, so they stay)
PAIRING_CODES = {"name-substitution", "wrong-character", "gender-pronoun", "number-missing", "number-conflict",
                 "time-unit", "relative-day", "opposite-meaning"}


def _route_uncertain(project: Project, issues) -> int:
    """A single certain finding of that kind on a pair whose pairing is uncertain (an added or missing line next to
    it) is not reported as certain: it becomes a candidate for the AI keep/reject filter, with the pair as its
    anchor. It keeps the severity it would have, and its message says why. Lowering the severity instead (the old
    way) still counted it."""
    from .checks.common import pair_conf
    where = {}
    for ch in project.chapters:
        if ch.pair_conf:
            for k in range(len(ch.pairs)):
                where[(ch.name, pair_label(ch, k))] = (ch, k, pair_conf(ch, k))
    n = 0
    for i in issues:
        if i.code not in PAIRING_CODES or i.count > 1 or i.examples or buckets.resolve(i) != buckets.CERTAIN:
            continue
        found = where.get((i.chapter, i.loc))
        if found is None or found[2] >= UNCERTAIN:
            continue
        ch, k, _conf = found
        si, ti = ch.pairs[k]
        i.bucket = buckets.CANDIDATE
        i.anchor = {"s": list(si), "t": list(ti), "claim": " ".join(i.message.split())[:200],
                    "kind": buckets.FILTER_KIND.get(i.code, "other")}
        i.message += " (line pairing uncertain here - an added or missing line is next to it; check the " \
                     "neighbouring lines)"
        n += 1
    if n:
        _log(f"  {n} finding(s) are not certain: they sit where the line pairing is uncertain, so they wait for "
             f"the AI keep/reject filter")
    return n


def _restore_word_list(project: Project, data) -> None:
    """The word list learned while pairing, from the alignment cache (None when the cache has none or this build
    cannot read it: the checks then learn it themselves where they need it)."""
    project.word_list = None
    if not data:
        return
    try:
        from .align import WordList
        project.word_list = WordList.from_dict(data)
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        project.word_list = None


def _print_summary(issues, candidates=(), diagnostics=(), dropped=0) -> None:
    c = Counter((i.check, i.severity) for i in issues)
    print(f"\n{'check':<14}{'high':>7}{'medium':>8}{'low':>6}{'info':>6}")
    for key, label in CHECK_LABELS.items():
        row = [c.get((key, s), 0) for s in ("high", "medium", "low", "info")]
        if any(row):
            print(f"{label:<14}{row[0]:>7}{row[1]:>8}{row[2]:>6}{row[3]:>6}")
    if candidates:
        print(f"{len(candidates)} candidate(s) not counted above (unverified: see the Candidates tab)")
    if dropped:
        print(f"{dropped} AI finding(s) raised but not reported (listed in the report's Dropped AI Findings tab)")
    if diagnostics:
        print(f"{len(diagnostics)} diagnostic(s) not counted (the report's Diagnostics tab and diagnostics.csv)")


if __name__ == "__main__":
    raise SystemExit(main())
