"""Turn the window's settings into command-line arguments (kept free of tkinter so it can be tested).

Three actions: build_args (Check tab), build_fix_args (Fix & export tab) and build_score_args (Score tab). They
share the AI settings (AI settings tab) through _ai_args.
"""
from __future__ import annotations

from pathlib import Path

from .paths import report_dir_for, safe_name
from .providers import PROVIDERS


def novel_name(s: dict) -> str:
    """The novel name the run will use: the typed name, else the main file's name."""
    folder = str(s.get("glossarion", "")).strip()
    if folder:
        return s["name"].strip() or Path(folder).name
    main = s["input"].strip() or s["translated"].strip()
    return s["name"].strip() or (Path(main).stem if main else "")


def _exists(label: str, path: str) -> None:
    if path and not Path(path).exists():
        raise ValueError(f"The {label} does not exist: {path}")


def _inputs(s: dict) -> tuple[str, list[str]]:
    """(main file, input arguments) from the Check tab's files."""
    xliff, raw, translated = s["input"].strip(), s["raw"].strip(), s["translated"].strip()
    folder = str(s.get("glossarion", "")).strip()
    if folder:
        _exists("Glossarion folder", folder)
        if not (Path(folder) / "translation_progress.json").is_file():
            raise ValueError(f"No translation_progress.json in the Glossarion folder: {folder}")
        return folder, ["--glossarion", folder]       # used instead of the other files
    for label, path in (("SDLXLIFF", xliff), ("raw file", raw), ("translated file", translated)):
        _exists(label, path)
    if xliff:
        return xliff, [xliff]                          # SDLXLIFF already pairs source and translation
    if translated and raw:
        return translated, ["--source", raw, "--target", translated]
    if translated:
        return translated, [translated]                # translation-only checks
    raise ValueError("Choose the translated file (and the raw file), or an SDLXLIFF.")


ALIGN_CHOICES = {"Content (Recommended)": "content", "Length Only (Legacy)": "length"}
MARK_LEVELS = {"High Only": "high", "High + Medium": "medium"}


def choice(mapping: dict, value, default: str) -> str:
    """The value behind a drop-down label; case does not matter (settings saved by older versions)."""
    text = str(value or "").strip().lower()
    return next((v for k, v in mapping.items() if k.lower() == text), default)


def _glossarion_args(s: dict) -> list[str]:
    """Marking chapters for retranslation in Glossarion - only when ticked (off by default)."""
    if not s.get("glossarion_mark"):
        return []
    if not str(s.get("glossarion", "")).strip():
        raise ValueError("Marking chapters for retranslation needs the Glossarion output folder.")
    level = choice(MARK_LEVELS, s.get("glossarion_level"), "high")
    return ["--glossarion-mark", "--glossarion-mark-level", level]


def build_unmark_args(s: dict) -> list[str]:
    """“Undo NovelQA marks”: put the chapters NovelQA marked in Glossarion back the way they were."""
    folder = str(s.get("glossarion", "")).strip()
    if not folder:
        raise ValueError("Choose the Glossarion output folder first.")
    _exists("Glossarion folder", folder)
    return ["--glossarion-unmark", folder]


def _align_args(s: dict) -> list[str]:
    """--align from the Line pairing drop-down (content is the default and needs no flag)."""
    value = str(s.get("align", "")).strip()
    mode = choice(ALIGN_CHOICES, value, value.split(" ")[0].lower() if value else "content")
    if mode not in ("content", "length"):
        raise ValueError(f"Unknown line pairing “{value}”.")
    return ["--align", mode] if mode != "content" else []


# Advanced tab: the newer safety steps are on by default; switching one off brings back the old behaviour.
# uncertain_apart: places the rules cannot prove are kept apart as candidates (off: --all-findings, every one is
# a finding, like before).
ADVANCED = (("pairing_safety", "--no-pairing-safety", "both"), ("glossary_extras", "--no-glossary-extras", "check"),
            ("emoticon_whitelist", "--no-emoticon-whitelist", "both"), ("fix_check", "--no-fix-check", "fix"),
            ("auto_medium", "--review-medium-mistranslations", "fix"),
            ("uncertain_apart", "--all-findings", "check"))


def _advanced_args(s: dict, step: str) -> list[str]:
    """The flags for the Advanced tab's switches that are off; step is "check" or "fix"."""
    return [flag for key, flag, used in ADVANCED if used in ("both", step) and not s.get(key, True)]


def _ai_args(s: dict, profile, need_key: bool = True) -> list[str]:
    """Provider, key, model and the other AI settings (AI settings tab)."""
    args = []
    provider = profile.provider if profile else s.get("provider", "openai")
    if profile and (profile.key or not profile.needs_key()):
        args += ["--ai-key-profile", profile.name]        # the key itself never goes on the command line
    elif provider in PROVIDERS:
        args += ["--ai-provider", provider]
    unit = str(s.get("unit") or "passage").lower()
    unit = "passage" if unit not in ("passage", "chapter", "line") else unit     # "Legacy" (another build)
    args += ["--ai-model", s["model"].strip() or "gpt-6-luna",
             "--ai-mode", str(s["mode"]).lower(), "--ai-unit", unit,
             "--ai-focus", str(s["focus"]).lower(), "--ai-concurrency", str(s["concurrency"])]
    if provider == "openai" and s["tier"]:
        args += ["--ai-service-tier", str(s["tier"]).lower()]
    reasoning = str(s.get("reasoning") or "").strip().lower()
    if reasoning and reasoning != "model default":
        args += ["--ai-reasoning", reasoning]
    if s["input_tokens"].strip():
        if not s["input_tokens"].strip().isdigit():
            raise ValueError("Input tokens per request must be a whole number.")
        args += ["--ai-input-tokens", s["input_tokens"].strip()]
    for key, flag, label, kind in (("batch_lines", "--ai-batch-lines", "Lines per request", int),
                                   ("output_tokens", "--ai-output-tokens", "Max answer tokens", int),
                                   ("rpm", "--ai-rpm", "Requests per minute", int),
                                   ("delay", "--ai-delay", "Delay between calls", float)):
        value = str(s.get(key, "")).strip()
        if not value:
            continue
        try:
            ok = kind(value) > 0
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f"{label} must be a {'whole ' if kind is int else ''}number above 0 (or blank).")
        args += [flag, value]
    if s.get("recall", False):
        args += ["--ai-high-recall"]
    if s["dry_run"]:
        args += ["--ai-dry-run"]
    elif need_key:
        if profile is None:
            raise ValueError("Choose an API key (AI settings tab, “Manage keys…” to add one), or tick Dry run.")
        if not profile.key and profile.needs_key():
            raise ValueError(f"The saved key “{profile.name}” is empty - enter it again in “Manage keys…”.")
    # the window always uses the review of material errors; the older "every change" review is CLI-only
    # (--ai-answers compact / full), kept for comparisons
    args += _fallback_args(s)
    return args


MAIN_KEY = "(Main Key)"
FALLBACK_ROWS = 3


def _fallback_args(s: dict) -> list[str]:
    """--ai-fallback for each filled row of “If a request fails, try”: a saved key and/or another model."""
    out = []
    for n in range(1, FALLBACK_ROWS + 1):
        key = str(s.get(f"fb{n}_key", "")).strip()
        model = str(s.get(f"fb{n}_model", "")).strip()
        if key.lower() in ("", MAIN_KEY.lower()):
            if model:
                out += ["--ai-fallback", f"={model}"]
        else:
            out += ["--ai-fallback", f"{key}={model}" if model else key]
    return out


def _epub_args(s: dict) -> list[str]:
    """Fixed EPUB options (Fix & export tab)."""
    args = []
    fix_epub = s.get("fix_epub", "").strip()
    if fix_epub:
        _exists("EPUB to fix", fix_epub)
        args += ["--epub-from", fix_epub]
    css = s.get("css", "").strip()
    if css:
        _exists("CSS file", css)
        args += ["--epub-css", css]
    if not s.get("lexend", True):
        args += ["--no-lexend"]
    if not s.get("keep_cover", True):
        args += ["--no-cover-image"]
    if not s.get("drop_copies", True):
        args += ["--keep-copies"]
    if s.get("credit", "").strip():
        args += ["--credit", s["credit"].strip()]
    if s.get("epub_title", "").strip():
        args += ["--epub-title", s["epub_title"].strip()]
    if not s.get("rethink", True):
        args += ["--no-rethink"]
    if s.get("apply_review"):
        args += ["--apply-review-fixes"]
    return args


def _percent(s: dict) -> str:
    value = str(s.get("score_percent", "5")).strip().rstrip("%") or "5"
    try:
        ok = 0 < float(value) <= 100
    except ValueError:
        ok = False
    if not ok:
        raise ValueError("The share of the story to score must be a percentage between 0 and 100.")
    return value


class Arguments(list):
    """Command-line arguments (a plain list) with .notes: things the window should tell the user about how the
    settings were turned into arguments."""

    def __init__(self, items=(), notes=()):
        super().__init__(items)
        self.notes = list(notes)


def _usable(profile) -> bool:
    """A saved key that can be used (a model on this PC needs none)."""
    return profile is not None and bool(profile.key or not profile.needs_key())


def build_args(s: dict, profile=None) -> tuple[list[str], Path]:
    """Check tab: command-line arguments (with .notes, see Arguments) and the report folder.
    profile: the saved API key (keys.KeyProfile) chosen for this run, or None."""
    _main, inputs = _inputs(s)
    name = novel_name(s)
    out = Path(s["out"].strip()) if s["out"].strip() else report_dir_for(name)
    args = inputs + ["--name", name, "-o", str(out)]
    if s["glossary"].strip():
        args += ["-g", s["glossary"].strip()]
    if s["ignore"].strip():
        args += ["--ignore", s["ignore"].strip()]
    if not s["checks"]:
        raise ValueError("Tick at least one check.")
    args += ["--checks", ",".join(s["checks"])] + _align_args(s) + _glossarion_args(s) + _advanced_args(s, "check")
    for field_name, flag in (("ratio_korean", "--ratio-korean"), ("ratio_chinese", "--ratio-chinese"),
                             ("ratio_chinese_traditional", "--ratio-chinese-traditional"),
                             ("ratio_tolerance", "--ratio-tolerance")):
        value = str(s.get(field_name, "")).strip().rstrip("%")
        if value:
            try:
                float(value)
            except ValueError:
                raise ValueError(f"Expected length “{value}” must be a number (percent).") from None
            args += [flag, value]
    reference = s.get("reference", "").strip()
    if reference:
        _exists("better translation", reference)
        args += ["--reference", reference]
        if s.get("use_reference") and s["ai"]:
            args += ["--ai-use-reference"]
    if s["fix_glossary"] and not s["glossary"].strip():
        raise ValueError("Fixing the glossary needs a glossary file.")
    verify = s.get("verify_findings", False)       # the AI keep/reject filter of uncertain findings (candidates)
    with_score = bool(s.get("score_too"))
    notes = []
    if verify and not (s["ai"] or s["fix_glossary"] or with_score) and not s.get("dry_run") and not _usable(profile):
        verify = False                                  # nothing else needs a key: skip the filter, do not fail
        notes.append("AI confirmation skipped: no API key - uncertain findings are listed as unverified candidates "
                     "instead.")
    if s["ai"] or s["fix_glossary"] or verify or with_score:
        args += ["--ai"] if s["ai"] else []
        args += ["--fix-glossary"] if s["fix_glossary"] else []
        if verify:
            args += ["--ai-verify-findings"]
        elif "verify_findings" in s and s["ai"]:
            args += ["--no-ai-verify-findings"]         # the review runs, the filter was switched off
        args += _ai_args(s, profile)
        if s["chapters"].strip():
            args += ["--ai-chapters", s["chapters"].strip()]
    # the Check tab never changes the book: fixing is only done from the Fix & export tab
    if with_score:
        args += ["--score", "--score-percent", _percent(s)]
    return Arguments(args, notes), out


def build_fix_args(s: dict, profile=None) -> tuple[list[str], Path, Path]:
    """Fix & export tab: (arguments, output folder, changes file). Uses the Check tab's files and novel name;
    the fixes come from the AI review saved in the novel's report folder (or the chosen review file)."""
    fix_epub = s.get("fix_epub", "").strip()
    try:
        main, inputs = _inputs(s)
    except ValueError:
        if not fix_epub:
            raise ValueError("Choose the EPUB to fix (or the translated file / SDLXLIFF on the Check tab).") from None
        _exists("EPUB to fix", fix_epub)
        main, inputs = fix_epub, [fix_epub]
    name = novel_name(s) or Path(main).stem
    out = Path(s["out"].strip()) if s["out"].strip() else report_dir_for(name)
    review = s.get("fix_review", "").strip()
    if review:
        _exists("AI review", review)
    else:
        found = out / "ai_review.jsonl"
        if not found.exists():
            raise ValueError(f"No AI review found for “{name}” ({found}). Run the AI review on the Check tab "
                             "first, or choose the review file (ai_review.jsonl).")
        review = str(found)
    args = inputs + ["--name", name, "-o", str(out), "--checks", "none", "--apply-fixes", review] + _align_args(s)
    if s["glossary"].strip():
        args += ["-g", s["glossary"].strip()]
    args += _epub_args(s) + _advanced_args(s, "fix")
    if s.get("rethink", True):
        args += _ai_args(s, profile)
    return args, out, out / f"{safe_name(name)}_changes.txt"


HUMANIZE_LINES = {"Flagged by the Scan (Cheaper)": "flagged", "Every Line": "all"}
HUMANIZE_KINDS = (("hz_dashes", "dashes"), ("hz_repeats", "repeats"), ("hz_tense", "tense"), ("hz_style", "style"))


def build_humanize_args(s: dict, profile=None, scan_only: bool = False) -> tuple[list[str], Path, Path]:
    """Humanize tab: (arguments, output folder, humanizer page). The book is the one chosen on the tab, else
    the fixed EPUB from Fix & export, else the translation on the Check tab."""
    name = novel_name(s)
    chosen = str(s.get("humanize_file", "")).strip()
    if chosen:
        _exists("book to humanize", chosen)
        name = s["name"].strip() or Path(chosen).stem
    out = Path(s["out"].strip()) if s["out"].strip() else report_dir_for(name or "novel")
    fixed = out / f"{safe_name(name)}_fixed.epub" if name else None
    if chosen:
        inputs = [chosen]
    elif fixed is not None and fixed.exists():
        inputs = [str(fixed)]
    elif str(s.get("glossarion", "")).strip():
        inputs = _inputs(s)[1]
    elif s["translated"].strip():
        _exists("translated file", s["translated"].strip())
        inputs = [s["translated"].strip()]
    elif s["input"].strip():
        _exists("SDLXLIFF", s["input"].strip())
        inputs = [s["input"].strip()]
    else:
        raise ValueError("Choose the book to humanize (or the translated file on the Check tab).")
    kinds = [k for key, k in HUMANIZE_KINDS if s.get(key, True)]
    if not kinds:
        raise ValueError("Tick at least one thing to work on.")
    lines = choice(HUMANIZE_LINES, s.get("hz_lines"), "flagged")
    args = inputs + ["--name", name or Path(inputs[-1]).stem, "-o", str(out),
                     "--humanize-scan" if scan_only else "--humanize", "--humanize-fix", ",".join(kinds),
                     "--humanize-lines", lines]
    if s["glossary"].strip():
        _exists("glossary", s["glossary"].strip())
        args += ["-g", s["glossary"].strip()]
    if not s.get("hz_word_bank", True):
        args += ["--no-word-bank"]
    if not s.get("hz_swap", True):
        args += ["--no-synonym-swap"]
    css = s.get("css", "").strip()
    if css:
        _exists("CSS file", css)
        args += ["--epub-css", css]
    if not s.get("lexend", True):
        args += ["--no-lexend"]
    if not s.get("keep_cover", True):
        args += ["--no-cover-image"]
    if s.get("credit", "").strip():
        args += ["--credit", s["credit"].strip()]
    if s.get("epub_title", "").strip():
        args += ["--epub-title", s["epub_title"].strip()]
    if not scan_only:
        if str(s.get("hz_chapters", "")).strip():
            args += ["--ai-chapters", s["hz_chapters"].strip()]
        if s.get("hz_ai", True):
            args += _ai_args(s, profile)
        else:
            args += ["--humanize-no-ai"]
            if not s.get("hz_swap", True):
                raise ValueError("Tick “Swap repeats from my synonym list” or “Rewrite with AI”.")
    return args, out, out / "humanize.html"


def build_score_args(s: dict, profile=None) -> tuple[list[str], Path, Path]:
    """Score tab: (arguments, output folder, score page). Works for any novel, with or without the raw text."""
    book, raw = s.get("score_file", "").strip(), s.get("score_raw", "").strip()
    if not book:
        raise ValueError("Choose the translated novel to score (EPUB, TXT or a folder of chapters).")
    _exists("novel to score", book)
    _exists("raw file", raw)
    name = s.get("score_name", "").strip() or Path(book).stem
    out = report_dir_for(name)
    inputs = ["--source", raw, "--target", book] if raw else [book]
    args = inputs + ["--name", name, "-o", str(out), "--score-only", "--score-percent", _percent(s)]
    args += _ai_args(s, profile)
    return args, out, out / "score.html"


GLOSSARY_SCOPES = {"Every Entry with a Non-English Word (Thorough)": "thorough", "Only Clearly Romanized Entries": "romanized"}


def build_glossary_fix_args(s: dict, profile=None, scan_only: bool = False, detect: bool = False) -> tuple[list[str], Path, Path]:
    """Glossary tab: (arguments, output folder, changes file). Works on a glossary file alone, before the novel is
    translated. scan_only: only count what would be sent (no key, nothing sent)."""
    path = str(s.get("gfix_file", "")).strip() or str(s.get("glossary", "")).strip()
    if not path:
        raise ValueError("Choose the glossary file (or the Glossary on the Check tab).")
    _exists("glossary", path)
    out = Path(s["out"].strip()) if str(s.get("out", "")).strip() else report_dir_for(Path(path).stem + " glossary")
    args = ["--fix-glossary-file", path, "-o", str(out),
            "--glossary-scope", choice(GLOSSARY_SCOPES, s.get("gfix_scope"), "thorough"),
            "--glossary-places", "keep" if s.get("gfix_places", False) else "translate",
            "--glossary-people", "titles" if s.get("gfix_people", True) else "none"]
    raw = str(s.get("gfix_raw", "")).strip()
    if raw:
        _exists("raw novel", raw)
        if not scan_only:
            args += ["--glossary-raw", raw]
    if detect:
        args += ["--glossary-detect", "all" if s.get("gfix_detect_all", True) else "candidates",
                 "--glossary-passes", str(max(1, min(5, int(s.get("gfix_passes", 1) or 1))))]
        if s.get("gfix_learn", True):
            args.append("--glossary-learn")
        if s.get("gfix_meaning", False):
            args.append("--glossary-meaning")
    if scan_only:
        args += _ai_args(dict(s, dry_run=True), profile, need_key=False)
    else:
        args += _ai_args(s, profile)
    return args, out, out / "glossary_changes.csv"
