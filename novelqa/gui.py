"""Desktop window for novelqa (what the Windows .exe opens on double-click).

Fills in the same options as the command line, runs the checks in the background, streams the log and
opens the report when it is done. Settings are remembered between runs. API keys live in the key manager
(keys.py): several named keys, and the window remembers which key each novel uses.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import __version__, library, prompts
from .checks import RULE_CHECKS, ai_refine
from .appargs import ALIGN_CHOICES, GLOSSARY_SCOPES, FALLBACK_ROWS, HUMANIZE_LINES, MAIN_KEY, MARK_LEVELS, build_args, \
    build_fix_args, build_glossary_fix_args, build_humanize_args, build_score_args, build_unmark_args, novel_name
from .keys import PROVIDER_CHOICES, KeyProfile, KeyStore, encryption_available
from .runner import Job
from .providers import PROVIDERS
from .paths import data_dir, report_dir_for

CHECK_LABELS = {"glossary": "Glossary", "romanization": "Romanization", "consistency": "Terminology",
                "compression": "Compression", "refine": "Refining", "artifacts": "AI Artifacts",
                "structure": "Chapter Structure"}
REASONING = ["Model Default", "None", "Minimal", "Low", "Medium", "High", "Xhigh", "Max"]
MODES, UNITS, FOCUS = ["Careful", "Fast"], ["Passage", "Chapter", "Line"], ["All", "Flagged"]
TIERS = [t.capitalize() for t in ai_refine.SERVICE_TIERS]
DEFAULTS = {
    "raw": "", "translated": "", "input": "", "glossary": "", "name": "", "out": "", "ignore": "",
    "glossarion": "", "library": "", "glossarion_mark": False, "glossarion_level": "High Only",
    "fix_glossary": False, "verify_findings": True,
    "ratio_korean": "229", "ratio_chinese": "250", "ratio_chinese_traditional": "250", "ratio_tolerance": "20",
    "checks": list(RULE_CHECKS), "ai": False, "provider": "openai", "model": "gpt-6-luna", "tier": "Flex",
    "align": "Content (Recommended)", "mode": "Careful", "unit": "Passage",
    "fb1_key": "", "fb1_model": "", "fb2_key": "", "fb2_model": "", "fb3_key": "", "fb3_model": "", "reasoning": "Low", "chapters": "", "focus": "All",
    "input_tokens": "", "concurrency": 4, "dry_run": True, "key_profile": "",
    "reference": "", "use_reference": True, "fix_after": False, "score_too": False,
    "fix_epub": "", "fix_review": "", "rethink": True, "css": "", "lexend": True, "keep_cover": True,
    "drop_copies": True, "apply_review": False, "credit": "", "epub_title": "", "score_file": "", "score_raw": "", "score_name": "",
    "score_percent": "5", "batch_lines": "", "output_tokens": "", "delay": "", "rpm": "",
    "humanize_file": "", "hz_dashes": True, "hz_repeats": True, "hz_tense": True, "hz_style": True,
    "hz_lines": "Flagged by the Scan (Cheaper)", "hz_word_bank": True, "hz_swap": True, "hz_ai": True,
    "hz_chapters": "",
    "pairing_safety": True, "glossary_extras": True, "emoticon_whitelist": True, "fix_check": True,
    "auto_medium": True, "uncertain_apart": True, "recall": True,
    "gfix_file": "", "gfix_raw": "", "gfix_scope": "Every Entry with a Non-English Word (Thorough)", "gfix_places": False, "gfix_people": True, "gfix_detect_all": True, "gfix_passes": "1", "gfix_learn": True, "gfix_meaning": False,
}
RECOMMENDED = {"align": "Content (Recommended)", "pairing_safety": True, "uncertain_apart": True,
               "glossary_extras": True, "emoticon_whitelist": True, "fix_check": True, "auto_medium": True,
               "recall": True}


# Grayish-black background with grayish-white text, easy on the eyes. One palette for the whole window.
COLORS = {
    "bg": "#2b2b2b",        # window
    "field": "#353535",     # entries, text boxes, lists
    "button": "#3c3c3c",
    "hover": "#474747",
    "pressed": "#525252",
    "border": "#4a4a4a",
    "fg": "#d6d6d6",        # text
    "muted": "#8e8e8e",     # disabled text
    "accent": "#5d7398",    # selection, progress bar
}


def apply_theme(root: tk.Tk) -> None:
    """Dark ttk theme. 'clam' is used on every platform because the native Windows theme ignores colours."""
    c = COLORS
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        return
    root.configure(background=c["bg"])
    style.configure(".", background=c["bg"], foreground=c["fg"], fieldbackground=c["field"],
                    bordercolor=c["border"], lightcolor=c["bg"], darkcolor=c["bg"], troughcolor=c["field"],
                    selectbackground=c["accent"], selectforeground=c["fg"], insertcolor=c["fg"],
                    focuscolor=c["border"], arrowcolor=c["fg"])
    style.map(".", foreground=[("disabled", c["muted"])], background=[("disabled", c["bg"])])
    style.configure("TButton", background=c["button"], lightcolor=c["button"], darkcolor=c["button"],
                    padding=(10, 4))
    style.map("TButton", background=[("disabled", c["bg"]), ("pressed", c["pressed"]), ("active", c["hover"])],
              lightcolor=[("pressed", c["pressed"]), ("active", c["hover"])],
              darkcolor=[("pressed", c["pressed"]), ("active", c["hover"])])
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, fieldbackground=c["field"], foreground=c["fg"], background=c["button"],
                        lightcolor=c["field"], darkcolor=c["field"], arrowcolor=c["fg"], insertcolor=c["fg"])
        style.map(name, fieldbackground=[("disabled", c["bg"]), ("readonly", c["field"])],
                  foreground=[("disabled", c["muted"])], bordercolor=[("focus", c["accent"])],
                  background=[("active", c["hover"]), ("pressed", c["pressed"])],
                  selectbackground=[("readonly", c["field"])], selectforeground=[("readonly", c["fg"])])
    style.configure("TCheckbutton", indicatorbackground=c["field"], indicatorforeground=c["fg"],
                    upperbordercolor=c["border"], lowerbordercolor=c["border"])
    style.map("TCheckbutton", background=[("active", c["bg"])],
              indicatorbackground=[("disabled", c["bg"]), ("pressed", c["hover"]), ("active", c["hover"])])
    style.configure("TLabelframe", bordercolor=c["border"])
    style.configure("TLabelframe.Label", foreground=c["fg"])
    style.configure("TNotebook", bordercolor=c["border"], tabmargins=(2, 4, 2, 0))
    style.configure("TNotebook.Tab", background=c["button"], foreground=c["muted"], bordercolor=c["border"],
                    lightcolor=c["button"], padding=(14, 5))
    style.map("TNotebook.Tab", background=[("selected", c["bg"]), ("active", c["hover"])],
              foreground=[("selected", c["fg"]), ("active", c["fg"])],
              lightcolor=[("selected", c["bg"])])
    style.configure("TProgressbar", background=c["accent"], troughcolor=c["field"], bordercolor=c["border"],
                    lightcolor=c["accent"], darkcolor=c["accent"])
    style.configure("Treeview", background=c["field"], fieldbackground=c["field"], foreground=c["fg"],
                    bordercolor=c["border"], lightcolor=c["field"], darkcolor=c["field"], rowheight=24)
    style.map("Treeview", background=[("selected", c["accent"])], foreground=[("selected", c["fg"])])
    style.configure("Treeview.Heading", background=c["button"], foreground=c["fg"], bordercolor=c["border"],
                    lightcolor=c["button"], darkcolor=c["button"], relief="flat", padding=(6, 4))
    style.map("Treeview.Heading", background=[("active", c["hover"])])
    style.configure("TScrollbar", background=c["button"], troughcolor=c["bg"], bordercolor=c["bg"],
                    arrowcolor=c["fg"], lightcolor=c["button"], darkcolor=c["button"])
    style.map("TScrollbar", background=[("active", c["hover"]), ("pressed", c["pressed"])])
    # the drop-down list of a combobox is a plain tk Listbox
    for opt, value in (("background", c["field"]), ("foreground", c["fg"]),
                       ("selectBackground", c["accent"]), ("selectForeground", c["fg"])):
        root.option_add(f"*TCombobox*Listbox.{opt}", value)


def dark_title_bar(root: tk.Tk) -> None:
    """Ask Windows 10/11 for a dark title bar (ignored elsewhere or on older Windows)."""
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        on = ctypes.c_int(1)
        for attribute in (20, 19):                    # DWMWA_USE_IMMERSIVE_DARK_MODE (newer, older builds)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(on),
                                                          ctypes.sizeof(on)) == 0:
                break
    except (AttributeError, OSError):
        pass


class TextBox(tk.Text):
    """Text widget with a themed scrollbar (like ScrolledText, whose scrollbar stays light on Windows)."""

    def __init__(self, master=None, **kw):
        c = COLORS
        self.frame = ttk.Frame(master)
        bar = ttk.Scrollbar(self.frame, orient="vertical")
        kw = dict(dict(background=c["field"], foreground=c["fg"], insertbackground=c["fg"],
                       selectbackground=c["accent"], selectforeground=c["fg"], relief="flat", borderwidth=0,
                       highlightthickness=1, highlightbackground=c["border"], highlightcolor=c["accent"],
                       padx=6, pady=4), **kw)
        super().__init__(self.frame, yscrollcommand=bar.set, **kw)
        bar.configure(command=self.yview)
        bar.pack(side="right", fill="y")
        self.pack(side="left", fill="both", expand=True)
        # place the frame, not the text, when the box is packed or gridded
        geometry = (vars(tk.Pack).keys() | vars(tk.Grid).keys() | vars(tk.Place).keys()) - vars(tk.Text).keys()
        for m in geometry:
            if not m.startswith("_") and m not in ("config", "configure"):
                setattr(self, m, getattr(self.frame, m))


def settings_path() -> Path:
    return data_dir() / "settings.json"


def title_widgets(widget) -> None:
    """Title Case for the labels, buttons, checkboxes and frame titles under `widget`. Notes (muted or wrapped
    text) and sentences stay as they are."""
    from .titlecase import title
    for w in widget.winfo_children():
        title_widgets(w)
        if w.winfo_class() not in ("TLabel", "TButton", "TCheckbutton", "TRadiobutton", "TLabelframe"):
            continue
        try:
            text = str(w.cget("text"))
            plain = text.replace("e.g. ", "").replace("i.e. ", "")
            if not text or len(text) > 110 or ". " in plain or plain.endswith("."):
                continue
            if w.winfo_class() == "TLabel" and (str(w.cget("wraplength")) not in ("", "0") or
                                                str(w.cget("foreground")) == COLORS["muted"]):
                continue
            w.configure(text=title(text))
        except tk.TclError:
            continue


def load_settings() -> dict:
    data = dict(DEFAULTS)
    try:
        data.update(json.loads(settings_path().read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass
    if str(data.get("unit", "")).strip().lower() == "legacy":
        data["unit"] = "Passage"                     # saved by a build that called the passage review "Legacy"
    for key, labels in (("align", ALIGN_CHOICES), ("glossarion_level", MARK_LEVELS), ("hz_lines", HUMANIZE_LINES),
                        ("reasoning", REASONING), ("mode", MODES), ("unit", UNITS),
                        ("focus", FOCUS), ("tier", TIERS),
                        *((f"fb{n}_key", [MAIN_KEY]) for n in range(1, FALLBACK_ROWS + 1))):
        value = str(data.get(key, ""))
        data[key] = next((label for label in labels if label.lower() == value.lower()), value)
    # checks added after the settings were saved start ticked (they are new, not switched off by you)
    known = data.get("checks_known") or ["glossary", "romanization", "consistency", "compression", "refine",
                                          "artifacts"]
    data["checks"] = list(data.get("checks") or []) + [c for c in RULE_CHECKS if c not in known
                                                         and c not in (data.get("checks") or [])]
    return data


def open_path(path: Path) -> None:
    if sys.platform.startswith("win"):
        os.startfile(str(path))                       # noqa: S606 - opens the user's own file
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        webbrowser.open(path.resolve().as_uri())


class App:
    STRINGS = ("raw", "translated", "input", "glossarion", "library", "glossarion_level", "glossary", "name", "out", "ignore", "provider", "model", "tier",
               "align", "mode", "unit", "reasoning", "fb1_key", "fb1_model", "fb2_key", "fb2_model", "fb3_key",
               "fb3_model", "ratio_korean", "ratio_chinese", "ratio_chinese_traditional",
               "ratio_tolerance", "chapters", "focus", "input_tokens", "key_profile", "reference", "fix_epub",
               "fix_review", "css", "credit", "epub_title", "score_file", "score_raw", "score_name", "score_percent",
               "batch_lines", "output_tokens", "delay", "rpm", "humanize_file", "hz_lines", "hz_chapters", "gfix_file", "gfix_raw", "gfix_scope", "gfix_passes")
    FLAGS = ("ai", "dry_run", "fix_glossary", "verify_findings", "use_reference", "fix_after", "score_too",
             "rethink", "lexend", "keep_cover", "drop_copies", "apply_review", "glossarion_mark", "hz_dashes",
             "hz_repeats", "hz_tense", "hz_style", "hz_word_bank", "hz_swap", "hz_ai", "pairing_safety",
             "glossary_extras", "emoticon_whitelist", "fix_check", "auto_medium", "uncertain_apart", "recall", "gfix_places",
             "gfix_people", "gfix_detect_all", "gfix_learn", "gfix_meaning")

    def __init__(self, root: tk.Tk):
        self.root = root
        self.q: queue.Queue = queue.Queue()
        self.running = False
        self.report: Path | None = None
        self.folder: Path | None = None
        s = load_settings()
        root.title(f"NovelQA {__version__} — Translation Checker")
        root.minsize(780, 660)

        self.v = {k: tk.StringVar(value=str(s[k])) for k in self.STRINGS}
        self.v["concurrency"] = tk.IntVar(value=int(s["concurrency"]))
        self.b = {k: tk.BooleanVar(value=bool(s[k])) for k in self.FLAGS}
        self.ai, self.dry = self.b["ai"], self.b["dry_run"]
        self.fix_glossary, self.verify_findings = self.b["fix_glossary"], self.b["verify_findings"]
        self.checks = {c: tk.BooleanVar(value=c in s["checks"]) for c in RULE_CHECKS}
        self.keys = KeyStore()
        self._migrate_key(s)
        if self.v["key_profile"].get() not in self.keys.profiles:
            self.v["key_profile"].set(next(iter(self.keys.names()), ""))

        tabs = ttk.Notebook(root)
        tabs.pack(fill="both", expand=False)
        self.buttons = []
        for title, build in (("Check", self._build_check), ("Glossary", self._build_glossary), ("Fix & Export", self._build_fix),
                             ("Humanize", self._build_humanize), ("Score", self._build_score),
                             ("AI Settings", self._build_ai), ("Advanced", self._build_advanced),
                             ("Prompts", self._build_prompts)):
            tab = ttk.Frame(tabs, padding=10)
            tabs.add(tab, text=title)
            tab.columnconfigure(0, weight=1)
            build(tab)

        bottom = ttk.Frame(root, padding=(10, 0, 10, 10))
        bottom.pack(fill="both", expand=True)
        bottom.columnconfigure(0, weight=1)
        bottom.rowconfigure(1, weight=1)
        bar = ttk.Frame(bottom)
        bar.grid(row=0, column=0, sticky="ew", pady=(6, 4))
        self.report_btn = ttk.Button(bar, text="Open result", command=self.open_report, state="disabled")
        self.report_btn.pack(side="left")
        self.folder_btn = ttk.Button(bar, text="Open folder", command=self.open_folder, state="disabled")
        self.folder_btn.pack(side="left", padx=6)
        self.stop_btn = ttk.Button(bar, text="■ Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=(12, 6))
        self.progress = ttk.Progressbar(bar, mode="determinate", length=220, maximum=100)
        self.progress.pack(side="right")
        self.status = ttk.Label(bar, text="", foreground=COLORS["muted"])
        self.status.pack(side="right", padx=8)
        self.job: Job | None = None
        self.stage = None
        self.log = TextBox(bottom, height=9, wrap="word", state="disabled",
                           font=("Consolas", 10) if sys.platform.startswith("win") else ("Courier", 10))
        self.log.grid(row=1, column=0, sticky="nsew")
        self._write("Check: pick the raw and translated files (or an SDLXLIFF) and the glossary, then press Run checks.\n"
                    "Checks only write the report; nothing is changed until you use the Fix & export tab.\n")
        self._profile_chosen(set_model=False)
        title_widgets(root)
        for field_name in ("name", "input", "translated", "glossarion"):
            self.v[field_name].trace_add("write", lambda *_: self._novel_changed())
        self._hint_job = None
        self.v["glossarion"].trace_add("write", lambda *_: self._hint_later())
        self._update_hint()
        root.after(100, self._poll)

    def _action(self, parent, text, kind):
        btn = ttk.Button(parent, text=text, command=lambda: self.start(kind))
        self.buttons.append(btn)
        return btn

    def _note(self, parent, text, row, columnspan=3):
        ttk.Label(parent, text=text, wraplength=820, justify="left", foreground=COLORS["muted"]).grid(
            row=row, column=0, columnspan=columnspan, sticky="w", padx=6, pady=(0, 6))

    # ---- Check tab
    def _build_check(self, tab) -> None:
        pad = {"padx": 6, "pady": 3}
        lib = ttk.Frame(tab)
        lib.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(lib, text="Pick a novel from my Glossarion folder…", command=self.open_library).pack(side="left")
        self.novel_hint = ttk.Label(lib, text="", foreground=COLORS["muted"])
        self.novel_hint.pack(side="left", padx=10)
        files = ttk.LabelFrame(tab, text="Files", padding=8)
        files.grid(row=1, column=0, sticky="ew")
        files.columnconfigure(1, weight=1)
        books = [("Books", "*.epub *.txt *.html *.xhtml"), ("All files", "*.*")]
        self._path_row(files, 0, "Raw (source) - EPUB, TXT or folder", "raw", file=True, folder=True, types=books)
        self._path_row(files, 1, "Translated - EPUB, TXT or folder", "translated", file=True, folder=True,
                       types=books)
        self._path_row(files, 2, "SDLXLIFF (optional, used instead of the two above)", "input", file=True,
                       folder=True, types=[("SDLXLIFF / zip", "*.zip *.sdlxliff *.xliff *.xlf"), ("All files", "*.*")])
        self._path_row(files, 3, "Glossarion output folder (optional, used instead of the files above)",
                       "glossarion", folder=True)
        mark = ttk.Frame(files)
        mark.grid(row=4, column=0, columnspan=3, sticky="w", padx=6)
        ttk.Checkbutton(mark, text="Mark chapters with serious problems for retranslation in Glossarion",
                        variable=self.b["glossarion_mark"]).pack(side="left")
        ttk.Combobox(mark, textvariable=self.v["glossarion_level"], values=list(MARK_LEVELS), state="readonly",
                     width=13).pack(side="left", padx=6)
        undo = ttk.Button(mark, text="Undo NovelQA marks", command=lambda: self.start("unmark"))
        undo.pack(side="left", padx=6)
        self.buttons.append(undo)
        ttk.Label(files, text="Off unless ticked. Either way glossarion_marks.txt lists the chapters; when ticked, "
                              "translation_progress.json is backed up first and only completed chapters become "
                              "qa_failed. Close Glossarion first.", foreground=COLORS["muted"], wraplength=820,
                  justify="left").grid(row=5, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 4))
        self._path_row(files, 6, "Glossary (optional)", "glossary", file=True,
                       types=[("Glossary", "*.csv *.tsv *.txt *.json"), ("All files", "*.*")])
        self._path_row(files, 7, "Better translation to compare with (optional)", "reference", file=True,
                       folder=True, types=books)
        ttk.Label(files, text="Novel name").grid(row=8, column=0, sticky="w", **pad)
        ttk.Entry(files, textvariable=self.v["name"]).grid(row=8, column=1, sticky="ew", **pad)
        self._path_row(files, 9, "Report folder (blank = reports\\<novel name> next to NovelQA)", "out",
                       folder=True)
        self._path_row(files, 10, "Ignore list (optional)", "ignore", file=True,
                       types=[("Text", "*.txt"), ("All files", "*.*")])
        lists = ttk.Frame(files)
        lists.grid(row=11, column=0, columnspan=3, sticky="w", padx=6, pady=(4, 0))
        ttk.Button(lists, text="Edit my romanization list…", command=self.open_roman_list).pack(side="left")
        ttk.Button(lists, text="Add a keep list…", command=self.add_keep_list).pack(side="left", padx=(6, 0))
        ttk.Button(lists, text="Edit emoticon whitelist…", command=self.open_emoticons).pack(side="left",
                                                                                         padx=(6, 0))
        ttk.Label(lists, text="the report's Keep buttons add to your list", foreground=COLORS["muted"]).pack(
            side="left", padx=8)

        chk = ttk.LabelFrame(tab, text="Checks", padding=8)
        chk.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        per_row = 4
        for i, c in enumerate(RULE_CHECKS):
            ttk.Checkbutton(chk, text=CHECK_LABELS.get(c, c), variable=self.checks[c]).grid(
                row=i // per_row, column=i % per_row, padx=8, sticky="w")
        rows = (len(RULE_CHECKS) + per_row - 1) // per_row
        ratios = ttk.Frame(chk)
        ratios.grid(row=rows, column=0, columnspan=per_row, sticky="w", pady=(6, 0))
        ttk.Label(ratios, text="Expected length (translated ÷ raw characters):").pack(side="left", padx=(8, 4))
        for label, key in (("Korean %", "ratio_korean"), ("Chinese %", "ratio_chinese"),
                           ("Trad. Chinese %", "ratio_chinese_traditional"), ("± %", "ratio_tolerance")):
            ttk.Label(ratios, text=label).pack(side="left", padx=(8, 3))
            ttk.Entry(ratios, textvariable=self.v[key], width=5).pack(side="left")
        self.advanced_hint = ttk.Label(chk, text="", foreground=COLORS["muted"])
        self.advanced_hint.grid(row=rows + 1, column=0, columnspan=per_row, sticky="w", padx=8, pady=(6, 0))

        ai = ttk.LabelFrame(tab, text="AI steps (key and model on the AI settings tab)", padding=8)
        ai.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        for col in (0, 1):
            ai.columnconfigure(col, weight=1)
        toggles = [("Run AI review of the translation", "ai"),
                   ("Let AI confirm uncertain findings (keep or reject only; runs with the review)",
                    "verify_findings"),
                   ("Fix romanized glossary terms (names are kept)", "fix_glossary"),
                   ("AI review uses the better translation as a reference", "use_reference"),
                   ("Also score the translation quality (Score tab: share of the story)", "score_too")]
        for n, (text, key) in enumerate(toggles):
            ttk.Checkbutton(ai, text=text, variable=self.b[key]).grid(row=n // 2, column=n % 2, sticky="w", **pad)
        opts = ttk.Frame(ai)
        opts.grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(opts, text="Chapters (e.g. 1-5, blank = all)").pack(side="left", padx=6)
        ttk.Entry(opts, textvariable=self.v["chapters"], width=12).pack(side="left")
        ttk.Label(opts, text="Lines").pack(side="left", padx=(16, 6))
        ttk.Combobox(opts, textvariable=self.v["focus"], values=FOCUS, state="readonly",
                     width=9).pack(side="left")
        ttk.Checkbutton(opts, text="Dry run (send nothing)", variable=self.dry).pack(side="left", padx=16)
        bar = ttk.Frame(tab)
        bar.grid(row=4, column=0, sticky="w", pady=(10, 0))
        self._action(bar, "▶ Run checks", "check").pack(side="left")

    # ---- Glossary tab
    def _build_glossary(self, tab) -> None:
        pad = {"padx": 6, "pady": 3}
        box = ttk.LabelFrame(tab, text="Fix the romanizations in a glossary (before you translate)", padding=8)
        box.grid(row=0, column=0, sticky="ew")
        box.columnconfigure(1, weight=1)
        self._note(box, "Murim / wuxia / xianxia glossaries are full of romanized terms (Cheongryong Geommun, Geomma). "
                        "The AI translates them - techniques, sects, ranks, items, realms and the titles of characters "
                        "(Geomma = Sword Demon) - and leaves people's names. The glossary alone is enough and your file is "
                        "never changed. Give the raw novel too and the AI also sees each entry in use (two short lines "
                        "from the raw and how often it appears): that tells a name from a title or an ordinary word "
                        "even without the Hanja. The review window lets you tick, edit and save.", 0)
        self._path_row(box, 1, "Glossary file (blank = the Glossary on the Check tab)", "gfix_file", file=True,
                       types=[("Glossary", "*.csv *.tsv *.txt *.json"), ("All files", "*.*")])
        self._path_row(box, 2, "Raw novel for context (optional: EPUB, TXT or folder)", "gfix_raw", file=True,
                       folder=True, types=[("Books", "*.epub *.txt *.html *.xhtml"), ("All files", "*.*")])
        ttk.Label(box, text="Look at").grid(row=3, column=0, sticky="w", **pad)
        ttk.Combobox(box, textvariable=self.v["gfix_scope"], values=list(GLOSSARY_SCOPES), state="readonly",
                     width=44).grid(row=3, column=1, sticky="w", **pad)
        ttk.Checkbutton(box, text="Keep the name of a place romanized (Hwangdeok County); off = places are translated too",
                        variable=self.b["gfix_places"]).grid(row=4, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(box, text="Also translate titles and nicknames among the characters (Geomma = Sword Demon); "
                                  "names stay", variable=self.b["gfix_people"]).grid(row=5, column=0, columnspan=3,
                                                                                    sticky="w", **pad)
        ttk.Checkbutton(box, text="Detect with AI: read every entry of the glossary (off = only the entries the scanner flags). "
                                  "Detection lists the problems and why; it fixes nothing", variable=self.b["gfix_detect_all"]
                        ).grid(row=6, column=0, columnspan=3, sticky="w", **pad)
        passes = ttk.Frame(box)
        passes.grid(row=7, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(passes, text="Detect passes").pack(side="left")
        ttk.Combobox(passes, textvariable=self.v["gfix_passes"], values=["1", "2", "3"], state="readonly",
                     width=3).pack(side="left", padx=6)
        ttk.Label(passes, foreground=COLORS["muted"], text="a cheap model read 2-3 times (in a different order each time) "
                  "finds more than once; the cost is per pass").pack(side="left")
        ttk.Checkbutton(box, text="Remember what Detect finds: add the romanizations to my known list, so later glossaries and "
                                  "the Romanization check catch them too", variable=self.b["gfix_learn"]
                        ).grid(row=8, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(box, text="Also ask about mistranslations and wrong entry types (unreliable without the Hanja, costs more; "
                                  "off = romanizations only)", variable=self.b["gfix_meaning"]
                        ).grid(row=9, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(box, text="Dry run (send nothing, show how many entries and requests)",
                        variable=self.dry).grid(row=10, column=0, columnspan=3, sticky="w", **pad)
        bar = ttk.Frame(tab)
        bar.grid(row=1, column=0, sticky="w", pady=(10, 0))
        self._action(bar, "🔍 Scan only (free)", "gfix_scan").pack(side="left")
        self._action(bar, "🔎 Detect with AI (no fixes)", "gdetect").pack(side="left", padx=8)
        self._action(bar, "▶ Fix with AI", "gfix").pack(side="left")
        ttk.Button(bar, text="Review the last result…", command=self.review_glossary).pack(side="left")
        ttk.Button(bar, text="Add the found romanizations to my list", command=self.add_found_romanizations
                   ).pack(side="left", padx=8)

    def review_glossary(self, folder=None) -> None:
        from .gui_glossary import ReviewWindow
        from .glossary_fixer import PROPOSALS
        try:
            args, out, _ = build_glossary_fix_args(self._settings(), self.profile(), scan_only=True)
        except ValueError as e:
            messagebox.showerror("NovelQA", str(e))
            return
        path = Path(folder or out) / PROPOSALS
        if not path.is_file():
            messagebox.showinfo("NovelQA", f"No result yet: {path} does not exist. Press Fix with AI first.")
            return
        ReviewWindow(self.root, path, on_done=lambda f: self._write(f"Glossary saved: {f}\n"))

    # ---- Fix & export tab
    def _build_fix(self, tab) -> None:
        pad = {"padx": 6, "pady": 3}
        box = ttk.LabelFrame(tab, text="Fixed EPUB", padding=8)
        box.grid(row=0, column=0, sticky="ew")
        box.columnconfigure(1, weight=1)
        self._note(box, "Puts the fixes from the AI review (Check tab) into the translation. First the AI thinks "
                        "again about every fix and drops the ones that are not needed or wrong. Writes "
                        "<novel>_fixed.epub and <novel>_changes.txt (every change, and every dropped fix) into the "
                        "report folder. Only safe fixes are made unless you tick 'Also apply review fixes'. Uses the "
                        "novel name, files and glossary from the Check tab.", 0)
        books = [("EPUB", "*.epub"), ("All files", "*.*")]
        self._path_row(box, 1, "EPUB to fix (blank = the translated file on the Check tab)", "fix_epub", file=True,
                       types=books)
        self._path_row(box, 2, "AI review (blank = the one in the novel's report folder)", "fix_review", file=True,
                       folder=True, types=[("AI review", "*.jsonl"), ("All files", "*.*")])
        ttk.Checkbutton(box, text="Let the AI think again about every fix before applying it (recommended)",
                        variable=self.b["rethink"]).grid(row=3, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(box, text="Also apply review fixes (style, fluency, tense, removals ...) - otherwise only listed",
                        variable=self.b["apply_review"]).grid(row=4, column=0, columnspan=3, sticky="w", **pad)
        look = ttk.LabelFrame(tab, text="Book", padding=8)
        look.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        look.columnconfigure(1, weight=1)
        self._path_row(look, 0, "CSS file to embed (blank = built-in style)", "css", file=True,
                       types=[("CSS", "*.css"), ("All files", "*.*")])
        ttk.Label(look, text="Translation credit").grid(row=1, column=0, sticky="w", **pad)
        credit = ttk.Frame(look)
        credit.grid(row=1, column=1, columnspan=2, sticky="ew", **pad)
        ttk.Entry(credit, textvariable=self.v["credit"], width=24).pack(side="left")
        self.credit_preview = ttk.Label(credit, text="", foreground=COLORS["muted"])
        self.credit_preview.pack(side="left", padx=10)
        self.v["credit"].trace_add("write", lambda *_: self._credit_preview())
        self._credit_preview()
        ttk.Label(look, text="Book title (blank = the original title)").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(look, textvariable=self.v["epub_title"]).grid(row=2, column=1, columnspan=2, sticky="ew", **pad)
        for n, (text, key) in enumerate((("Embed the Lexend font", "lexend"),
                                         ("Keep the cover image as the book's thumbnail (the cover page is always "
                                          "removed)", "keep_cover"),
                                         ("Remove repeats: second copies of chapters, paragraphs repeated word for word, AI notes, site ads",
                                          "drop_copies")), 3):
            ttk.Checkbutton(look, text=text, variable=self.b[key]).grid(row=n, column=0, columnspan=3, sticky="w",
                                                                         **pad)
        self._note(look, "The table of contents is rebuilt: one entry per chapter, named after its heading.", 6)
        bar = ttk.Frame(tab)
        bar.grid(row=2, column=0, sticky="w", pady=(10, 0))
        self._action(bar, "▶ Fix & export EPUB", "fix").pack(side="left")

    def open_roman_list(self) -> None:
        from .romanlist import RomanList
        rl = RomanList()                         # creates the file with examples the first time
        self._write(f"Your romanization list: {rl.path} ({len(rl)} entries). One row per romanization; only the "
                    f"first column is required. Save it and run the checks again.\n")
        open_path(rl.path)

    def _credit_preview(self) -> None:
        from .epub_out import credit_line
        line = credit_line(self.v["credit"].get())
        self.credit_preview.configure(text=f"at the start of every chapter: “{line}”" if line else
                                      "blank: no credit line")

    # ---- Humanize tab
    def _build_humanize(self, tab) -> None:
        pad = {"padx": 6, "pady": 3}
        box = ttk.LabelFrame(tab, text="Humanizer - less stiff, less machine-like English", padding=8)
        box.grid(row=0, column=0, sticky="ew")
        box.columnconfigure(1, weight=1)
        self._note(box, "Its own step, apart from the report and the fixed EPUB. The free scan finds em dashes, "
                        "gestures and words that keep coming back (“he smiled” … “he smiled”), tense slips and "
                        "piled-up past perfect, and stock AI phrases - in the translation or in the author's own "
                        "writing. Then your synonym list swaps repeats (free) and the AI rewrites the flagged "
                        "lines with its own prompt (Prompts tab). Names, numbers, glossary terms and dialogue "
                        "are protected.", 0)
        books = [("Books", "*.epub *.txt *.html *.xhtml"), ("All files", "*.*")]
        self._path_row(box, 1, "Book to humanize (blank = fixed EPUB, else Check tab)",
                       "humanize_file", file=True, folder=True, types=books)
        what = ttk.Frame(box)
        what.grid(row=2, column=0, columnspan=3, sticky="w", **pad)
        ttk.Label(what, text="Work on:").pack(side="left")
        for text, key in (("Em dashes", "hz_dashes"), ("Repeated expressions and words", "hz_repeats"),
                          ("Tense", "hz_tense"), ("Stiff / AI-ish phrasing", "hz_style")):
            ttk.Checkbutton(what, text=text, variable=self.b[key]).pack(side="left", padx=(8, 0))
        how = ttk.Frame(box)
        how.grid(row=3, column=0, columnspan=3, sticky="w", **pad)
        ttk.Checkbutton(how, text="Swap repeats from my synonym list (free, no AI)",
                        variable=self.b["hz_swap"]).pack(side="left")
        ttk.Checkbutton(how, text="Rewrite with AI", variable=self.b["hz_ai"]).pack(side="left", padx=(16, 0))
        ttk.Label(how, text="Lines").pack(side="left", padx=(16, 6))
        ttk.Combobox(how, textvariable=self.v["hz_lines"], values=list(HUMANIZE_LINES), state="readonly",
                     width=26).pack(side="left")
        lists = ttk.Frame(box)
        lists.grid(row=4, column=0, columnspan=3, sticky="w", **pad)
        ttk.Button(lists, text="Edit my synonym list…", command=self.open_synonyms).pack(side="left")
        ttk.Button(lists, text="Edit word list…", command=self.open_word_bank).pack(side="left", padx=6)
        ttk.Checkbutton(lists, text="Offer the word list to the AI", variable=self.b["hz_word_bank"]).pack(
            side="left", padx=(10, 0))
        ttk.Label(lists, text="Chapters (blank = all)").pack(side="left", padx=(16, 6))
        ttk.Entry(lists, textvariable=self.v["hz_chapters"], width=10).pack(side="left")
        self._note(box, "Synonym list (data\\synonyms.csv): word, alternatives separated by |, mode. suggest = shown "
                        "and given to the AI; replace = the free pass swaps repeats for them (use alternatives that "
                        "fit in the same place); avoid = flagged every time - put each AI model's favourite words "
                        "here. Word list (data\\word_bank.txt): words the AI may use for variety. The AI uses the "
                        "AI settings tab (Dry run shows the cost first); the EPUB look comes from Fix & export.", 5)
        bar = ttk.Frame(tab)
        bar.grid(row=1, column=0, sticky="w", pady=(10, 0))
        self._action(bar, "🔍 Scan only (free)", "humanize_scan").pack(side="left")
        self._action(bar, "▶ Humanize", "humanize").pack(side="left", padx=8)

    def open_synonyms(self) -> None:
        from .humanize import SynonymList
        sl = SynonymList()                       # creates the file with examples the first time
        self._write(f"Your synonym list: {sl.path} ({len(sl)} words). Columns: word, alternatives (separated by |), "
                    f"mode (suggest / replace / avoid), note. Save it and run the Humanizer again.\n")
        open_path(sl.path)

    def open_word_bank(self) -> None:
        from .humanize import load_word_bank, word_bank_path
        words = load_word_bank()                 # creates the file with the default words the first time
        self._write(f"Your word list: {word_bank_path()} ({len(words)} words), separated by commas or one per "
                    f"line.\n")
        open_path(word_bank_path())

    # ---- Score tab
    def _build_score(self, tab) -> None:
        pad = {"padx": 6, "pady": 3}
        box = ttk.LabelFrame(tab, text="Translation quality score", padding=8)
        box.grid(row=0, column=0, sticky="ew")
        box.columnconfigure(1, weight=1)
        self._note(box, "Rates any translation - it does not have to be a novel you check or refine. The AI reads "
                        "random passages from the whole story and scores accuracy (with the raw text), fluency, "
                        "grammar, consistency and style. The same novel always gets the same passages.", 0)
        books = [("Books", "*.epub *.txt *.html *.xhtml"), ("All files", "*.*")]
        self._path_row(box, 1, "Translated novel - EPUB, TXT or folder", "score_file", file=True, folder=True,
                       types=books)
        self._path_row(box, 2, "Raw (optional - adds accuracy)", "score_raw", file=True, folder=True, types=books)
        ttk.Label(box, text="Name (blank = file name)").grid(row=3, column=0, sticky="w", **pad)
        ttk.Entry(box, textvariable=self.v["score_name"]).grid(row=3, column=1, columnspan=2, sticky="ew", **pad)
        ttk.Label(box, text="Share of the story to rate (%)").grid(row=4, column=0, sticky="w", **pad)
        ttk.Entry(box, textvariable=self.v["score_percent"], width=6).grid(row=4, column=1, sticky="w", **pad)
        bar = ttk.Frame(tab)
        bar.grid(row=1, column=0, sticky="w", pady=(10, 0))
        self._action(bar, "▶ Score", "score").pack(side="left")

    # ---- AI settings tab
    def _build_ai(self, tab) -> None:
        pad = {"padx": 6, "pady": 3}
        ai = ttk.LabelFrame(tab, text="AI settings (used by every AI step)", padding=8)
        ai.grid(row=0, column=0, sticky="ew")
        for c in (1, 3):
            ai.columnconfigure(c, weight=1)
        ttk.Label(ai, text="API key (remembered per novel)").grid(row=0, column=0, sticky="w", **pad)
        keyrow = ttk.Frame(ai)
        keyrow.grid(row=0, column=1, sticky="ew", **pad)
        keyrow.columnconfigure(0, weight=1)
        self.key_box = ttk.Combobox(keyrow, textvariable=self.v["key_profile"], values=self.keys.names(),
                                    state="readonly", width=16)
        self.key_box.grid(row=0, column=0, sticky="ew")
        self.key_box.bind("<<ComboboxSelected>>", lambda _e: self._profile_chosen())
        ttk.Button(keyrow, text="Manage keys…", command=self.manage_keys).grid(row=0, column=1, padx=(6, 0))
        self.key_info = ttk.Label(ai, text="", foreground=COLORS["muted"])
        self.key_info.grid(row=0, column=2, columnspan=2, sticky="w", **pad)
        ttk.Label(ai, text="Model").grid(row=1, column=0, sticky="w", **pad)
        modelrow = ttk.Frame(ai)
        modelrow.grid(row=1, column=1, sticky="ew", **pad)
        modelrow.columnconfigure(0, weight=1)
        self.model_box = ttk.Combobox(modelrow, textvariable=self.v["model"],
                                      values=["gpt-6-luna", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-5-nano"])
        self.model_box.grid(row=0, column=0, sticky="ew")
        ttk.Button(modelrow, text="List models", command=self.list_models).grid(row=0, column=1, padx=(6, 0))
        ttk.Label(ai, text="OpenAI tier").grid(row=1, column=2, sticky="w", **pad)
        self.tier_box = ttk.Combobox(ai, textvariable=self.v["tier"], values=TIERS,
                                     state="readonly", width=12)
        self.tier_box.grid(row=1, column=3, sticky="w", **pad)
        ttk.Label(ai, text="Mode").grid(row=2, column=0, sticky="w", **pad)
        ttk.Combobox(ai, textvariable=self.v["mode"], values=MODES, state="readonly",
                     width=12).grid(row=2, column=1, sticky="w", **pad)
        ttk.Label(ai, text="Reasoning").grid(row=2, column=2, sticky="w", **pad)
        ttk.Combobox(ai, textvariable=self.v["reasoning"], values=REASONING, state="readonly",
                     width=14).grid(row=2, column=3, sticky="w", **pad)
        ttk.Label(ai, text="Review by (Chapter: whole chapters per request)").grid(row=3, column=0, sticky="w", **pad)
        ttk.Combobox(ai, textvariable=self.v["unit"], values=UNITS, state="readonly",
                     width=12).grid(row=3, column=1, sticky="w", **pad)
        ttk.Label(ai, text="Parallel calls").grid(row=3, column=2, sticky="w", **pad)
        ttk.Spinbox(ai, from_=1, to=64, textvariable=self.v["concurrency"], width=6).grid(
            row=3, column=3, sticky="w", **pad)
        ttk.Label(ai, text="Input tokens per request (blank = 6,000; Chapter 24,000)").grid(row=4, column=0,
                                                                                            sticky="w", **pad)
        ttk.Entry(ai, textvariable=self.v["input_tokens"], width=14).grid(row=4, column=1, sticky="w", **pad)
        ttk.Checkbutton(ai, text="Dry run (send nothing)", variable=self.dry).grid(row=4, column=2, columnspan=2,
                                                                                  sticky="w", **pad)
        speed = ttk.LabelFrame(ai, text="Speed, cost and batching (blank = default)", padding=6)
        speed.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        cells = (("Batch size: lines per request", "batch_lines", 6), ("Max answer tokens", "output_tokens", 8),
                 ("Delay between calls (s)", "delay", 6), ("Requests per minute", "rpm", 6))
        for n, (text, key, width) in enumerate(cells):
            r, c = divmod(n, 3)
            ttk.Label(speed, text=text).grid(row=r, column=2 * c, sticky="w", padx=(4 if c == 0 else 14, 4), pady=2)
            ttk.Entry(speed, textvariable=self.v[key], width=width).grid(row=r, column=2 * c + 1, sticky="w")
        ttk.Checkbutton(speed, text="Keep unsure findings (someone checks the report again): plausible errors of meaning "
                                    "stay in the report marked unsure instead of going to the second check",
                        variable=self.b["recall"]).grid(row=2, column=0, columnspan=6, sticky="w", padx=4, pady=(4, 0))
        ttk.Label(speed, text="The AI review reports only real errors of meaning (wrong person, reversed meaning, "
                              "missing or invented content) and answers with nothing else; glossary spellings are "
                              "fixed by the program, lines already reviewed are free, and a second check looks only "
                              "at doubtful findings. Batching: blank = requests filled to about 6,000 tokens (7,500 in "
                              "fast mode) - fewer, cheaper calls; with Parallel calls above, faster runs. "
                              "Reasoning (above) is billed as output too: “low” or “minimal” costs far less. "
                              "Max answer tokens caps what each "
                              "answer may cost; on reasoning models it includes their thinking, and a cap that is "
                              "too low cuts answers off (CUT OFF in the log; NovelQA then asks again in smaller "
                              "parts). Delay and requests per minute keep you under a provider's rate limit.",
                  foreground=COLORS["muted"], wraplength=820, justify="left").grid(
            row=3, column=0, columnspan=6, sticky="w", padx=4, pady=(4, 0))
        fb = ttk.LabelFrame(ai, text="If a request fails (content refused, rate or daily limit, timeout, error), "
                                     "try in this order", padding=6)
        fb.grid(row=6, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        fb.columnconfigure(2, weight=1)
        self.fallback_boxes = []
        for n in range(1, FALLBACK_ROWS + 1):
            ttk.Label(fb, text=f"{n}.").grid(row=n, column=0, sticky="w", padx=(4, 2))
            box = ttk.Combobox(fb, textvariable=self.v[f"fb{n}_key"], values=self._fallback_choices(),
                               state="readonly", width=22)
            box.grid(row=n, column=1, sticky="w", padx=4, pady=2)
            self.fallback_boxes.append(box)
            row = ttk.Frame(fb)
            row.grid(row=n, column=2, sticky="ew", padx=4)
            ttk.Label(row, text="model (blank = the key's default)").pack(side="left")
            ttk.Entry(row, textvariable=self.v[f"fb{n}_model"], width=30).pack(side="left", padx=6)
        ttk.Label(fb, text="Pick a saved key, or “(main key)” to try another model with the same key. Refused "
                           "content goes to the next one for that request only; a key that is out of credit or at "
                           "its daily limit is skipped for the rest of the run.", foreground=COLORS["muted"],
                  wraplength=820, justify="left").grid(row=FALLBACK_ROWS + 1, column=0, columnspan=3, sticky="w",
                                                       padx=4, pady=(4, 0))
        self._note(ai, "Free options (Manage keys… → provider): OpenRouter models ending in :free, Google Gemini, "
                       "Groq, Cerebras and Mistral free tiers (low rate limits), or Ollama / LM Studio running on "
                       "your own PC (no key, nothing leaves your computer). Hosted providers have content rules; "
                       "for 19+ novels use NanoGPT or a model on your PC.", 7, columnspan=4)

    # ---- Advanced tab
    def _build_advanced(self, tab) -> None:
        pad = {"padx": 6, "pady": 3}
        self._note(tab, "The newer safety steps are all on by default. Untick one to go back to how NovelQA worked "
                        "before it; the older methods are kept here too. Used by Check and Fix & Export.", 0, 1)

        def option(box, row, text, key, note):
            ttk.Checkbutton(box, text=text, variable=self.b[key]).grid(row=row, column=0, sticky="nw", **pad)
            ttk.Label(box, text=note, wraplength=560, justify="left", foreground=COLORS["muted"]).grid(
                row=row, column=1, sticky="w", **pad)

        pairing = ttk.LabelFrame(tab, text="Line Pairing", padding=8)
        pairing.grid(row=1, column=0, sticky="ew")
        ttk.Label(pairing, text="Pair lines by").grid(row=0, column=0, sticky="w", **pad)
        row = ttk.Frame(pairing)
        row.grid(row=0, column=1, sticky="w", **pad)
        ttk.Combobox(row, textvariable=self.v["align"], values=list(ALIGN_CHOICES), state="readonly",
                     width=22).pack(side="left")
        ttk.Label(row, text="content finds missing / added paragraphs; length = the old method",
                  foreground=COLORS["muted"]).pack(side="left", padx=8)
        option(pairing, 1, "Pairing safety", "pairing_safety",
               "Where NovelQA is unsure which English line belongs to a raw line, its fixes wait for your review, "
               "and name / pronoun / number findings there become candidates. Off = the old way.")

        checks = ttk.LabelFrame(tab, text="Checks", padding=8)
        checks.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        option(checks, 0, "Extra glossary checks", "glossary_extras",
               "Also report one-letter raw terms, and two different raw terms that share the same English.")
        option(checks, 1, "Emoticon whitelist", "emoticon_whitelist",
               "Never report the listed emoticons (ㅋㅋ, ^^ …) as untranslated text. Off = report them too.")
        ttk.Button(checks, text="Edit emoticon whitelist…", command=self.open_emoticons).grid(
            row=2, column=1, sticky="w", **pad)
        option(checks, 3, "Keep uncertain findings apart", "uncertain_apart",
               "Places the rules cannot prove (a line that may be omitted, a number or pronoun that may be wrong ...) "
               "are listed as candidates, not counted as findings; the AI confirms or rejects them when "
               "“Let AI confirm uncertain findings” is ticked. Off = every one is a finding, like before.")

        fix = ttk.LabelFrame(tab, text="Fix & Export", padding=8)
        fix.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        option(fix, 0, "Auto-fix medium mistranslations", "auto_medium",
               "Medium-severity mistranslation fixes are made on their own, like before. Off = only high-severity "
               "ones; the medium ones wait in the review list.")
        option(fix, 1, "Check the fixed EPUB", "fix_check",
               "After exporting: is the EPUB package sound, are there new problems, is every fix really in the "
               "book (<novel>_regression.txt).")
        self._note(fix, "Always on: a fix that would change or remove a word on your romanization list or a kept "
                        "name is never made on its own - your lists outrank the AI. Every fix, with the reason and "
                        "evidence for it, is written to <novel>_fix_ledger.jsonl.", 2, 2)

        bar = ttk.Frame(tab)
        bar.grid(row=5, column=0, sticky="w", pady=(10, 0))
        ttk.Button(bar, text="Reset to Recommended", command=self.reset_advanced).pack(side="left")
        self.v["align"].trace_add("write", lambda *_: self._advanced_changed())
        for key in RECOMMENDED:
            if key in self.b:
                self.b[key].trace_add("write", lambda *_: self._advanced_changed())
        self._advanced_changed()

    def _advanced_changed(self) -> None:
        """The Check tab says when something on the Advanced tab is not the recommended setting."""
        changed = [key for key, value in RECOMMENDED.items()
                   if (self.b[key].get() if key in self.b else self.v[key].get()) != value]
        self.advanced_hint.configure(
            text=f"Advanced tab: {len(changed)} setting{'s' if len(changed) != 1 else ''} changed from the "
                 f"recommended" if changed else "Line pairing and the safety steps: Advanced tab (all recommended)")

    def reset_advanced(self) -> None:
        for key, value in RECOMMENDED.items():
            (self.b[key] if key in self.b else self.v[key]).set(value)

    # ---- layout helpers
    # ---- prompts tab
    def _build_prompts(self, tab) -> None:
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=1)

        ttk.Label(tab, wraplength=860, justify="left",
                  text="Instructions sent to the AI. {source_language} becomes Korean/Chinese/Japanese. The answer "
                       "format is added automatically, so you only edit the instructions. Saved prompts are used "
                       "by every run; Reset brings back the default.").grid(row=0, column=0, sticky="w", pady=(0, 6))
        bar = ttk.Frame(tab)
        bar.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        self.prompt_names = list(prompts.TITLES)
        self.prompt_choice = tk.StringVar(value=prompts.TITLES[self.prompt_names[0]])
        box = ttk.Combobox(bar, textvariable=self.prompt_choice, state="readonly", width=34,
                           values=[prompts.TITLES[n] for n in self.prompt_names])
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda _e: self._show_prompt())
        ttk.Button(bar, text="Save", command=self._save_prompt).pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="Reset to default", command=self._reset_prompt).pack(side="left", padx=6)
        ttk.Button(bar, text="Open prompts folder",
                   command=lambda: (prompts.prompts_dir().mkdir(parents=True, exist_ok=True),
                                    open_path(prompts.prompts_dir()))).pack(side="left")
        self.prompt_status = ttk.Label(bar, text="")
        self.prompt_status.pack(side="left", padx=10)
        self.prompt_text = TextBox(tab, wrap="word", undo=True, height=17,
                                        font=("Consolas", 10) if sys.platform.startswith("win") else ("Courier", 10))
        self.prompt_text.grid(row=2, column=0, sticky="nsew")
        self._shown_prompt = None
        self._show_prompt()

    def _current_prompt(self) -> str:
        title = self.prompt_choice.get()
        return next(n for n in self.prompt_names if prompts.TITLES[n] == title)

    def _show_prompt(self) -> None:
        if self._shown_prompt and self.prompt_text.edit_modified():
            if messagebox.askyesno("NovelQA", f"Save your changes to “{prompts.TITLES[self._shown_prompt]}”?"):
                prompts.save(self._shown_prompt, self.prompt_text.get("1.0", "end"))
        name = self._current_prompt()
        self.prompt_text.delete("1.0", "end")
        self.prompt_text.insert("1.0", prompts.load(name))
        self.prompt_text.edit_modified(False)
        self._shown_prompt = name
        custom = prompts.load(name) != prompts.DEFAULTS[name]
        self.prompt_status.configure(text="edited" if custom else "default")

    def _save_prompt(self) -> None:
        name = self._current_prompt()
        text = self.prompt_text.get("1.0", "end").strip()
        if not text:
            messagebox.showerror("NovelQA", "The prompt is empty - use Reset to default instead.")
            return
        prompts.save(name, text)
        self.prompt_text.edit_modified(False)
        self.prompt_status.configure(text="saved" if text != prompts.DEFAULTS[name] else "default")

    def _reset_prompt(self) -> None:
        name = self._current_prompt()
        prompts.reset(name)
        self.prompt_text.delete("1.0", "end")
        self.prompt_text.insert("1.0", prompts.DEFAULTS[name])
        self.prompt_text.edit_modified(False)
        self.prompt_status.configure(text="default")

    def _path_row(self, parent, row, label, key, file=False, folder=False, types=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(parent, textvariable=self.v[key]).grid(row=row, column=1, sticky="ew", padx=6, pady=3)
        btns = ttk.Frame(parent)
        btns.grid(row=row, column=2, sticky="e")
        if file:
            ttk.Button(btns, text="File…", width=7,
                       command=lambda: self._pick(key, filedialog.askopenfilename(filetypes=types or []))
                       ).pack(side="left")
        if folder:
            ttk.Button(btns, text="Folder…", width=8,
                       command=lambda: self._pick(key, filedialog.askdirectory())).pack(side="left", padx=(4, 0))

    # ---- API keys
    def _migrate_key(self, s: dict) -> None:
        """A key remembered by an older version becomes a saved key."""
        old = str(s.get("key", "")).strip()
        if old and s.get("remember_key") and not self.keys.profiles:
            provider = s.get("provider") if s.get("provider") in ai_refine.PROVIDERS else "openai"
            name = {"openai": "OpenAI", "nanogpt": "NanoGPT"}.get(provider, provider)
            try:
                self.keys.put(KeyProfile(name=name, provider=provider, key=old))
                self.keys.save()
                self.v["key_profile"].set(name)
            except (OSError, ValueError):
                pass

    def profile(self) -> KeyProfile | None:
        return self.keys.get(self.v["key_profile"].get())

    def _profile_chosen(self, set_model: bool = True) -> None:
        p = self.profile()
        if p is None:
            self.key_info.configure(text="no key yet - use Manage keys…" if not self.keys.names() else "")
            return
        if set_model and p.model:
            self.v["model"].set(p.model)
        if p.provider in ai_refine.PROVIDERS:
            self.v["provider"].set(p.provider)
        self.tier_box.configure(state="readonly" if p.provider == "openai" else "disabled")
        if PROVIDERS.get(p.provider, {}).get("local") and set_model:
            self.v["concurrency"].set(1)                 # a model on this PC answers one request at a time
        self.key_info.configure(text=p.provider + (f" · {p.note}" if p.note else "") +
                                ("" if p.key else " · key missing"))

    def _novel_changed(self) -> None:
        name = self.keys.profile_for_novel(novel_name(self._settings()))
        if name and name != self.v["key_profile"].get():
            self.v["key_profile"].set(name)
            self._profile_chosen()
            self._write(f"Using the API key “{name}” saved for this novel.\n")

    # ---- library
    PER_NOVEL = (("raw", "raw file"), ("translated", "translated file"), ("input", "SDLXLIFF"),
                 ("glossary", "glossary"), ("reference", "better translation"), ("chapters", "chapter range"),
                 ("out", "report folder"), ("fix_epub", "EPUB to fix"), ("fix_review", "AI review file"),
                 ("humanize_file", "book to humanize"))

    def _hint_later(self) -> None:
        if self._hint_job is not None:
            self.root.after_cancel(self._hint_job)
        self._hint_job = self.root.after(400, self._update_hint)

    def _update_hint(self) -> None:
        """The English title of the Glossarion folder on this tab (the folder's own name is often Korean)."""
        self._hint_job = None
        folder = self.v["glossarion"].get().strip()
        text = ""
        if folder and Path(folder).is_dir():
            try:
                found = library.scan_folder(folder)
            except OSError:
                found = None
            if found is not None and found.progress:           # a Glossarion folder (not any folder you typed)
                text = f"English title: {found.title}" if found.title else "no English title found in this folder"
        self.novel_hint.configure(text=text)

    def open_library(self) -> None:
        """Your Glossarion folders by their English names; the one you pick becomes this tab's novel."""
        from .gui_library import LibraryWindow
        shown = getattr(self, "library_window", None)
        if shown is not None and shown.top.winfo_exists():
            shown.top.lift()
            return
        if not self.v["library"].get().strip():
            guess, current = library.default_root(), self.v["glossarion"].get().strip()
            if not guess.is_dir() and current:
                guess = Path(current).parent
            if guess.is_dir():
                self.v["library"].set(str(guess))
        self.library_window = LibraryWindow(self.root, self.v["library"], self.v["glossarion"].get(),
                                            self.use_library_novel, on_close=self._save)

    def use_library_novel(self, entry, name: str) -> None:
        """A novel picked in the Library. What belonged to the previous novel (its glossary, chapter range,
        report folder ...) is cleared, so the new novel is never checked with the old one's settings. A novel
        you checked before keeps its report folder: its name stays the folder's name."""
        current = self.v["glossarion"].get().strip() or self.v["translated"].get().strip()
        target = entry.folder if entry.state == "ready" else entry.epub_path
        if current and Path(current) == Path(target):
            self._write(f"Library: {entry.label} is already the novel on this tab.\n")
            return
        cleared = [label for key, label in self.PER_NOVEL if self.v[key].get().strip()]
        for key, _label in self.PER_NOVEL:
            self.v[key].set("")
        if entry.state == "ready":
            self.v["glossarion"].set(entry.folder)
        else:                                          # no Glossarion progress file: the translated EPUB alone
            self.v["glossarion"].set("")
            self.v["translated"].set(entry.epub_path)
        earlier = report_dir_for(entry.name)
        kept = earlier.exists() and not report_dir_for(name).exists()
        self.v["name"].set(entry.name if kept else name)
        self._write(f"Library: {entry.label}  ({entry.name})\n" +
                    (f"  Its earlier reports are in {earlier}, so the novel keeps the folder's name.\n"
                     if kept else "") +
                    (f"  Only the translated EPUB is checked: {library.STATE_HELP['epub']}\n"
                     if entry.state == "epub" else "") +
                    (f"  Cleared (they belonged to the previous novel): {', '.join(cleared)}.\n" if cleared else ""))
        self._save()

    def _fallback_choices(self) -> list[str]:
        return ["", MAIN_KEY] + self.keys.names()

    def manage_keys(self) -> None:
        KeyManager(self.root, self.keys, self.v["key_profile"].get(), on_close=self._keys_closed)

    def _keys_closed(self, selected: str | None) -> None:
        self.keys = KeyStore(self.keys.path)
        self.key_box.configure(values=self.keys.names())
        for box in getattr(self, "fallback_boxes", []):
            box.configure(values=self._fallback_choices())
        if selected and selected in self.keys.profiles:
            self.v["key_profile"].set(selected)
        elif self.v["key_profile"].get() not in self.keys.profiles:
            self.v["key_profile"].set(next(iter(self.keys.names()), ""))
        self._profile_chosen()

    def _pick(self, key, value):
        if value:
            self.v[key].set(value)
            if key in ("input", "translated", "glossarion") and not self.v["name"].get():
                self.v["name"].set(Path(value).stem)

    def _write(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    # ---- settings / arguments
    def _settings(self) -> dict:
        data = {k: v.get() for k, v in self.v.items()}
        data.update({k: v.get() for k, v in self.b.items()})
        data["checks"] = [c for c, var in self.checks.items() if var.get()]
        data["checks_known"] = list(RULE_CHECKS)
        return data

    def _save(self) -> None:
        try:
            p = settings_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self._settings(), ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass

    def build_args(self) -> tuple[list[str], Path]:
        return build_args(self._settings(), profile=self.profile())

    # ---- actions
    def start(self, kind: str = "check") -> None:
        """Run one of the three actions: check (Check tab), fix (Fix & export) or score (Score)."""
        if self.running:
            return
        settings = self._settings()
        try:
            if kind == "fix":
                args, out, result = build_fix_args(settings, self.profile())
            elif kind == "score":
                args, out, result = build_score_args(settings, self.profile())
            elif kind in ("gfix", "gfix_scan", "gdetect"):
                args, out, result = build_glossary_fix_args(settings, self.profile(), scan_only=kind == "gfix_scan",
                                                            detect=kind == "gdetect")
                if kind == "gdetect":
                    result = out / "glossary_detect.csv"
            elif kind in ("humanize", "humanize_scan"):
                args, out, result = build_humanize_args(settings, self.profile(), scan_only=kind == "humanize_scan")
            elif kind == "unmark":
                args, out, result = build_unmark_args(settings), None, None
                if not messagebox.askyesno("NovelQA", "Put the chapters NovelQA marked for retranslation back the "
                                                      "way they were in Glossarion's translation_progress.json?\n\n"
                                                      "A backup is saved first. Close Glossarion before you do this."):
                    return
            else:
                args, out = build_args(settings, self.profile())
                result = out / "report.html"
                if "--glossarion-mark" in args and not messagebox.askyesno(
                        "NovelQA", "After the checks, chapters with serious problems will be marked qa_failed in "
                                   "Glossarion's translation_progress.json, so Glossarion translates them again.\n\n"
                                   "A backup is saved first and “Undo NovelQA marks” reverses it. Close Glossarion "
                                   "(or stop its translation) first.\n\nContinue?"):
                    return
        except ValueError as e:
            messagebox.showerror("NovelQA", str(e))
            return
        for note in getattr(args, "notes", []):          # e.g. the AI confirmation was skipped for lack of a key
            self._write(note + "\n")
        uses_ai = "--ai-model" in args
        if self.profile() and uses_ai and kind != "score":
            self.keys.remember(novel_name(settings), self.profile().name)
            try:
                self.keys.save()
            except OSError:
                pass
        self._save()
        self.report, self.folder, self.kind = result, out, kind
        self.running = True
        for btn in self.buttons:
            btn.configure(state="disabled")
        self.report_btn.configure(state="disabled")
        self.folder_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal", text="■ Stop")
        self._write("\n" + "─" * 60 + "\n")
        self.stage = None
        self.stopping = False
        self._show_progress("Starting", 0, 0)
        self.job = Job(args)

    def stop(self) -> None:
        """First press: stop gently (no new requests; answers on their way are cached). Second: at once."""
        job = self.job
        if job is None:
            return
        if not job.event.is_set():
            job.stop()
            self.stopping = True
            self._write("\nStopping: no new AI requests are sent; requests already on their way finish and are "
                        "cached. Press “Stop now” to end at once.\n")
            self.stop_btn.configure(text="■ Stop now" if job.in_process else "■ Stopping…",
                                    state="normal" if job.in_process else "disabled")
            return
        if job.kill():
            self.job = None
            self._write("\nStopped at once. Answers received so far are cached, so running again continues from "
                        "there. Files that were being written may be incomplete.\n")
            self._finished(130)

    def _show_progress(self, stage: str, done: int, total: int) -> None:
        """Bar and text: “AI review 120/800 (15%) · about 12 min left”."""
        now = time.monotonic()
        if self.stage is None or self.stage[0] != stage or done < self.stage[2]:
            self.stage = (stage, now, done)                # a new step: the time estimate starts again
        if total > 0:
            if str(self.progress.cget("mode")) != "determinate":
                self.progress.stop()
                self.progress.configure(mode="determinate")
            self.progress.configure(maximum=total, value=min(done, total))
            text = f"{stage} {done:,}/{total:,} ({100 * done / total:.0f}%)"
            _, t0, d0 = self.stage
            if done > d0 and done < total and now - t0 > 5:
                left = (now - t0) / (done - d0) * (total - done)
                text += f" · about {left / 60:.0f} min left" if left >= 90 else f" · about {left:.0f} s left"
        else:
            if str(self.progress.cget("mode")) != "indeterminate":
                self.progress.configure(mode="indeterminate", value=0)
                self.progress.start(12)
            text = stage
        self.status.configure(text=text)

    def _poll(self) -> None:
        try:
            while True:
                item = self.q.get_nowait()
                if isinstance(item, tuple) and item[0] == "models":
                    self.model_box.configure(values=item[1])
                    self._write(f"{len(item[1])} models available - pick one from the Model list.\n")
                else:
                    self._write(str(item))
        except queue.Empty:
            pass
        job = self.job
        for _ in range(500):                                # the running action's log and progress
            if job is None or job is not self.job:
                break
            item = job.get()
            if item is None:
                if not job.alive():                         # ended without saying so (crashed or killed)
                    self.job = None
                    self._finished(1)
                break
            if isinstance(item, tuple) and item[0] == "done":
                self.job = None
                self._finished(item[1])
                break
            if isinstance(item, tuple) and item[0] == "progress":
                self._show_progress(*item[1:])
            else:
                self._write(str(item))
        self.root.after(100, self._poll)

    def run(self) -> None:
        self.start("check")

    def _finished(self, rc: int) -> None:
        self.running = False
        self.progress.stop()
        self.progress.configure(mode="determinate", maximum=100, value=100 if rc == 0 else 0)
        stopped = rc == 130 or getattr(self, "stopping", False)
        self.status.configure(text="stopped" if stopped else ("done" if rc == 0 else ""))
        self.stop_btn.configure(state="disabled", text="■ Stop")
        for btn in self.buttons:
            btn.configure(state="normal")
        if self.folder and self.folder.exists():
            self.folder_btn.configure(state="normal")
        if rc == 0 and getattr(self, "kind", "") == "gfix" and self.folder and (self.folder / "glossary_proposals.json").is_file():
            self._write("\nDone. The review window shows what the AI proposes.\n")
            self.review_glossary(self.folder)
        if rc == 0 and self.report and self.report.exists():
            self.report_btn.configure(state="normal")
            self._write(f"\nStopped - {self.report.name} has what was done before the stop (“Open result”).\n"
                        if stopped else f"\nDone. Press “Open result” for {self.report.name}.\n")
        elif rc == 0:
            self._write("\nDone.\n")
        elif rc == 130:
            self._write("\nStopped.\n")
        else:
            self._write(f"\nStopped (exit code {rc}). See the messages above.\n")

    def open_report(self) -> None:
        """Through the window's report server, so the report's Keep buttons save to your lists."""
        if not (self.report and self.report.exists()):
            return
        if self.report.suffix.lower() in (".html", ".htm"):
            try:
                if getattr(self, "report_server", None) is None:
                    from .reportserver import ReportServer
                    self.report_server = ReportServer(log=lambda m: self.q.put(m))
                webbrowser.open(self.report_server.url_for(self.report))
                return
            except OSError:
                pass
        open_path(self.report)

    def open_emoticons(self) -> None:
        from .emoticons import Emoticons
        emo = Emoticons()                        # creates the file with Glossarion's default list the first time
        self._write(f"Emoticon whitelist: {emo.path} ({len(emo)} emoticons). One per line; “re:” = a regular "
                    f"expression, “chars:” = characters never reported. Save it and run the checks again.\n")
        open_path(emo.path)

    def add_found_romanizations(self) -> None:
        """The romanizations the last Detect with AI found (romanizations_found.csv) join your known list, for the
        glossary scan and the Romanization check alike."""
        from .romanlist import RomanList
        try:
            args, out, _ = build_glossary_fix_args(self._settings(), self.profile(), scan_only=True)
        except ValueError as e:
            messagebox.showerror("NovelQA", str(e))
            return
        path = Path(out) / "romanizations_found.csv"
        if not path.is_file():
            messagebox.showinfo("NovelQA", f"Nothing to add yet: {path} does not exist. Run Detect with AI first.")
            return
        try:
            rl = RomanList()
            added, updated = rl.merge_file(path)
        except (OSError, ValueError) as e:
            messagebox.showerror("NovelQA", f"Could not add them: {e}")
            return
        self._write(f"Added to {rl.path.name}: {added} new romanization(s), {updated} changed. The glossary scan and the "
                    f"Romanization check know them from the next run on.\n")

    def add_keep_list(self) -> None:
        """Add a keep list downloaded from a report (opened from its file) to your romanization list."""
        from .romanlist import RomanList
        downloads = Path.home() / "Downloads"
        path = filedialog.askopenfilename(title="Keep list downloaded from a report",
                                          initialdir=str(downloads) if downloads.is_dir() else None,
                                          filetypes=[("Keep list", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            rl = RomanList()
            added, updated = rl.merge_file(path)
        except (OSError, ValueError) as e:
            messagebox.showerror("NovelQA", f"Could not add the keep list: {e}")
            return
        self._write(f"Keep list added to {rl.path.name}: {added} new word(s), {updated} changed. They count from the "
                    f"next run on.\n")

    def open_folder(self) -> None:
        if self.folder and self.folder.exists():
            open_path(self.folder)

    def list_models(self) -> None:
        p = self.profile()
        if p is None or (not p.key and p.needs_key()):
            messagebox.showerror("NovelQA", "Choose an API key first (add one with “Manage keys…”).")
            return
        base, key = p.endpoint(), p.key
        only = PROVIDERS.get(p.provider, {}).get("model_filter", "")
        self._write(f"Listing models for the key “{p.name}” ({p.provider})"
                    f"{' - free ones only (' + only + ')' if only else ''}…\n")

        def work():
            try:
                self.q.put(("models", ai_refine.list_models(base, key, only)))
            except RuntimeError as e:
                self.q.put(f"{e}\n")
        threading.Thread(target=work, daemon=True).start()


class KeyManager:
    """Window for the saved API keys: add, edit, test and delete named keys."""

    def __init__(self, root: tk.Tk, store: KeyStore, selected: str, on_close):
        c = COLORS
        self.store, self.on_close = store, on_close
        self.top = top = tk.Toplevel(root)
        top.title("NovelQA — API keys")
        top.configure(background=c["bg"])
        top.transient(root)
        top.minsize(640, 380)
        top.protocol("WM_DELETE_WINDOW", self.close)
        frame = ttk.Frame(top, padding=10)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(1, weight=1)
        where = "encrypted for your Windows user" if encryption_available() else "as plain text"
        ttk.Label(frame, wraplength=600, justify="left",
                  text="Save one key per provider or purpose, e.g. “OpenAI” for normal novels and “NanoGPT 19+” "
                       "for adult novels. The key you pick for a novel is remembered for that novel. Keys are "
                       f"stored in {store.path} ({where}).").grid(row=0, column=0, columnspan=2, sticky="w",
                                                                    pady=(0, 8))
        self.listbox = tk.Listbox(frame, width=24, exportselection=False, activestyle="none", relief="flat",
                                  background=c["field"], foreground=c["fg"], selectbackground=c["accent"],
                                  selectforeground=c["fg"], highlightthickness=1, highlightbackground=c["border"],
                                  highlightcolor=c["accent"], borderwidth=0)
        self.listbox.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self._show_selected())
        form = ttk.Frame(frame)
        form.grid(row=1, column=1, sticky="nsew")
        form.columnconfigure(1, weight=1)
        self.f = {k: tk.StringVar() for k in ("name", "provider", "key", "base_url", "model", "note")}
        self.show_key = tk.BooleanVar(value=False)
        rows = [("Name", "name"), ("Provider", "provider"), ("API key", "key"),
                ("Base URL (blank = provider default)", "base_url"), ("Default model (optional)", "model"),
                ("Note (e.g. 19+ novels)", "note")]
        for r, (label, k) in enumerate(rows):
            ttk.Label(form, text=label).grid(row=r, column=0, sticky="w", padx=6, pady=4)
            if k == "provider":
                prow = ttk.Frame(form)
                prow.grid(row=r, column=1, sticky="ew", padx=6, pady=4)
                ttk.Combobox(prow, textvariable=self.f[k], values=list(PROVIDER_CHOICES), state="readonly",
                             width=12).pack(side="left")
                self.provider_hint = ttk.Label(prow, text="", foreground=c["muted"], cursor="hand2")
                self.provider_hint.pack(side="left", padx=(8, 0))
                self.provider_hint.bind("<Button-1>", lambda _e: self._open_signup())
                self.f[k].trace_add("write", lambda *_: self._provider_hint())
            elif k == "key":
                row = ttk.Frame(form)
                row.grid(row=r, column=1, sticky="ew", padx=6, pady=4)
                row.columnconfigure(0, weight=1)
                self.key_entry = ttk.Entry(row, textvariable=self.f[k], show="•")
                self.key_entry.grid(row=0, column=0, sticky="ew")
                ttk.Checkbutton(row, text="show", variable=self.show_key,
                                command=lambda: self.key_entry.configure(show="" if self.show_key.get() else "•")
                                ).grid(row=0, column=1, padx=(6, 0))
            else:
                ttk.Entry(form, textvariable=self.f[k]).grid(row=r, column=1, sticky="ew", padx=6, pady=4)
        bar = ttk.Frame(frame)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        ttk.Button(bar, text="New", command=self.new).pack(side="left")
        ttk.Button(bar, text="Save", command=self.save).pack(side="left", padx=6)
        ttk.Button(bar, text="Delete", command=self.delete).pack(side="left")
        ttk.Button(bar, text="Test key", command=self.test).pack(side="left", padx=6)
        ttk.Button(bar, text="Close", command=self.close).pack(side="right")
        self.status = ttk.Label(frame, text="", foreground=c["muted"])
        self.status.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.editing: str | None = None
        self._refresh(selected)
        title_widgets(top)
        dark_title_bar(top)
        top.grab_set()

    def _provider_hint(self) -> None:
        preset = PROVIDERS.get(self.f["provider"].get(), {})
        if not preset:
            self.provider_hint.configure(text="any OpenAI-compatible address in Base URL")
            return
        text = preset["label"]
        if preset.get("local"):
            text += " - no key needed (type anything or leave blank)"
        elif preset.get("signup"):
            text += " - get a key (click)"
        self.provider_hint.configure(text=text)

    def _open_signup(self) -> None:
        url = PROVIDERS.get(self.f["provider"].get(), {}).get("signup")
        if url:
            webbrowser.open(url)

    def _refresh(self, select: str | None = None) -> None:
        self.listbox.delete(0, "end")
        names = self.store.names()
        for n in names:
            novels = sum(1 for pn in self.store.novels.values() if pn == n)
            self.listbox.insert("end", n + (f"  ({novels} novel{'s' if novels != 1 else ''})" if novels else ""))
        if select in names:
            i = names.index(select)
            self.listbox.selection_set(i)
            self.listbox.see(i)
            self._show_selected()
        elif names:
            self.listbox.selection_set(0)
            self._show_selected()
        else:
            self.new()
        if self.store.unreadable:
            self.status.configure(text="Could not decrypt: " + ", ".join(self.store.unreadable) +
                                       " (saved on another Windows account or computer) - enter the key again.")

    def _selected_name(self) -> str | None:
        sel = self.listbox.curselection()
        return self.store.names()[sel[0]] if sel else None

    def _show_selected(self) -> None:
        name = self._selected_name()
        p = self.store.get(name) if name else None
        if not p:
            return
        self.editing = p.name
        for k in self.f:
            self.f[k].set(getattr(p, k))

    def new(self) -> None:
        self.editing = None
        self.listbox.selection_clear(0, "end")
        for k in self.f:
            self.f[k].set("")
        self.f["provider"].set("openai")
        self.status.configure(text="New key: fill in the name and the key, then Save.")

    def _form(self) -> KeyProfile:
        return KeyProfile(**{k: v.get().strip() for k, v in self.f.items()})

    def save(self) -> None:
        p = self._form()
        if not p.key and p.needs_key():
            messagebox.showerror("NovelQA", "Paste the API key first.", parent=self.top)
            return
        try:
            self.store.put(p, old_name=self.editing)
            self.store.save()
        except (ValueError, OSError) as e:
            messagebox.showerror("NovelQA", str(e), parent=self.top)
            return
        self.editing = p.name
        self._refresh(p.name)
        self.status.configure(text=f"Saved “{p.name}”.")

    def delete(self) -> None:
        name = self._selected_name()
        if not name:
            return
        if not messagebox.askyesno("NovelQA", f"Delete the saved key “{name}”?", parent=self.top):
            return
        self.store.delete(name)
        try:
            self.store.save()
        except OSError as e:
            messagebox.showerror("NovelQA", str(e), parent=self.top)
        self._refresh()
        self.status.configure(text=f"Deleted “{name}”.")

    def test(self) -> None:
        p = self._form()
        if not p.key and p.needs_key():
            self.status.configure(text="Paste the API key first.")
            return
        self.status.configure(text=f"Testing the key with {p.endpoint()} …")
        result: queue.Queue = queue.Queue()

        def work():
            try:
                models = ai_refine.list_models(p.endpoint(), p.key)
                result.put(f"The key works: {len(models)} models available.")
            except RuntimeError as e:
                result.put(f"The key did not work: {str(e)[:200]}")

        def check():
            try:
                self.status.configure(text=result.get_nowait())
            except queue.Empty:
                self.top.after(200, check)
        threading.Thread(target=work, daemon=True).start()
        self.top.after(200, check)

    def close(self) -> None:
        selected = self._selected_name() or self.editing
        self.top.grab_release()
        self.top.destroy()
        self.on_close(selected)


def main() -> None:
    root = tk.Tk()
    apply_theme(root)
    App(root)
    dark_title_bar(root)
    root.mainloop()


if __name__ == "__main__":
    main()
