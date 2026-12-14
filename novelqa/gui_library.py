"""The Library window: your Glossarion folders listed by their English names (opened from the Check tab).

Glossarion's folders are named after the Korean or Chinese source file, but the translated EPUB inside has the
English title - library.py reads it, this window lists it. Type to search (English name, folder name or EPUB name),
click a heading to sort, double-click a novel (or press Enter) to use it for the checks. Nothing in the folders is
changed.
"""
from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import library
from .gui import COLORS, TextBox, dark_title_bar, open_path, title_widgets
from .paths import report_dir_for


class LibraryWindow:
    COLUMNS = (("title", "English name", 330, "w", True), ("folder", "Folder", 250, "w", True),
               ("chapters", "Chapters", 88, "e", False), ("changed", "Changed", 108, "w", False),
               ("checked", "Checked", 104, "w", False), ("glossary", "Glossary", 88, "center", False),
               ("state", "Status", 140, "w", False))
    NEWEST_FIRST = ("chapters", "changed", "checked")       # these sort from the biggest / newest when clicked

    def __init__(self, parent, root_var: tk.StringVar, current: str, on_use, on_close=None):
        """root_var: the Glossarion library folder (remembered by the window's settings); current: the folder
        picked on the Check tab (selected in the list); on_use(entry, name): called with the chosen novel;
        on_close(): called when the window closes (the app saves its settings, so the folder is remembered)."""
        c = COLORS
        self.root_var, self.on_use, self.on_close = root_var, on_use, on_close
        self.current = str(current or "").strip()
        self.entries: list[library.Entry] = []
        self.checked: dict[str, float] = {}             # folder -> when its report.html was last written
        self.summaries: dict[str, dict] = {}            # folder -> progress_summary (read when a novel is looked at)
        self.pending: set[str] = set()
        self.q: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.generation = 0
        self.scanning = False
        self.sort, self.reverse = "changed", True
        self.progress = (0, 0)
        self.note = ""                                  # shown when no scan is running (an error, a hint)
        self.last_refresh = 0.0
        self.dirty = False
        self.after_id = None
        self.summary_job = None
        self.top = top = tk.Toplevel(parent)
        top.title("NovelQA — Library")
        top.configure(background=c["bg"])
        top.transient(parent)
        width, height = min(1160, top.winfo_screenwidth() - 80), min(720, top.winfo_screenheight() - 140)
        top.geometry(f"{width}x{height}")                 # a small screen still shows the whole window
        top.minsize(min(860, width), min(520, height))
        top.protocol("WM_DELETE_WINDOW", self.close)
        frame = ttk.Frame(top, padding=10)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(2, weight=1)

        head = ttk.Frame(frame)
        head.grid(row=0, column=0, sticky="ew")
        head.columnconfigure(1, weight=1)
        ttk.Label(head, text="Glossarion folder").grid(row=0, column=0, sticky="w", padx=(0, 8))
        entry = ttk.Entry(head, textvariable=root_var)
        entry.grid(row=0, column=1, sticky="ew")
        entry.bind("<Return>", lambda _e: self.start_scan())
        ttk.Button(head, text="Folder…", command=self.choose_folder).grid(row=0, column=2, padx=(6, 0))
        ttk.Button(head, text="Rescan", command=lambda: self.start_scan(force=True)).grid(row=0, column=3,
                                                                                         padx=(6, 0))
        ttk.Label(head, text="Search").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.query = tk.StringVar()
        self.search = ttk.Entry(head, textvariable=self.query)
        self.search.grid(row=1, column=1, sticky="ew", pady=(8, 0))
        self.query.trace_add("write", lambda *_: self.refresh(select_first=True))
        self.count = ttk.Label(head, text="", foreground=c["muted"])
        self.count.grid(row=1, column=2, columnspan=2, sticky="e", padx=(8, 0), pady=(8, 0))
        ttk.Label(frame, foreground=c["muted"], wraplength=1060, justify="left",
                  text="The English name is read from the translated EPUB inside each folder. Click a heading to "
                       "sort; Checked = when NovelQA last wrote a report for it. Double-click a novel (or press "
                       "Enter) to use it on the Check tab.").grid(row=1, column=0, sticky="w", pady=(6, 6))

        box = ttk.Frame(frame)
        box.grid(row=2, column=0, sticky="nsew")
        box.columnconfigure(0, weight=1)
        box.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(box, columns=[col[0] for col in self.COLUMNS], show="headings",
                                 selectmode="browse")
        bar = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        bar.grid(row=0, column=1, sticky="ns")
        for key, label, width, anchor, stretch in self.COLUMNS:
            self.tree.heading(key, text=label, command=lambda k=key: self.sort_by(k))
            self.tree.column(key, width=width, anchor=anchor, stretch=stretch, minwidth=50)
        self.tree.tag_configure("dim", foreground=c["muted"])
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.bind("<Double-1>", self._double)
        self.tree.bind("<Return>", self.use)
        top.bind("<Escape>", lambda _e: self.close())
        self.search.bind("<Return>", self.use)
        self.search.bind("<Down>", self._into_list)

        self.detail = TextBox(frame, height=9, wrap="word", state="disabled")
        self.detail.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        bottom = ttk.Frame(frame)
        bottom.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self.use_btn = ttk.Button(bottom, text="Use this novel", command=self.use, state="disabled")
        self.use_btn.pack(side="left")
        self.open_btn = ttk.Button(bottom, text="Open folder", command=self.open_folder, state="disabled")
        self.open_btn.pack(side="left", padx=6)
        ttk.Button(bottom, text="Close", command=self.close).pack(side="right")
        self.status = ttk.Label(bottom, text="", foreground=c["muted"])
        self.status.pack(side="right", padx=10)

        title_widgets(top)
        dark_title_bar(top)
        self._headings()
        self._render(None)
        self.start_scan()
        self._poll()
        self.search.focus_set()
        top.update_idletasks()
        try:
            top.grab_set()
        except tk.TclError:                              # the window is not on screen yet (some Linux desktops)
            pass

    # ---- scanning
    def start_scan(self, force: bool = False) -> None:
        self.stop.set()                                   # an earlier scan ends at its next folder
        self.stop = stop = threading.Event()
        self.generation += 1
        gen = self.generation
        self.entries, self.checked, self.progress, self.note = [], {}, (0, 0), ""
        root = Path(self.root_var.get().strip()) if self.root_var.get().strip() else None
        if root is None or not root.is_dir():
            self.scanning = False
            self.note = "Choose your Glossarion folder (Folder…)."
            self.refresh()
            return
        self.scanning = True

        def work():
            try:
                for n, total, entry in library.iter_scan(root, stop=stop.is_set, use_cache=not force):
                    self.q.put((gen, "entry", n, total, entry))
                self.q.put((gen, "done"))
            except Exception as e:                        # noqa: BLE001 - shown in the window, never a crash
                self.q.put((gen, "error", str(e)))

        threading.Thread(target=work, daemon=True).start()
        self.refresh()

    def _poll(self) -> None:
        changed = False
        try:
            for _ in range(500):
                gen, kind, *rest = self.q.get_nowait()
                if kind == "summary":                      # not tied to a scan
                    folder, summary = rest
                    self.pending.discard(folder)
                    self.summaries[folder] = summary
                    cur = self._selected()
                    if cur is not None and cur.folder == folder:
                        self._render(cur)
                    continue
                if gen != self.generation:
                    continue
                if kind == "entry":
                    n, total, entry = rest
                    self.entries.append(entry)
                    self.progress = (n, total)
                    changed = True
                elif kind == "done":
                    self.scanning = False
                    self._compute_checked()
                    changed = True
                elif kind == "error":
                    self.scanning = False
                    self.note = f"The scan stopped: {rest[0][:160]}"
                    changed = True
        except queue.Empty:
            pass
        now = time.monotonic()
        if (changed or self.dirty) and (not self.scanning or now - self.last_refresh > 0.3):
            self.refresh()
            self.dirty = False
        elif changed:
            self.dirty = True
        try:
            self.after_id = self.top.after(80, self._poll)
        except tk.TclError:
            self.after_id = None

    def _compute_checked(self) -> None:
        names = library.display_names(self.entries)
        out = {}
        for e in self.entries:
            best = 0.0
            for name in {names[e.folder], e.name}:        # a novel checked before keeps its old report folder
                try:
                    best = max(best, (report_dir_for(name) / "report.html").stat().st_mtime)
                except OSError:
                    pass
            out[e.folder] = best
        self.checked = out

    # ---- list
    def _sort_key(self):
        if self.sort == "checked":
            return lambda e: (self.checked.get(e.folder, 0.0), (e.title or e.name).casefold())
        return library.SORTS[self.sort]

    def sort_by(self, column: str) -> None:
        if column == self.sort:
            self.reverse = not self.reverse
        else:
            self.sort, self.reverse = column, column in self.NEWEST_FIRST
        self.refresh()

    def _headings(self) -> None:
        for key, label, *_ in self.COLUMNS:
            arrow = (" ▼" if self.reverse else " ▲") if key == self.sort else ""
            self.tree.heading(key, text=label + arrow)

    def _values(self, e: library.Entry) -> tuple:
        stamp = self.checked.get(e.folder, 0.0)
        return (e.title or "—", e.name, e.chapters or "", library.when(e.modified)[:10], library.when(stamp)[:10],
                "yes" if e.glossary else "", library.STATE_TEXT[e.state])

    def refresh(self, select_first: bool = False) -> None:
        self.last_refresh = time.monotonic()
        index = {e.folder: n for n, e in enumerate(self.entries)}
        rows = library.search(self.entries, self.query.get())
        rows.sort(key=self._sort_key(), reverse=self.reverse)
        selection = self.tree.selection()
        keep = selection[0] if selection else None
        self.tree.delete(*self.tree.get_children())
        for e in rows:
            self.tree.insert("", "end", iid=f"e{index[e.folder]}", values=self._values(e),
                             tags=() if e.usable else ("dim",))
        target = f"e{index[rows[0].folder]}" if (select_first and rows) else keep
        if target is None and self.current:             # the novel picked on the Check tab, once it is listed
            hit = next((f"e{n}" for n, e in enumerate(self.entries) if Path(e.folder) == Path(self.current)), None)
            if hit and self.tree.exists(hit):
                target, self.current = hit, ""
        if target and self.tree.exists(target):
            self.tree.selection_set(target)
            self.tree.focus(target)
            self.tree.see(target)
        self._headings()
        total = len(self.entries)
        text = f"{len(rows)} of {total} novels" if self.query.get().strip() else f"{total} novels"
        self.count.configure(text=text)
        n, of = self.progress
        self.status.configure(text=f"Reading folders… {n}/{of}" if self.scanning else self.note)
        self._on_select()

    # ---- selection
    def _selected(self) -> library.Entry | None:
        sel = self.tree.selection()
        if not sel:
            return None
        try:
            return self.entries[int(sel[0][1:])]
        except (ValueError, IndexError):
            return None

    def _on_select(self, _event=None) -> None:
        e = self._selected()
        self.use_btn.configure(state="normal" if e is not None and e.usable else "disabled")
        self.open_btn.configure(state="normal" if e is not None else "disabled")
        self._render(e)
        if self.summary_job is not None:
            self.top.after_cancel(self.summary_job)
            self.summary_job = None
        if e is not None and e.progress and e.folder not in self.summaries and e.folder not in self.pending:
            self.summary_job = self.top.after(350, self._load_summary)    # not while the arrow keys scroll past

    def _load_summary(self) -> None:
        """The exact chapter numbers of the selected novel (its progress file is big, so only this one)."""
        self.summary_job = None
        e = self._selected()
        if e is None or e.folder in self.summaries or e.folder in self.pending:
            return
        self.pending.add(e.folder)
        folder = e.folder

        def work():
            self.q.put((None, "summary", folder, library.progress_summary(folder)))

        threading.Thread(target=work, daemon=True).start()

    def _render(self, e: library.Entry | None) -> None:
        if e is None:
            text = "Pick a novel from the list." if self.entries else \
                ("Reading the folders…" if self.scanning else "No novel folders found here.")
        else:
            text = library.describe(e, checked=library.when(self.checked.get(e.folder, 0.0)),
                                    summary=self.summaries.get(e.folder))
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def _into_list(self, _event=None):
        kids = self.tree.get_children()
        if kids:
            if not self.tree.selection():
                self.tree.selection_set(kids[0])
            self.tree.focus_set()
            self.tree.focus(self.tree.selection()[0])
        return "break"

    def _double(self, event) -> None:
        if self.tree.identify_row(event.y):
            self.use()

    # ---- actions
    def choose_folder(self) -> None:
        start = self.root_var.get().strip()
        folder = filedialog.askdirectory(parent=self.top, initialdir=start if Path(start).is_dir() else
                                         str(Path.home()), title="Your Glossarion folder")
        if folder:
            self.root_var.set(folder)
            self.start_scan()

    def open_folder(self) -> None:
        e = self._selected()
        if e is not None:
            open_path(Path(e.folder))

    def use(self, _event=None):
        e = self._selected()
        if e is None:
            return "break"
        if not e.usable:
            messagebox.showinfo("NovelQA", f"{library.STATE_TEXT[e.state]}: {library.STATE_HELP[e.state]}",
                                parent=self.top)
            return "break"
        names = library.display_names(self.entries)
        self.close()
        self.on_use(e, names.get(e.folder, e.label))
        return "break"

    def close(self) -> None:
        self.stop.set()
        if self.summary_job is not None:
            try:
                self.top.after_cancel(self.summary_job)
            except tk.TclError:
                pass
            self.summary_job = None
        if self.after_id is not None:
            try:
                self.top.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None
        try:
            self.top.grab_release()
            self.top.destroy()
        except tk.TclError:
            pass
        if self.on_close is not None:
            self.on_close()
            self.on_close = None                          # once, however the window was closed
