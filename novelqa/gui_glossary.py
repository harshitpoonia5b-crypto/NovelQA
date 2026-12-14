"""Review window for the glossary fixer: tick the translations you want, edit any of them, save the glossary."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import glossary_fixer
from .gui import COLORS, dark_title_bar, title_widgets

SHOWS = ("Fixes and unsure fixes", "Sure fixes", "Unsure fixes", "Kept (names)", "Everything")


class ReviewWindow:
    def __init__(self, parent, proposals_file: Path, on_done=None):
        c = COLORS
        self.glossary, self.proposals = glossary_fixer.load_proposals(proposals_file)
        self.on_done = on_done
        self.top = top = tk.Toplevel(parent)
        top.title("NovelQA — Glossary review")
        top.configure(background=c["bg"])
        top.transient(parent)
        top.geometry(f"{min(1180, top.winfo_screenwidth() - 80)}x{min(700, top.winfo_screenheight() - 140)}")
        top.minsize(800, 440)
        frame = ttk.Frame(top, padding=10)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(2, weight=1)
        ttk.Label(frame, foreground=c["muted"], wraplength=1100, justify="left",
                  text="Ticked rows are written. Click the first column (or press Space) to tick or untick; double-click "
                       "a New cell to edit it - an edited row is ticked. Unsure fixes are not ticked: check them. "
                       f"Glossary: {self.glossary}").grid(row=0, column=0, sticky="w")
        bar = ttk.Frame(frame)
        bar.grid(row=1, column=0, sticky="ew", pady=(8, 6))
        ttk.Label(bar, text="Show").pack(side="left")
        self.show = tk.StringVar(value=SHOWS[0])
        box = ttk.Combobox(bar, textvariable=self.show, values=SHOWS, state="readonly", width=24)
        box.pack(side="left", padx=6)
        box.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
        ttk.Button(bar, text="Tick all sure fixes", command=lambda: self.tick("sure")).pack(side="left", padx=(12, 0))
        ttk.Button(bar, text="Tick all shown", command=lambda: self.tick("shown")).pack(side="left", padx=6)
        ttk.Button(bar, text="Untick all", command=lambda: self.tick("none")).pack(side="left")
        self.count = ttk.Label(bar, text="", foreground=c["muted"])
        self.count.pack(side="right")
        cols = ("use", "raw", "old", "new", "kind", "sure", "reason")
        box = ttk.Frame(frame)
        box.grid(row=2, column=0, sticky="nsew")
        box.columnconfigure(0, weight=1)
        box.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(box, columns=cols, show="headings", selectmode="browse")
        for key, label, width, stretch in (("use", "Use", 44, False), ("raw", "Original", 190, False),
                                           ("old", "Now", 210, True), ("new", "New (editable)", 260, True),
                                           ("kind", "Kind", 80, False), ("sure", "Sure", 50, False),
                                           ("reason", "Why", 300, True)):
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, stretch=stretch, minwidth=40, anchor="center" if key in ("use", "sure") else "w")
        bar2 = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar2.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        bar2.grid(row=0, column=1, sticky="ns")
        self.tree.tag_configure("off", foreground=c["muted"])
        self.tree.bind("<Button-1>", self._click)
        self.tree.bind("<space>", self._space)
        self.tree.bind("<Double-1>", self._edit)
        bottom = ttk.Frame(frame)
        bottom.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(bottom, text="Save glossary…", command=self.save).pack(side="left")
        ttk.Button(bottom, text="Close", command=top.destroy).pack(side="right")
        self.status = ttk.Label(bottom, text="", foreground=c["muted"])
        self.status.pack(side="right", padx=10)
        title_widgets(top)
        dark_title_bar(top)
        self.refresh()

    # ---- list
    def _visible(self, p: dict) -> bool:
        s = self.show.get()
        if s == "Everything":
            return True
        if s == "Kept (names)":
            return p["action"] != "fix"
        if p["action"] != "fix" and not p["new"]:
            return False
        return {"Sure fixes": p["sure"], "Unsure fixes": not p["sure"]}.get(s, True)

    def refresh(self) -> None:
        sel = self.tree.selection()
        keep = sel[0] if sel else None
        self.tree.delete(*self.tree.get_children())
        shown = 0
        for n, p in enumerate(self.proposals):
            if not self._visible(p):
                continue
            shown += 1
            self.tree.insert("", "end", iid=f"p{n}", values=(
                "☑" if p["apply"] else "☐", p["raw"], p["old"], p["new"] or ("(kept)" if p["action"] == "keep" else ""),
                p["kind"], "yes" if p["sure"] else "no", p["reason"]), tags=() if p["apply"] else ("off",))
        if keep and self.tree.exists(keep):
            self.tree.selection_set(keep)
        n_on = sum(1 for p in self.proposals if p["apply"])
        self.count.configure(text=f"{shown} shown, {n_on} ticked of {len(self.proposals)}")

    def _row(self, iid: str) -> dict:
        return self.proposals[int(iid[1:])]

    def _toggle(self, iid: str) -> None:
        p = self._row(iid)
        if not p["new"]:
            self.status.configure(text="Nothing to write for this row: type a New translation first.")
            return
        p["apply"] = not p["apply"]
        self.refresh()

    def _click(self, event) -> None:
        if self.tree.identify_region(event.x, event.y) == "cell" and self.tree.identify_column(event.x) == "#1":
            iid = self.tree.identify_row(event.y)
            if iid:
                self._toggle(iid)

    def _space(self, _event) -> str:
        sel = self.tree.selection()
        if sel:
            self._toggle(sel[0])
        return "break"

    def tick(self, what: str) -> None:
        for p in self.proposals:
            if what == "none":
                p["apply"] = False
            elif p["new"] and (what == "shown" and self._visible(p) or what == "sure" and p["action"] == "fix" and p["sure"]):
                p["apply"] = True
        self.refresh()

    def _edit(self, event) -> None:
        iid = self.tree.identify_row(event.y)
        if not iid or self.tree.identify_column(event.x) != "#4":
            return
        x, y, w, h = self.tree.bbox(iid, "#4")
        p = self._row(iid)
        entry = ttk.Entry(self.tree)
        entry.insert(0, p["new"])
        entry.place(x=x, y=y, width=w, height=h)
        entry.focus_set()

        def done(_e=None):
            text = " ".join(entry.get().split())
            entry.destroy()
            if text and text != p["old"]:
                p["new"], p["apply"] = text, True
            self.refresh()

        entry.bind("<Return>", done)
        entry.bind("<FocusOut>", done)
        entry.bind("<Escape>", lambda _e: (entry.destroy(), None))

    # ---- save
    def save(self) -> None:
        src = Path(self.glossary)
        todo = sum(1 for p in self.proposals if p["apply"] and p["new"])
        if not todo:
            messagebox.showinfo("NovelQA", "Nothing is ticked.", parent=self.top)
            return
        target = filedialog.asksaveasfilename(parent=self.top, title="Save the fixed glossary",
                                              initialdir=str(src.parent), initialfile=f"{src.stem}_fixed{src.suffix}",
                                              defaultextension=src.suffix)
        if not target:
            return
        try:
            out, n, problems = glossary_fixer.apply(src, self.proposals, out_path=Path(target))
        except (OSError, ValueError) as e:
            messagebox.showerror("NovelQA", f"Could not save: {e}", parent=self.top)
            return
        msg = f"Saved {n} translation(s) to {out}"
        if problems:
            msg += "\n\nNot written:\n" + "\n".join(problems[:10])
        messagebox.showinfo("NovelQA", msg, parent=self.top)
        self.status.configure(text=f"Saved {out.name}")
        if self.on_done:
            self.on_done(out)
