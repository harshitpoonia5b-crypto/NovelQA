"""Where NovelQA keeps its files.

* reports/<novel name>/  next to the program (the folder NovelQA.exe was extracted to, or translation-qa/ when
  run from source) - one folder per novel, created automatically
* data/                  knowledge file, cache and window settings, also next to the program; if that folder is
  not writable (e.g. under Program Files) they go to %APPDATA%\\NovelQA (~/.config/NovelQA elsewhere)
"""
from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from pathlib import Path


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def safe_name(name: str) -> str:
    """A novel name usable as a folder name on Windows, macOS and Linux (Korean/Chinese kept)."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return name[:120] or "novel"


def reports_dir() -> Path:
    return app_dir() / "reports"


def report_dir_for(name: str) -> Path:
    return reports_dir() / safe_name(name)


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".novelqa-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


@lru_cache(maxsize=1)
def data_dir() -> Path:
    local = app_dir() / "data"
    if _writable(local):
        return local
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "NovelQA"
