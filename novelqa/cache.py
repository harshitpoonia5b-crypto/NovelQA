"""On-disk cache shared by all runs and novels.

* align/  - paragraph alignment per chapter (keyed by the chapter text, glossary and aligner version), so
            re-runs only align chapters that changed
* ai/     - AI answers (keyed by model + prompt), so a request is never paid for twice

Default folder: data/cache next to the program (see paths.py). Safe to delete.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def default_dir() -> Path:
    from .paths import data_dir
    return data_dir() / "cache"


class Cache:
    def __init__(self, root: Path | str | None = None, enabled: bool = True):
        self.root = Path(root) if root else default_dir()
        self.enabled = enabled
        self.hits = 0
        self.misses = 0

    def dir(self, kind: str) -> Path | None:
        return self.root / kind if self.enabled else None

    def get(self, kind: str, key: str):
        if not self.enabled:
            return None
        try:
            value = json.loads((self.root / kind / f"{key}.json").read_text(encoding="utf-8"))
            self.hits += 1
            return value
        except (OSError, ValueError):
            self.misses += 1
            return None

    def put(self, kind: str, key: str, value) -> None:
        if not self.enabled:
            return
        try:
            p = self.root / kind / f"{key}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass


def text_key(*parts) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()
