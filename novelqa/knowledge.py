"""Your romanization knowledge: words to translate, words that are fine as they are, and findings that were
dismissed as false positives. It starts from the built-in lists in lexicon.py and grows in a JSON file as you
or the AI confirm things, so later runs catch (or skip) them without asking the AI again.

Default file: data/knowledge.json next to the program (see paths.py).
The file is plain JSON and safe to edit by hand.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from .lexicon import ACCEPTED, CHINESE_ROMANIZED, KOREAN_ROMANIZED


def default_path() -> Path:
    from .paths import data_dir
    return data_dir() / "knowledge.json"


def finding_key(issue) -> str:
    """Stable identity of a finding, used to remember dismissals."""
    if getattr(issue, "key", ""):
        return issue.key
    raw = "|".join([issue.chapter, issue.loc, issue.source[:200], issue.target[:200]])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class Knowledge:
    def __init__(self, path: Path | str | None = None, learn: bool = True):
        self.path = Path(path) if path else default_path()
        self.learn_enabled = learn
        self.data = {"version": 1, "translate": {}, "accepted": {}, "dismissed": {}}
        self.dirty = False
        self.roman_list = None                  # romanlist.RomanList: the user's own list wins over everything
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
            for k in ("translate", "accepted", "dismissed"):
                if isinstance(stored.get(k), dict):
                    self.data[k].update(stored[k])
        except (OSError, ValueError):
            pass

    # ---- lookups
    def status(self, word: str) -> str | None:
        """'accepted' (fine as is), 'translate' (should be translated) or None (unknown)."""
        w = word.lower().replace("’", "'")
        if self.roman_list is not None:
            listed = self.roman_list.status(w)
            if listed:
                return listed
        if w in self.data["accepted"]:
            return "accepted"
        if w in self.data["translate"]:
            return "translate"
        if w in ACCEPTED:
            return "accepted"
        if w in KOREAN_ROMANIZED or w in CHINESE_ROMANIZED:
            return "translate"
        return None

    def meaning(self, word: str) -> str:
        w = word.lower()
        if self.roman_list is not None and self.roman_list.meaning(w):
            return self.roman_list.meaning(w)
        entry = self.data["translate"].get(w)
        if entry:
            return entry.get("meaning", "")
        return KOREAN_ROMANIZED.get(w) or CHINESE_ROMANIZED.get(w) or ""

    def accepted_phrases(self) -> list[str]:
        """Multi-word accepted terms such as 'mount hua', longest first."""
        words = [w for w in set(ACCEPTED) | set(self.data["accepted"]) if " " in w]
        words = [w for w in words if w not in self.data["translate"]]
        return sorted(words, key=len, reverse=True)

    def translate_words(self) -> set[str]:
        out = set(KOREAN_ROMANIZED) | set(CHINESE_ROMANIZED) | set(self.data["translate"])
        return {w for w in out if self.status(w) == "translate"}

    def is_dismissed(self, code: str, key: str) -> bool:
        return f"{code}:{key}" in self.data["dismissed"]

    # ---- learning
    def _stamp(self, **kw) -> dict:
        return dict({k: v for k, v in kw.items() if v}, added=date.today().isoformat())

    def learn(self, word: str, meaning: str = "", example: str = "", source: str = "ai") -> None:
        w = word.lower().strip()
        if not self.learn_enabled or not w or self.data["translate"].get(w, {}).get("source") == "user":
            return
        self.data["accepted"].pop(w, None)
        self.data["translate"][w] = self._stamp(meaning=meaning, example=example[:160], source=source)
        self.dirty = True

    def accept(self, word: str, reason: str = "", source: str = "ai") -> None:
        w = word.lower().strip()
        if not self.learn_enabled or not w or self.data["accepted"].get(w, {}).get("source") == "user":
            return
        self.data["translate"].pop(w, None)
        self.data["accepted"][w] = self._stamp(reason=reason, source=source)
        self.dirty = True

    def dismiss(self, code: str, key: str, reason: str = "", label: str = "") -> None:
        if not self.learn_enabled:
            return
        self.data["dismissed"][f"{code}:{key}"] = self._stamp(reason=reason[:200], finding=label[:160])
        self.dirty = True

    def save(self) -> Path | None:
        if not self.dirty or not self.learn_enabled:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        self.dirty = False
        return self.path
