"""Token counting for request budgets.

Uses OpenAI's `tiktoken` (o200k_base, the GPT-4o/4.1/5/o-series vocabulary) when it is installed and its
vocabulary file can be loaded; otherwise a deliberately cautious estimate: about one token per Hangul/Hanzi/
kana character and one per ~3.5 other characters (real counts are usually a bit lower).
"""
from __future__ import annotations

import math
import os
import re
import sys

_CJK = re.compile(r"[가-힣㄰-㆏一-鿿㐀-䶿぀-ヿ]")

if getattr(sys, "frozen", False):          # packaged app: use the vocabulary bundled next to the code
    _bundled = os.path.join(getattr(sys, "_MEIPASS", ""), "tiktoken_cache")
    if os.path.isdir(_bundled):
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", _bundled)

try:  # pragma: no cover - depends on the environment
    import tiktoken

    _enc = tiktoken.get_encoding("o200k_base")

    def count_tokens(text: str) -> int:
        return len(_enc.encode(text, disallowed_special=()))

    EXACT = True
except Exception:  # pragma: no cover
    def count_tokens(text: str) -> int:
        cjk = len(_CJK.findall(text))
        return math.ceil(cjk * 1.0 + (len(text) - cjk) / 3.5)

    EXACT = False

MESSAGE_OVERHEAD = 12      # role markers and formatting around system + user messages


def request_tokens(system: str, user: str) -> int:
    return count_tokens(system) + count_tokens(user) + MESSAGE_OVERHEAD
