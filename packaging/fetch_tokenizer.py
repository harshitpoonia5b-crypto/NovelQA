"""Download the o200k_base tokenizer vocabulary into build/tiktoken_cache so the app can bundle it."""
import os
from pathlib import Path

cache = Path(__file__).resolve().parents[1] / "build" / "tiktoken_cache"
cache.mkdir(parents=True, exist_ok=True)
os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)

import tiktoken  # noqa: E402

tiktoken.get_encoding("o200k_base")
print(f"tokenizer vocabulary cached in {cache} ({sum(f.stat().st_size for f in cache.iterdir()) // 1024} KB)")
