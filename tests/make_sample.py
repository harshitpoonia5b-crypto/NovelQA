"""Write a small invented sample (SDLXLIFF + glossary) for trying the tool or smoke-testing a build.

    python tests/make_sample.py OUTPUT_FOLDER
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import GLOSSARY, sdlxliff_bytes  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "sample")
out.mkdir(parents=True, exist_ok=True)
(out / "chapter0001.xhtml.sdlxliff").write_bytes(sdlxliff_bytes())
(out / "glossary.txt").write_text(GLOSSARY, encoding="utf-8")
print(f"Sample written to {out}")
