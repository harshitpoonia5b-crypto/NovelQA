# PyInstaller recipe: builds NovelQA (window app) and novelqa-cli (command line).
#
#   cd translation-qa
#   pip install pyinstaller wordfreq tiktoken pypinyin
#   python packaging/fetch_tokenizer.py          # optional: bundle the tokenizer vocabulary
#   pyinstaller packaging/novelqa.spec --noconfirm
#
# Output: dist/NovelQA(.exe) and dist/novelqa-cli(.exe)
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

ROOT = Path(SPECPATH).resolve().parent
datas, hidden = [(str(ROOT / "novelqa" / "assets"), "novelqa/assets")], []   # Lexend font for EPUB output
hidden += ["sqlite3", "novelqa.checks.ai_material", "novelqa.benchmark", "novelqa.library"]   # imported inside functions

try:                                   # English word frequencies only (keeps the program small)
    import wordfreq
    datas += [(str(f), "wordfreq/data") for f in (Path(wordfreq.__file__).parent / "data").glob("*_en.msgpack.gz")]
    datas += collect_data_files("langcodes")
    hidden += ["wordfreq"]
except ImportError:
    pass
try:                                   # exact token counts; vocabulary bundled if fetched beforehand
    import tiktoken  # noqa: F401
    hidden += ["tiktoken", "tiktoken_ext", "tiktoken_ext.openai_public"]
    cache = ROOT / "build" / "tiktoken_cache"
    if cache.is_dir() and any(cache.iterdir()):
        datas.append((str(cache), "tiktoken_cache"))
except ImportError:
    pass
try:                                   # Chinese novels
    import pypinyin  # noqa: F401
    datas += collect_data_files("pypinyin")
    hidden += ["pypinyin"]
except ImportError:
    pass

try:
    import tkinter  # noqa: F401
    HAVE_TK = True
except ImportError:
    HAVE_TK = False


def program(script, name, console, excludes=(), extra=()):
    a = Analysis([str(ROOT / script)], pathex=[str(ROOT)], datas=datas, hiddenimports=hidden + list(extra),
                 excludes=list(excludes))
    pyz = PYZ(a.pure)
    return EXE(pyz, a.scripts, a.binaries, a.datas, name=name, console=console, upx=False,
               icon=None)


program("novelqa_cli.py", "novelqa-cli", console=True, excludes=["tkinter"])
if HAVE_TK:
    program("novelqa_app.py", "NovelQA", console=False, extra=["novelqa.gui_library"])   # the Library window
