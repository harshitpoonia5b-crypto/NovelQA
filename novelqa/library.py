"""Your Glossarion library: every novel folder under one root, listed with its English name.

Glossarion names an output folder after the source file - usually the Korean or Chinese title - but the translated
EPUB inside it has the English title. This module reads that title (the EPUB's metadata title, else the EPUB's file
name, else metadata.json, else the folder's own name when that is English) so the folders can be listed, searched
and picked by the name you know. Read only: nothing in a folder is changed.

A full scan of hundreds of folders must be quick, so it only lists each folder's files and opens the EPUB's small
package file: translation_progress.json (18 MB for one novel - it holds the chunk texts) is NOT read for the list.
The exact chapter numbers of one novel come from progress_summary(), read when that novel is looked at.

* scan_folder(folder)    one Entry: English title, translated chapter files, glossary, whether it can be checked
* iter_scan(root) / scan(root)  every subfolder; unchanged folders come from a small cache (library_cache.json)
* display_names(...)     the novel name for each entry: the English title, plus the folder name where two share one
* search(entries, text)  the entries matching the typed words (English title, folder name or EPUB name)
* progress_summary(folder)  completed / total / marked chapters and the models, from translation_progress.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

from .glossarion import DONE, PROGRESS, RAW_CHAPTERS

CACHE_VERSION = 1
CACHE_NAME = "library_cache.json"
MAX_EPUBS = 4                    # EPUBs read per folder (the newest ones) when looking for the English title
MAX_OPF = 5_000_000              # a package file larger than this is not read
ENGLISH_SHARE = 0.5              # a title counts as English when at least this share of its letters is Latin
NAME_LIMIT = 64                  # longest English title used as a novel name (the report folder is named after it)
PAGE_EXT = (".html", ".xhtml", ".htm", ".xht")
# pages Glossarion writes next to the chapters that are not chapters (its own reports, the cover)
NOT_CHAPTERS = ("validation_results", "truncation_failures", "cover.", "nav.", "toc.")

STATE_TEXT = {
    "ready": "Ready",
    "no-raw": "No raw chapters",
    "empty": "Nothing translated",
    "epub": "EPUB only",
    "none": "Nothing to check",
}
STATE_HELP = {
    "ready": "Glossarion's progress file, the raw chapters and the translated chapters are all there.",
    "no-raw": f"{PROGRESS} is there but {RAW_CHAPTERS} (the raw chapters) is not, so there is nothing to compare "
              "the translation with.",
    "empty": "Glossarion has not translated any chapter in this folder (or the chapter files are gone).",
    "epub": f"No {PROGRESS}: only the translated EPUB can be checked, without the raw text (translation-only "
            "checks).",
    "none": f"No {PROGRESS} and no EPUB: nothing NovelQA can read here.",
}
_CJK = re.compile("[ᄀ-ᇿ぀-ヿ㄰-㆏㐀-䶿一-鿿가-힯豈-﫿"
                  "ｦ-ﾟ]")
_LATIN = re.compile("[A-Za-z]")
_TITLE_KEYS = ("translated_title", "title_translated", "english_title", "title_en", "title")


def default_root() -> Path:
    """Where Glossarion normally keeps its output folders: Documents\\Glossarion."""
    return Path.home() / "Documents" / "Glossarion"


def looks_english(text: str) -> bool:
    """Mostly Latin letters (a title with a Korean name in brackets still counts; a Korean title does not)."""
    latin, cjk = len(_LATIN.findall(text)), len(_CJK.findall(text))
    return latin >= 3 and latin >= ENGLISH_SHARE * (latin + cjk)


def clean_stem(stem: str) -> str:
    """An EPUB file name as a title: underscores become spaces."""
    return re.sub(r"\s+", " ", stem.replace("_", " ")).strip(" .-")


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def epub_info(path) -> dict:
    """{"title", "language", "creator"} from an EPUB's package file ({} when it cannot be read). Only the small
    container and package files are opened, never the chapters."""
    try:
        with zipfile.ZipFile(path) as z:
            container = ET.fromstring(z.read("META-INF/container.xml"))
            rootfile = next(e.get("full-path") for e in container.iter() if _local(e.tag) == "rootfile")
            if z.getinfo(rootfile).file_size > MAX_OPF:
                return {}
            opf = ET.fromstring(z.read(rootfile))
    except Exception:                    # noqa: BLE001 - any odd or damaged file: the scan goes on without it
        return {}
    info: dict = {}
    for e in opf.iter():
        name = _local(e.tag)
        if name in ("title", "language", "creator") and name not in info and (e.text or "").strip():
            info[name] = re.sub(r"\s+", " ", e.text.strip())
    return info


def _read_json(path: Path, limit: int = 2_000_000):
    try:
        if path.stat().st_size > limit:
            return None
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _metadata_titles(folder: Path) -> list[str]:
    """Title fields of Glossarion's metadata.json (the translated one first)."""
    data = _read_json(folder / "metadata.json")
    if not isinstance(data, dict):
        return []
    return [data[k].strip() for k in _TITLE_KEYS if isinstance(data.get(k), str) and data[k].strip()]


def _source_epub(folder: Path) -> str:
    """The raw EPUB this folder was translated from (Glossarion's source_epub.txt), when it left one."""
    try:
        return (folder / "source_epub.txt").read_text(encoding="utf-8-sig", errors="replace").strip()[:500]
    except OSError:
        return ""


def _glossary_name(names) -> str:
    """The glossary file Glossarion's folder loader would use (same rule as glossarion.load_folder)."""
    for name in ("glossary.csv", "glossary.json", "glossary.txt"):
        if name in names:
            return name
    return next(iter(sorted(n for n in names if n.endswith("_glossary.csv"))), "")


def is_chapter_file(name: str) -> bool:
    """A translated chapter page in a Glossarion folder: response_0012_….html (older Glossarion) or the source
    chapter's own name (chapter0012.xhtml), but not the cover or Glossarion's report pages."""
    low = name.lower()
    return low.endswith(PAGE_EXT) and not low.startswith(NOT_CHAPTERS)


@dataclass
class Entry:
    folder: str                      # the folder's full path
    name: str                        # the folder's name (often Korean or Chinese)
    title: str = ""                  # the English title; "" when none was found
    title_from: str = ""             # "EPUB title", "EPUB file name", "metadata.json" or "folder name"
    epub: str = ""                   # file name of the translated EPUB ("" when there is none)
    epubs: list = field(default_factory=list)       # every EPUB file name in the folder
    chapters: int = 0                # translated chapter files in the folder
    progress: bool = False           # translation_progress.json is there
    raw: bool = False                # chapters_full.json (the raw chapters) is there
    glossary: str = ""               # the glossary file, when there is one
    source: str = ""                 # the raw EPUB it was translated from (source_epub.txt)
    modified: float = 0.0            # when the folder, its progress file or its EPUB last changed

    @property
    def state(self) -> str:
        if self.progress:
            if not self.raw:
                return "no-raw"
            return "ready" if self.chapters else "empty"
        return "epub" if self.epub else "none"

    @property
    def usable(self) -> bool:
        return self.state in ("ready", "epub")

    @property
    def label(self) -> str:
        return self.title or self.name

    @property
    def epub_path(self) -> str:
        return str(Path(self.folder) / self.epub) if self.epub else ""


def _listing(folder: Path) -> tuple[dict, int]:
    """({file name: (size, mtime_ns)} of the folder's own files except the chapter pages, number of chapter
    pages). One directory listing: a folder with 600 chapters costs no more than one with 6."""
    files, chapters = {}, 0
    try:
        with os.scandir(folder) as it:
            for e in it:
                try:
                    if not e.is_file():
                        continue
                    if is_chapter_file(e.name):
                        chapters += 1
                        continue
                    st = e.stat()
                    files[e.name] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    continue
    except OSError:
        pass
    return files, chapters


def _signature(files: dict, chapters: int) -> str:
    return hashlib.sha1(repr((CACHE_VERSION, sorted(files.items()), chapters)).encode("utf-8")).hexdigest()


def _build(folder: Path, files: dict, chapters: int) -> Entry:
    e = Entry(folder=str(folder), name=folder.name, chapters=chapters)
    e.progress, e.raw = PROGRESS in files, RAW_CHAPTERS in files
    e.glossary = _glossary_name(files)
    e.epubs = sorted((n for n in files if n.lower().endswith(".epub")), key=lambda n: (-files[n][1], n))
    mtimes = [files[n][1] / 1e9 for n in ([PROGRESS] if e.progress else []) + e.epubs]
    try:
        mtimes.append(folder.stat().st_mtime)
    except OSError:
        pass
    e.modified = max(mtimes, default=0.0)
    if "source_epub.txt" in files:
        e.source = _source_epub(folder)
    # the English title: the newest EPUB's metadata title, else its file name; then the older EPUBs the same way
    # (a Korean copy of the book may be the newest file), then metadata.json, then an English folder name
    for epub in e.epubs[:MAX_EPUBS]:
        title = epub_info(folder / epub).get("title", "")
        for text, source in ((title, "EPUB title"), (clean_stem(Path(epub).stem), "EPUB file name")):
            if text and looks_english(text):
                e.title, e.title_from, e.epub = text, source, epub
                break
        if e.title:
            break
    if not e.title:
        e.epub = e.epubs[0] if e.epubs else ""
        for text in _metadata_titles(folder) if "metadata.json" in files else ():
            if looks_english(text):
                e.title, e.title_from = text, "metadata.json"
                break
    if not e.title and looks_english(folder.name):
        e.title, e.title_from = clean_stem(folder.name), "folder name"
    return e


def scan_folder(folder) -> Entry:
    """Read one folder (no cache)."""
    folder = Path(folder)
    files, chapters = _listing(folder)
    return _build(folder, files, chapters)


def folders_in(root) -> list[Path]:
    """The novel folders under `root` (by name). A root that is itself a Glossarion output folder is the one
    novel; hidden and system folders are left out."""
    root = Path(root)
    if (root / PROGRESS).is_file():
        return [root]
    out = []
    try:
        with os.scandir(root) as it:
            for e in it:
                try:
                    if e.is_dir() and not e.name.startswith((".", "$")) and e.name != "__pycache__":
                        out.append(Path(e.path))
                except OSError:
                    continue
    except OSError:
        return []
    return sorted(out, key=lambda p: p.name.casefold())


def cache_path() -> Path:
    from .paths import data_dir
    return data_dir() / CACHE_NAME


def _cache_file(cache_file) -> Path | None:
    """None = the program's data folder, False = no cache, else that file."""
    if cache_file is False:
        return None
    return Path(cache_file) if cache_file else cache_path()


def _load_cache(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != CACHE_VERSION or not isinstance(data.get("folders"), dict):
        return {}
    return data["folders"]


def _save_cache(path: Path | None, folders: dict) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"version": CACHE_VERSION, "folders": folders}, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def _from_cache(record) -> Entry | None:
    try:
        known = {f.name for f in fields(Entry)}
        return Entry(**{k: v for k, v in record["entry"].items() if k in known})
    except (KeyError, TypeError, AttributeError):
        return None


def iter_scan(root, stop=None, use_cache: bool = True, cache_file=None):
    """Yield (position, total, Entry) for every novel folder under `root`. A folder whose files have not changed
    since the last scan comes from the cache. `stop()` returning true ends the scan early (the cache then keeps
    what was read so far); `cache_file`: None = the program's data folder, False = no cache."""
    path = _cache_file(cache_file)
    old = _load_cache(path) if use_cache else {}
    new: dict = {}
    todo = folders_in(root)
    try:
        for n, folder in enumerate(todo, 1):
            if stop is not None and stop():
                break
            files, chapters = _listing(folder)
            sig, key = _signature(files, chapters), str(folder)
            entry = _from_cache(old[key]) if key in old and old[key].get("sig") == sig else None
            if entry is None:
                entry = _build(folder, files, chapters)
            new[key] = {"sig": sig, "entry": asdict(entry)}
            yield n, len(todo), entry
    finally:
        if path is not None and new:
            kept = {k: v for k, v in old.items() if k not in new and Path(k).exists()}
            _save_cache(path, {**kept, **new})


def scan(root, stop=None, use_cache: bool = True, cache_file=None) -> list[Entry]:
    return [e for _n, _t, e in iter_scan(root, stop, use_cache, cache_file)]


def progress_summary(folder) -> dict:
    """What Glossarion's translation_progress.json says: {"completed", "total", "failed", "models"} (models =
    {name: chapters}). Counted the way the folder loader reads it: special pages are left out, and a chapter
    merged into another one is not a chapter of its own. The file is large (it holds the chunk texts), so this is
    read for one novel at a time, never for the whole list. {} when it cannot be read."""
    try:
        data = json.loads((Path(folder) / PROGRESS).read_bytes())
    except (OSError, ValueError):
        return {}
    entries = data.get("chapters", {}) if isinstance(data, dict) else {}
    done = total = failed = 0
    models: Counter = Counter()
    for e in entries.values() if isinstance(entries, dict) else ():
        if not isinstance(e, dict) or e.get("is_special"):
            continue
        status = str(e.get("status") or "")
        if status == "merged":
            continue
        total += 1
        done += status == DONE
        failed += status == "qa_failed"
        if status == DONE and e.get("model_name"):
            models[str(e["model_name"])] += 1
    return {"completed": done, "total": total, "failed": failed, "models": dict(models.most_common(5))}


def short(text: str, limit: int = NAME_LIMIT) -> str:
    """A long title cut at a word so the report folder and the files inside it stay well under Windows' 260
    character path limit."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut[limit // 2:]:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-.")


def display_names(entries) -> dict[str, str]:
    """{folder: novel name}: the English title, or the folder name when there is none. Two folders with the same
    English title (a second run of one novel) get the folder name in brackets so their reports stay apart."""
    base = {e.folder: short(e.title) if e.title else e.name for e in entries}
    count = Counter(v.casefold() for v in base.values())
    return {f: v if count[v.casefold()] == 1 else f"{v} ({Path(f).name})" for f, v in base.items()}


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def search(entries, text: str) -> list[Entry]:
    """Entries whose English title, folder name or EPUB name contains every typed word (case, spaces,
    underscores and punctuation do not matter)."""
    terms = [t for t in (_norm(w) for w in re.split(r"\s+", text.strip())) if t]
    if not terms:
        return list(entries)
    out = []
    for e in entries:
        hay = _norm(f"{e.title} {e.name} {e.epub}")
        if all(t in hay for t in terms):
            out.append(e)
    return out


SORTS = {
    "title": lambda e: (not e.title, (e.title or e.name).casefold(), e.name.casefold()),
    "folder": lambda e: (e.name.casefold(),),
    "chapters": lambda e: (e.chapters, (e.title or e.name).casefold()),
    "changed": lambda e: (e.modified,),
    "state": lambda e: (STATE_TEXT[e.state], (e.title or e.name).casefold()),
}


def when(stamp: float) -> str:
    return datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M") if stamp else ""


def describe(e: Entry, checked: str = "", summary: dict | None = None) -> str:
    """A few lines about one novel for the window's detail box. `summary`: progress_summary(), when read."""
    lines = [e.title or "(no English title found)", f"Folder: {e.folder}"]
    if e.epub:
        extra = f" (+{len(e.epubs) - 1} more)" if len(e.epubs) > 1 else ""
        lines.append(f"EPUB: {e.epub}{extra}" + (f" - the title is the {e.title_from}" if e.title_from.startswith("EPUB")
                                                    else ""))
    elif e.title_from:
        lines.append(f"The English title comes from the {e.title_from}.")
    if e.source:
        lines.append(f"Translated from: {e.source}")
    chapters = f"Chapters: {e.chapters} translated chapter files"
    if summary:
        marked = f", {summary['failed']} marked for retranslation" if summary.get("failed") else ""
        models = ", ".join(f"{m} ({n})" for m, n in summary.get("models", {}).items())
        chapters = (f"Chapters: Glossarion has {summary['completed']} of {summary['total']} completed{marked}; "
                    f"{e.chapters} chapter files" + (f"; translated by {models}" if models else ""))
    lines.append(chapters + ("" if e.raw or not e.progress else "; raw chapters MISSING"))
    lines.append("Glossary: " + (e.glossary or "none in the folder"))
    lines.append(f"Changed: {when(e.modified)}" + (f"    Last report: {checked}" if checked else ""))
    lines.append(f"{STATE_TEXT[e.state]}: {STATE_HELP[e.state]}")
    return "\n".join(lines)


def table(entries) -> str:
    """The list as text (novelqa --library): English title | folder | chapters | status."""
    rows = []
    for e in sorted(entries, key=SORTS["title"]):
        rows.append(f"{e.title or '-'}  |  {e.name}  |  {e.chapters or '-'}  |  {STATE_TEXT[e.state]}")
    return "\n".join(rows)
