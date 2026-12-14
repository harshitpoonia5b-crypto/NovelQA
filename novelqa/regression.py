"""After the fixes: check the fixed EPUB itself, so a fix that broke something is caught before you publish.

1. The package - the file that was written, opened again: mimetype first and uncompressed, container.xml and
   the OPF readable, every manifest file present, every spine entry in the manifest, a table of contents whose
   links resolve, every chapter well-formed XHTML, every image a chapter shows present, no leftover hidden
   tool comments (Glossarion chunk markers ...), the same number of chapters as the book that went in, and the
   applied fixes really in it (so the EPUB is the edited book, not an older build).
2. The text - the deterministic checks on every chapter before and after the fixes: leftover Korean/Chinese/
   Japanese, a paragraph repeated word for word, a word doubled ("the the"), unbalanced quotation marks, tool
   markers / refusals / notes. Anything that is there after but not before was caused by a fix.
3. Titles - the chapter numbers in the table of contents match the chapter headings.

Written to <novel>_regression.txt; the log says how many problems the fixes introduced.
"""
from __future__ import annotations

import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from .text import CJK_RE

REPEAT_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.I)
REPEAT_OK = {"had", "that", "ha", "hah", "heh", "huh", "knock", "tsk", "very", "no", "yes", "bye", "go", "come",
             "run", "tick", "tock", "boom", "bang", "thump", "drip", "ding", "dong", "la", "blah", "is", "wait",
             "please", "now", "more", "again", "away", "on", "far", "so", "hey", "okay", "ok"}
COMMENT_RE = re.compile(r"<!--(.*?)-->", re.S)
NUM_RE = re.compile(r"\d+")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def snapshot(book) -> dict:
    """What the book looks like before the fixes (texts per chapter, images, titles)."""
    return {"chapters": [[b.text for b in ch.blocks if b.kind != "img"] for ch in book.chapters],
            "images": sum(1 for ch in book.chapters for b in ch.blocks if b.kind == "img"),
            "count": len(book.chapters)}


def problems(paragraphs: list[str], emoticons=None) -> list[tuple[str, str]]:
    """(kind, paragraph) for every deterministic problem in a chapter."""
    from .checks.artifacts import PATTERNS
    out, seen = [], {}
    for p in paragraphs:
        if not p.strip():
            continue
        plain = emoticons.strip(p) if emoticons is not None else p
        if CJK_RE.search(plain):
            out.append(("leftover Korean/Chinese/Japanese", p))
        for m in REPEAT_RE.finditer(p):
            if m.group(1).lower() not in REPEAT_OK:
                out.append((f"doubled word “{m.group(0)}”", p))
                break
        if p.count("“") != p.count("”") and abs(p.count("“") - p.count("”")) > 1:
            out.append(("unbalanced quotation marks", p))
        for code, sev, rx, _msg, _sug in PATTERNS:
            if sev == "high" and rx.search(p):
                out.append((f"tool text ({code})", p))
                break
        key = re.sub(r"\W+", " ", p.lower()).strip()
        if len(key) >= 30:
            seen[key] = seen.get(key, 0) + 1
            if seen[key] == 2:
                out.append(("paragraph repeated word for word", p))
    return out


def check_package(path: Path) -> tuple[list[str], dict]:
    """Errors in the EPUB package, and what it contains: {chapters: [[texts]], titles: [...], toc: [...]}."""
    errors, info = [], {"chapters": [], "toc": [], "headings": [], "images": 0}
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        return [f"not a readable EPUB: {e}"], info
    with z:
        names = z.namelist()
        if not names or names[0] != "mimetype" or z.getinfo("mimetype").compress_type != zipfile.ZIP_STORED:
            errors.append("the first file must be an uncompressed “mimetype”")
        try:
            container = ET.fromstring(z.read("META-INF/container.xml"))
            opf_path = next(e.get("full-path") for e in container.iter() if _local(e.tag) == "rootfile")
            opf = ET.fromstring(z.read(opf_path))
        except (KeyError, StopIteration, ET.ParseError) as e:
            return errors + [f"container.xml / OPF unreadable: {e}"], info
        base = posixpath.dirname(opf_path)
        full = lambda href: posixpath.normpath(posixpath.join(base, href.split("#")[0]))
        manifest = {e.get("id"): e for e in opf.iter() if _local(e.tag) == "item"}
        for i, item in manifest.items():
            if full(item.get("href", "")) not in names:
                errors.append(f"manifest file missing: {item.get('href')}")
        spine = [e.get("idref") for e in opf.iter() if _local(e.tag) == "itemref"]
        for ref in spine:
            if ref not in manifest:
                errors.append(f"spine entry not in the manifest: {ref}")
        nav = next((i for i in manifest.values() if "nav" in (i.get("properties") or "").split()), None)
        if nav is None and not any((i.get("media-type") or "") == "application/x-dtbncx+xml"
                                   for i in manifest.values()):
            errors.append("no table of contents (nav or NCX)")
        if nav is not None:
            try:
                nav_path = full(nav.get("href"))
                doc = ET.fromstring(z.read(nav_path))
                for a in (e for e in doc.iter() if _local(e.tag) == "a"):
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(nav_path),
                                                               (a.get("href") or "").split("#")[0]))
                    label = "".join(a.itertext()).strip()
                    if target not in names:
                        errors.append(f"table of contents link goes nowhere: {label} → {a.get('href')}")
                    info["toc"].append((label, target))
            except (KeyError, ET.ParseError) as e:
                errors.append(f"table of contents unreadable: {e}")
        from .epub_out import blocks_from_html
        for ref in spine:
            item = manifest.get(ref)
            if item is None or "html" not in (item.get("media-type") or "") or item is nav:
                continue
            href = full(item.get("href"))
            try:
                raw = z.read(href).decode("utf-8")
            except (KeyError, UnicodeDecodeError) as e:
                errors.append(f"chapter unreadable: {href} ({e})")
                continue
            try:
                ET.fromstring(raw)
            except ET.ParseError as e:
                errors.append(f"chapter is not well-formed XHTML: {href} ({e})")
            for c in COMMENT_RE.findall(raw):
                if re.search(r"GLOSSARION|NOVELQA|SPLIT MARKER", c, re.I):
                    errors.append(f"hidden tool comment left in {href}: {c.strip()[:60]}")
                    break
            for src in re.findall(r"""<img\b[^>]*\bsrc\s*=\s*["']([^"']+)""", raw, re.I):
                info["images"] += 1
                if posixpath.normpath(posixpath.join(posixpath.dirname(href), src)) not in names:
                    errors.append(f"image missing: {src} (in {href})")
            blocks = blocks_from_html(raw)
            texts = [b.text for b in blocks if b.kind != "img"]
            info["chapters"].append((href, texts))
            info["headings"].append(next((b.text for b in blocks if b.kind == "h"), ""))
    return errors, info


def run(before: dict, path: Path, fixes=None, emoticons=None, chapter_names=None) -> dict:
    """Check the written EPUB against the book before the fixes. Returns {errors, new, missing_fixes, lines}."""
    errors, info = check_package(path)
    after = [texts for _href, texts in info["chapters"]]
    new = []
    if len(after) != before["count"]:
        errors.append(f"{len(after)} chapters in the EPUB, but the book had {before['count']}")
    for n, texts in enumerate(after):
        old = before["chapters"][n] if n < len(before["chapters"]) else []
        had = {(k, p) for k, p in problems(old, emoticons)}
        had_kinds = {}
        for k, _p in had:
            had_kinds[k] = had_kinds.get(k, 0) + 1
        for kind, p in problems(texts, emoticons):
            if (kind, p) in had:
                continue
            name = chapter_names[n] if chapter_names and n < len(chapter_names) else f"chapter {n + 1}"
            new.append({"chapter": name, "problem": kind, "text": p[:240]})
    # the table of contents numbers against the chapter headings
    for (label, _target), heading in zip(info["toc"], info["headings"]):
        a, b = NUM_RE.findall(label), NUM_RE.findall(heading)
        if a and b and a[0] != b[0]:
            errors.append(f"table of contents says “{label}” but the chapter heading is “{heading}”")
    # the applied fixes are in the file that was written
    missing = []
    joined = {n: " ".join(t) for n, t in enumerate(after)}
    for f in fixes or []:
        if f.status == "applied" and f.final and f.book_chapter is not None:
            text = joined.get(f.book_chapter, "")
            probe = re.sub(r"\s+", " ", f.final).strip()[:80]
            if probe and probe not in re.sub(r"\s+", " ", text):
                missing.append({"chapter": f.chapter, "loc": f.loc, "text": f.final[:160]})
    lines = [f"Fixed EPUB checked: {path.name}",
             f"Package: {'OK' if not errors else str(len(errors)) + ' problem(s)'}; chapters {len(after)}; "
             f"images {info['images']}",
             f"Problems the fixes introduced: {len(new)}",
             f"Applied fixes not found in the EPUB: {len(missing)}", ""]
    if errors:
        lines += ["PACKAGE"] + [f"  - {e}" for e in errors] + [""]
    if new:
        lines += ["NEW PROBLEMS (not there before the fixes)"] + [
            f"  [{x['chapter']}] {x['problem']}: {x['text']}" for x in new] + [""]
    if missing:
        lines += ["FIXES NOT IN THE EPUB"] + [f"  [{x['chapter']} {x['loc']}] {x['text']}" for x in missing]
    return {"errors": errors, "new": new, "missing_fixes": missing, "lines": lines}
