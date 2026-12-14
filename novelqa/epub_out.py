"""Clean EPUB output for the (fixed) translation.

read_book()  reads the translated EPUB (or a folder / text file / the SDLXLIFF chapters) into blocks that keep
             their inline formatting (italics, bold ...) and illustrations. Text blocks come in exactly the
             same order as loaders.html_blocks(), so fixes found by the checks can be put back in place.
write_epub() writes a fresh EPUB 3 (with an EPUB 2 table of contents for older readers):
  * your CSS file, or a built-in style; the Lexend font embedded (optional)
  * no cover page (cover.xhtml / cover.html) - the cover image is kept as the library thumbnail unless you
    switch that off
  * a clean table of contents: one entry per chapter, named after its heading
  * "Translation: <name>" under every chapter title when a translation credit is given
"""
from __future__ import annotations

import html
import re
import sys
import uuid
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .loaders import (BLOCK_RE, SCENE_BREAK_RE, _clean_inline, _local, _tag_blocks, chapter_number_of,
                      load_monolingual, loose_blocks, needs_loose)
from .model import Segment


def assets_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", "")) / "novelqa" / "assets"
    return Path(__file__).resolve().parent / "assets"


LEXEND_FILES = {"normal": "Lexend-Regular.ttf", "bold": "Lexend-Bold.ttf"}
FONT_FACE = """/* Lexend - Copyright 2018 The Lexend Project Authors (https://github.com/googlefonts/lexend),
   SIL Open Font License 1.1 (https://openfontlicense.org) */
@font-face { font-family: "Lexend"; font-style: normal; font-weight: normal; src: url("../fonts/Lexend-Regular.ttf"); }
@font-face { font-family: "Lexend"; font-style: normal; font-weight: bold; src: url("../fonts/Lexend-Bold.ttf"); }
"""
DEFAULT_CSS = """body { font-family: "Lexend", sans-serif; line-height: 1.6; margin: 0 3%; }
h1, h2, h3, h4, h5, h6 { text-align: center; line-height: 1.3; margin: 1.6em 0 0.8em; font-weight: bold; }
h1.chapter-title { font-size: 1.4em; }
p { margin: 0 0 0.9em 0; text-indent: 0; }
p.tl-credit { text-align: center; font-size: 0.85em; opacity: 0.75; margin: 0 0 1.6em 0; }
p.scene-break { text-align: center; margin: 1.4em 0; }
hr.scene-break { border: none; border-top: 1px solid currentColor; width: 30%; margin: 1.6em auto; opacity: 0.5; }
div.illustration { text-align: center; margin: 1em 0; }
div.illustration img { max-width: 100%; height: auto; }
"""
INLINE_TAGS = {"em", "i", "strong", "b", "u", "s", "del", "ins", "sup", "sub", "small", "span", "mark", "ruby",
               "rt", "rp", "code", "q", "cite", "abbr", "br", "img"}
VOID_TAGS = {"br", "img"}
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif",
               ".webp": "image/webp", ".svg": "image/svg+xml"}
BOOK_RE = re.compile(BLOCK_RE.pattern + r"|(?P<img><img\b[^>]*>)", re.S | re.I)
HEADING_MARKS_RE = re.compile(r"^\s*#{1,6}\s*")
TITLE_RE = re.compile(r"^\s*(chapter|episode|ch\.?|ep\.?)\s*(\d+)\s*(?:[:.\-–—]\s*)?(.*?)\s*$", re.I)


@dataclass
class Block:
    kind: str                  # h | p | li | hr | img
    html: str                  # inner XHTML, cleaned (for img: the image path inside the book)
    text: str                  # plain text, as the checks see it
    tag: str = "p"             # h1..h6, p, li, hr, img


@dataclass
class BookChapter:
    name: str                  # file name without extension - the same name the checks use
    blocks: list[Block]
    in_toc: bool = True        # image-only pages stay in the book but not in the table of contents
    fixed_title: str = ""      # title in the book's common style (normalize_titles)

    def text_blocks(self) -> list[int]:
        """Indexes of the blocks that correspond to the checks' segments, in order."""
        return [i for i, b in enumerate(self.blocks) if b.kind != "img"]

    def title(self) -> str:
        if self.fixed_title:
            return self.fixed_title
        for b in self.blocks:
            if b.kind == "h":
                return HEADING_MARKS_RE.sub("", b.text).strip() or b.text
            if b.kind == "p":
                break
        n = chapter_number_of([Segment(0, self.name)])
        return f"Chapter {n}" if n is not None else self.name


@dataclass
class Book:
    title: str = ""
    creators: list[str] = field(default_factory=list)
    language: str = "en"
    identifier: str = ""
    chapters: list[BookChapter] = field(default_factory=list)
    images: dict[str, tuple[bytes, str]] = field(default_factory=dict)   # "images/x.jpg" -> (data, media type)
    cover: str | None = None                                            # key in images


# ---------------------------------------------------------------------------------------------
# Reading

def clean_inline_html(fragment: str, image_src=None) -> str:
    """Inner HTML reduced to well-formed XHTML with inline formatting only. image_src(src) -> new src or None."""
    out, stack = [], []
    for token in re.split(r"(<[^>]*>)", fragment):
        if not token:
            continue
        if not token.startswith("<"):
            out.append(html.escape(html.unescape(token).replace("\xa0", " "), quote=False))
            continue
        m = re.match(r"<\s*(/)?\s*([a-zA-Z][\w:-]*)([^>]*?)(/?)\s*>$", token, re.S)
        if not m:
            continue                                            # comments, doctype ...
        closing, name, attrs = m.group(1), m.group(2).lower().split(":")[-1], m.group(3)
        if name not in INLINE_TAGS:
            continue
        if name in VOID_TAGS:
            if closing:
                continue
            if name == "br":
                out.append("<br/>")
            else:
                src = re.search(r"""\bsrc\s*=\s*["']([^"']+)["']""", attrs)
                new = image_src(html.unescape(src.group(1))) if src and image_src else None
                if new:
                    alt = re.search(r"""\balt\s*=\s*["']([^"']*)["']""", attrs)
                    out.append(f'<img src="{html.escape(new)}" alt="{html.escape(alt.group(1) if alt else "")}"/>')
            continue
        if closing:
            if name in stack:
                while stack:
                    top = stack.pop()
                    out.append(f"</{top}>")
                    if top == name:
                        break
            continue
        cls = re.search(r"""\bclass\s*=\s*["']([^"']*)["']""", attrs)
        out.append(f'<{name} class="{html.escape(cls.group(1))}">' if cls else f"<{name}>")
        stack.append(name)
    while stack:
        out.append(f"</{stack.pop()}>")
    return "".join(out).strip()


def blocks_from_html(doc: str, image_src=None) -> list[Block]:
    """Blocks of an (X)HTML chapter. Text blocks follow loaders.html_blocks() one to one."""
    doc = re.sub(r"<head\b.*?</head>", "", doc, flags=re.S | re.I)
    if needs_loose(doc, _tag_blocks(doc)):                      # text outside paragraph tags: plain lines
        return [Block(seg.kind, "" if seg.kind == "hr" else html.escape(seg.text, quote=False), seg.text,
                      "h1" if seg.kind == "h" else ("hr" if seg.kind == "hr" else "p")) for seg in loose_blocks(doc)]
    out: list[Block] = []

    def add_images(fragment):
        for img in re.finditer(r"<img\b[^>]*>", fragment, re.I):
            tag = clean_inline_html(img.group(0), image_src)
            if tag:
                out.append(Block("img", tag, "", "img"))

    for m in BOOK_RE.finditer(doc):
        if m.group("comment") is not None:
            continue
        if m.group("img") is not None:
            add_images(m.group("img"))
            continue
        if m.group("tag") is None:
            out.append(Block("hr", "", "* * *", "hr"))
            continue
        body = m.group("body")
        text = _clean_inline(body)
        if not text:
            add_images(body)
            continue
        tag = m.group("tag").lower()
        kind = "h" if tag.startswith("h") else ("li" if tag == "li" else "p")
        if SCENE_BREAK_RE.match(text):
            out.append(Block("hr", html.escape(text, quote=False), "* * *", "p"))
            continue
        out.append(Block(kind, clean_inline_html(body, image_src), text, tag if kind == "h" else "p"))
    return out


def _opf(z: zipfile.ZipFile):
    container = ET.fromstring(z.read("META-INF/container.xml"))
    opf_path = next(e.get("full-path") for e in container.iter() if _local(e.tag) == "rootfile")
    return opf_path, ET.fromstring(z.read(opf_path))


def read_epub(path: Path | str) -> Book:
    book = Book()
    with zipfile.ZipFile(path) as z:
        opf_path, opf = _opf(z)
        base = PurePosixPath(opf_path).parent
        names = set(z.namelist())

        def full(href: str, rel_to: PurePosixPath) -> str:
            p = PurePosixPath(*(part for part in (rel_to / href.split("#")[0]).parts))
            parts = []
            for part in p.parts:
                if part == "..":
                    if parts:
                        parts.pop()
                elif part != ".":
                    parts.append(part)
            return "/".join(parts)

        for e in opf.iter():
            tag = _local(e.tag)
            if tag == "title" and not book.title:
                book.title = (e.text or "").strip()
            elif tag == "creator" and (e.text or "").strip():
                book.creators.append(e.text.strip())
            elif tag == "language" and (e.text or "").strip():
                book.language = e.text.strip()
            elif tag == "identifier" and not book.identifier:
                book.identifier = (e.text or "").strip()
        manifest = {e.get("id"): e for e in opf.iter() if _local(e.tag) == "item"}
        cover_id = next((e.get("content") for e in opf.iter() if _local(e.tag) == "meta" and
                         e.get("name") == "cover"), None)
        cover_item = manifest.get(cover_id) if cover_id else None
        if cover_item is None or "image" not in (cover_item.get("media-type") or ""):
            cover_item = next((i for i in manifest.values() if "cover-image" in (i.get("properties") or "")), None)
        used: dict[str, str] = {}

        def take_image(zip_path: str) -> str | None:
            """Copy an image into the new book; returns its path there (images/name)."""
            if zip_path in used:
                return used[zip_path]
            if zip_path not in names:
                return None
            ext = PurePosixPath(zip_path).suffix.lower()
            if ext not in IMAGE_TYPES:
                return None
            stem, n = PurePosixPath(zip_path).stem, 1
            new = f"images/{stem}{ext}"
            while new in book.images:
                n += 1
                new = f"images/{stem}_{n}{ext}"
            book.images[new] = (z.read(zip_path), IMAGE_TYPES[ext])
            used[zip_path] = new
            return new

        if cover_item is not None:
            book.cover = take_image(full(cover_item.get("href"), base))
        nav_ids = {i for i, e in manifest.items() if "nav" in (e.get("properties") or "").split()}
        for ref in (e for e in opf.iter() if _local(e.tag) == "itemref"):
            item = manifest.get(ref.get("idref"))
            if item is None or "html" not in (item.get("media-type") or "") or ref.get("idref") in nav_ids:
                continue
            href = full(item.get("href"), base)
            try:
                doc = z.read(href).decode("utf-8", "replace")
            except KeyError:
                continue
            if re.search(r"""epub:type\s*=\s*["'][^"']*\btoc\b""", doc):
                continue                                         # an old table-of-contents page
            doc_dir = PurePosixPath(href).parent

            def image_src(src, doc_dir=doc_dir):
                new = take_image(full(src, doc_dir))
                return f"../{new}" if new else None

            blocks = blocks_from_html(doc, image_src)
            name = PurePosixPath(href).stem
            has_text = any(b.kind != "img" for b in blocks)
            if not has_text:
                if "cover" in name.lower() or not blocks or (cover_item is not None and not book.chapters):
                    continue                                     # the cover page: dropped
                book.chapters.append(BookChapter(name, blocks, in_toc=False))
                continue
            book.chapters.append(BookChapter(name, blocks))
    return book


def book_from_segments(chapters, title: str = "") -> Book:
    """A book built from the checks' chapters (SDLXLIFF input, or text without an EPUB)."""
    book = Book(title=title)
    for ch in chapters:
        blocks = []
        for seg in ch.target:
            kind = seg.kind if seg.kind in ("h", "p", "li", "hr") else "p"
            blocks.append(Block(kind, html.escape(seg.text, quote=False), seg.text, "h1" if kind == "h" else "p"))
        book.chapters.append(BookChapter(ch.name, blocks))
    return book


def read_book(path: Path | str) -> Book:
    """EPUB with formatting and images; folders and text files as plain paragraphs."""
    p = Path(path)
    if p.suffix.lower() == ".epub":
        return read_epub(p)
    book = Book(title=p.stem)
    for name, segs in load_monolingual(p):
        blocks = [Block(s.kind, html.escape(s.text, quote=False), s.text, "h1" if s.kind == "h" else "p")
                  for s in segs]
        book.chapters.append(BookChapter(name, blocks))
    return book


# ---------------------------------------------------------------------------------------------
# Writing

def credit_line(credit: str) -> str:
    """'Translation: godtl' for the credit box's 'godtl'; nothing for a blank box."""
    credit = (credit or "").strip()
    if not credit:
        return ""
    return credit if re.match(r"(?i)translat(ion|ed by|or)\b", credit) else f"Translation: {credit}"


def _x(s: str) -> str:
    return html.escape(s, quote=True)


def _same_title(a: str, b: str) -> bool:
    norm = lambda x: re.sub(r"[\W_]+", " ", HEADING_MARKS_RE.sub("", x)).strip().lower()
    return bool(norm(a)) and norm(a) == norm(b)


def normalize_titles(book: Book) -> int:
    """One title style for the whole book (Chapter 12 / Episode 12: subtitle, whichever most chapters use),
    used for the table of contents and the chapter headings. Returns how many titles changed."""
    parsed = {}
    for ci, ch in enumerate(book.chapters):
        m = TITLE_RE.match(ch.title())
        if m:
            parsed[ci] = m
    if len(parsed) < max(2, 0.6 * len([c for c in book.chapters if c.in_toc])):
        return 0                                                 # titles are not "Chapter N" style
    words = [("Episode" if m.group(1).lower().startswith("ep") else "Chapter") for m in parsed.values()]
    word = max(set(words), key=words.count)
    changed = 0
    for ci, m in parsed.items():
        ch = book.chapters[ci]
        new = f"{word} {int(m.group(2))}" + (f": {m.group(3)}" if m.group(3) else "")
        if new != ch.title():
            changed += 1
        ch.fixed_title = new
    return changed


def chapter_xhtml(ch: BookChapter, lang: str, credit: str = "") -> str:
    """One chapter as XHTML. The credit line goes right under the chapter title (or first, without a title)."""
    title = ch.title()
    body: list[str] = []
    credit_at, title_done = 0, False
    for i, b in enumerate(ch.blocks):
        if title_done and len(body) == credit_at and b.kind in ("h", "p") and _same_title(b.text, title):
            continue                                             # the title repeated as the first line
        if b.kind == "h" and not title_done and all(x.kind not in ("p", "li") for x in ch.blocks[:i]):
            inner = html.escape(ch.fixed_title, quote=False) if ch.fixed_title else \
                (HEADING_MARKS_RE.sub("", b.html).strip() or html.escape(title, quote=False))
            body.append(f'<h1 class="chapter-title">{inner}</h1>')
            title_done, credit_at = True, len(body)
        elif b.kind == "h":
            level = b.tag if re.fullmatch(r"h[2-6]", b.tag) else "h2"
            body.append(f"<{level}>{b.html}</{level}>")
        elif b.kind == "hr":
            body.append(f'<p class="scene-break">{b.html}</p>' if b.html else '<hr class="scene-break"/>')
        elif b.kind == "img":
            body.append(f'<div class="illustration">{b.html}</div>')
        else:
            body.append(f"<p>{b.html}</p>")
    line = credit_line(credit)
    already = any(b.text.lower().startswith(("translation:", "translated by", "translator:")) for b in ch.blocks[:4])
    if line and not already:
        body.insert(credit_at, f'<p class="tl-credit">{html.escape(line, quote=False)}</p>')
    epub_type = "chapter" if ch.in_toc else "bodymatter"
    return ('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" '
            f'xml:lang="{_x(lang)}" lang="{_x(lang)}">\n<head>\n<meta charset="utf-8"/>\n<title>{_x(title)}</title>\n'
            '<link rel="stylesheet" type="text/css" href="../styles/style.css"/>\n</head>\n<body>\n'
            f'<section epub:type="{epub_type}">\n' + "\n".join(body) + "\n</section>\n</body>\n</html>\n")


def stylesheet(css_text: str | None, embed_lexend: bool) -> str:
    css = css_text if css_text and css_text.strip() else DEFAULT_CSS
    if embed_lexend:
        css = FONT_FACE + "\n" + css
        if css_text and css_text.strip() and "lexend" not in css_text.lower():
            css += '\nbody { font-family: "Lexend", sans-serif; }\n'
    elif not (css_text and css_text.strip()):
        css = css.replace('font-family: "Lexend", sans-serif; ', "")
    return css


def write_epub(book: Book, path: Path | str, css_text: str | None = None, embed_lexend: bool = True,
               credit: str = "", keep_cover_image: bool = True, title: str | None = None,
               language: str = "en", same_title_style: bool = True) -> Path:
    path = Path(path)
    if same_title_style:
        normalize_titles(book)
    path.parent.mkdir(parents=True, exist_ok=True)
    title = (title or book.title or path.stem).strip()
    ident = book.identifier or f"urn:uuid:{uuid.uuid4()}"
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    files: list[tuple[str, str, str, str]] = []          # (zip path, id, media type, properties)
    chapters = [(f"text/chapter_{n:04d}.xhtml", ch) for n, ch in enumerate(book.chapters, 1)]
    line = credit_line(credit)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip", compress_type=zipfile.ZIP_STORED)

        def put(name, data, mtype, props="", ident_=None):
            z.writestr(f"OEBPS/{name}", data, compress_type=zipfile.ZIP_DEFLATED)
            files.append((name, ident_ or re.sub(r"[^A-Za-z0-9]", "_", name), mtype, props))

        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0" encoding="utf-8"?>\n<container version="1.0" '
                   'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n<rootfiles><rootfile '
                   'full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>\n'
                   '</container>\n', compress_type=zipfile.ZIP_DEFLATED)
        put("styles/style.css", stylesheet(css_text, embed_lexend), "text/css", ident_="css")
        if embed_lexend:
            for weight, fname in LEXEND_FILES.items():
                put(f"fonts/{fname}", (assets_dir() / "fonts" / fname).read_bytes(), "font/ttf",
                    ident_=f"font_{weight}")
        for name, (data, mtype) in book.images.items():
            if name == book.cover and not keep_cover_image:
                continue
            props = "cover-image" if name == book.cover else ""
            put(name, data, mtype, props, ident_="cover-image" if name == book.cover else None)
        for name, ch in chapters:
            put(name, chapter_xhtml(ch, language, credit), "application/xhtml+xml",
                ident_=f"ch{PurePosixPath(name).stem.split('_')[-1]}")
        toc = [(name, ch.title()) for name, ch in chapters if ch.in_toc]
        nav = ('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n<html xmlns="http://www.w3.org/1999/xhtml" '
               f'xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="{_x(language)}" lang="{_x(language)}">\n'
               f'<head>\n<meta charset="utf-8"/>\n<title>{_x(title)}</title>\n</head>\n<body>\n'
               '<nav epub:type="toc" id="toc">\n<h1>Contents</h1>\n<ol>\n' +
               "".join(f'<li><a href="{_x(n)}">{_x(t)}</a></li>\n' for n, t in toc) +
               "</ol>\n</nav>\n</body>\n</html>\n")
        put("nav.xhtml", nav, "application/xhtml+xml", "nav", ident_="nav")
        ncx = ('<?xml version="1.0" encoding="utf-8"?>\n<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" '
               f'version="2005-1">\n<head><meta name="dtb:uid" content="{_x(ident)}"/></head>\n'
               f'<docTitle><text>{_x(title)}</text></docTitle>\n<navMap>\n' +
               "".join(f'<navPoint id="np{i}" playOrder="{i}"><navLabel><text>{_x(t)}</text></navLabel>'
                       f'<content src="{_x(n)}"/></navPoint>\n' for i, (n, t) in enumerate(toc, 1)) +
               "</navMap>\n</ncx>\n")
        put("toc.ncx", ncx, "application/x-dtbncx+xml", ident_="ncx")
        meta = [f'<dc:identifier id="bookid">{_x(ident)}</dc:identifier>', f"<dc:title>{_x(title)}</dc:title>",
                f"<dc:language>{_x(language)}</dc:language>",
                f'<meta property="dcterms:modified">{modified}</meta>']
        meta += [f"<dc:creator>{_x(c)}</dc:creator>" for c in book.creators]
        if line:
            name = re.sub(r"(?i)^translation\s*:\s*", "", line)
            meta += [f'<dc:contributor id="translator">{_x(name)}</dc:contributor>',
                     '<meta refines="#translator" property="role" scheme="marc:relators">trl</meta>']
        if book.cover and keep_cover_image:
            meta.append('<meta name="cover" content="cover-image"/>')
        manifest = "".join(f'<item id="{i}" href="{_x(n)}" media-type="{m}"' + (f' properties="{p}"' if p else "")
                           + "/>\n" for n, i, m, p in files)
        spine = "".join(f'<itemref idref="ch{PurePosixPath(n).stem.split("_")[-1]}"/>\n' for n, _ in chapters)
        opf = ('<?xml version="1.0" encoding="utf-8"?>\n<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
               'unique-identifier="bookid">\n<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n' +
               "\n".join(meta) + "\n</metadata>\n<manifest>\n" + manifest + "</manifest>\n"
               '<spine toc="ncx">\n' + spine + "</spine>\n</package>\n")
        z.writestr("OEBPS/content.opf", opf, compress_type=zipfile.ZIP_DEFLATED)
    return path
