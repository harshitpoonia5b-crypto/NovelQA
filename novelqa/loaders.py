"""Load bilingual chapters from SDLXLIFF/XLIFF (file, folder or .zip) or from source+target EPUB/TXT."""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath

from .model import Chapter, Segment

XLIFF_EXT = (".sdlxliff", ".xliff", ".xlf", ".mxliff", ".mqxliff")
BLOCK_RE = re.compile(
    r"<!--(?P<comment>.*?)-->|<hr\b[^>]*>|<(?P<tag>h[1-6]|p|li|dt|dd|td|figcaption)\b[^>]*>(?P<body>.*?)</(?P=tag)\s*>",
    re.S | re.I)
SCENE_BREAK_RE = re.compile(r"^[\s*＊※◆◇■□●○#~\-=_·•◈◎☆★]+$")
CHUNK_RE = re.compile(r"GLOSSARION_CHUNK_START\b.*?\bidx=(\d+)")


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _clean_inline(fragment: str) -> str:
    fragment = re.sub(r"<br\s*/?>", " ", fragment, flags=re.I)
    fragment = re.sub(r"<[^>]+>", "", fragment)
    return re.sub(r"\s+", " ", html.unescape(fragment).replace(" ", " ")).strip()


def _body_text_chars(doc: str) -> int:
    body = re.sub(r"<(script|style)\b.*?</\1\s*>|<!--.*?-->", " ", doc, flags=re.S | re.I)
    return len(_clean_inline(body))


def needs_loose(doc: str, segs: list[Segment]) -> bool:
    """True when most of the text sits outside paragraph tags (text in <div>s or lines split by <br>)."""
    total = _body_text_chars(doc)
    captured = sum(len(s.text) for s in segs if s.kind != "hr")
    return total > 200 and captured < 0.6 * total


def loose_blocks(doc: str) -> list[Segment]:
    """Segments for documents without paragraph tags: headings, then lines split at <div>, <br> and newlines."""
    body = re.sub(r"<(script|style)\b.*?</\1\s*>|<!--.*?-->", " ", doc, flags=re.S | re.I)
    body = re.sub(r"<(h[1-6])\b[^>]*>(.*?)</\1\s*>", lambda m: "\n\x01" + _clean_inline(m.group(2)) + "\n", body,
                  flags=re.S | re.I)
    body = re.sub(r"<hr\b[^>]*>", "\n* * *\n", body, flags=re.I)
    body = re.sub(r"<br\s*/?>|</?(?:div|p|section|article|blockquote|li|ul|ol|tr|td|table|center)\b[^>]*>", "\n", body,
                  flags=re.I)
    body = html.unescape(re.sub(r"<[^>]+>", "", body)).replace("\xa0", " ")
    segs: list[Segment] = []
    for line in body.split("\n"):
        heading = line.startswith("\x01")
        text = re.sub(r"\s+", " ", line.lstrip("\x01")).strip()
        if not text:
            continue
        kind = "h" if heading else ("hr" if SCENE_BREAK_RE.match(text) else "p")
        segs.append(Segment(len(segs), "* * *" if kind == "hr" else text, kind))
    return segs


def html_blocks(doc: str) -> list[Segment]:
    """Paragraph-level segments of an (X)HTML document, in order. Scene breaks become kind 'hr'.
    Documents that keep their text outside paragraph tags are split at <div>, <br> and line breaks."""
    doc = re.sub(r"<head\b.*?</head>", "", doc, flags=re.S | re.I)
    segs = _tag_blocks(doc)
    return loose_blocks(doc) if needs_loose(doc, segs) else segs


def _tag_blocks(doc: str) -> list[Segment]:
    segs: list[Segment] = []
    chunk = None
    for m in BLOCK_RE.finditer(doc):
        if m.group("comment") is not None:
            c = CHUNK_RE.search(m.group("comment"))
            if c:
                chunk = int(c.group(1))
            continue
        if m.group("tag") is None:
            segs.append(Segment(len(segs), "* * *", "hr", chunk))
            continue
        text = _clean_inline(m.group("body"))
        if not text:
            continue
        tag = m.group("tag").lower()
        kind = "h" if tag.startswith("h") else ("li" if tag == "li" else "p")
        if SCENE_BREAK_RE.match(text):
            kind, text = "hr", "* * *"
        segs.append(Segment(len(segs), text, kind, chunk))
    return segs


def _looks_like_html(s: str) -> bool:
    return bool(re.search(r"<(?:p|h[1-6]|body|div|li)\b", s, re.I))


def _text(el) -> str:
    return "".join(el.itertext()) if el is not None else ""


def parse_xliff(data: bytes, name: str) -> list[Chapter]:
    root = ET.fromstring(data)
    chapters = []
    for f in (e for e in root.iter() if _local(e.tag) == "file"):
        label = f.get("original") or name
        label = PurePosixPath(label.replace("\\", "/")).name
        label = re.sub(r"\.(x?html?|sdlxliff|xliff|xlf)$", "", label, flags=re.I)
        src_segs: list[Segment] = []
        tgt_segs: list[Segment] = []
        html_mode = False
        for unit in (e for e in f.iter() if _local(e.tag) in ("trans-unit", "unit")):
            pairs = _unit_pairs(unit)
            for s, t in pairs:
                if _looks_like_html(s):
                    html_mode = True
                    src_segs.extend(html_blocks(s))
                    tgt_segs.extend(html_blocks(t))
                else:
                    s, t = _clean_inline(s), _clean_inline(t)
                    if s or t:
                        src_segs.append(Segment(len(src_segs), s))
                        tgt_segs.append(Segment(len(tgt_segs), t))
        for i, s in enumerate(src_segs):
            s.idx = i
        for i, t in enumerate(tgt_segs):
            t.idx = i
        if any(s.kind != "hr" for s in src_segs):
            ch = Chapter(label, src_segs, tgt_segs, prealigned=not html_mode)
            if ch.prealigned:
                ch.pairs = [([i], [i]) for i in range(len(src_segs))]
            chapters.append(ch)
    return chapters


def _unit_pairs(unit) -> list[tuple[str, str]]:
    kids = {_local(c.tag): c for c in unit}
    if _local(unit.tag) == "unit":                        # XLIFF 2.x
        out = []
        for seg in (c for c in unit if _local(c.tag) == "segment"):
            sk = {_local(c.tag): c for c in seg}
            out.append((_text(sk.get("source")), _text(sk.get("target"))))
        return out
    seg_source = kids.get("seg-source")
    target = kids.get("target")
    if seg_source is not None:                            # Trados: <mrk mtype="seg" mid="n">
        src = {m.get("mid"): _text(m) for m in seg_source.iter() if _local(m.tag) == "mrk"
               and m.get("mtype") == "seg"}
        tgt = {m.get("mid"): _text(m) for m in (target.iter() if target is not None else [])
               if _local(m.tag) == "mrk" and m.get("mtype") == "seg"}
        if src:
            return [(src[k], tgt.get(k, "")) for k in src]
    return [(_text(kids.get("source")), _text(target))]


def load_bilingual(path: str | Path) -> list[Chapter]:
    p = Path(path)
    items: list[tuple[str, bytes]] = []
    if p.is_dir():
        for f in p.rglob("*"):
            if f.suffix.lower() in XLIFF_EXT:
                items.append((f.name, f.read_bytes()))
    elif p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.lower().endswith(XLIFF_EXT):
                    items.append((PurePosixPath(n).name, z.read(n)))
    else:
        items.append((p.name, p.read_bytes()))
    chapters = []
    for name, data in sorted(items, key=lambda x: natural_key(x[0])):
        chapters.extend(parse_xliff(data, name))
    return chapters


# ---------------------------------------------------------------------------------------------
# Monolingual sources (EPUB / folder of .txt or .html / single .txt) for source+target pairing.

def _epub_docs(p: Path) -> list[tuple[str, str]]:
    with zipfile.ZipFile(p) as z:
        container = ET.fromstring(z.read("META-INF/container.xml"))
        opf_path = next(e.get("full-path") for e in container.iter() if _local(e.tag) == "rootfile")
        opf = ET.fromstring(z.read(opf_path))
        base = PurePosixPath(opf_path).parent
        manifest = {e.get("id"): e for e in opf.iter() if _local(e.tag) == "item"}
        docs = []
        for ref in (e for e in opf.iter() if _local(e.tag) == "itemref"):
            item = manifest.get(ref.get("idref"))
            if item is None or "html" not in (item.get("media-type") or ""):
                continue
            href = str(base / item.get("href")) if str(base) != "." else item.get("href")
            try:
                docs.append((PurePosixPath(href).stem, z.read(href).decode("utf-8", "replace")))
            except KeyError:
                continue
        return docs


def _txt_segments(text: str) -> list[Segment]:
    parts = re.split(r"\n\s*\n", text) if re.search(r"\n\s*\n", text) else text.splitlines()
    segs = []
    for part in parts:
        t = re.sub(r"\s+", " ", part).strip()
        if t:
            kind = "hr" if SCENE_BREAK_RE.match(t) else "p"
            segs.append(Segment(len(segs), "* * *" if kind == "hr" else t, kind))
    return segs


def load_monolingual(path: str | Path) -> list[tuple[str, list[Segment]]]:
    p = Path(path)
    if p.suffix.lower() == ".epub":
        docs = [(n, html_blocks(h)) for n, h in _epub_docs(p)]
    elif p.is_dir():
        files = sorted((f for f in p.iterdir() if f.suffix.lower() in (".txt", ".html", ".xhtml", ".htm")),
                       key=lambda f: natural_key(f.name))
        docs = []
        for f in files:
            raw = f.read_text(encoding="utf-8-sig", errors="replace")
            docs.append((f.stem, html_blocks(raw) if f.suffix.lower() != ".txt" else _txt_segments(raw)))
    else:
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
        docs = [(p.stem, html_blocks(raw) if _looks_like_html(raw) else _txt_segments(raw))]
    return [(n, s) for n, s in docs if any(x.kind != "hr" for x in s)]


_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
CHAPTER_RE = re.compile(
    r"제\s*(\d+)\s*[화장회편부]|^\s*(\d+)\s*화\b|第\s*([0-9零〇一二两三四五六七八九十百千]+)\s*[章回节節话話]|"
    r"\b(?:chapter|episode|ch\.?|ep\.?)\s*(\d+)|^\s*(\d+)\s*$", re.I)


def _cn_number(s: str) -> int | None:
    if s.isdigit():
        return int(s)
    total, cur = 0, 0
    for ch in s:
        if ch in _CN_DIGITS:
            cur = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            total += (cur or 1) * _CN_UNITS[ch]
            cur = 0
        else:
            return None
    return total + cur


def chapter_number_of(segs: list[Segment]) -> int | None:
    """Chapter number from the first heading/lines: 제12화, 12화, 第十二章, Chapter 12, Episode 12."""
    for seg in [x for x in segs if x.kind != "hr"][:3]:
        m = CHAPTER_RE.search(seg.text[:80])
        if m:
            n = _cn_number(next(g for g in m.groups() if g))
            if n is not None:
                return n
    return None


def _unique_numbers(items, number) -> dict[int, tuple] | None:
    """{number: item} when at least 80% of items have a distinct number, else None."""
    out = {}
    for it in items:
        n = number(it)
        if n is not None and n not in out:
            out[n] = it
    return out if items and len(out) >= 0.8 * len(items) else None


def pair_docs(src, tgt) -> tuple[list[tuple[str, list, str, list]], str]:
    """Pair two lists of (name, segments): same file names, else chapter numbers in the headings, else numbers
    in the file names, else reading order. Returns [(src name, src segs, tgt name, tgt segs)] and how."""
    tmap = {n: s for n, s in tgt}
    how = "file names"
    if sum(n in tmap for n, _ in src) >= 0.8 * len(src):
        pairs = [(n, s, n, tmap[n]) for n, s in src if n in tmap]
    else:
        pairs = None
        for how, number in (("chapter numbers in the headings", lambda it: chapter_number_of(it[1])),
                            ("numbers in the file names",
                             lambda it: int(re.findall(r"\d+", it[0])[-1]) if re.findall(r"\d+", it[0]) else None)):
            sn, tn = _unique_numbers(src, number), _unique_numbers(tgt, number)
            if sn and tn and len(set(sn) & set(tn)) >= 0.5 * min(len(src), len(tgt)):
                pairs = [(sn[k][0], sn[k][1], tn[k][0], tn[k][1]) for k in sorted(set(sn) & set(tn))]
                break
        if pairs is None:
            how = "reading order"
            pairs = [(sn_, s, tn_, t) for (sn_, s), (tn_, t) in zip(src, tgt)]
    return pairs, how


def load_pair(source: str | Path, target: str | Path, log=None) -> list[Chapter]:
    """Pair raw and translated chapters: same file names, else chapter numbers in the headings,
    else numbers in the file names, else reading order."""
    src, tgt = load_monolingual(source), load_monolingual(target)
    pairs, how = pair_docs(src, tgt)
    if log:
        log(f"Paired {len(pairs)} chapters by {how} ({len(src)} raw, {len(tgt)} translated"
            f"{'; unpaired chapters are skipped' if len(pairs) < max(len(src), len(tgt)) else ''}).")
    return [Chapter(tn_, s, t, meta={"paired_by": how}) for _, s, tn_, t in pairs]


def load_target_only(target: str | Path) -> list[Chapter]:
    return [Chapter(n, [], t) for n, t in load_monolingual(target)]
