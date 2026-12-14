"""Tiny synthetic fixtures (invented sentences) for the tests."""
from __future__ import annotations

import html

from novelqa.align import align_chapter
from novelqa.checks.common import build_index
from novelqa.glossary import _from_lines
from novelqa.loaders import parse_xliff
from novelqa.model import Project

GLOSSARY = """Glossary Columns: raw_name, translated_name, gender, description

=== CHARACTERS ===
* 리벨 = Libel [Male]: A young mage. Later called Ribel by the townsfolk.
* 기스 경 = Sir Giseu [Male]: A knight of the north.
* 하나 = Hana [Female]: The innkeeper's daughter.

=== TERMS ===
* 1성위 = First Star Rank: The lowest magic rank.
* 2성위 = Second Star Rank: The second rank.
* 3성위 = Third Star: The third rank.
* 마나 둔감증 = Mana Insensitivity: A condition.
"""

SOURCE_LINES = [
    ("h1", "제1화"),
    ("p", "리벨은 아침 일찍 일어났다."),
    ("p", "“기스 경, 오늘도 수련입니까?”"),
    ("p", "기스 경이 고개를 끄덕였다."),
    ("p", "리벨에게는 마나 둔감증이 있었다."),
    ("p", "그래도 그는 1성위에 오르기 위해 백 번이고 천 번이고 마법진을 그렸다."),
    ("p", "하나는 창밖에서 그 모습을 지켜보았다."),
    ("p", "-성공 확률 : 15%"),
    ("p", "콰아아앙!"),
    ("p", "마법진이 폭발했다."),
    ("p", "“선배, 괜찮아요?”"),
    ("p", "리벨은 웃으며 손을 흔들었다."),
]
TARGET_LINES = [
    ("h1", "Episode 1"),
    ("p", "Ribel woke up early in the morning."),
    ("p", "“Sir Giseu, more training today?”"),
    ("p", "Sir Giseu nodded."),
    ("p", "Libel had Mana Insensitivity."),
    ("p", "Even so, he drew magic circles."),
    ("p", "Hana steadied himself and watched from the window."),
    # the probability line is missing on purpose
    ("p", "Kwaang!"),
    ("p", "The magic circle exploded."),
    ("p", "“Sunbae, are you okay?”"),
    ("p", "Libel smiled and waved his hand 리벨."),
]


def _html(lines) -> str:
    body = "".join(f"<{t}>{html.escape(x)}</{t}>" for t, x in lines)
    return f"<html><head><title>x</title></head><body>{body}</body></html>"


def sdlxliff_bytes(src=SOURCE_LINES, tgt=TARGET_LINES, name="chapter0001") -> bytes:
    s, t = html.escape(_html(src)), html.escape(_html(tgt))
    return (f'<?xml version="1.0" encoding="utf-8"?><xliff xmlns="urn:oasis:names:tc:xliff:document:1.2" '
            f'version="1.2"><file original="{name}" datatype="html" source-language="ko" target-language="en">'
            f'<body><trans-unit id="1"><source>{s}</source><target>{t}</target></trans-unit></body></file>'
            f'</xliff>').encode("utf-8")


def project(glossary_text: str = GLOSSARY, chapters=None) -> Project:
    chapters = chapters if chapters is not None else parse_xliff(sdlxliff_bytes(), "chapter0001.xhtml.sdlxliff")
    p = Project("Test", "ko", chapters, _from_lines(glossary_text))
    idx = build_index(p)
    for ch in p.chapters:
        align_chapter(ch, [idx.source_ids(s.text) for s in ch.source], [idx.target_ids(s.text) for s in ch.target])
    return p


def write_epub(path, docs) -> None:
    """Minimal EPUB: docs = [(file name, xhtml body html)] in reading order."""
    import zipfile
    manifest = "".join(f'<item id="c{n}" href="Text/{f}" media-type="application/xhtml+xml"/>'
                       for n, (f, _) in enumerate(docs))
    spine = "".join(f'<itemref idref="c{n}"/>' for n in range(len(docs)))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
                   'version="1.0"><rootfiles><rootfile full-path="OEBPS/content.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf",
                   f'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                   f'<manifest>{manifest}</manifest><spine>{spine}</spine></package>')
        for f, body in docs:
            z.writestr(f"OEBPS/Text/{f}", f"<html xmlns=\"http://www.w3.org/1999/xhtml\"><head><title>t</title>"
                                          f"</head><body>{body}</body></html>")


def chapter_html(lines) -> str:
    return "".join(f"<{t}>{html.escape(x)}</{t}>" for t, x in lines)


PNG_1PX = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")


def write_rich_epub(path, chapters) -> None:
    """EPUB like a translation tool's output: metadata, a cover image and cover page, an old table of contents
    page in the spine, then chapters = [(file name, body html)]. OEBPS/Images/pic.png is available."""
    import zipfile
    items = ['<item id="cover-img" href="Images/cover.jpg" media-type="image/jpeg" properties="cover-image"/>',
             '<item id="pic" href="Images/pic.png" media-type="image/png"/>',
             '<item id="cover" href="Text/cover.xhtml" media-type="application/xhtml+xml"/>',
             '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
             '<item id="toc" href="Text/toc.xhtml" media-type="application/xhtml+xml"/>']
    items += [f'<item id="c{n}" href="Text/{f}" media-type="application/xhtml+xml"/>' for n, (f, _) in
              enumerate(chapters)]
    spine = '<itemref idref="cover"/><itemref idref="nav"/><itemref idref="toc"/>' + \
        "".join(f'<itemref idref="c{n}"/>' for n in range(len(chapters)))
    page = ('<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>t</title><style>p{color:red}</style></head>'
            '<body>{}</body></html>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
                   'version="1.0"><rootfiles><rootfile full-path="OEBPS/content.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("OEBPS/content.opf",
                   '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                   '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>The Test Novel</dc:title>'
                   '<dc:creator>Some Author</dc:creator><dc:language>en</dc:language>'
                   '<dc:identifier>urn:uuid:12345678-1234-1234-1234-123456789abc</dc:identifier></metadata>'
                   f'<manifest>{"".join(items)}</manifest><spine>{spine}</spine></package>')
        z.writestr("OEBPS/Images/cover.jpg", b"\xff\xd8\xff\xe0fakejpeg")
        z.writestr("OEBPS/Images/pic.png", PNG_1PX)
        z.writestr("OEBPS/Text/cover.xhtml", page.replace("{}", '<div><img src="../Images/cover.jpg" alt=""/></div>'))
        z.writestr("OEBPS/nav.xhtml", page.replace("{}", '<nav epub:type="toc"><ol><li><a href="Text/c.xhtml">'
                                                         'Chapter 1</a></li></ol></nav>'))
        z.writestr("OEBPS/Text/toc.xhtml", page.replace("{}", '<div epub:type="toc"><p>Chapter 1</p>'
                                                              '<p>Chapter 2</p></div>'))
        for f, body in chapters:
            z.writestr(f"OEBPS/Text/{f}", page.replace("{}", body))
