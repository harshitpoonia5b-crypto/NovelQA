"""Title Case for the window's labels, buttons and checkboxes ("Run AI Review of the Translation")."""
from __future__ import annotations

import re

SMALL = {"a", "an", "the", "and", "or", "nor", "but", "of", "to", "in", "on", "at", "by", "for", "from", "with",
         "as", "per", "vs", "via", "into", "than", "if", "e.g.", "i.e."}


def title(text: str) -> str:
    """Capitalise each word (small words stay lowercase unless first). Acronyms (AI, EPUB, OpenAI), paths,
    file names and numbers are left alone."""
    out, first = [], True
    for part in re.split(r"(\s+)", text):
        if not part or part.isspace():
            out.append(part)
            continue
        m = re.match(r"^([^A-Za-z]*)([A-Za-z][A-Za-z'’\-]*)(.*)$", part)
        if not m or re.search(r"[\\/<>@_]|\.\w", part) or re.search(r"\d", m.group(2)):
            out.append(part)
            first = False
            continue
        pre, core, post = m.groups()
        low = core.lower()
        if any(c.isupper() for c in core[1:]):
            new = core                                    # AI, EPUB, OpenAI, SDLXLIFF
        elif not first and (len(core) == 1 or (not pre and (low in SMALL or low + post in SMALL))):
            new = low
        else:
            new = "-".join(w[:1].upper() + w[1:] for w in core.split("-"))
        out.append(pre + new + post)
        first = post.endswith((":", "—", "–"))
    return "".join(out)
