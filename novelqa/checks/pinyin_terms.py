"""Chinese terms left (partly) in pinyin: technique names, mixed English + pinyin compounds, spelled-out terms.

The romanization check finds a word that is a known romanization or the pinyin of one source word; what it cannot
see is a whole *phrase* whose first half was translated and whose second half was not (Nine Yang Shen Gong, Wusheng
Sword Jue, Qinglian Sword Fa). Every word of such a phrase is capitalised, so it looks like a name. The source line
tells them apart (novelqa/zhterms.py): a token that is the pinyin of Chinese characters of the aligned line, beside
a technique suffix (诀 功 法 术 经 印 步 遁 ...) or beside translated English words, is a term left in pinyin;
a surname-first person, a place or organisation (Taixu Sect, Wuliang Heaven) or a titled person is a name and is
left alone.

One candidate per distinct phrase (its count and examples on the card), anchored at the place it first appears:
the AI keep/reject filter answers "a term that should be translated, or a name?". A phrase that a more specific
check already reported in the same place (a known romanization, a glossary term) is not reported twice.
"""
from __future__ import annotations

from .. import pinyin, zhterms
from ..lexicon import ENGLISH_LOOKALIKES
from ..model import Issue, Project
from ..text import snippet
from .common import Occurrences, pair_label
from .romanization import _glossary_forms, knowledge_of

CHECK = "romanization"
SEVERITY = {"technique": "high", "mixed": "medium", "pinyin": "medium"}


def run(project: Project) -> list[Issue]:
    if project.lang != "zh" or not pinyin.HAVE_PYPINYIN or not any(ch.source for ch in project.chapters):
        return []
    kb = knowledge_of(project)
    glossary = _glossary_forms(project)
    ignore = project.ignore
    carded = project.stats.get("carded") or {}

    allowed_raws = {g.raw for g in project.glossary if g.mode == "allow"}      # 道 Dao, 气 qi: kept as pinyin

    def allowed(core: str, piece: str = "", tech: bool = False) -> bool:
        if piece and piece in allowed_raws:
            return True
        if tech:
            return False                       # a technique suffix is judged by its character, not by its pinyin
        return core in glossary or core in ignore or core in ENGLISH_LOOKALIKES or kb.status(core) == "accepted"

    found: dict[str, dict] = {}
    for ch in project.chapters:
        for k, (si, ti) in enumerate(ch.pairs):
            if not si or not ti:
                continue
            src = " ".join(ch.source[i].text for i in si)
            tgt = " ".join(ch.target[j].text for j in ti)
            loc = pair_label(ch, k)
            for r in zhterms.runs_of(tgt, src, allowed):
                cores = [t.core for t in r.tokens if t.kind == "P"]
                if all((ch.name, loc) in carded.get(c, ()) for c in cores):
                    continue                                    # a more specific check has this place already
                rec = found.setdefault(zhterms.norm(r.text), {"occ": Occurrences(), "first": None, "why": r.why,
                                                              "pieces": r.pieces, "cores": set()})
                rec["cores"].update(cores)
                if rec["first"] is None:
                    rec["first"] = (list(si), list(ti), src, r)
                rec["occ"].add(ch.name, loc, snippet(src, r.pieces[0] if r.pieces else ""), snippet(tgt, r.text),
                               [r.text])
    issues: list[Issue] = []
    for key, rec in found.items():
        si, ti, src, r = rec["first"]
        occ = rec["occ"]
        shown = occ.examples[0]["highlight"][0]
        pieces = " + ".join(dict.fromkeys(rec["pieces"]))
        pin = ", ".join(t.text for t in r.tokens if t.kind == "P")
        if rec["why"] == "technique":
            msg = (f"“{shown}” is a technique name with part of it left in pinyin ({pin} = {pieces}): translate the "
                   f"whole name, or add it to your glossary if it should stay.")
            claim = (f"“{shown}” looks like a Chinese technique name left partly in pinyin ({pin} for {pieces}): a "
                     f"term that should be translated, or a proper name?")
        elif rec["why"] == "mixed":
            msg = (f"“{shown}” mixes English with pinyin ({pin} = {pieces}): part of the Chinese term was translated "
                   f"and part transliterated.")
            claim = (f"“{shown}” mixes English words with pinyin ({pin} for {pieces}): a Chinese term left partly "
                     f"untranslated, or a proper name?")
        else:
            msg = f"“{shown}” spells out the Chinese {pieces} in pinyin ({pin})."
            claim = f"“{shown}” is pinyin of {pieces}: a term that should be translated, or a name?"
        issue = occ.to_issue(CHECK, "romanized-term", SEVERITY[rec["why"]], msg,
                             suggestion="Translate it (and add it to the glossary), or mark it as kept if it is a name.",
                             highlight=[shown])
        issue.key = key
        issue.bucket = "candidate"
        issue.anchor = {"s": si, "t": ti, "kind": "romanization", "claim": claim,
                        "evidence": {"pieces": rec["pieces"], "why": rec["why"]}}
        issues.append(issue)
    covered = {c for rec in found.values() for c in rec["cores"]}
    names = project.stats.get("spelled_names")
    if names:                                   # these are candidates now, not names to add to the glossary
        for c in covered:
            names.pop(c, None)
    project.stats["carded"] = carded
    for key, rec in found.items():
        for c in rec["cores"]:
            project.stats["carded"].setdefault(c, set()).update(
                (e["chapter"], e["loc"]) for e in rec["occ"].examples)
    return issues
