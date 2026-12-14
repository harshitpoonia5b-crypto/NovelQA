"""Chinese terminology left (partly) in pinyin: technique names, mixed English + pinyin compounds, realm words.

A Chinese web novel's technique names are the usual casualty of machine translation: *Nine Yang Shen Gong* (九阳神功)
has its first half translated and its second half transliterated, *Wusheng Sword Jue* (无生剑诀) keeps the name and
the suffix. Every word of these is capitalised, so "it is a name" is the wrong guess; what tells a term from a name
is the Chinese behind it. The functions here read one English line next to its source line:

* find the capitalised runs of the English line (Wusheng Sword Jue, Nine Yang Shen Gong, Yin-Yang Dun);
* give every token of a run a kind: P - pinyin of Chinese characters of the source line (phonetic evidence, tone
  marks, spaces and hyphens do not matter: Lún Huí = Lun Hui = Lunhui); A - allowed (a word of the glossary or of
  your lists); E - English; X - something else;
* decide what the run is: a technique (a P token stands for a technique suffix - 诀 功 法 术 经 印 步 遁 ... - the
  tokens in between are the translated half), a mixed compound (English and pinyin together), pinyin that spells
  out a term, or a name (a person: surname-first, one to three tokens; a place or an organisation: ends in Sect,
  Heaven, Family, Holy Land ...; a person with a title: Elder X, Lord of X). Only names are left alone.

Nothing here lists the phrases of one novel: the suffixes and the name patterns are general, the evidence for a
phrase is its own source line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product

from . import pinyin
from .english import zipf
from .romanlist import fold_marks, norm
from .text import ZH_RUN_RE, is_sentence_start

# a word with its accents, apostrophes and hyphens inside (Xian'er, Lún, Soul-Suppressing)
TOKEN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿǖǘǚǜɑ]+(?:['’‐\-][A-Za-zÀ-ÖØ-öø-ÿǖǘǚǜɑ]+)*")

# Chinese characters that end a technique or a term of cultivation: 诀 功 法 术 经 印 步 遁 指 掌 拳 腿 爪 咒 ...
TECH_END = set("诀功法术经印步遁指掌拳腿爪咒典录谱篇")
# characters that end a title or a way of addressing someone: 主 老 祖 师 兄 弟 姐 妹 子 女 君 帝 尊 圣 仙 者 人
TITLE_END = set("主老祖师兄弟姐妹子女君帝尊圣仙者人")

# English nouns that end the name of a place or an organisation (Yaoguang Holy Land, Taixu Sect, Wuliang Heaven)
PLACE_ORG = {
    "sect", "clan", "family", "house", "land", "holy", "heaven", "heavens", "mountain", "mountains", "mount", "peak",
    "valley", "palace", "hall", "pavilion", "temple", "monastery", "gate", "city", "town", "village", "kingdom",
    "empire", "dynasty", "province", "continent", "region", "island", "lake", "sea", "river", "forest", "desert",
    "tower", "castle", "manor", "school", "academy", "alliance", "guild", "faction", "cult", "society", "court",
    "league", "army", "abyss", "territory", "domain", "plane", "world", "square", "street", "road", "bridge",
}
REALM = {"realm", "stage", "layer", "level", "rank", "boundary"}
TITLE_WORDS = {"elder", "master", "lord", "old", "young", "madam", "lady", "sir", "senior", "junior", "grand",
               "patriarch", "ancestor", "emperor", "empress", "king", "queen", "prince", "princess", "saint",
               "sect", "monarch", "venerable", "immortal", "uncle", "aunt", "brother", "sister", "miss", "mister"}
# words that start a sentence or a clause and are not part of a name
STOP = {"the", "a", "an", "his", "her", "their", "my", "your", "our", "its", "this", "that", "these", "those", "he",
        "she", "they", "it", "we", "i", "you", "as", "after", "before", "with", "when", "once", "if", "and", "but",
        "or", "of", "in", "on", "at", "to", "for", "from", "by", "then", "while", "though", "although", "using",
        "used", "use", "into", "over", "under", "through", "during", "between", "every", "each", "all", "some", "any",
        "no", "not", "so", "yet", "now", "here", "there", "what", "who", "how", "why", "where", "which", "let",
        "after", "against", "behind", "beyond", "within", "without", "upon", "toward", "towards", "across"}
CONNECTORS = {"of", "the", "de"}
# common surnames in pinyin (the first token of a person: Gu Changge, Ji Hanjing) - single and double syllable
SURNAMES = set("""
wang li zhang liu chen yang huang zhao wu zhou xu sun ma zhu hu guo he gao lin luo zheng liang xie song tang han
feng deng cao peng zeng xiao tian dong pan yuan cai jiang yu du ye cheng wei su lu ding ren shen yao cui zhong tan
fan jin shi liao jia xia fu fang bai zou meng xiong qin qiu yin xue yan duan lei hou long tao gu mao hao gong shao
wan qian dai mo kong xiang chang niu ji di qi nan yue ouyang shangguan situ murong duanmu dongfang xiahou zhuge
gongsun linghu nangong huangfu yuchi xuanyuan helian dugu taishi zhangsun yuwen zongzheng
""".split())


def _plain(token: str) -> str:
    """The comparison form of an English token: no accents, case, hyphens, apostrophes or a possessive."""
    return norm(re.sub(r"['’]s$", "", token))


@lru_cache(maxsize=8192)
def source_pieces(src: str) -> dict[str, tuple[tuple[str, int, int], ...]]:
    """Every piece of one to six Chinese characters of the source line, by its pinyin: {"lunhui": (("轮回", 4, 6),)}.
    A character with two readings (长 chang / zhang) gives both."""
    out: dict[str, list[tuple[str, int, int]]] = {}
    if not pinyin.HAVE_PYPINYIN:
        return {}
    from pypinyin import Style, pinyin as py     # type: ignore
    for m in ZH_RUN_RE.finditer(src):
        run = m.group(0)
        readings = py(run, style=Style.NORMAL, heteronym=True, v_to_u=False)
        if len(readings) != len(run):
            continue
        n = len(run)
        for i in range(n):
            for j in range(i + 1, min(n, i + 6) + 1):
                combos = 1
                for k in range(i, j):
                    combos *= len(readings[k])
                if combos > 8:
                    sylls = [[readings[k][0]] for k in range(i, j)]
                else:
                    sylls = [readings[k] for k in range(i, j)]
                for combo in product(*sylls):
                    out.setdefault("".join(combo).replace("ü", "v"), []).append((run[i:j], m.start() + i, m.start() + j))
    return {k: tuple(v) for k, v in out.items()}


def is_tech_piece(piece: str) -> bool:
    return bool(piece) and piece[-1] in TECH_END


def is_title_piece(piece: str) -> bool:
    return bool(piece) and piece[-1] in TITLE_END


@dataclass
class Token:
    text: str
    start: int
    end: int
    core: str
    kind: str = "X"                       # P pinyin of the source, A allowed, E English, X other
    piece: str = ""                       # the Chinese characters a P token spells
    tech: bool = False


@dataclass
class Run:
    tokens: list[Token]
    start: int
    end: int
    text: str
    why: str = ""                         # technique | mixed | pinyin
    pieces: list[str] = field(default_factory=list)


def _english(core: str) -> bool:
    z = zipf(core)
    return z is not None and z >= 1.5


def _kind(tok: Token, pieces: dict, allowed) -> None:
    """P / A / E / X for one token (see the module text)."""
    parts = [p for p in re.split(r"[-‐]", tok.text) if p]
    cores = [_plain(p) for p in parts]
    got = pieces.get(tok.core)
    if not got and len(parts) > 1 and all(c in pieces for c in cores):
        got = pieces.get(cores[-1])                       # Gong-Fa written in parts: each part is pinyin
    if got:
        tok.piece = got[0][0]
        tok.tech = any(is_tech_piece(p[0]) for p in got)
        # a word the lists approve (yin, gong) is approved for the character it stands for (阴), not for every
        # character with that pinyin: a technique suffix (印 yin) is judged by its own source character
        tok.kind = "A" if allowed(tok.core, tok.piece, tok.tech) else "P"
        return
    if allowed(tok.core) or all(allowed(c) for c in cores):
        tok.kind = "A" if not _english(tok.core) else "E"
        return
    if _english(tok.core) or (len(parts) > 1 and all(_english(c) for c in cores)):
        tok.kind = "E"


def runs_of(tgt: str, src: str, allowed) -> list[Run]:
    """The capitalised runs of an English line that hold pinyin of the source line, classified (see the module
    text). allowed(core, piece="", tech=False) -> True for a word the glossary, your lists or the knowledge file
    approve (piece: the Chinese characters the token spells; tech: they end a technique)."""
    pieces = source_pieces(src)
    if not pieces:
        return []
    folded = fold_marks(tgt)
    toks = []
    for m in TOKEN.finditer(folded):
        text = re.sub(r"['’]s$", "", tgt[m.start():m.end()])
        core = _plain(text)
        if core:
            toks.append(Token(text, m.start(), m.start() + len(text), core))
    caps = []
    for n, t in enumerate(toks):
        first = t.text[:1].isupper()
        if first and is_sentence_start(tgt, t.start):
            nxt = toks[n + 1] if n + 1 < len(toks) else None
            joined = nxt is not None and nxt.text[:1].isupper() and tgt[t.end:nxt.start].strip() == ""
            first = (t.core not in STOP) and (joined or _plain(t.text) in pieces)
        caps.append(first and t.core not in STOP)
    out: list[Run] = []
    n = 0
    while n < len(toks):
        if not caps[n]:
            n += 1
            continue
        group = [n]
        m = n + 1
        while m < len(toks):
            gap = tgt[toks[m - 1].end:toks[m].start]
            if caps[m] and gap.strip() == "":
                group.append(m)
                m += 1
            elif (toks[m].core in CONNECTORS and m + 1 < len(toks) and caps[m + 1] and
                  tgt[toks[m].end:toks[m + 1].start].strip() == "" and gap.strip() == ""):
                group += [m, m + 1]
                m += 2
            else:
                break
        n = m
        run_toks = [toks[i] for i in group]
        for t in run_toks:
            _kind(t, pieces, allowed)
        if not any(t.kind == "P" for t in run_toks):
            continue
        out.append(Run(run_toks, run_toks[0].start, run_toks[-1].end, tgt[run_toks[0].start:run_toks[-1].end]))
    return [r for r in out if _judge(r)]


def _judge(run: Run) -> bool:
    """Decide what a run is. True when it should be looked at (a term left in pinyin); False for a name."""
    toks = run.tokens
    p = [t for t in toks if t.kind == "P"]
    english = [t for t in toks if t.kind == "E" and t.core not in CONNECTORS]
    tech = any(t.tech for t in p)
    run.pieces = [t.piece for t in p]
    last = toks[-1]
    first = toks[0]
    if not tech:
        if last.kind == "E" and last.core in PLACE_ORG:
            return False                                         # Yaoguang Holy Land, Taixu Sect
        if first.core in TITLE_WORDS:
            return False                                         # Old Man Wangxian, Lord of Zifu, Elder Chen
        if len(p) >= 2 and not english and is_title_piece(p[-1].piece):
            return False                                         # Qingxuan Zhenren: a name and its title
        syllables = sum(len(pinyin.parse(t.core) or (t.core,)) for t in p)
        if not english and len(toks) <= 3 and syllables <= 4 and len(p) == len(toks) and \
                (first.core in SURNAMES or _plain(first.text) in SURNAMES):
            return False                                         # Gu Changge, Ji Hanjing: a person
        if len(toks) == 1 and not is_title_piece(p[0].piece):
            return False                                         # a lone word: a name, a place, an ordinary word
    if tech:
        run.why = "technique"
    elif english:
        run.why = "mixed"
    else:
        run.why = "pinyin"
    return True
