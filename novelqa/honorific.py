"""Is "Gae-san" a romanized honorific? The source line decides, not the English suffix.

An English word that ends in -san, -gun, -yang or -ya looks like an honorific suffix, but in a Korean novel 산 (mountain),
군 (county), 양 and 야 are very often the last syllable of a person's or a place's name: Jeok Gae-san (적개산), Wi-gun
(위군), Hwang Ja-yang (황자양). A real romanized honorific is the translation of an address morpheme that the SOURCE
has, attached to a name: 이도님 -> Lee Do-nim, 원아 -> Won-ah. So an English "Name-suffix" counts only when

* it is not part of a glossary name whose term is in the source line (the glossary knows 적개산 = Jeok Gae-san), and
* the source line has the morpheme that the suffix stands for: 님 for -nim, 씨 for -ssi, 형 for -hyung, 哥 for -ge,
  さん for -san in a Japanese line. For the morphemes that are also name syllables (아 야 군 양) the source word that
  carries it must not be a glossary term itself (정아 is a name; 원아 is a name and a call).

Japanese suffixes (-san, -kun, -chan, -sama, -dono, -senpai) need Japanese text in the source line: a Korean or Chinese
line never has them. Without a source line nothing can be judged and the suffix is reported as before.
"""
from __future__ import annotations

import re

from .text import KO_PARTICLE_ALT, ko_stems

# the Korean address words that are almost never a name syllable: attached to a name they are honorifics
KO_ADDRESS = {
    "nim": ("님",), "ssi": ("씨",), "hyung": ("형",), "hyeong": ("형",), "noona": ("누나",), "nuna": ("누나",),
    "oppa": ("오빠",), "unnie": ("언니",), "eonni": ("언니",), "sunbae": ("선배",), "seonbae": ("선배",),
    "ajussi": ("아저씨",), "ahjussi": ("아저씨",), "daepyo": ("대표",), "sajang": ("사장",),
}
# morphemes that are also the last syllable of names and places: 아/야 (a call), 군 (Mr. / county), 양 (Miss / name)
KO_NAMEISH = {"ah": "아", "ya": "야", "gun": "군", "yang": "양"}
ZH_ADDRESS = {
    "gege": ("哥哥",), "ge": ("哥",), "jiejie": ("姐姐", "姊姊"), "jie": ("姐", "姊"), "meimei": ("妹妹",), "mei": ("妹",),
    "didi": ("弟弟",), "shixiong": ("师兄", "師兄"), "shijie": ("师姐", "師姐"), "shimei": ("师妹", "師妹"),
    "shidi": ("师弟", "師弟"), "shifu": ("师父", "師父", "师傅", "師傅"), "shizun": ("师尊", "師尊"), "xiong": ("兄",),
    "er": ("儿", "兒"),
}
JA_ADDRESS = {
    "san": ("さん", "サン", "氏"), "kun": ("くん", "君", "クン"), "chan": ("ちゃん", "チャン"), "sama": ("様", "さま", "サマ"),
    "dono": ("殿", "どの"), "senpai": ("先輩", "せんぱい", "センパイ"),
}
KANA = re.compile(r"[぀-ヿ]")
# an address word after a name, written close (이도님이, 이도님께서는) or apart (이도 님과, 이도 님.): a Hangul character,
# optional space, the word, up to two particles, and the end of the word. The particle list holds 님이 / 님은 as units,
# so the stems ko_stems makes never end in 님 - the word is looked for itself.
def _address_re(morphemes) -> re.Pattern:
    words = "|".join(map(re.escape, morphemes))
    if "님" in morphemes:
        # 님 is almost never a name syllable: any 님 after a name (or its Hanja in brackets) is the address word, also
        # with a verb ending (님이신지) or a missing space (님이왜) after it
        return re.compile(rf"[가-힣)）\]］]\s*(?:{words})")
    return re.compile(rf"[가-힣]\s*(?:{words})(?:{KO_PARTICLE_ALT}){{0,2}}(?![가-힣])")


def _in_glossary_name(word: str, names) -> bool:
    """The English word (Gae-san) is part of the English of a glossary term that is in the source line."""
    pattern = re.compile(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", re.I)
    return any(pattern.search(n) for n in names)


def supported(suffix: str, word: str, src: str, lang: str, names=(), raws=()) -> bool:
    """True when the source line backs the English honorific `word` (Name-suffix). names: the English of the glossary
    terms found in the line; raws: those terms. With no source line the answer is True (nothing to judge by)."""
    suffix = suffix.lower()
    if not src.strip():
        return True
    if _in_glossary_name(word, names):
        return False
    if suffix in JA_ADDRESS:
        return bool(KANA.search(src)) and any(m in src for m in JA_ADDRESS[suffix])
    if suffix in ZH_ADDRESS:
        return any(m in src for m in ZH_ADDRESS[suffix])
    tokens = re.findall(r"[가-힣]+", src)
    stems = {s for tok in tokens for s in ko_stems(tok)}
    if suffix in KO_ADDRESS:
        return bool(_address_re(KO_ADDRESS[suffix]).search(src))
    if suffix in KO_NAMEISH:
        m = KO_NAMEISH[suffix]
        return any(s.endswith(m) and len(s) > len(m) and s not in raws for s in stems)
    return True


def supported_in_entry(suffix: str, raw: str, lang: str) -> bool:
    """A glossary entry's English ends in an honorific: only when its term itself ends in the address morpheme (이도님).
    A name that ends in 산, 군, 양, 아 or 야 is a name."""
    suffix, raw = suffix.lower(), raw.strip()
    for table in (KO_ADDRESS, ZH_ADDRESS, JA_ADDRESS):
        if suffix in table:
            return any(raw.endswith(m) and (len(raw) > len(m) or table is not KO_ADDRESS) for m in table[suffix])
    return False
