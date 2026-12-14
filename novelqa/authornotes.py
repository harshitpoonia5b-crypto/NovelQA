"""Author's notes and site text in the raw (Korean and Chinese web novels).

Authors end chapters with lines for their readers - asking for votes, tickets, comments or subscriptions,
thanking tippers, announcing extra or skipped updates, plugging a new book - and scraped raws carry site text
(笔趣阁, 最快更新, 뉴토끼 ...). Translators normally leave these out, which is right: they are not omissions.

A line counts as an author's note when
* it has an unmistakable marker anywhere in the chapter (求月票, 感谢…打赏, 作者有话说, PS:, 작가의 말, 선작, 추천 부탁,
  휴재, 연재 공지 ...), or
* it sits at the very end of the chapter, is not dialogue, and talks to the readers (感谢, 订阅, 明天, 대단히 감사합니다,
  댓글, 구독, 다음 화 ...) - or it follows a separator line there.
"""
from __future__ import annotations

import re

STRONG = re.compile(
    # Chinese
    r"求(?:月票|推荐票?|票票?|收藏|订阅|追读|打赏|评论|五星|好评|书评|保底|全订)|月票|推荐票|打赏|盟主|舵主|万赏|加更|"
    r"(?:^|[，,。！!\s第])(?:[一二三四五六七八九十两]|\d+)更(?:[！!。，,~～送奉到]|$)|作者有话说|作者的话|本章完|天才一秒记住|"
    r"最快更新|最新章节|无弹窗|笔趣阁|顶点小说|阅读网址|手机(?:版|用户|阅读)|书友群|[Qq]{2}群|微信公众号|起点中文|纵横中文|"
    r"新书(?:已|发布|推荐|求)|请假(?:条|一天)|"
    # Korean
    r"작가의\s?말|작가\s?후기|선작|선호작|추천\s?(?:부탁|해\s?주|눌러)|댓글\s?(?:부탁|남겨|달아)|후원(?:해\s?주신|\s?감사)|"
    r"휴재|연재\s?(?:공지|시간|주기|일정)|공모전|구독\s?(?:부탁|해\s?주)|뉴토끼|북토끼|노벨피아|문피아|카카오페이지|"
    r"네이버\s?시리즈|리디북스|"
    # both
    r"^\s*[(（\[]?\s*(?:P\.?S\.?|ps)\s*[:：.、)）\]]")
WEAK = re.compile(
    r"感谢|谢谢|上架|订阅|收藏|推荐|更新|明天|今天|今日|晚点|大家|书友|读者|"
    r"감사합니다|감사드립니다|감사해요|추천|댓글|구독|후원|쿠폰|내일|오늘은 여기|다음 화|독자|연재|여러분")
QUOTE_START = "“\"'‘「『"
SEPARATOR = re.compile(r"^\s*(?:[-—–=*~ㅡ_·•.]\s*){3,}$")


def is_author_note(text: str, at_end: bool = False) -> bool:
    """Is this raw line an author's note or site text? at_end: it is among the chapter's last lines."""
    t = (text or "").strip()
    if not t or len(t) > 220:
        return False
    if STRONG.search(t):
        return True
    return at_end and t[:1] not in QUOTE_START and bool(WEAK.search(t))


def note_lines(chapter, tail: int = 5) -> set[int]:
    """Indices of the source lines of a chapter that are author's notes: marked lines anywhere, reader-facing
    lines among the last `tail` lines, and everything after a separator in the last lines."""
    src = chapter.source
    n = len(src)
    out = {i for i, s in enumerate(src) if is_author_note(s.text, at_end=i >= n - tail)}
    for i in range(max(0, n - tail - 3), n):
        if src[i].kind == "hr" or SEPARATOR.match(src[i].text or ""):
            if any(k in out for k in range(i + 1, n)):
                out.update(range(i + 1, n))      # the notes block after a separator at the end
            break
    return out
