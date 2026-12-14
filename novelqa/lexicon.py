"""Built-in word lists: romanizations to translate (with a suggested meaning), romanizations that are
fine in English because readers already know them, honorific suffixes and English look-alikes.

Your own additions (and everything the AI confirms or dismisses) are kept separately in the knowledge
file - see knowledge.py - and take priority over these lists.
"""
from __future__ import annotations

import re

# Romanizations most English readers already know: never flagged. Multi-word entries are matched as
# phrases ("Mount Hua"), single words anywhere.
ACCEPTED = {
    # Chinese
    "qi", "chi", "dantian", "dao", "tao", "daoist", "taoist", "daoism", "taoism", "yin", "yang", "yin-yang",
    "kung fu", "kungfu", "gongfu", "wushu", "tai chi", "taiji", "feng shui", "fengshui", "shaolin", "wudang",
    "emei", "kunlun", "mount hua", "huashan", "mount tai", "jiangshi", "wuxia", "xianxia", "xuanhuan", "wulin",
    "mahjong", "dim sum", "wonton", "tofu", "bok choy", "kowtow", "kowtowed", "kowtowing", "qipao",
    "cheongsam", "hanfu", "guqin", "erhu", "pipa", "yuan", "renminbi", "li", "zongzi", "baozi", "jiaozi",
    "mantou", "bagua", "wuxing", "qigong", "nunchaku", "sifu", "shifu", "hanzi", "pinyin", "mandarin",
    "cantonese", "beijing", "shanghai", "nanjing", "luoyang", "chang'an", "changan", "kaifeng", "xianyang",
    "tang", "song", "ming", "qing", "han", "zhou", "shang", "qin", "sui", "yuan dynasty", "jade emperor",
    "nuwa", "pangu", "sun wukong", "guanyin", "laozi", "confucius", "mencius", "zhuangzi", "sun tzu",
    # Korean
    "kimchi", "soju", "taekwondo", "hanbok", "k-pop", "kpop", "k-drama", "bibimbap", "bulgogi", "chaebol",
    "hangul", "hanok", "won", "seoul", "busan", "incheon", "gangnam", "jeju", "makgeolli", "tteokbokki",
    "kimbap", "gimbap", "ramyeon", "samgyeopsal", "manhwa", "manhua", "hallyu", "goryeo", "joseon",
    "silla", "baekje", "goguryeo",
    # Japanese (often used in fantasy translations)
    "ninja", "samurai", "katana", "shogun", "sake", "sushi", "anime", "manga", "kimono", "geisha", "ronin",
    "dojo", "sensei", "shinobi", "onsen", "yokai", "oni",
}

# Korean romanizations that should normally be translated -> meaning / usual English rendering
KOREAN_ROMANIZED = {
    # family / social address
    "hyung": "older brother", "hyeong": "older brother", "hyungnim": "big brother", "hyeongnim": "big brother",
    "noona": "older sister", "nuna": "older sister", "oppa": "older brother", "orabeoni": "older brother",
    "orabeonim": "older brother", "unnie": "older sister", "eonni": "older sister", "onni": "older sister",
    "dongsaeng": "younger sibling", "sunbae": "senior", "seonbae": "senior", "sunbaenim": "senior",
    "seonbaenim": "senior", "hoobae": "junior", "hubae": "junior", "ahjussi": "mister", "ajussi": "mister",
    "ajeossi": "mister", "ahjumma": "ma'am", "ajumma": "ma'am", "ajumeoni": "ma'am", "halmeoni": "grandmother",
    "halmoni": "grandmother", "harabeoji": "grandfather", "abeoji": "father", "abeonim": "father",
    "eomeoni": "mother", "eomeonim": "mother", "eomma": "mom", "umma": "mom", "omma": "mom",
    "agassi": "young lady", "agasshi": "young lady", "seonsaengnim": "teacher", "sonsaengnim": "teacher",
    "seonsaeng": "teacher", "sajangnim": "boss", "sajang": "boss", "hoejang": "chairman", "hoejangnim": "chairman",
    "daepyo": "CEO", "daepyonim": "CEO", "bujang": "manager", "bujangnim": "manager", "gwajang": "section chief",
    "timjang": "team leader", "teamjang": "team leader", "daeri": "assistant manager", "jusik": "shares",
    "gongja": "young master", "gongjanim": "young master", "doryeonnim": "young master",
    "doryeon": "young master", "jeonha": "Your Highness", "pyeha": "Your Majesty", "mama": "Your Highness",
    "gunju": "lord", "yeongju": "lord", "nim": "honorific", "ssi": "honorific", "chingu": "friend",
    "samchon": "uncle", "imo": "aunt", "gomo": "aunt", "hyungsu": "sister-in-law", "jemsu": "sister-in-law",
    # interjections
    "aigoo": "oh my", "aigo": "oh my", "aish": "ugh", "omo": "oh my", "daebak": "awesome", "jinjja": "really",
    "gwaenchana": "it's okay", "hwaiting": "you can do it", "aniyo": "no", "ani": "no", "mwoya": "what",
    "jebal": "please", "jom": "please", "eotteoke": "what do I do",
    # murim / martial arts (Korean readings)
    "murim": "martial world", "gangho": "martial world", "danjeon": "dantian", "naegong": "internal energy",
    "oegong": "external martial arts", "gyeonggong": "lightness skill", "geomgi": "sword energy",
    "gangi": "qi barrier", "jinki": "true qi", "jingi": "true qi", "naegi": "internal qi", "mugong": "martial arts",
    "cheonma": "Heavenly Demon", "sapa": "unorthodox faction", "jeongpa": "orthodox faction",
    "mapa": "demonic faction", "sogrim": "Shaolin", "sorim": "Shaolin", "mudang": "Wudang (or shaman)",
    "hwasan": "Mount Hua", "gonryun": "Kunlun", "jongnam": "Zhongnan", "cheongseong": "Qingcheng",
    "jeomchang": "Diancang", "amipa": "Emei", "gaebang": "Beggars' Sect", "hyeol": "acupoint",
    "hyeoldo": "acupoint", "jeomhyeol": "pressure point strike", "sajeon": "elder", "jangmun": "sect leader",
    "jangmunin": "sect leader", "jangro": "elder", "taesang": "grand elder", "sabu": "master", "sahyung": "senior brother",
    "sahyeong": "senior brother", "sajae": "junior brother", "samae": "junior sister", "sajeo": "senior sister",
    "sajo": "grandmaster", "sasuk": "martial uncle", "sabaek": "martial uncle", "jeja": "disciple",
    "mugeom": "martial sword", "geomhwa": "sword flower", "geomgang": "sword aura", "hwagyeong": "Transcendent Realm",
    "hyeongyeong": "Profound Realm", "saengsagyeong": "Life-and-Death Realm", "jeoljeong": "Peak Realm",
    "ilryu": "first-rate", "iryu": "second-rate", "samryu": "third-rate", "hwangu": "rebirth",
    # culture / food / units
    "banchan": "side dishes", "jjigae": "stew", "pojangmacha": "street stall", "ondol": "heated floor",
    "nyang": "tael", "jeon": "coin", "pyeong": "pyeong (3.3 m²)", "ri": "li (distance)", "chon": "inch",
}

# Pinyin romanizations that should normally be translated -> meaning / usual English rendering
CHINESE_ROMANIZED = {
    # sect relations / address
    "shixiong": "senior martial brother", "shidi": "junior martial brother", "shijie": "senior martial sister",
    "shimei": "junior martial sister", "shizun": "master", "shishu": "martial uncle", "shibo": "martial uncle",
    "shigu": "martial aunt", "shizu": "grandmaster", "shiniang": "master's wife", "shisun": "martial grandnephew",
    "laozu": "patriarch", "zuzong": "ancestor", "zongzhu": "sect master", "zhangmen": "sect leader",
    "zhanglao": "elder", "taishang": "grand elder", "daozhang": "Daoist priest", "daoyou": "fellow Daoist",
    "pindao": "this humble Daoist", "dizi": "disciple", "qianbei": "senior", "houbei": "junior",
    "xiaoyou": "young friend", "gongzi": "young master", "shaoye": "young master", "shaozhu": "young lord",
    "guniang": "young lady", "xiaojie": "miss", "furen": "madam", "laoye": "master", "xiansheng": "mister",
    "gege": "older brother", "jiejie": "older sister", "meimei": "younger sister", "didi": "younger brother",
    "dage": "big brother", "erge": "second brother", "sange": "third brother", "xiaodi": "little brother",
    "xiongdi": "brother", "laoda": "boss", "laoshi": "teacher", "biaoge": "cousin", "biaomei": "cousin",
    "niangqin": "mother", "fuqin": "father", "diedie": "dad", "niang": "mother", "yeye": "grandpa",
    "nainai": "grandma", "zhangfu": "husband", "niangzi": "wife", "xianggong": "husband",
    # titles / court
    "wangye": "prince", "huangshang": "Your Majesty", "bixia": "Your Majesty", "dianxia": "Your Highness",
    "niangniang": "Your Grace", "taijian": "eunuch", "guifei": "noble consort", "huanghou": "empress",
    "huangdi": "emperor", "taizi": "crown prince", "gongzhu": "princess", "junzhu": "princess", "fujin": "consort",
    "benwang": "this prince", "bengong": "this palace", "benzuo": "this seat", "benzun": "this venerable",
    "zhen": "We (imperial)", "daren": "lord", "zhuzi": "master", "nucai": "this servant",
    # cultivation
    "jindan": "Golden Core", "yuanying": "Nascent Soul", "zhuji": "Foundation Establishment",
    "lianqi": "Qi Refining", "huashen": "Deity Transformation", "dujie": "Tribulation Transcendence",
    "dacheng": "Great Accomplishment", "jingjie": "realm", "xiulian": "cultivation", "xiuxian": "cultivation",
    "xiuzhen": "cultivation", "xiuwei": "cultivation base", "linggen": "spiritual root",
    "lingshi": "spirit stone", "lingqi": "spiritual qi", "lingli": "spiritual power", "zhenqi": "true qi",
    "zhenyuan": "true essence", "neili": "internal force", "neigong": "internal art", "waigong": "external art",
    "qinggong": "lightness skill", "dianxue": "acupoint strike", "xuedao": "acupoint", "jingmai": "meridians",
    "fabao": "magic treasure", "lingbao": "spirit treasure", "faqi": "magic tool", "danyao": "pill",
    "lingdan": "spirit pill", "danfang": "pill recipe", "zongmen": "sect", "menpai": "sect", "zongpai": "sect",
    "shanmen": "sect gate", "tianjiao": "prodigy", "tiancai": "genius", "mozun": "Demon Lord",
    "mojun": "Demon Lord", "moxiu": "demonic cultivator", "yaoshou": "demon beast", "yaoguai": "demon",
    "yaozu": "demon race", "guixiu": "ghost cultivator", "xian": "immortal", "xianren": "immortal",
    "xiandi": "Immortal Emperor", "xianjie": "Immortal Realm", "shengren": "saint", "shenshou": "divine beast",
    "tianxia": "all under heaven", "jianghu": "martial world", "wudao": "martial dao", "jianqi": "sword qi",
    "jianyi": "sword intent", "daoxin": "dao heart", "xinmo": "heart demon", "tianjie": "heavenly tribulation",
    "leijie": "lightning tribulation", "dongfu": "cave abode", "mijing": "secret realm", "chuanchengzhe": "inheritor",
    "gongfa": "cultivation technique", "xinfa": "mental cultivation method", "jianfa": "sword technique",
    "shenshi": "divine sense", "shenhun": "soul", "yuanshen": "primordial spirit", "roushen": "physical body",
    "tianjiao zhizi": "heaven's chosen", "lingzhi": "spirit herb", "lingyao": "spirit herb",
    # interjections / units / misc
    "aiya": "oh no", "aiyo": "oh my", "aiyaa": "oh no", "shichen": "two-hour period", "zhang": "zhang (~3.3 m)",
    "cun": "inch", "jin": "catty (~0.5 kg)", "liang": "tael", "wen": "copper coin",
    "guan": "string of coins", "mu": "mu (land area)", "zhu": "incense time",
}

# Honorific suffixes glued to English names: Ban-nim, Lin-gege, Yuki-chan ...
HONORIFIC_SUFFIX_RE = re.compile(
    r"\b[A-Z][a-zA-Z]+-(nim|ssi|ah|ya|gun|yang|hyung|hyeong|noona|nuna|oppa|unnie|eonni|sunbae|seonbae|"
    r"ajussi|ahjussi|daepyo|sajang|gege|jiejie|meimei|didi|shixiong|shijie|shimei|shidi|shifu|shizun|"
    r"xiong|jie|mei|ge|er|sama|san|kun|chan|dono|senpai)\b")

# English words that also happen to be valid romanizations; never flag these on their own.
ENGLISH_LOOKALIKES = set("""
a an and as at ban bang band bane bar be bean been bin bit bite bun buns but by can cane chin cheap
dan dang dare do dog don done dong door down dun gale game gang gin go goal gone gong gun guns hang
han he hen him hip his ho hon hong hum hung hunt i in is it jab jam jan jin jog joke jun just
kin king ko la lam lan land lane lang lee leg lens let lie life like line ling lion lip long look lung
ma mad man mana mane mango many map mat me men mi mile mind mine mo moan mob mom mon moon mud mug
na nab name nan nap ne no nod none noon nun o oh on one onion open ore pa pace pal pan pang pat pay
pen pi pin pine po pod pop pot pun ra ram ran rang rap rat rob robe rod rode rot run rune rung
sa sad sake sale san sang sap sat say sea see seen sen set shin ship sin sing sip sit so sod son song
soon sore soul sun sung ta tab tag tan tang tap tea ten tin to toe ton tong too top toto tug tun
up us wan war was we wee wet win wine wing wit woe won wonder yang yen yes yin yo yum
chang change hello honey hey haha hahaha huh hmm hmph mm um uh ah aha ahh ooh oops ow ouch tsk
pea peon neon sumo papa mama auntie data media area idea opera aria era via
""".split())
