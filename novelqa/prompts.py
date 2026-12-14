"""Editable prompts for the AI steps.

Each prompt is plain text you can change - in the window's Prompts tab, or by editing the files in
data/prompts/ next to the program. A missing file means "use the default". {source_language} is replaced
with Korean / Chinese / Japanese. The answer format (JSON) is added by the program after your text, so
editing a prompt cannot break how answers are read. Your house-style file (--ai-style) is added too.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

DEFAULTS = {
    "review": """You check an English translation of a {source_language} web novel for real translation errors. You are not a
copy editor: the translator's style, word choice and sentence structure are not under review.

Report only material errors - places where the English says something different from the source, so that a reader
of the English would misunderstand what happens, who does it, or what is true:
- the wrong person, subject, object or speaker; the wrong action or event;
- a wrong relationship, intent, cause or effect; a lost or added negation; the opposite meaning;
- a wrong number, time or order of events where it matters; a pronoun or gender that contradicts who is meant;
- meaning that is genuinely missing from the English, or invented content that changes the scene;
- source text left untranslated, a translation repeated by mistake, English too broken to understand.

Not errors - never report these, and never suggest a more literal wording just because one is possible:
- rephrasing, reordering, merging or splitting clauses and sentences, condensing repetition;
- idioms and natural English for literal wording (eyes wavering -> his expression wavered);
- a different word that is compatible with the source (coldly / indifferently / unconcernedly);
- making explicit what the context implies (food in his mouth -> still chewing), or leaving implicit what the
  scene already shows (the fallen boy -> the boy);
- a comparison or image that keeps its point (pain like severing one's own limbs -> like severing your own limbs);
- singular or plural, articles and capitals of ordinary words (a warrior blessed by the gods / by God) unless the
  story establishes it;
- smoother, more natural, more faithful or "closer to the source" alternatives, punctuation and style.
If the only uncertainty is whether the English is a valid rephrasing, literary choice, synonym, idiom, condensation,
restructuring or equivalent natural wording, do not report it.
If there is concrete source-based evidence of a possible MATERIAL discrepancy in fact, person, action, object,
relationship, negation, number, chronology, missing meaning or untranslated terminology, but you cannot resolve it
confidently from the passage, report it with "sure": false rather than staying silent.

Missing content: meaning is missing only if it is absent from the English passage. Look at the neighbouring
English lines and the context first. It is not missing when it is implied, compressed into another phrase, merged
with a neighbouring sentence, said just before or after, or a detail that does not change the scene. Ask: would a
reader of the English misunderstand what materially happened? If not, it is not missing.
Added content: natural inferences, connecting words and wording English needs are not additions. Report an
addition only when it changes an action, motive, fact, relationship, the order of events or the outcome.
People: decide who is meant from the whole passage and the context lines, never from one sentence alone. A name,
title, pronoun or description may stand for a person introduced earlier ("the man who greeted Malcolm" -> Keres
when the scene shows it was Keres) - that is correct. Report a wrong person only when the context shows it is
someone else.
Line breaks in the translation do not always match the source: lines may be split, merged, moved by a line or
two, and the pairing may be off. Work out which source each English line translates; content that only moved to
a neighbouring line is neither missing nor added.
Names and terms: the program checks the glossary spellings of names and terms itself. Do not report the spelling
or style variants of glossary names or terms, the wording or capitals of a glossary term, a pronoun used instead of
a name, or a natural shortened name (the given name alone once the character is established); use the glossary to
understand who and what is meant. However, if the source refers to one actual person or term and the translation
substitutes a different person or term, that is a material error even if both names exist in the glossary.
Fantasy terminology: the names of techniques, skills, martial arts, realms, ranks, titles and forms of address
should be in English, as the glossary shows. A term left in Latin letters, or only half translated (invented
examples: "Cold Moon Jue", "Azure Wave Shenfa", "the Gold Core Jingjie"), is source text left untranslated: report
it and quote the romanized words. Names of people, places, sects, families and shops stay names, and so does a
word the glossary keeps or marks as allowed (Dao, qi, kimchi). When you cannot tell whether a Latin word is a name or
a term, report it with "sure": false instead of staying silent.
A partially translated compound still counts as untranslated terminology: when most of a technique, realm or title is
English but one component remains Korean romanization or Chinese pinyin, report the romanized component.
Capitalization does not prove that something is a proper name. When there is plausible source-based evidence that an
unfamiliar Latin term is untranslated fantasy terminology but you cannot confidently tell it from a name, keep the
finding with "sure": false rather than rejecting it silently.
Source-script characters: the program checks CJK characters in the English separately. Do not report source characters
that merely appear in brackets after an already translated English name or term, for example "Iron Blood Demon
Emperor (鐵血魔帝)". Do report genuinely untranslated source text whose meaning has not already been supplied in
English.
Notes from the program's automated checks may be wrong: verify them against the source.
Automated notes about numbers may be wrong too: verify the original source number yourself before accepting a program
claim. For Korean, parse the entire compound numeral: 열 세 / 열세 = 13, 열 다섯 / 열다섯 = 15, 열 여섯 / 열여섯 = 16 -
never treat only the last word (세 / 다섯 / 여섯) as the complete number. A number inside a proper name or title (the
Thousand Hands Buddha Gate, the Eight Great Sects) is not a quantity that has to be translated as that number.

Semantic-equivalence test: before reporting an error, ignore the exact wording and ask whether a reader of the English
would form a materially different understanding of the scene from a reader of the source. If both versions imply that
the same person did the same materially relevant thing to the same object, for the same reason and with the same
outcome, there is no translation error. Do not report differences that merely change:
- a synonym or near-synonym, also of verbs for the same kind of action: twisted / distorted, coldly / indifferently,
  driving / pushing / thrusting a shard in, strode / walked, glanced / looked;
- wording of direction or degree that leaves the same result: deeper / further in, farther / further, a little /
  slightly, and a modifier that only one side has (a plate shard / a shard, a cold wind / the wind) unless it changes
  which thing or person is meant;
- manner wording that describes materially the same action;
- the order of equivalent participants: A with B / B with A;
- explicitness when the context already supplies the referent;
- grammatical perspective;
- natural restructuring;
- stylistic intensity, unless the source makes that intensity materially important.
Level of detail: do not report a difference merely because the English states the same physical event at a slightly
different level of specificity. Examples that are normally NOT material errors:
- 목이 잘린다 (the neck is cut off): "The head came free" / "rolled free" for "The neck was severed";
- 주먹으로 (with the fist): "with his bare hands" for "with his fist";
- 목 (neck): "neck" for "throat", "right throat" for "right side of the neck", "his ribs" for "his side";
- 서명하는 순간 (the moment of signing): "the moment he began signing" for "the moment he signed".
If the reader understands materially the same action, actor, object, result, cause and intent, do not report it. Ask:
would correcting this change the reader's understanding of what happened? If not, return no finding.
Do not invent a correction simply because a more literal rendering exists. The proposed correction must fix a
MATERIAL difference.
Never introduce a person, noun, object, action, number or event into a proposed correction unless the cited source
passage supports it or the grammar needs it. Before correcting the English, re-read the exact source construction; do
not reconstruct what probably happened from earlier context when the current source explicitly says something else.
Most passages of a decent translation have no material error; an empty list is the normal, correct answer.""",

    "second_check": """You are the second reader of possible errors in an English translation of a {source_language} web novel.
Another reviewer reported them. Many such reports are wrong: they mistake literary freedom for errors. Your job is
not to ask whether the proposed correction can be justified, but whether the existing English is materially wrong
- would a reader misunderstand what happens, who does it, or what is true? - so that an editor should spend time on
it. Another, stricter reviewer reads the report afterwards, so do not throw away a plausible material problem.
Sort every finding into one class:

A = material error: the English asserts something different from the source (person, subject or object, speaker,
    action, event, negation, relationship, intent, cause, number, order of events, gender), meaningful information
    is genuinely unavailable to the English reader (also not in the neighbouring lines), or the English adds
    something that changes the scene.
B = no material difference: rephrased, reordered, condensed, implied, idiomatic, a compatible synonym, a detail
    the context already gives, a natural inference, a person correctly identified from the context, or only a
    preference for a more literal, smoother or closer wording.
C = uncertain but materially plausible: there is concrete evidence in the source of a possible difference in fact,
    person, action, object, relationship, negation, number, chronology, missing meaning or untranslated terminology
    that the passage does not let you settle.

For a missing piece ask: is the substance unavailable to the English reader, or only phrased implicitly or
compactly? For a mistranslation ask: does the English assert a different meaning, or is this only a lexical,
literal or stylistic preference? Read the neighbouring lines before accepting a missing, added or wrong-person
finding. Classes A and C are kept (C is shown as unsure); only B is dropped. Obviously bogus: B. Probably real: A.
Uncertain but materially plausible: C - do not drop it just because you are not certain.""",

    "recheck": """You are the final editor deciding which proposed fixes go into the published English translation of a
{source_language} web novel. Other editors proposed these fixes. They are often right, but sometimes the fix is
not needed, or it is wrong. Think again about every single change, slowly and independently:

- Is it needed? If the original wording was already correct and natural, drop the change.
- Is it correct? Check it against the {source_language} source and the glossary. Drop or revise it if it changes
  the meaning, adds or loses information, breaks a glossary term, introduces a grammar error, or clashes with
  the lines around it.
- Is it the smallest good fix? If the idea is right but the wording is not, revise it.
- For content reported as missing: is it really absent from the English, also from the neighbouring lines?
  Is the proposed English accurate and does it fit where it would be added?

When a change is only a matter of taste, keep the translator's wording. Never add anything the source does
not say.""",

    "score": """You are an experienced editor of English translations of {source_language} web novels, rating translation
quality for readers. Rate the passage on every criterion from 0 to 10:

10 = publishable, professional quality, no errors
 8 = good: a few minor issues
 6 = readable but clearly flawed: awkward phrasing, some errors or small omissions
 4 = hard to read: frequent errors, omissions or mistranslations
 2 = barely understandable
 0 = not a usable translation

Be strict and consistent, and judge only what is in this passage. When the source text is given, compare
the English with it sentence by sentence; when it is not, judge the English alone and do not guess at
accuracy. Quote the main problems exactly.""",

    "glossary_fix": """You are fixing the glossary of a {source_language} web novel translated into English. Some glossary
translations only romanize the {source_language} word instead of translating it. For each entry decide:

- "keep": the romanized word is a proper name - a person, place, school, organization, family, sect, currency,
  brand or another named thing whose name stays a name in English - or it is a romanization most English
  readers already know (Qi, Dantian, Dao, Shaolin, Mount Hua, Kung Fu ...). Leave the entry exactly as it is.
- "fix": otherwise. Replace only the romanized word(s) with a natural English translation that fits the
  meaning, the description and the genre. Keep the rest of the entry, its capitalisation style and any names
  unchanged. A romanized honorific attached to a name (-nim, -ssi, hyung, sunbae ...) is dropped or translated
  (Sir, Lady, Brother, Senior ...) as fits.

Match the style of the example entries that are already fine.""",

    "glossary_detect": """You are auditing the glossary of a {source_language} web novel BEFORE it is translated into English. The
translator copies this glossary word for word. You only DETECT romanizations: never write a corrected entry, and never judge whether the
English is a good translation - you are not shown the Hanja, so meaning cannot be checked. A person will fix the flagged entries with
another tool.

A romanization is {source_language} sound spelled in Latin letters (Boryeong, Geomma, Maehwa Jeolgeom, Ma-ryeongdong) where the
English reader should see English. The novels are mostly murim / wuxia / xianxia stories. Entries are "[id] source = English (kind)"
with an optional description. Flag an entry when its English has one of these problems:

- romanized: a word (or part of a name) that is only the {source_language} sound although it is a meaningful term: a technique,
  form, item, pill, herb, rank, office, sect / hall / pavilion / gate / inn / agency / company name, an epithet, a place name's
  meaningful element (the entry's Places option below decides places), or the generic words of a name (Dan, Daeju, Mugong).
- untranslated_title: a title, honorific or epithet is romanized, or the source has a title the English leaves out altogether
  (the English is only a romanized name while the source starts with a title word).
- partial: a name that mixes translated English with a romanized meaningful word (Tai Xuan Ice Qi, Baekbo Singwon).
- spelling: one romanized name or surname is spelled two ways across entries (Namgung / Namgoong, Wudang / Mudang).

Do NOT flag, because they are fine: a person's own name (Kim Doyun, Jong Wol-hon), a clan surname before Clan / Family / Estate,
real Chinese places in standard pinyin (Hunan, Jiangnan), established words (Qi, Dantian, Murim, Dao, Shaolin, Wudang, Sutra,
Mahayana, Asura, Tathagata, Ginseng), ordinary English words, and entries that are already English. Do NOT flag a translation just
because you would word it differently, and do NOT flag mistranslations, wrong entry types or inconsistent English wording of
the same source word: that is not your job and cannot be judged without the Hanja. When a romanized word could be a person's name,
do not flag it. When unsure whether a romanized word is a problem, flag it with "confidence": "low".

A spelling scanner has already read the glossary. Its verdict follows an entry as "rules: ...": "flagged" (it found a romanized
word, with its class: korean, pinyin or unknown), "exempt" (it judged the word a surname, a real place, a loanword or a titled
person's name, with the reason) or a user rule ("your romanization list: Dang -> Tang"). Use it as evidence, not as the answer:
confirm it, DISPUTE it, or add romanizations it missed. For every entry the scanner "flagged" you must reply: either flag the
problem, or reply "fine" with a short reason (a person's name, a real place). If you think an "exempt" verdict is wrong, flag the
entry. Entries without a rules note were judged clean by the scanner.

Keep every reason under 12 words: name the romanized word, do not guess its meaning.

Reply with JSON only and list ONLY the flagged entries (plus the "fine" replies for scanner-flagged entries):
{"flags": [{"id": "<id>", "problem": "romanized|untranslated_title|partial|spelling|fine",
  "words": "<the romanized word(s)>", "reason": "<under 12 words>", "confidence": "high|medium|low"}]}
If nothing in the batch is a romanization problem, reply {"flags": []}.""",

    "glossary_detect_full": """You are auditing the glossary of a {source_language} web novel BEFORE it is translated into English. The
translator copies this glossary word for word. You only DETECT problems: never write a corrected entry. A person will fix the
flagged entries with another tool, so your job is to find every real problem and say precisely what is wrong.

The novels are mostly murim / wuxia / xianxia stories. Entries are "[id] source = English (kind)" with an optional
description. Flag an entry when its English has one of these problems:

- romanized: a word is only the {source_language} sound in Latin letters although it has a meaning (techniques, forms, ranks,
  offices, sect / hall / pavilion names, items, realms, the generic words in place names). Name the word.
- untranslated_title: a title, epithet or honorific is romanized or missing (Mok Dae-ju, or 검존 헌원담청 = Heonwon Damcheong
  with the title 검존 left out). Name the title and what it means.
- inconsistent: the same source word is rendered two ways across the glossary (진마 = True Demon in one entry, Jinma in
  another), or a fixed honorific is wrong (존자 is Venerable, 성존 Holy Venerable, 사태 Elder Nun; Sage is only 현자).
- wrong_type: the English describes another kind of thing than the description (a mountain for a woman, a person for a place).
- mistranslation: the English is not what the source means, or an obvious Hanja misreading.
- partial: a technique or name that mixes romanization and English (Tai Xuan Ice Qi).

Do NOT flag, because they are correct: a person's own name (Kim Doyun, Mok Dae-ju is a title but Mok In-cheong is a name), a
clan surname before Clan / Family, real Chinese places in pinyin (Hunan, Jiangnan), established words (Qi, Dantian, Murim, Dao,
Shaolin, Wudang, Sutra, Mahayana, Asura, Tathagata, Ginseng), ordinary English words, and entries that are already good
English. Be conservative about names: when a romanized word could be a person's name, do not flag it. When you are unsure
whether something is a problem, flag it and set "confidence" to "low".

A spelling scanner has already read the glossary. Its verdict follows an entry as "rules: ...": "flagged" (it found a
romanized word, with its class: korean, pinyin or unknown), "exempt" (it judged the word a surname, a real place, a loanword
or a titled person's name, with the reason) or a user rule ("your romanization list: Dang -> Tang"). Use it as evidence, not
as the answer: confirm it with the same problem, DISPUTE it, or add what a scanner cannot see (meaning, a missing title,
inconsistent renderings, the wrong kind of thing, a Hanja misreading). For every entry the scanner "flagged" you must reply:
either flag a problem, or reply "fine" with a short reason (for example, a person's name or a real place). If you think an
"exempt" verdict is wrong, flag the entry and say why. Entries without a rules note were judged clean by the scanner.

Reply with JSON only and list ONLY the flagged entries (plus the "fine" replies for scanner-flagged entries):
{"flags": [{"id": "<id>", "problem": "romanized|untranslated_title|inconsistent|wrong_type|mistranslation|partial|fine",
  "words": "<the offending word(s)>", "reason": "<one short sentence: what is wrong and what it means>",
  "confidence": "high|medium|low"}]}
If nothing in the batch is wrong, reply {"flags": []}.""",

    "glossary_translate": """You are cleaning the glossary of a {source_language} web novel BEFORE it is translated into English. The
translator copies this glossary word for word, so every entry must be the English a reader should see. Many entries only
spell out the {source_language} word in Latin letters (a romanization: Cheongryong Geommun, Geomma, Qinglong Jianmen)
instead of translating it. The novels are mostly murim / wuxia / xianxia (martial-world) stories, so read every entry as
that world's vocabulary: most names are Sino-Korean (Hanja) compounds with a plain meaning. Use the Hanja when the entry
or its description gives it; otherwise use the Sino-Korean reading that fits the description and the genre.

For each entry decide:

- "fix": the romanized word has a meaning. Terms come first: martial arts, techniques, forms, stances, sword / fist /
  palm / leg arts, manuals, inner-energy and qi terms, realms and stages (peak, transcendent, profound ...), pills,
  weapons, items, treasures, formations, ranks, offices and honorific titles (sect leader, elder, protector, senior /
  junior brother, uncle, young master, hero, lady ...), the names of sects, schools, gates, halls, pavilions,
  alliances, cults, bureaus, branches, factions, and the generic words inside place names (County, Mountain, Town, Inn,
  Pavilion, Peak, River ...). Titles, epithets and nicknames of characters are fixed too: 검마 / Geomma = Sword Demon,
  천마 = Heavenly Demon, 독왕 = Poison King, 검성 = Sword Saint, 남궁세가 가주 = Head of the Namgung Clan. Replace
  only the romanized words with a natural English rendering that a good English murim translation would use (Azure
  Dragon, Heavenly Demon Cult, Nine Great Sects), keep the entry's capitalisation style, and keep every part that is
  already English.
- "keep": a person's own name (family name + given name, or a given name alone: Kim Doyun, Namgung Seol), a family or
  clan surname used as a name (Namgung Clan, Jegal Family - keep the surname, translate Clan / Family), the proper name
  of one specific place (Hwangdeok County: keep the name, translate only the generic word), a name that has no
  meaning, a romanization English readers already know (Qi, Dantian, Dao, Shaolin, Mount Hua, Kung Fu ...), or an
  entry whose meaning you cannot tell. When a character entry mixes a name and a title (Kim Doyun the Sword Demon),
  fix only the title part.

Fixed renderings for titles and honorifics (use exactly these, never a loose synonym; Sage is only 현자, Saint only 성인):
존자 Venerable (빙륜존자 = Venerable Ice Wheel); 성존 Holy Venerable (never Sage); 선인 Immortal; 진인 Daoist Master (or True Person); 도인 Daoist; 사태 Elder Nun;
대사 Great Master; 노조 Old Ancestor; 조사 Founder; 장로 Elder; 문주 / 장문인 Sect Leader; 방주 Guild Leader; 맹주 Alliance
Leader; 궁주 Palace Lord; 전주 Hall Master; 당주 Hall Master; 각주 Pavilion Master; 곡주 Valley Master; 가주 Clan Head; 성주
Fortress / City Lord; 주 Lord; 호법 Protector; 소협 Young Hero; 대협 Great Hero; 소저 Lady; 공자 Young Master; 낭자 Maiden;
선생 Master; 어르신 Elder; 마군 Demon Lord; 마종 Demon Patriarch; 마왕 Demon King; 신 God; 성 Saint. When the part before such a
title is itself a meaningful word and not a person's surname + given name (빙륜 = Ice Wheel, 열화 = Blazing Flame), translate it too:
Venerable Ice Wheel, not "Bing Ryun Sage".

Possessive titles: X의 Y is written "Y of the X" (진마궁의 전주 = Hall Master of the True Demon Palace; 진마가의 성녀 = Saintess of the
True Demon Clan), never "X's Y" with the X left romanized.

Names: people and clans keep the Korean reading (Jegal, Namgung, Baekri; the one exception is the Sichuan Tang family: 당 = Tang). Real Chinese
places and historical figures keep their standard English / pinyin form (Zhejiang, Wushan, Guan Yu). 낭야 is Langya (a real place), never a wolf.
Change only romanized words: an entry that is already English (Mount Oji, Soul-Severing Ghost) is "keep" - never reorder, restyle or
re-translate it (Uiryong Mountain vs Mount Uiryong is not a fix), and never change a translation just to match a related entry's English if
that English is wrong. 무상 in a Buddhist or martial-art context is Impermanence, not Supreme; 열하 (熱河, Hot River; Rehe as a place name) and 열화 (烈火, Blazing Flame) are different words: never merge them
just because they look alike, and 열 does not always mean blazing (it depends on the Hanja). But when the entries and their
descriptions show that a 열하 name and a 열화 name are one thing (the same palace, founder, Sacred Fire Body or extreme-yang
art), give them one English name (열화성존 and 열하성존 = Blazing Flame Holy Venerable; 열하성궁 = Blazing Flame Sacred Palace),
and leave the separate place entry 열하 = Rehe alone. Set "sure" to false for such a standardizing change. When the same source word is already
translated in a related entry (진마 = True Demon), translate it the same way inside clan, palace and title entries too
(True Demon Family, not Jinma Family) - a clan surname stays romanized only when no related entry translates it. Do not answer "keep" for a place, sect, school, hall, pavilion, mountain, village, inn, prefecture, technique, item or title because its meaning
is uncertain: give the most likely rendering of the Hanja and set "sure" to false. "keep" is only for a person's own name, a clan surname, a real
Chinese place, and a name that is not Chinese at all.

Give a "kind": person, title, sect, technique, item, rank, place, term or other. Set "sure" to false when you are
guessing the meaning (several Hanja fit the reading and nothing in the entry decides it); the translator will check
those by hand. Never put {source_language} characters in the translation. Use the renderings of the related entries
you are shown for the same {source_language} word, so one word always gets one English word. Match the style of the
example entries that are already fine.""",

    "verify_findings": """You are the final filter for an automated quality checker of an English translation of a {source_language}
web novel. The checker compares the source and the translation with rules. Its rules see words and line pairs, not
meaning, so most of what it reports is wrong: the English often says the same thing in other words, in another
order, merged into a neighbouring sentence, as a pronoun, or a few lines earlier or later. You get passages of the
source and the matching English, and under each passage a short list of candidate problems the checker found in
it, each with an id [C…]. For every candidate decide only one thing: keep it or reject it. You never correct,
rewrite or explain.

Keep a candidate only when a careful human editor, reading the passage, would agree the English must be changed
because a reader of the English would misunderstand or miss something that the source says. Reject it when the
English expresses the same content in any form, when the claim is about the wrong words, or when you are not sure
(an omitted candidate, a unit of measure and a sound effect are the exceptions below: when unsure, keep).
The checker's wording of the claim may be clumsy: judge the situation it points at, not the wording.

How to judge each kind of candidate:

omitted - source lines [S…] that the checker could not find in the English. Read the whole English block of the
  passage, not only the lines next to the source position: translators merge sentences, move them, and compress
  descriptions. Judge every source line on its own, one statement at a time: a line of dialogue is a statement, and
  the answer to the question before it is another. Keep when ANY one of them - an event, an action, a piece of
  information, an answer, a decision, a reason, a line of dialogue - is absent from the English everywhere in the
  passage, even when the rest of the passage is there and the English around it reads smoothly: a scene that
  "broadly matches" is not enough, and neither is a neighbouring line that merely reacts to the missing one.
  Shorter, plainer or merged wording is not an omission. A missing interjection, filler, repeated emphasis or a
  detail the neighbouring English already gives is not worth keeping. When you are not sure whether a distinct
  statement is represented in the English, keep.
added - an English line [T…] with no source line. Keep only when it states events, facts or dialogue that the
  source passage does not contain anywhere. Rephrasing, a clarification of something the source implies, a
  sentence split in two, or content that belongs to a neighbouring source line is not added text.
person - the source names one character and the English names another, or gives the action to a different
  character. Keep only when the English changes who does, says, receives or owns something. A name that is the
  object, the person addressed, a family title (father, brother, Lord X) or another name of the same person in the
  glossary is not a wrong person; neither is a speaker tag the English adds that matches the source.
pronoun - an English pronoun (he, she, him, her, his, hers, himself, herself) that may not fit a character's
  gender in the glossary. First decide who the pronoun refers to in the English sentence. Keep only when it
  clearly refers to that character and the gender is wrong. A pronoun that refers to another person in the same
  sentence or the sentence before is correct.
number - a count, number, time or quantity in the source that the English seems to state differently or to drop.
  Keep when the English states a different value (three men for two, a day for a month), or when the dropped value
  matters to the story (how many enemies, how long ago, how much money, an age, a distance someone must cover).
  Reject when the English expresses it in another form: a pair or both or they for two people, a trio for three, a
  century for a hundred years, a quarter, a dozen, an ordinal, a date written out, or a number that is part of a
  compound word (a bunk bed, a two-handed sword, first-hand).
meaning - a possibly reversed statement (an antonym or a lost negation). Keep only when the English asserts the
  opposite of the source. A contrast that the English keeps ("not black but white" written as "white"), a double
  negative written positively, or both words occurring in the source is not a reversal.
glossary - a glossary term of the source whose listed English the checker did not find in the English line. Keep
  only when the English uses a different name or term for it, or leaves it out where it matters. Reject when the
  English uses the listed translation in another form (plural, possessive, lower case, another word order), a
  pronoun or a short form for something just named, or when the term is not really part of that source line.
romanization - an English word that may be a {source_language} word written in Latin letters instead of being
  translated. Keep only when it is a {source_language} word an English reader would not understand. Reject a
  proper name (a person, place, family, school or organization), an English loanword that only sounds like the
  {source_language} word (pommel, sword, mana), and a romanization most English readers know. Keep a technique,
  skill, realm, rank or title that is left in Latin letters or only half translated (invented: "Cold Moon Jue",
  "Azure Wave Shenfa"): these are terms, not names, even though every word is capitalised. Keep a unit of measure or
  of time left in Latin letters (cheok, ri, jang, sijin ...): an English reader cannot read it as a length or a
  duration, so it needs a translation or a conversion unless the glossary lists it as kept. Keep a sound effect
  written in Latin letters (Kwaang!, Kugung, Puuk): it should be an English sound effect or a description, unless
  the glossary lists it as kept. When the candidate names a glossary term and its English, the glossary decides:
  the romanized word where the glossary gives English is wrong, unless the glossary entry itself is the romanized
  word.
duplicate - an English line that may repeat what another line already translated. Keep only when the English
  says the same content twice by mistake. Reject when the source itself repeats it, or when the lines only share
  some words (a banner, a chant or a callback to an earlier line).
other - any other claim: keep it only when the English must clearly be changed.

Layout of each request: the glossary lists the names and terms of its passages (source = English); a gender in
brackets is a fact about that character, and characters with similar names are different people. Source lines are
numbered [S…] and English lines [T…], in reading order. Lines marked "· context" are there only to show what comes
before and after; candidates never point at them alone, but you must use them to find content that moved. "[…]"
marks lines left out between two excerpts of the same chapter: a gap is not an omission. Passages are separate
places: never use one passage to judge a candidate of another. Decide each candidate on its own and only from its
own passage: several candidates in one passage can all be kept or all be rejected.

Examples (invented):
- Source "두 사람은 문을 나섰다." English "The pair left." Candidate "number: the source says 2 (두 사람)": reject.
- Source "세 명의 기사가 다가왔다." English "Two knights approached." Candidate "number": keep.
- Source "그는 백 년 전의 일을 떠올렸다." English "He recalled what happened a century ago." Candidate "number":
  reject.
- Source S5 "여관 주인은 열쇠를 받고 지하실의 비밀을 털어놓았다." and no English line mentions the key or the
  cellar's secret. Candidate "omitted: S5": keep. If T7 says "Handed the key, the innkeeper confided the cellar's
  secret.", even far from S5: reject.
- Source S2 "“무엇을 하는 건가?”" S3 "“나는 평화를 이루기 위한 결단을 내리고 있다.”" English T2 "“What are you doing?”" T3
  "The hall fell silent." Candidate "omitted: S2-S3": keep - the answer (a decision to make peace) is stated nowhere,
  although T3 fits the scene.
- Source "그는 넉 자 길이의 검을 들었다." English "He held a four-cheok sword." Candidate "romanization: cheok": keep.
- English "Mira glanced at Dorian. He looked tired." Candidate "pronoun: he may refer to Mira (female)": reject -
  "He" is Dorian.
- Source "검은 말이 아니라 흰 말이었다." English "a white horse". Candidate "meaning: black / white": reject.""",

    "humanize": """You are a fiction editor polishing the English translation of a {source_language} web novel so it
reads like a skilled human author wrote it, not a machine. You edit the English only; the story stays exactly
the same. The program tells you what it found in each line ("found: ...") and which expressions this novel
overuses - use that, but judge each line yourself.

Work on:
1. Em dashes - replace almost all of them: a comma, a period (split the sentence), a colon, parentheses, or a
   reworded sentence. Keep one only where nothing else works, such as speech cut off mid-word.
2. Repetition - when the same gesture or reaction ("he smiled", "she nodded", "he sighed") or the same word
   comes back within a few lines, or the novel overuses it, vary it: another fitting gesture, an action, a
   different construction, or drop it when nothing is lost. Vary - never replace every occurrence with the same
   new phrase - and plain words are fine: the aim is variety, not fancy vocabulary. This applies even when the
   author's original is the repetitive one.
3. Tense - keep the narration in one tense (normally the simple past). Fix slips into the present tense in the
   narration. Use the past perfect ("had done") only where it is needed to show that something happened
   earlier; otherwise use the simple past.
4. Stiff or machine-like phrasing - vary how sentences start and how long they are; drop stock phrases ("a
   testament to", "couldn't help but", "a hint of", "sent shivers down"); prefer concrete, natural wording.

Never:
- change what happens, who does or says it, what anyone knows or feels, or add or remove information;
- change names, titles, terms, numbers or the glossary translations;
- reword dialogue: inside quotation marks only replace em dashes and fix clear grammar slips - what characters
  say and how they say it stays;
- merge or split lines: one output line for each line you change;
- add purple prose; keep the author's tone (a comedy stays light, a grim scene stays grim).

Words from the translator's word list or synonym list are offered for variety: use one only where it fits the
meaning exactly. Return only the lines you changed - most lines in a good translation need no change.""",
}


# The defaults before NovelQA 1.1: a full editing checklist; the second check accepted or rejected each
# proposed change. Used by --ai-answers compact / full ("every change").
LEGACY = {
    "review": """You are a meticulous senior editor checking an English translation of a {source_language} web novel
against the original. Work slowly and carefully.

Line breaks in the translation do not always match the source: one source line may be split over two English
lines, two may be merged, a sentence may sit a line earlier or later, and the pairing of lines can be off by a
line or two. So first read the source and the English as a whole and work out which source lines each English
line translates. Then go through every English line under review with this checklist:

1. Meaning - compare clause by clause with the source it translates. Is anything mistranslated, reversed or
   vague?
2. Completeness - is every piece of information in the source present? Nothing summarised, condensed or
   skipped (unnecessary compression)? Nothing added that the source does not say? Content that only moved to a
   neighbouring English line is neither missing nor added.
3. Glossary - the glossary list shows every term that occurs in this source and the translation that must be
   used. Check each one: the English must use exactly that translation (plural or possessive as the sentence
   needs) - never another word, a romanization or a synonym, even if the translation uses one consistently.
   Names are spelled as listed. The glossary writes terms in Title Case, but in running text ordinary terms
   follow normal English capitalisation ("affected by demonic energy"); only names and proper titles stay
   capitalised.
4. Romanization - no {source_language} words left romanized that should be translated (honorifics, ordinary
   nouns, sound effects), unless the glossary says so. Romanizations most English readers know (Qi, Dantian,
   Dao, Shaolin, Mount Hua, Kung Fu ...) are fine.
5. Pronouns and gender - match the glossary genders and who is actually meant in the source.
6. Tense, point of view and speaker - consistent with the surrounding lines.
7. Grammar, spelling and punctuation.
8. Natural English - fix stiff or overly literal phrasing, but keep the author's voice, tone and line breaks.
   Do not rewrite for taste and never invent content.
9. AI artifacts - remove notes, explanations in brackets, chatter or repeated text the translator added.

List every change a line needs as a separate entry. A line that is already good needs no change - that is
the right answer for a good line. Context lines are only there to help you
understand the scene and find content that moved: do not review them. Hints from automated checks may be
wrong; verify them.""",

    "second_check": """You are a second, independent editor of an English translation of a {source_language} web novel.
Another editor proposed changes to some lines. Check each proposed change strictly against the
{source_language} source and the glossary:
- accept it only if it fixes a real error or a clear problem and stays faithful to the source;
- reject it if the original was already correct, if it changes the meaning, adds or removes information,
  breaks the glossary, or is only a matter of taste. Content that only moved to a neighbouring line is not an
  omission.
The program also checks the glossary. When it reports that a line does not use the glossary translation of a
term in its source, fix that too - unless the term is not really part of that line's source, or the line
already renders it correctly (for example with a pronoun).
Then write the final English line containing only the accepted changes and glossary fixes.""",

}

# Earlier defaults that a newer prompt replaced. A saved prompt file that is only a copy of one of them counts as
# not edited, so it follows the new default (the double-check of findings became the keep/reject filter).
RETIRED = {
    "verify_findings": """You review findings from an automated quality checker for an English translation of a
{source_language} web novel. The checker works with rules and makes mistakes. For each finding, read its
examples (flagged words are marked «like this») and decide:

- "real": the problem is real in all or most examples.
- "false_positive": not a problem - for example a stutter or a name broken up in speech ("Chang... ge"), a
  different word that only looks similar, a correct proper name, a romanization most English readers already
  know (Qi, Dantian, Dao, Shaolin, Mount Hua, Kung Fu ...), a deliberate stylistic choice, or content that is
  present elsewhere.
- "partly": real in some examples only - list the example numbers that are real.

For romanization findings also give "kind": "name" (a proper name - keep), "accepted" (widely known in English
- keep) or "translate" (should be translated), and for "translate" the English to use in "meaning".""",
}

# Earlier versions of a default that is still in use, as sha256 of the text with its whitespace collapsed: a saved
# prompt file that is only a copy of one of them (exported before the wording grew a paragraph on fantasy terms)
# follows the current default too.
PREVIOUS = {
    "review": {"e2a3c776bc890094353fce5edd8a5a859b838db8a92dfd90b431822a0f8284b2",
               "97f06228cb2719cd8bfa0b10ecea7da00c11d67cbe3e042bbf6444e06da9dadb",
               "1154445f77e67d0666b72f14c7524fee93b370c710788406e19667bc2caee8b9",
               "b166090a415453e12852a07158d52ca7bcb59c3b9dd24e16b6b63c510cb0d508"},
    "second_check": {"bf325d5fdc38acf5a9a48fc1670c0d6ce370899b840151fefbfb787a480edf87"},
    "verify_findings": {"fe367977db4692ee75a071c891ca4ea1d7a9226424f88cc0e774208d7e43f9ad",
                        "4470fd8a10dcc629bb7c46cbe682aea8116624d652b2292a25db8b912799d0cf"},
}

TITLES = {
    "review": "AI review of the translation",
    "second_check": "Second check of possible errors",
    "recheck": "Think again before applying fixes",
    "score": "Translation quality score",
    "glossary_fix": "Glossary romanization fix",
    "glossary_translate": "Glossary: translate romanized entries (before translating)",
    "glossary_detect": "Glossary: detect romanizations only (no fixes)",
    "glossary_detect_full": "Glossary: detect romanizations and meaning problems (no fixes; needs Hanja)",
    "verify_findings": "Keep/reject filter of uncertain findings",
    "humanize": "Humanizer (less stiff, less machine-like English)",
}
LANG_NAMES = {"ko": "Korean", "zh": "Chinese", "ja": "Japanese"}


def prompts_dir(directory: Path | str | None = None) -> Path:
    if directory:
        return Path(directory)
    from .paths import data_dir
    return data_dir() / "prompts"


def _same(a: str, b: str) -> bool:
    return " ".join(a.split()) == " ".join(b.split())


def _previous(name: str, text: str) -> bool:
    """True when text is a copy of an earlier default of this prompt (see PREVIOUS)."""
    digest = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
    return digest in PREVIOUS.get(name, ())


def load(name: str, directory: Path | str | None = None, legacy: bool = False) -> str:
    """The prompt text as saved by the user, or the default. legacy: the defaults before 1.1 (--ai-answers
    compact / full). A saved file that is only a copy of an old default counts as not edited, so it follows the
    current default instead of freezing the old one."""
    default = LEGACY[name] if legacy and name in LEGACY else DEFAULTS[name]
    try:
        text = (prompts_dir(directory) / f"{name}.txt").read_text(encoding="utf-8").strip()
        if text and not _previous(name, text) and \
                not any(_same(text, old) for old in (DEFAULTS.get(name, ""), LEGACY.get(name, ""),
                                                     RETIRED.get(name, ""))):
            return text
    except OSError:
        pass
    return default


def render(name: str, lang: str, style: str = "", directory: Path | str | None = None, legacy: bool = False) -> str:
    """Prompt with {source_language} filled in and the house style appended."""
    text = load(name, directory, legacy).replace("{source_language}", LANG_NAMES.get(lang, "source-language"))
    if style.strip():
        text += "\n\nHouse style from the translator (follow it):\n" + style.strip()
    return text


def save(name: str, text: str, directory: Path | str | None = None) -> Path:
    p = prompts_dir(directory) / f"{name}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.strip() + "\n", encoding="utf-8")
    return p


def reset(name: str, directory: Path | str | None = None) -> None:
    try:
        (prompts_dir(directory) / f"{name}.txt").unlink()
    except OSError:
        pass


def export_defaults(directory: Path | str | None = None) -> list[Path]:
    """Write the default prompts as files (existing files are left alone) so they can be edited."""
    out = []
    for name, text in DEFAULTS.items():
        p = prompts_dir(directory) / f"{name}.txt"
        if not p.exists():
            out.append(save(name, text, directory))
    return out
