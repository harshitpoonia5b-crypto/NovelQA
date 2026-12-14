"""Real English words the frequency list (wordfreq) lacks: armour and weapons, medieval life, vivid verbs.

The scan for unknown words (checks/unknown_words.py) reports every word that is not in the frequency list, and
translations of fantasy novels are full of rare English: surcoat, gambeson, halberds, seethed, sidled. These words
are English for certain, so they are known from the start and the scan's list stays short. Anything else you
meet is one click: the Keep button in the report puts a word on your own list (romanizations.csv, policy skip).
"""
from __future__ import annotations

WORDS = frozenset("""
almoner armful armguards axemen bedpost bedroll belabor belying besmirched blasphemed blatancy bloodcurdling
bowmaster bowstring bumpkins canoodling caroused cauterized cavalrymen cherubic clansman coifs colloquialisms
contorting convulse crossbowmen cuirasses demobilize desiccating destriers dewdrops docility dryads dully duelists
epaulets epigraphy equerry eyeholes falcata felicitations firepit flayings flowerbed foalhood foreleg fratricide
gambeson gaminess gemcutters ghouldom gnashed guzzled halberds handaxe hatless hedonists hotheads hyperventilated
immolated inerasable kinslayer kinslaying laxness loincloths lowborn lumberman lungful margraves midmorning mugwort
nitpicked oarsman oarsmen obsequiously orcish partaken partible philtrum pigpen pinpricks pockmarked pockmarks
polearm potbellied prattled preened preternaturally prickle prickled prickling quizzically rentboy ricasso riffraff
rivulet rivulets saddlebag salivated seethed sheathe sidled skittered skybridge slackened slunk smoldered spectating
subsume surcoat swelter sycophancy systematize tartness teemed thrum thrummed trapezius underfed undulate
unnameable unsheathe uproariously uvula vambraces vassalage wakeful warband warfront wastrel whinny
""".split())


def is_known(word: str) -> bool:
    """A listed word, or its plural (gambesons, bowstrings, destriers)."""
    w = word.lower()
    return w in WORDS or (w.endswith("s") and w[:-1] in WORDS) or (w.endswith("es") and w[:-2] in WORDS)
