"""Individual checks. Each module exposes run(project) -> list[Issue] (ai_refine takes a config too).

Every finding belongs to a bucket (certain, candidate or diagnostic, see novelqa/buckets.py); the command line
splits them after the rule checks have run.
"""
from . import (artifacts, characters, cjk_target, compression, consistency, facts, glossary_check, glossary_usage,
               lengths, pinyin_terms, refine, romanization, structure, unknown_words)

RULE_CHECKS = {
    "glossary": (glossary_check, glossary_usage, characters),       # characters: gender pronouns, wrong characters
    "romanization": (romanization, pinyin_terms, unknown_words),    # then pinyin phrases, then the scan for unknown words
    "consistency": (consistency,),
    "compression": (compression, lengths, facts),                   # lengths: diagnostics (condensed, merged, ratios)
    "refine": (refine, cjk_target),            # cjk_target: leftover Korean / Chinese characters, by kind
    "artifacts": (artifacts,),
    "structure": (structure,),
}
