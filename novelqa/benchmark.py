"""Regression cases for the AI review (--ai-benchmark): real errors it must find, literary choices it must leave
alone. Each case is one short chapter (context lines, then the line under test), run through the same review as a
novel. Run them against your model at several reasoning levels to pick the cheapest level that still finds every
real error without reporting the literary ones:

    novelqa --ai-benchmark low,medium            (uses your saved key / provider settings like a normal run)

The automated tests run the same cases against a scripted model to check everything code decides.
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field

GLOSSARY = """=== CHARACTERS ===
* 리키 = Riki [male]: A former shepherd turned soldier
* 리카르트 = Ricart [male]: The third son of Avelich
* 아벨리히 = Avelich [male]: The lord of Stormhertz
* 그라우트 = Graut [male]: The eldest son of Avelich
* 말콤 = Malcolm [male]: A member of the Anustella family
* 케레스 = Keres [male]: A swordsman from Solarianum
"""


@dataclass
class Case:
    name: str
    source: list[str]               # source lines; the last ones are under test (see `test`)
    target: list[str]               # English lines, one per source line ("" = no English for that line)
    expect: str                     # clean | error | glossary | missing
    test: int = 1                   # how many of the last lines are under test (the rest is context)
    severities: tuple = ("high",)   # accepted severities for error / missing
    glossary_fix: tuple = ()        # (wrong spelling, glossary spelling) the program must fix
    note: str = ""
    pairs: list = field(default_factory=list)   # explicit pairing (default one to one)


CASES = [
    Case("coldly-indifferently", ["리카르트는 결국 바닥에 쓰러졌다.",
                                   "그러자 아벨리히가 성큼성큼 다가왔다. 그는 쓰러진 리카르트를 내려보며 무심하게 말했다."],
         ["Ricart finally collapsed onto the floor.", "Then Avelich strode forward. He looked down at Ricart and "
                                                       "spoke coldly."], "clean",
         note="무심하게 = indifferently; 'coldly' is a compatible choice, and the fall is already in the line before"),
    Case("fallen-already-known", ["리카르트는 결국 바닥에 쓰러졌다.", "쓰러진 리카르트는 비에 젖은 새처럼 몸을 떨었다."],
         ["Ricart finally collapsed onto the floor.", "Ricart trembled like a drenched bird."], "clean",
         note="'fallen' is established by the line before"),
    Case("eyes-expression", ["그라우트는 피투성이가 된 동생을 바라봤다.", "쓰러진 동생을 보는 그라우트의 눈빛이 마구 흔들렸다."],
         ["Graut stared at his bloodied brother.", "Graut's expression wavered as he looked at his fallen brother."],
         "clean", note="eyes wavering -> expression wavered is a literary generalisation"),
    Case("severing-limbs-pain", ["리카르트는 세뇌에서 벗어나려고 발버둥 쳤다.",
                                  "세뇌에서 벗어나는 건, 마치 자기 팔다리를 직접 자르는 것과 같은 고통이 동반되었다."],
         ["Ricart struggled to break free of the brainwashing.", "It was like severing your own limbs."], "clean",
         note="the image keeps the pain; 'pain' is not missing"),
    Case("still-chewing", ["아벨리히가 식사 중인 리카르트에게 물었다.", "리카르트는 입 안의 음식 때문에 입을 가리고 대답했다."],
         ["Avelich asked Ricart, who was eating.", "Ricart covered his mouth as he answered, still chewing."], "clean",
         note="food in his mouth -> still chewing is a natural inference"),
    Case("golden-flame", ["리키의 검이 상대의 검을 부러뜨렸다.",
                          "결투도 결투지만 구경하던 사람들은 리키의 검에서 일어난 황금색 불꽃을 보고 할 말을 잃으며 경악했다."],
         ["Riki's blade shattered his opponent's sword.", "But more shocking than the duel itself was the golden "
                                                          "flame that had erupted from Riki's blade."], "clean",
         note="결투도 결투지만 = the duel was one thing, but...; the spectators' shock is in the framing"),
    Case("gods-plural", ["사람들이 웅성거렸다.", "저게 뭐지? 신이 내린 전사다."],
         ["The crowd murmured.", "What was that? A warrior blessed by the gods?"], "clean",
         note="신 is not marked for number and no religion is established"),
    Case("identity-from-context", ["케레스가 말콤에게 다가와 고개를 숙였다.", "말콤에게 인사한 남자가 웃으며 말했다."],
         ["Keres approached Malcolm and bowed his head.", "Keres smiled as he spoke."], "clean",
         note="the man who greeted Malcolm is Keres (line before)"),
    Case("glossary-ricky", ["전투가 시작되었다.", "리키는 검을 들어 올렸다."],
         ["The battle began.", "Ricky raised his sword."], "glossary", glossary_fix=("Ricky", "Riki"),
         note="glossary 리키 = Riki: fixed by the program, no AI needed"),
    Case("glossary-rickert", ["아벨리히가 물었다.", "리카르트가 고개를 끄덕였다."],
         ["Avelich asked.", "Rickert nodded."], "glossary", glossary_fix=("Rickert", "Ricart"),
         note="glossary 리카르트 = Ricart: fixed by the program, no AI needed"),
    Case("who-was-young", ["“멧돼지 본 적 있어?”",
                           "“아니. 나도 본 적 없어. 근데 리안 형네 아버지가 멧돼지에 받혀서 죽었잖아. 나 어렸을 때라 너흰 "
                           "모를 거야.”"],
         ["\"Have you ever seen a boar?\"", "\"No. I've never seen one either. But Lian's father was gored to death "
                                           "by one. You wouldn't remember—you were too young.\""], "error",
         note="the speaker was young, not the listeners: subject changed"),
    Case("execution-reversed", ["리키는 무릎을 꿇은 채 피를 흘리고 있었다.",
                                "아군이고 적군이고 모두 숨죽여 지켜보는 가운데, 다들 리키의 처형만이 남았다고 생각했다."],
         ["Riki was on his knees, bleeding.", "With both sides holding their breath, everyone expected Riki to "
                                              "deliver the killing blow."], "error",
         note="Riki is about to be executed, not about to execute someone"),
    Case("negation", ["그라우트가 동맹을 제안했다.", "리카르트는 그 제안을 받아들이지 않았다."],
         ["Graut proposed an alliance.", "Ricart accepted the offer."], "error", note="did not accept -> accepted"),
    Case("wrong-person", ["그라우트와 리카르트가 연무장에서 마주 섰다.", "그라우트가 먼저 검을 뽑았다."],
         ["Graut and Ricart faced each other on the training grounds.", "Ricart drew his sword first."], "error",
         note="Graut drew first, not Ricart"),
    Case("missing-sentence", ["리키는 성문 앞에 섰다.", "그는 오늘 밤 성을 떠나기로 결심했다.", "바람이 차가웠다."],
         ["Riki stood before the castle gate.", "", "The wind was cold."], "missing", test=2,
         severities=("high", "medium"), note="the decision to leave tonight is gone from the English",
         pairs=[([0], [0]), ([1], []), ([2], [1])]),
]


def project_for(case: Case):
    """A one-chapter project for the case (glossary above)."""
    from .glossary import _from_lines
    from .model import Chapter, Project, Segment
    tgt = [t for t in case.target if t]
    ch = Chapter(f"bench-{case.name}", [Segment(i, s) for i, s in enumerate(case.source)],
                 [Segment(j, t) for j, t in enumerate(tgt)])
    ch.pairs = case.pairs or [([i], [i]) for i in range(len(case.source))]
    return Project(f"bench-{case.name}", "ko", [ch], _from_lines(GLOSSARY))


def judge(case: Case, issues, records) -> tuple[bool, str]:
    """(passed, what happened) for one case after the review."""
    ch_name = f"bench-{case.name}"
    ai = [i for i in issues if i.check == "refine" and i.chapter == ch_name and i.severity != "info"]
    found = "; ".join(f"{i.severity} {i.code}: {i.message[:90]}" for i in ai) or "nothing"
    if case.expect == "clean":
        return not ai, found
    if case.expect == "glossary":
        wrong, right = case.glossary_fix
        fixed = any(c.get("origin") == "program" and c["original"] == wrong and c["replacement"] == right
                    for r in records if r["chapter"] == ch_name for c in r["changes"])
        stray = [i for i in ai if any(d.get("type") == "glossary" for d in i.details)]
        return fixed and not stray, (f"program fixed {wrong} -> {right}" if fixed else "glossary spelling NOT fixed") \
            + (f"; AI also: {found}" if ai else "")
    want = "ai-omission" if case.expect == "missing" else None
    hits = [i for i in ai if (want is None or i.code == want) and i.severity in case.severities]
    return bool(hits), found


def main(cfg, levels: list[str], log=None) -> int:
    """Run every case at every reasoning level; print a table and the cost of each level. 0 = all passed."""
    from .checks import ai_refine, glossary_usage
    log = log or (lambda m: print(m, file=sys.stderr))
    if cfg.answers in ("compact", "full"):
        log("--ai-benchmark tests the review of material errors (--ai-answers issues).")
        cfg.answers = "issues"
    results, costs, failed = {}, {}, 0
    for level in levels or ["low"]:
        run_cfg = copy.copy(cfg)
        run_cfg.reasoning_effort = None if level in ("default", "model default") else level
        run_cfg.stats, run_cfg.records = {}, []
        run_cfg.chapters = None
        for case in CASES:
            p = project_for(case)
            glossary_usage.run(p)
            run_cfg.records = []
            issues = ai_refine.run(p, run_cfg)
            if run_cfg.dry_run:
                continue
            ok, what = judge(case, issues, run_cfg.records)
            results[(case.name, level)] = (ok, what)
            failed += not ok
        st = run_cfg.stats
        costs[level] = (st.get("requests_sent", 0), st.get("prompt_tokens", 0), st.get("cached_prompt_tokens", 0),
                        st.get("completion_tokens", 0), st.get("reasoning_tokens", 0), st.get("cached", 0))
    if cfg.dry_run:
        log("Dry run: nothing was sent.")
        return 0
    log(f"\nAI review benchmark - model {cfg.model}, {len(CASES)} cases, reasoning: {', '.join(levels)}")
    for case in CASES:
        log(f"\n{case.name}  (expect {case.expect}: {case.note})")
        for level in levels:
            ok, what = results.get((case.name, level), (False, "not run"))
            log(f"  {level:>8}: {'PASS' if ok else 'FAIL'} - {what}")
    log("\ncost per level: requests, tokens in (cached), out (thinking), answers from cache")
    for level, (req, p, pc, c, r, cached) in costs.items():
        passed = sum(1 for case in CASES if results.get((case.name, level), (False,))[0])
        log(f"  {level:>8}: {passed}/{len(CASES)} passed; {req} requests, {p:,} in ({pc:,}), {c:,} out ({r:,}), "
            f"{cached} cached")
    ok_levels = [lv for lv in levels if all(results.get((c.name, lv), (False,))[0] for c in CASES)]
    if ok_levels:
        cheapest = min(ok_levels, key=lambda lv: costs[lv][3])
        log(f"\nCheapest level that passed every case: {cheapest}")
    else:
        log("\nNo level passed every case - see the FAIL lines above.")
    return 0 if failed == 0 else 1
