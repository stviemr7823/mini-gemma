"""MG08: deterministic extended-conversation evidence evaluation.

Creates a disposable synthetic world; never reads your actual conversation DB,
contacts a language model, or changes mini_gemma.py.

Usage: python mg08_evaluate.py [--scale 1|2|4] [--case NAME] [--json]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile
from time import perf_counter

from mg05_chat import Continuity, likely_observation

# Stable, deliberately varied background observations. They are invented test
# material, not an export of Gemma's private ED600 conversation corpus.
OBJECTS = (
    "blue notebook", "walnut desk", "kitchen radio", "linen tote",
    "green teapot", "wooden ruler", "yellow scarf", "paper calendar",
    "ceramic bowl", "old fountain pen", "wool blanket", "small bookcase",
)
PLACES = ("hallway", "garden", "library", "market", "studio", "porch")
ACTIVITIES = ("reading", "walking", "drawing", "cooking", "gardening", "writing")

# (session number, user turn number): (label, user text).
# These are fixed islands in 600 otherwise mundane user turns (60 x 10).
ANCHORS = {
    (3, 3): ("thanksgiving", "We held Thanksgiving at my brother's house."),
    (10, 1): ("violin", "My brother owns a violin."),
    (16, 5): ("repair", "The violin was repaired in Duluth."),
    (23, 2): ("relation", "Matt is my brother."),
    (44, 7): ("residence", "Matt lives in Saint Michael."),
    (6, 4): ("picnic", "The autumn picnic was beside the duck pond."),
    (6, 5): ("picnic_food", "We brought pear cake and oat bread."),
    (28, 6): ("oslo_question", "Did I ever say I might move to Oslo?"),
    (41, 6): ("nora", "Nora studies architecture in Madison."),
    (5, 8): ("heron", "At dawn I watched a heron by the river."),
    (52, 9): ("lantern", "The lantern uses a copper hinge."),
    (54, 4): ("copper", "The copper kettle is on the kitchen shelf."),
    (47, 3): ("recital", "My recital is on Wednesday."),
    (48, 3): ("mixed_schedule", "I work Tuesday through Thursday; can you remind me?"),
    (48, 4): ("workplace", "My workplace is the library."),
    (49, 3): ("schedule_question", "Do I work Tuesday or Friday?"),
}


@dataclass(frozen=True)
class Probe:
    name: str
    question: str
    required: tuple[str, ...] = ()
    known_distractors: tuple[str, ...] = ()
    on_date: str | None = None
    expect_empty: bool = False
    note: str = ""


PROBES = (
    Probe("family-location", "Where does my brother live?",
          ("relation", "residence"), ("violin",)),
    Probe("thanksgiving-chain", "Where was Thanksgiving held?",
          ("thanksgiving", "relation", "residence"), ("violin", "repair"),
          note="Association chains provide candidates, not proof of event location."),
    Probe("picnic-meal", "What did we eat at the autumn picnic?",
          ("picnic", "picnic_food"),
          note="Tests weak same-session neighbor recovery."),
    Probe("oslo-question", "What did I say about Oslo?", ("oslo_question",),
          note="Only the unqualified transcript preserves this question."),
    Probe("nora-study", "What does Nora study?", ("nora",)),
    Probe("heron-sighting", "What bird did I watch at dawn?", ("heron",)),
    Probe("lantern-hinge", "What material is the lantern hinge?",
          ("lantern",), ("copper",)),
    Probe("workshop-correction", "When is the workshop?", ("workshop_new",),
          ("workshop_old",)),
    Probe("strict-dinner", "What is dinner?", ("dinner_new",),
          ("dinner_old",), on_date="2026-12-07"),
    Probe("undated-dinner", "What is dinner?", ("dinner_new",),
          ("dinner_old",), note="No date constraint; older plan may appear."),
    Probe("future-dinner", "What is dinner?", on_date="2026-12-09",
          expect_empty=True),
    Probe("assistant-only", "What did I say about the violet narwhal?",
          expect_empty=True, note="Assistant content must not count as a user fact."),
    Probe("unknown-topic", "Where is the ultraviolet aardvark?",
          expect_empty=True),
    Probe("recital-alias", "When is my performance?", ("recital",),
          note="Expected lexical paraphrase miss: recital != performance."),
    Probe("mixed-schedule", "What is my work schedule at the library?",
          ("workplace", "mixed_schedule"),
          ("schedule_question",),
          note="Mixed statement stays unqualified; plain inquiry is not evidence."),
)

# A label refers either to a memory row or to a transcript row, not to an
# inferred assertion. Different tables can both contain ID 1.
Source = tuple[str, int]
_MEMORY = re.compile(r"\[memory (\d+);", flags=re.I)
_TRANSCRIPT = re.compile(r"\[transcript turn (\d+);", flags=re.I)


def filler(session: int, turn: int) -> str:
    """Deterministic ordinary talk with a few non-admitted remarks/questions."""
    if turn == 0:
        return "Hello, mini-gemma."
    obj = OBJECTS[(session * 7 + turn * 3) % len(OBJECTS)]
    place = PLACES[(session + turn) % len(PLACES)]
    activity = ACTIVITIES[(session * 5 + turn) % len(ACTIVITIES)]
    if turn == 4 and session % 3 == 1:
        return f"Did I mention the {obj} near the {place}?"
    choices = (
        f"I put the {obj} near the {place}.",
        f"I spent an hour {activity} this afternoon.",
        f"The {obj} needs cleaning this weekend.",
        f"I found my {obj} in the {place}.",
        f"I am enjoying {activity} in the evenings.",
    )
    return choices[(session + 2 * turn) % len(choices)]


def seed_world(chat: Continuity, *, scale: int = 1) -> dict[str, Source]:
    """Populate exactly scale * 600 user + 600 assistant transcript turns.

    Only the initial 60 sessions contain the fixed labeled probes. Additional
    sessions exercise retrieval stability under increasing background volume.
    """
    if scale not in (1, 2, 4):
        raise ValueError("scale must be 1, 2, or 4")
    sources: dict[str, Source] = {}
    for session in range(60 * scale):
        sid = f"mg08-session-{session:03d}"
        for turn in range(10):
            special = ANCHORS.get((session, turn))
            text = special[1] if special else filler(session, turn)
            before = chat.db.execute("SELECT coalesce(max(id), 0) FROM memories").fetchone()[0]
            chat.record_turn(sid, "user", text)
            transcript_id = chat.db.execute(
                "SELECT max(id) FROM conversation_turns").fetchone()[0]
            after = chat.db.execute("SELECT coalesce(max(id), 0) FROM memories").fetchone()[0]
            if special:
                key = special[0]
                admitted = likely_observation(text)
                if admitted != (after > before):
                    raise AssertionError(f"Admission inconsistency for {key}")
                sources[key] = ("memory", after) if admitted else ("transcript", transcript_id)
            # A model reply is in the transcript but never indexed as a user fact.
            reply = ("The violet narwhal lives on Mars." if session == 55 and turn == 8
                     else "Understood.")
            chat.record_turn(sid, "assistant", reply)

    # Manually dated and corrected notes deliberately coexist with transcript
    # history. These are not generated from unqualified model responses.
    old = chat.note("mg08-dates-old", "Dinner is pizza.", valid_on="2026-12-06")
    new = chat.note("mg08-dates-new", "Dinner is pasta.", valid_on="2026-12-07")
    workshop_old = chat.note("mg08-workshop-old", "The workshop is on Monday.")
    workshop_new = chat.note("mg08-workshop-new", "The workshop is on Tuesday.",
                             supersedes=workshop_old)
    sources.update(dinner_old=("memory", old), dinner_new=("memory", new),
                   workshop_old=("memory", workshop_old),
                   workshop_new=("memory", workshop_new))
    return sources


def selected_sources(evidence: str) -> set[Source]:
    return ({("memory", int(x)) for x in _MEMORY.findall(evidence)} |
            {("transcript", int(x)) for x in _TRANSCRIPT.findall(evidence)})


def assess(chat: Continuity, source_ids: dict[str, Source],
           probe: Probe, *, hops: int) -> dict:
    messages, packet = chat.prompt(probe.question, session="mg08-new-session",
                                   on_date=probe.on_date,
                                   association_hops=hops)
    selected = selected_sources(packet)
    found = tuple(k for k in probe.required if source_ids[k] in selected)
    noise = tuple(k for k in probe.known_distractors if source_ids[k] in selected)
    return {
        "case": probe.name, "hops": hops,
        "required_found": len(found), "required_total": len(probe.required),
        "missing": tuple(k for k in probe.required if k not in found),
        "known_noise": len(noise), "noise_labels": noise,
        "candidates": len(selected),
        "unlabelled_candidates": len(selected - {source_ids[k] for k in
            (*probe.required, *probe.known_distractors)}),
        "evidence_chars": len(packet),
        "prompt_chars": sum(len(m["content"]) for m in messages),
        "empty_ok": (not packet) if probe.expect_empty else None,
    }


def summary(results: list[dict]) -> dict:
    return {
        "required_found": sum(r["required_found"] for r in results),
        "required_total": sum(r["required_total"] for r in results),
        "known_noise": sum(r["known_noise"] for r in results),
        "unlabelled_candidates": sum(r["unlabelled_candidates"] for r in results),
        "candidates": sum(r["candidates"] for r in results),
        "empty_ok": sum(r["empty_ok"] is True for r in results),
        "empty_total": sum(r["empty_ok"] is not None for r in results),
        "max_evidence_chars": max(r["evidence_chars"] for r in results),
        "max_prompt_chars": max(r["prompt_chars"] for r in results),
    }


def run(*, scale: int = 1, cases: tuple[Probe, ...] = PROBES) -> dict:
    with tempfile.TemporaryDirectory(prefix="mg08-") as root:
        path = Path(root) / "world.sqlite3"
        started = perf_counter()
        with Continuity(path) as chat:
            sources = seed_world(chat, scale=scale)
            count_user = chat.db.execute(
                "SELECT count(*) FROM conversation_turns WHERE role='user'").fetchone()[0]
            count_assistant = chat.db.execute(
                "SELECT count(*) FROM conversation_turns WHERE role='assistant'").fetchone()[0]
            count_memories = chat.db.execute("SELECT count(*) FROM memories").fetchone()[0]
        seed_seconds = round(perf_counter() - started, 3)
        # Reopen: this verifies the on-disk world rather than an in-memory cache.
        started = perf_counter()
        with Continuity(path) as chat:
            results = {str(h): [assess(chat, sources, p, hops=h) for p in cases]
                       for h in (0, 1, 2)}
        retrieval_seconds = round(perf_counter() - started, 3)
        db_bytes = path.stat().st_size
    return {
        "title": "MG08 synthetic extended-conversation evidence evaluation",
        "limitations": "Invented reproducible chatter; graded evidence discovery only. "
                       "Known distractors are not an exhaustive relevance judgment; "
                       "no LM answers or independent ED600 labels were used.",
        "scale": scale,
        "sessions": 60 * scale,
        "user_turns": count_user,
        "assistant_turns": count_assistant,
        "memory_records": count_memories,
        "sqlite_bytes": db_bytes,
        "seed_seconds": seed_seconds,
        "retrieval_seconds": retrieval_seconds,
        "cases": [p.name for p in cases],
        "runs": results,
        "summaries": {str(h): summary(results[str(h)]) for h in (0, 1, 2)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), default=1,
                        help="600, 1200 or 2400 user turns (and equal assistant turns)")
    parser.add_argument("--case", choices=[p.name for p in PROBES],
                        help="Evaluate one labeled question within the full corpus")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    cases = tuple(p for p in PROBES if args.case in (None, p.name))
    report = run(scale=args.scale, cases=cases)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    print(f"MG08 | {report['sessions']} sessions, "
          f"{report['user_turns']} user turns + {report['assistant_turns']} assistant turns")
    print(f"Records: {report['memory_records']}; DB: {report['sqlite_bytes']} bytes; "
          f"seed: {report['seed_seconds']}s; retrieval: {report['retrieval_seconds']}s")
    print("Synthetic fixtures. Coverage is required evidence found, NOT answer quality.")
    print(f"\n{'Case':25} {'0 hops':18} {'1 hop':18} {'2 hops':18}")
    print("-" * 82)
    for p in cases:
        cells = []
        for h in (0, 1, 2):
            r = next(x for x in report['runs'][str(h)] if x['case'] == p.name)
            verdict = ("empty OK" if r['empty_ok'] else "empty FAIL") if p.expect_empty \
                      else f"{r['required_found']}/{r['required_total']}"
            cells.append(f"{verdict}, n{r['known_noise']}")
        print(f"{p.name:25} {cells[0]:18} {cells[1]:18} {cells[2]:18}")
    print("-" * 82)
    for h in (0, 1, 2):
        r = report['summaries'][str(h)]
        print(f"{h} hops: {r['required_found']}/{r['required_total']} required, "
              f"known noise {r['known_noise']}, "
              f"empty {r['empty_ok']}/{r['empty_total']}, "
              f"max evidence {r['max_evidence_chars']} chars, "
              f"extra unlabelled candidates {r['unlabelled_candidates']}")
    print("NOTE: Repeated test cases share labels; totals are per-case evidence links.")


if __name__ == '__main__':
    main()

