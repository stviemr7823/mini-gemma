"""MG04 synthetic retrieval probes; grades evidence discovery, not answers.

Usage: python mg04_evaluate.py [--case NAME] [--json]
No external dependencies or calls. The memory engine is unchanged.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json

from mini_gemma import MiniGemma


@dataclass(frozen=True)
class Fact:
    key: str
    text: str
    session: str
    valid_on: str | None = None
    supersedes: str | None = None


@dataclass(frozen=True)
class Case:
    name: str
    category: str
    facts: tuple[Fact, ...]
    question: str
    required: tuple[str, ...] = ()
    distractors: tuple[str, ...] = ()
    on_date: str | None = None
    hints: tuple[str, ...] = ()
    neighbors: bool = False
    limit: int = 8
    expect_empty: bool = False
    note: str = ""


def f(key, text, session, valid_on=None, supersedes=None):
    return Fact(key, text, session, valid_on, supersedes)


CASES = (
    Case("session-meal", "context", (
        f("place", "Thanksgiving happened at Matt's house in Saint Michael.", "feast"),
        f("food", "We ate turkey, stuffing, and potatoes.", "feast")),
        "What did we eat at Thanksgiving?", required=("food",), neighbors=True,
        note="An adjacent record supplies the meal."),
    Case("session-topic-drift", "noise", (
        f("place", "Thanksgiving was at Matt's house.", "day"),
        f("bicycle", "I replaced a bicycle tire.", "day")),
        "Where was Thanksgiving?", required=("place",),
        distractors=("bicycle",), neighbors=True,
        note="Same-session adjacency can include unrelated material."),
    Case("cross-session-family", "association", (
        f("home", "Matt lives in Saint Michael.", "s1"),
        f("event", "We had Thanksgiving at my brother's house.", "s2"),
        f("relation", "Matt is my brother.", "s3")),
        "Where did we have Thanksgiving?", required=("event", "relation", "home"),
        note="A two-hop evidence chain is not a proof of event location."),
    Case("violin-drift", "noise", (
        f("event", "We held Thanksgiving at my brother's house.", "s1"),
        f("violin", "My brother owns a violin.", "s2"),
        f("repair", "The violin was repaired in Duluth.", "s3")),
        "Where was Thanksgiving?", required=("event",),
        distractors=("violin", "repair"),
        note="Valid lexical edges can lead to irrelevant conclusions."),
    Case("lecture-occupation", "association", (
        f("lecture", "I met Lila at the lecture.", "s1"),
        f("job", "Lila works as an architect.", "s2")),
        "What does the person from my lecture do?", required=("lecture", "job"),
        note="One-hop link through a shared name."),
    Case("recital-rename", "missing-link", (
        f("original", "My recital is scheduled for Friday.", "s1"),
        f("update", "The performance was rescheduled for Saturday.", "s2")),
        "When is my recital?", required=("original", "update"),
        note="No shared cue connects recital and performance."),
    Case("dinner-strict-date", "temporal", (
        f("old", "Dinner will be pizza.", "s1", "2026-12-06"),
        f("today", "Dinner will be pasta.", "s2", "2026-12-07")),
        "What is dinner?", required=("today",), distractors=("old",),
        on_date="2026-12-07", note="Strict event date supplied by caller."),
    Case("dinner-without-date", "temporal", (
        f("old", "Dinner will be pizza.", "s1", "2026-12-06"),
        f("today", "Dinner will be pasta.", "s2", "2026-12-07")),
        "What is dinner?", required=("today",), distractors=("old",),
        note="Without a date both event dates are eligible."),
    Case("dinner-absent-date", "abstention", (
        f("old", "Dinner will be pizza.", "s1", "2026-12-06"),
        f("today", "Dinner will be pasta.", "s2", "2026-12-07")),
        "What is dinner?", on_date="2026-12-08", expect_empty=True,
        note="An unmatched strict date returns no evidence."),
    Case("corrected-meeting", "correction", (
        f("old", "The meeting is on Monday.", "s1"),
        f("new", "The meeting is on Tuesday.", "s2", supersedes="old")),
        "When is the meeting?", required=("new",), distractors=("old",),
        note="Superseded records stay in storage, not active recall."),
    Case("pronoun-with-hint", "references", (
        f("john", "John is learning piano.", "s1"),),
        "What is he doing?", hints=("John",), required=("john",),
        note="Caller provides a referent."),
    Case("pronoun-without-hint", "missing-link", (
        f("john", "John is learning piano.", "s1"),),
        "What is he doing?", required=("john",),
        note="Ungrounded pronoun is not resolved."),
    Case("unknown-question", "abstention", (
        f("garden", "The gardener planted yellow roses.", "s1"),),
        "Which comet did I photograph?", expect_empty=True,
        note="No source evidence matches."),
    Case("long-inventory", "comprehensive",
        tuple(f(f"item{i:02d}", f"Fieldnotes entry {i:02d} records observation {i:02d}.",
                f"s{i:02d}") for i in range(1, 12)),
        "Summarize every Fieldnotes entry.",
        required=tuple(f"item{i:02d}" for i in range(1, 12)),
        note="An eight-record return cannot cover eleven required sources."),
    Case("same-name-distractor", "noise", (
        f("buy", "Alex bought a red bicycle.", "s1"),
        f("repair", "Alex repaired a bicycle yesterday.", "s2")),
        "What did Alex buy?", required=("buy",), distractors=("repair",),
        note="Matching an entity is not sufficient to answer a question."),
    Case("date-blocks-association", "temporal", (
        f("event", "Thanksgiving was at my brother's house.", "s1", "2026-11-26"),
        f("relation", "Matt is my brother.", "s2", "2026-12-07")),
        "Where was Thanksgiving?", required=("event",), distractors=("relation",),
        note="Explicitly incompatible dates block bridges."),
    Case("superseded-association", "correction", (
        f("event", "Thanksgiving was at my brother's house.", "s1"),
        f("old", "Matt is my brother.", "s2"),
        f("new", "David is my brother.", "s3", supersedes="old"),
        f("home", "Matt lives in Saint Michael.", "s4")),
        "Where was Thanksgiving?", required=("event", "new"),
        distractors=("old", "home"),
        note="Corrected associations must not resurface old facts."),
)


def evaluate(case: Case, hops: int) -> dict:
    """Score retrieved source labels; never grade hypothetical LM answers."""
    with MiniGemma(":memory:") as memory:
        ids = {}
        for fact in case.facts:
            ids[fact.key] = memory.remember(
                fact.text, session=fact.session, valid_on=fact.valid_on,
                supersedes=ids[fact.supersedes] if fact.supersedes else None,
                observed_at="2026-12-07T00:00:00+00:00")
        hits = memory.recall(
            case.question, limit=case.limit, on_date=case.on_date,
            hints=case.hints, include_neighbors=case.neighbors,
            association_hops=hops)
        id_set = {m.id for m in hits}
        reverse = {v: k for k, v in ids.items()}
        found = tuple(k for k in case.required if ids[k] in id_set)
        noise = tuple(k for k in case.distractors if ids[k] in id_set)
        return {
            "case": case.name, "category": case.category, "hops": hops,
            "required_found": len(found), "required_total": len(case.required),
            "missing_labels": tuple(k for k in case.required if k not in found),
            "known_noise": len(noise), "known_noise_labels": noise,
            "selected": tuple(reverse[m.id] for m in hits),
            "candidate_count": len(hits),
            "expect_empty": case.expect_empty,
            "abstention_ok": (len(hits) == 0) if case.expect_empty else None,
        }


def summarize(results) -> dict:
    return {
        "cases": len(results),
        "required_found": sum(r["required_found"] for r in results),
        "required_total": sum(r["required_total"] for r in results),
        "known_noise": sum(r["known_noise"] for r in results),
        "candidate_count": sum(r["candidate_count"] for r in results),
        "empty_correct": sum(r["abstention_ok"] is True for r in results),
        "empty_total": sum(r["expect_empty"] for r in results),
    }


def run(cases=CASES) -> dict:
    return {
        "title": "MG04 synthetic evidence-availability probes",
        "limitations": "Handcrafted fixtures; not held-out or answer-quality evaluation",
        "cases": [asdict(c) for c in cases],
        "runs": {
            str(h): [evaluate(c, h) for c in cases] for h in (0, 1, 2)
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", help="Show a single fixture and its selected labels")
    p.add_argument("--json", action="store_true", help="Machine-readable output")
    args = p.parse_args()
    cases = [c for c in CASES if args.case is None or c.name == args.case]
    if not cases:
        p.error(f"Unknown fixture: {args.case!r}")
    report = run(cases)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print("MG04 — synthetic retrieval probes (engine unchanged)")
    print("Coverage = found / required; n = explicitly labeled distractors")
    print(f'\n{"Case":27} {"0 hops":15} {"1 hop":15} {"2 hops":15}')
    print("-" * 76)
    for c in cases:
        cells = []
        for h in (0, 1, 2):
            r = next(x for x in report["runs"][str(h)] if x["case"] == c.name)
            coverage = ("empty OK" if r["abstention_ok"] else "empty FAIL") \
                       if c.expect_empty else f'{r["required_found"]}/{r["required_total"]}'
            cells.append(f'{coverage}, n{r["known_noise"]}')
        print(f'{c.name:27} {cells[0]:15} {cells[1]:15} {cells[2]:15}')
    print("-" * 76)
    for h in (0, 1, 2):
        s = summarize(report["runs"][str(h)])
        print(f'{h} hops: required {s["required_found"]}/{s["required_total"]}; '
              f'known noise {s["known_noise"]}; '
              f'empty {s["empty_correct"]}/{s["empty_total"]}; '
              f'candidates {s["candidate_count"]}')
    if args.case:
        print("\nNOTE:", cases[0].note)
        for h in (0, 1, 2):
            r = report["runs"][str(h)][0]
            print(f'{h} hops: {list(r["selected"])}; '
                  f'missing={list(r["missing_labels"])}; '
                  f'known noise={list(r["known_noise_labels"])}')
    print("\nNot an accuracy estimate: retrieved evidence is not a verified answer.")


if __name__ == "__main__":
    main()
