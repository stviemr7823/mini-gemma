# MG04 — Measure before modifying the engine

MG04 adds **only evaluation files**; `mini_gemma.py` and the established
MG01–MG03 tests are unchanged. No LM, external API, or additional package.

## Run

```bash
.venv/bin/python -m unittest -v test_mini_gemma test_mg04_evaluate
.venv/bin/python mg04_evaluate.py
.venv/bin/python mg04_evaluate.py --case violin-drift
.venv/bin/python mg04_evaluate.py --json > mg04-results.json
```

The JSON is an optional saved observation of this run. It contains only
constructed synthetic cases, not real conversation data.

## What the scores mean

Each of the 17 synthetic cases starts with an independent, disposable SQLite
memory and explicitly labeled *required source records* and *known
irrelevant source records*. The same case is evaluated with 0, 1, and 2
association hops. Each query returns at most eight candidates. Session
adjacency is enabled only in the two examples intended to test it.

- **Evidence coverage** = required records retrieved / required records
  labeled. This is not an assessment of answer correctness.
- **Known distractors** counts only explicitly labeled extraneous records.
  The score is not precision, since other retrieved records are unjudged.
- **Empty cases** check whether the engine correctly returns no evidence.
- **Observed timestamps** are fixed in the fixtures for reproducibility;
  `valid_on` is a separate event-date field.

The cases were **not sampled from ED600** and do not establish retrieval
quality on real user conversations. They merely expose known failure classes
such as topic drift, temporal boundaries, partial comprehensive recall,
corrections, and missing synonym or pronoun bridges.

## Suggested next step

Preserve MG04 as a fixed baseline. Then construct a separate held-out set of
real evaluation questions, with audited evidence labels, before changing
retrieval defaults or adding any new mechanism.
