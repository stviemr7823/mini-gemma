# MG08 — Extended conversational evidence trial

**Goal:** Measure Mini Gemma's continuity behavior on repeatable conversations.
The mixed-turn extension changes evidence selection in `mg05_chat.py`; it leaves
`mini_gemma.py` and existing source records intact.

This is an **offline, reproducible synthetic stress fixture**, not an import of
Big Gemma's ED600 data. It creates 60 sessions containing 600 invented user turns
and 600 assistant turns, plus four manually dated/corrected test memories.
Sixteen deliberately planted conversational turns are distributed across
sessions; the rest is mundane background chatter and questions. Larger `--scale`
values add only background sessions (not more gold observations).

The small mixed-turn extension adds a work schedule stated before a question,
an admitted workplace observation, and a conflicting plain inquiry. It checks
that the full mixed turn is quoted as unqualified transcript evidence alongside
the workplace record, while the plain inquiry stays out of an ordinary schedule
packet. Explicit questions about what the user previously said may still search
ordinary questions in the preserved transcript.

The evaluator closes and reopens a disposable SQLite database, then prepares
exactly the evidence that the existing `Continuity.prompt()` would send to the
LM at 0, 1, and 2 association hops. **No LM is called**, no credentials are
needed, and your real `~/.local/share/mini-gemma/world.sqlite3` is never opened.
All database files are created under a temporary directory and removed at the end.

## Run

```bash
.venv/bin/python -m unittest -v test_mini_gemma test_mg04_evaluate \
    test_mg05_chat test_mg06_prompt test_mg07_retention test_mg08_evaluate

.venv/bin/python mg08_evaluate.py
.venv/bin/python mg08_evaluate.py --case thanksgiving-chain
.venv/bin/python mg08_evaluate.py --scale 4
.venv/bin/python mg08_evaluate.py --json > ~/Downloads/mg08-results.json
```

`--scale 1` = 600 user turns plus 600 assistant turns (60 sessions).
`--scale 2` = 1,200 + 1,200 (120 sessions).
`--scale 4` = 2,400 + 2,400 (240 sessions).

The JSON report records evidence coverage and known distractors **per question**,
plus admitted memory count, SQLite database bytes, candidate counts, maximum
prompt/evidence characters, and approximate local run times.

## How to interpret the results

- `required_found / required_total`: whether specifically labeled source
  observations appear in the LM evidence packet, **not** whether the LM would
  answer correctly.
- `known_noise`: labeled distractors present in the packet. This is a **lower
  bound** on irrelevant content. `unlabelled_candidates` are reported separately;
  they have not been independently graded.
- `empty_ok`: deliberately unanswerable cases for which no evidence was supplied.
- `recital-alias` intentionally tests a missing lexical synonym, not a bug in
  file storage. A 0/1 result is informative, not a successful recall.
- Associations such as *brother → Matt → residence* offer potentially relevant
  evidence. They do not logically establish the location of Thanksgiving.
- Test results are **not** a held-out accuracy estimate. The fixture generator
  and scoring labels are both authored for this trial. More varied and
  independently labeled conversations are needed before changing policy.
- Timings are local measurements, not guarantees or benchmarks across machines.

The intended decision at this checkpoint is whether an everyday conversation
can work with the current small engine. Avoid introducing new retrieval machinery
solely to improve scores on these authored examples.

**Privacy:** The repository is public. Never commit a real world database, raw
conversation history, private ED600 material, credentials, or unsanitized reports.

