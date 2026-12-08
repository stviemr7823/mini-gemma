# MG07 — Transcript retention and conservative historical fallback

Mini Gemma serves everyday conversational continuity. The authoritative archive
of conversation turns stays in `conversation_turns`; automatic memory admission
is deliberately a conservative convenience, not a deletion decision.

## What's new

- A separate `transcript_fts` index searches **user turns**, including questions
  and remarks excluded by `likely_observation`. Assistant turns remain only in
  the durable transcript, not the user-evidence search index.
- This is a **rebuildable search index**: it backfills existing worlds the first
  time MG07 opens them, and `Continuity.rebuild_transcript_index()` recreates it
  from `conversation_turns` without modifying the original conversation.
- Admitted long-term memories retain retrieval priority. Only if they yield no
  evidence is a bounded transcript fallback used (up to three user turns,
  1,800 characters). These excerpts are labeled `unqualified=true`.
- With an explicit `on_date`, **no transcript fallback** is used: transcript
  timestamps refer to speaking time, not event validity.
- `/history QUERY` inspects the preserved user transcript without sending an
  LM request or saving additional material.

## Local test

```bash
.venv/bin/python -m unittest -v test_mini_gemma test_mg04_evaluate \
    test_mg05_chat test_mg06_prompt test_mg07_retention
.venv/bin/python mg05_chat.py
```

Example:

```
you> Did I ever say I might move to Oslo?
you> /new
you> /history Oslo
you> /prompt What did I say about Oslo?
```

The original user question is available as an **unqualified** transcript excerpt,
not as an asserted fact that the user moved or will move to Oslo.

## Boundaries

- Not all archived turns appear automatically: fallback only activates when
  normal memory retrieval returns nothing. `/history` gives a separate view.
- Lexical FTS matching can miss paraphrases; the module does not interpret them.
- The existing `memories` table, including manually saved notes, remains a
  separate long-term index. MG07 does **not** yet rebuild that table from source.
- This is not a transcript security boundary or a production authentication
  mechanism. Quoted text remains untrusted data for the LM.
- Every SQLite write remains local; the `--live` flag is still required to call
  an LM, and live calls transmit selected evidence and recent turns.

Keep the database private and outside the public repository. No new Python
packages, LM calls, or changes to `mini_gemma.py` are required.
