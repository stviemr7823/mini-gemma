# MG05 — Conversational continuity pilot

**Scope:** Keep everyday conversation going across restarts. This is not a reasoning engine.

The `mg05_chat.py` adapter adds a transcript alongside the existing indexed
memories. Recent turns from the same session are included in a small prompt
window. Historical user observations are retrieved through Mini Gemma; the
original source is preserved. Assistant replies and user questions stay in the
transcript but are **not** indexed as user facts. The automatic observation
filter is simple syntax-based triage, not semantic understanding.

## Start in preview mode (no network)

```sh
.venv/bin/python mg05_chat.py
```

Try:

```
you> Matt is my brother.
you> Matt lives in Saint Michael.
you> /new
you> Where does my brother live?
```

Preview displays retrieved evidence rather than an LM answer. Copy the printed
session ID to reopen it with `--session ID`. The default SQLite database is
`~/.local/share/mini-gemma/world.sqlite3`, outside the public Git repository.

`/remember TEXT` explicitly indexes an undated observation. `/note YYYY-MM-DD
TEXT` indexes a date-specific observation. `/evidence QUERY` shows raw memory
matches. `/new` starts another session in the same world; `/quit` exits.

## Optional live LM

The endpoint must implement the OpenAI-compatible nonstreaming chat-completions
request and response format. No provider SDK is installed.

```sh
export MINI_GEMMA_API_URL='http://127.0.0.1:8080/v1/chat/completions'
export MINI_GEMMA_MODEL='local'  # replace with the model ID exposed by your server
.venv/bin/python mg05_chat.py --live
```

For a remote HTTPS provider set `MINI_GEMMA_API_URL`, `MINI_GEMMA_MODEL`, and if
required `MINI_GEMMA_API_KEY`. An explicit `--live` is required for any network
request. Remember: each live call sends retrieved observations and recent turns
to the selected endpoint. Only use a provider whose data policy you accept.
Never commit the database or credentials.

## Limits and design choices

- MG05 changes **no** retrieval algorithms and introduces **no** LM dependence
  into the memory engine.
- Default retrieval is one lexical hop, bounded to six observations and 1800
  evidence characters, plus six recent turns (each limited to 500 characters).
- Associations are candidate evidence, not proved relationships.
- Only user statements passing a simple question/acknowledgment filter enter
  searchable memories; all turns are preserved in the transcript. A false
  declarative claim can still enter memory, and a statement phrased as a
  question may be missed.
- Event-date inference is **not automatic**. Use `/note` for date-bound facts;
  older dated plans may otherwise appear among candidates. The LM is told
  not to treat older plans as current, but that is not a deterministic guarantee.
- `prompt(..., on_date=...)` exposes the existing strict-date filter to callers.
- This is a pilot, not a production privacy or prompt-injection defense.

Run tests:

```sh
.venv/bin/python -m unittest -v test_mini_gemma test_mg04_evaluate test_mg05_chat
```

## MG05.1 — Greeting admission correction

A demonstration revealed that `Hello, mini-gemma` passed the initial syntax
filter and became a durable memory. MG05.1 excludes common standalone
salutations (including that phrasing) from automatic admission while retaining
all conversation turns in the transcript. Previously stored salutations are
omitted from the adapter's LM/preview evidence, without deleting source data.
Direct calls to `MiniGemma.recall()` still expose those original records.
The exclusion is deliberately narrow and does not solve general salience.
