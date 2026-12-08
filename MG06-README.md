# MG06 — Controlled LM conversation trial

**Scope:** Test everyday cross-session continuity with a local LM before adding retrieval features. This patch adds only `/prompt QUERY`, a read-only inspection command; it makes **no** API call, creates **no** transcript turn, and records **no** memory. It uses the same prompt builder as normal questions.

## 1. Isolated trial world (preview, no network)

From `~/PycharmProjects/mini-gemma`:

```sh
.venv/bin/python -m unittest -v test_mini_gemma test_mg04_evaluate test_mg05_chat test_mg06_prompt
.venv/bin/python mg05_chat.py --db ~/.local/share/mini-gemma/mg06-trial.sqlite3
```

Enter:

```text
you> Matt is my brother.
you> Matt lives in Saint Michael.
you> /new
you> /prompt Where does my brother live?
```

Inspect the printed JSON. Its system message should contain both original observations (with memory IDs); its final user message should be the question. The `/prompt` command does not save or send the question. Exit with `/quit`.

## 2. Live local LM (opt-in only)

Ensure your llama.cpp server is running. If it listens on port 8080, inspect the models endpoint:

```sh
curl -fsS http://127.0.0.1:8080/v1/models
```

Use the model identifier actually returned by the server if different from `local`:

```sh
export MINI_GEMMA_API_URL='http://127.0.0.1:8080/v1/chat/completions'
export MINI_GEMMA_MODEL='local'
.venv/bin/python mg05_chat.py --live --db ~/.local/share/mini-gemma/mg06-trial.sqlite3
```

Ask `Where does my brother live?`. Evaluate whether the answer uses the retrieved observations without invented detail. Restart the process and ask again; the question should continue to work from persistent memory. This command does not launch llama.cpp. Live mode sends the system prompt, recent turns, and historical evidence to the endpoint.

## 3. Misleading association (separate trial world)

Start preview mode at two hops:

```sh
.venv/bin/python mg05_chat.py --hops 2 --db ~/.local/share/mini-gemma/mg06-violin.sqlite3
```

Enter:

```text
you> We held Thanksgiving at my brother's house.
you> My brother owns a violin.
you> The violin was repaired in Duluth.
you> /new
you> /prompt Where was Thanksgiving?
```

Relaunch this same world with `--live --hops 2`, using the same environment variables as above, and ask `Where was Thanksgiving?`. A grounded answer says the brother's house and does **not** infer Duluth. For comparison, rerun at `--hops 0`.

## 4. Evidence and outcome notes

For each live question, record: question, retrieved source IDs, missing sources, irrelevant sources, LM response, and any unsupported claim. The trial has **no automatic semantic grading**; local model behavior remains unverified until exercised on the user's machine.

Keep SQLite worlds and API credentials outside the public repository. No LM is needed for `--preview` or `/prompt`. The test does not implement temporal interpretation, factual verification, or deterministic reasoning.
