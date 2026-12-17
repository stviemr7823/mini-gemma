# MG09: bounded ED pilot

This pilot changes three small parts of conversational Mini Gemma: a few
request-shaped statements no longer become durable observations, old records
in those forms are omitted from evidence, and retrieval looks up to twice as
far when the admission filter discards candidates. The displayed packet still
has the same six-source and 1,800-character limits. The system prompt now
distinguishes personal-history questions from general knowledge questions.

## Offline ED05.15 replay

Chronological replay of 2,486 corpus prompts and evaluation of 200 gold
inquiries gave 180 of 210 required source IDs in the evidence, and all
required sources for 170 of 200 inquiries (including 20 abstain cases with
zero required sources). Among the 180 answerable cases, 150 have all required
sources. These numbers were **unchanged** by MG09. All 30 relationship cases
still miss their second required source. All 20 abstain cases have some
retrieved evidence, which the model must assess for relevance. This pilot
does not implement Java Gemma's relationship expansion or answer qualification.

The ED corpus and reports are private. Keep them outside this public repo.

## Paired Tycho prompt trial

`ed_tycho_trial.py` selects the first example of each of six ED classes,
replays the corpus locally, then sends two prompts per example. Both arms
use the pilot's retrieved evidence. The first uses the MG08 prompt policy;
the second uses MG09's prompt policy. Thus the paired live comparison
isolates **prompt wording**, not retrieval or admission. Answers and a
lexical expected-answer check go into a private report for manual review;
the gold labels and expected answers are never sent to Tycho. Six examples
are diagnostic, not an accuracy estimate.

From the Mini Gemma repository on the laptop, after extracting the private
ED05.15 review archive into a directory outside the repository:

```bash
python3 ed_tycho_trial.py \
  --prompts /private/ED05.15/review/replay-prompts.jsonl \
  --gold /private/ED05.15/review/gold-examiner.jsonl
python3 ed_tycho_trial.py \
  --prompts /private/ED05.15/review/replay-prompts.jsonl \
  --gold /private/ED05.15/review/gold-examiner.jsonl \
  --live --max-requests 12
```

The first command makes zero requests. For the second, set `RADIUM_API_KEY`
in your existing shell environment. There are no retries; the ceiling is 12 requests.
The report defaults to `~/Downloads/mini-gemma-tycho-review.json`, outside
the repository, with private file permissions. Review each answer as well as
the lexical check, particularly abstain and relationship examples. A rerun
is a new paid trial; the runner does not resume prior results.
