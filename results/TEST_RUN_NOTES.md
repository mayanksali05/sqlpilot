# Test-split run: qwen3:4b-instruct, A0–A3

- Files: `A0_qwen3-4b-instruct_test.jsonl` … `A3_qwen3-4b-instruct_test.jsonl` (398 rows each, the
  full held-out test split; no question is in dev).
- Harness frozen at commit `95d54e6` (main after PR #7). Run on Kaggle (2× T4, Ollama), finished
  2026-12-21, one question at a time, `--max-tokens 2048 --request-timeout 300`, the same settings as
  the dev-100 runs. Traces are not committed (see `.gitignore`).
- Wall clock from the traces: A0 14 min, A1 53 min, A2 78 min, A3 117 min.

## Gold SQL timeouts (2 questions)

On Kaggle the gold SQL of **q518** (card_games) and **q701** (codebase_community) went past the
30 s limit in every config, so those rows are marked `gold_failed` and `python -m eval.score` counts
them as wrong. Run locally, the same gold queries finish in 1.4 s and 0.7 s. Grading the stored
`pred_sql` against them locally gives:

| Question | A0 | A1 | A2 | A3 |
| --- | --- | --- | --- | --- |
| q518 | wrong | wrong | right | wrong (abstained) |
| q701 | right | right | right | wrong (abstained) |

So the raw table's EX is too low by 0.25 pts for A0 and A1 (one question each) and by 0.5 pts for
A2 (two questions); false success is too high by the same amounts. A3 does not change, because it
abstained on both. The result files are left exactly as Kaggle wrote them.

## First answers, for the verifier's own effect

`A3_qwen3-4b-instruct_test_first_answers.jsonl` holds the first SQL that A3 submitted to the verifier
on each question (379 of 398; of the other 19, 17 ran out of budget and 2 crashed first). It was extracted
from the run's trace and graded locally on 2026-12-22 by `eval/verifier_effect.py`. No model was
called and no question was run again.
