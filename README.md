# SQLPilot

A verifier-first agent harness for text-to-SQL, built from scratch to run on free LLMs.

The question this project answers: **how much of an agent's accuracy comes from the harness
rather than the model?** It runs four configurations on BIRD Mini-Dev (498 unique questions,
11 SQLite databases) and measures what each harness component adds.

## Results

Test split (398 held-out questions), `qwen3:4b-instruct` on Ollama, harness at commit `95d54e6`.
The table is `python -m eval.score results/A?_qwen3-4b-instruct_test.jsonl` output; brackets are
95% bootstrap confidence intervals.

| Config | What it adds | EX | False success | Abstain | Abstained but right | Failed | Gold SQL failed | Tokens/q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | One-shot SQL, full schema | 46.2% (41.2–50.8) | 53.8% (49.2–58.8) | 0.0% | 0.0% | 0.0% | 0.5% | 993 |
| A1 | Agent loop + tools | 49.0% (44.0–53.8) | 40.5% (35.7–45.2) | 0.0% | 0.0% | 10.6% | 0.5% | 11,543 |
| A2 | + context manager | 49.2% (44.5–54.0) | 38.2% (33.7–43.0) | 0.0% | 0.0% | 12.6% | 0.5% | 16,947 |
| A3 | + verifier, larger limits | 47.0% (41.7–51.8) | 28.4% (24.4–33.2) | 19.8% | 5.5% | 4.8% | 0.5% | 20,715 |

The 0.5% gold SQL failures are two questions (q518, q701) whose gold query timed out on Kaggle but
runs in under 2 s locally. Graded locally ([results/TEST_RUN_NOTES.md](results/TEST_RUN_NOTES.md)),
EX becomes 46.5% / 49.2% / 49.7% / 47.0% and false success 53.5% / 40.2% / 37.7% / 28.4%
for A0 / A1 / A2 / A3. The comparisons below use these local grades. Each is on the same 398
questions (paired bootstrap, 95% CI):

- **The verifier** cuts false success by 14.6 points (−18.6 to −10.8) and costs 5.3 points of EX
  (−8.5 to −2.0). It rejected 77 of 171 wrong first answers, but also 40 of 208 right ones. This
  compares the first SQL A3 submitted with what A3 finally returned, so the limits are the same on
  both sides (`python -m eval.verifier_effect results/A3_qwen3-4b-instruct_test.jsonl`).
- **A3 vs A2 is not the verifier alone.** A3 also has larger limits: 10 steps, 50K tokens and 180 s
  per question, against 8 steps, 40K tokens and 120 s for A1 and A2. Together, the verifier and the
  larger limits change false success by −9.3 points (−13.3 to −5.5) and EX by −2.8 (−6.5 to +1.0).
  An earlier version of this README credited that whole difference to the verifier and called its
  accuracy cost unclear.
- **The context manager (A2 vs A1)** makes no clear difference (EX +0.5, false success −2.5, both
  intervals include 0) and uses 47% more tokens per question.
- **The agent loop (A1 vs A0)** cuts false success by 13.3 points (−18.1 to −8.8), partly because
  some runs now end on the budget instead of giving a wrong answer; its EX gain (+2.8) is not clear.

- **EX** (execution accuracy): the agent answered (did not abstain or run out of budget) and its SQL
  returns the same rows as the gold SQL.
- **False success**: the agent answered confidently and was wrong. The headline number.
- **Abstain**: the verifier withheld an answer. In A3 this includes runs where the verifier asked
  for a fix and the agent then ran out of steps, tokens or time before fixing it.
- **Failed**: the run ran out of budget before the verifier gave any verdict (or before the agent
  answered, in A0-A2), or crashed.
- **Abstained but right**: the verifier abstained although the SQL it held was correct. Shows how
  much accuracy the verifier gives up by being cautious.
- **Gold SQL failed**: the dataset's own SQL failed to run (for example a timeout), so the row could not
  be graded and counts as wrong. It should be 0%; the scorer prints a warning when it is not.

## How it works

```
question + database
        |
  context manager  ->  free LLM  ->  step router  ->  SQL sandbox (read-only)
        ^                                 |                 |
        |                                 v                 |
        +---------- rows or error --------+-----------------+
                                          |
                                     final answer
                                          |
                                      verifier  -> pass    -> answer
                                          |     -> revise  -> back into the loop
                                          +     -> abstain -> honest "not sure"
```

| File | Job |
| --- | --- |
| `harness/loop.py` | The agent loop and the four configs (A0-A3) |
| `harness/tools.py` | Read-only SQL sandbox + validated tools |
| `harness/context.py` | Relevant-schema retrieval, sample values, history compaction |
| `harness/verifier.py` | Rule checks + LLM judge: pass, revise or abstain |
| `harness/budget.py` | Step, token and time limits |
| `harness/tracing.py` | JSONL trace of every model call, tool call and verdict |
| `harness/models.py` | One OpenAI-style client for Ollama, llama.cpp, Groq, Gemini, OpenRouter, Nebius |
| `eval/run_bird.py` | Resumable benchmark runner |
| `eval/score.py` | Ablation table with bootstrap 95% confidence intervals |
| `viewer/app.py` | Streamlit trace viewer |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` on Linux
pip install -r requirements.txt
pytest                          # 44 tests, no model or API key needed
```

Get the data: see `data/README.md`.

## Run

Laptop dev loop (Ollama; pick a small model that supports tool calling):

```bash
ollama pull <model>
python -m eval.run_bird --config eval/configs/A1.yaml --provider ollama --model <model> ^
    --data data/minidev/MINIDEV/mini_dev_sqlite.json --db-root data/minidev/MINIDEV/dev_databases ^
    --split dev --limit 20
```

Model settings: `--max-tokens` (reply cap, default 1024), `--request-timeout` (seconds per call,
default 120) and `--max-retries` (default 6). Thinking models such as `qwen3:4b` (on Ollama this tag is
the thinking-only Qwen3-4B-Thinking-2507) spend reply tokens on reasoning, so give them a larger cap, or
use the non-thinking `qwen3:4b-instruct`. The settings are stored on every result row, and resuming into
a file made with different settings stops with an error. The settings include a hash of the system
prompt (`prompt_sha`), so a prompt change also needs a new `--out` file.

Small models sometimes type `final_answer("SELECT ...")` as text instead of calling the tool. The
harness reads the SQL inside it (if SQLite can compile it) and treats it as the answer.

On Kaggle, copy the databases from `/kaggle/input` to local disk before running. Reading SQLite
straight from `/kaggle/input` was slow enough that both agent queries and gold queries timed out.

Kaggle T4 (llama.cpp `llama-server` on port 8080, started in the same notebook):

```bash
python -m eval.run_bird --config eval/configs/A3.yaml --provider llamacpp --model local \
    --data ... --db-root ... --split test --workers 4
```

Hosted comparison (needs `GROQ_API_KEY` in the environment):

```bash
python -m eval.run_bird --config eval/configs/A1.yaml --provider groq --model openai/gpt-oss-120b \
    --data ... --db-root ... --split test --limit 100
```

Score and view:

```bash
python -m eval.score results/*.jsonl --csv results/table.csv
streamlit run viewer/app.py
```

## Evaluation rules

- `--split dev` is 100 fixed questions for tuning. `--split test` is the other 398.
  Report numbers from `test` only.
- Temperature 0. Prompts live in code, under version control.
- Every number in this README comes from a committed file in `results/`.

## Status

- [x] Harness, runner, scorer, tests (week 1-2 scaffold)
- [ ] Download BIRD Mini-Dev, run A0 on 50 dev questions, measure tokens and seconds per question
- [ ] Kaggle notebook that starts `llama-server` and runs the eval
- [ ] Tune context manager (week 3) and verifier (week 4) on the dev split
- [ ] Full held-out runs, results table, write-up
