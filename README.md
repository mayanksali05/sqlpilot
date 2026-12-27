# SQLPilot

A verifier-first agent harness for text-to-SQL, built from scratch to run on free LLMs.

The question this project answers: **how much of an agent's accuracy comes from the harness
rather than the model?** It runs four configurations on BIRD Mini-Dev (498 unique questions,
11 SQLite databases) and measures what each harness component adds.

## Results

Test split (398 held-out questions), `qwen3:4b-instruct` on Ollama, harness at commit `95d54e6`.
A second model, Qwen3-30B, is [below](#a-second-model-qwen3-30b-a3b-instruct-2507).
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

### A second model: Qwen3-30B-A3B-Instruct-2507

The same 398 questions, prompts and settings, run twice on different servers: a hosted API (Nebius
Token Factory, the main run) and our own vLLM server on one H100. The model does not repeat exactly,
so the runs are shown side by side, not averaged
([results/TEST_RUN_NOTES_30B.md](results/TEST_RUN_NOTES_30B.md)). Brackets are 95% intervals.

| Config | API: EX | API: false success | API: abstain | API: failed | GPU: EX | GPU: false success | GPU: abstain | GPU: failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 57.5% (52.8–62.6) | 42.5% (37.4–47.2) | 0.0% | 0.0% | 58.5% (53.8–63.3) | 41.5% (36.7–46.2) | 0.0% | 0.0% |
| A1 | 50.3% (45.2–55.0) | 25.6% (21.6–30.2) | 0.0% | 24.1% | 50.0% (44.7–54.8) | 29.4% (24.9–34.2) | 0.0% | 20.6% |
| A2 | 50.3% (45.5–55.3) | 27.9% (23.6–32.4) | 0.0% | 21.9% | 45.5% (40.7–50.5) | 26.6% (22.4–31.2) | 0.0% | 27.9% |
| A3 | 55.3% (50.3–60.3) | 25.6% (21.4–30.2) | 11.1% | 8.0% | 52.0% (47.2–56.8) | 29.4% (25.1–33.9) | 10.3% | 8.3% |

- **The verifier** again trades right answers for fewer wrong ones, with a smaller effect on wrong
  answers than on the 4B model. With equal limits (A3's first answer against its final one):

  | Run | False success | EX | Wrong first answers rejected | Right first answers rejected |
  | --- | --- | --- | --- | --- |
  | 4B | −14.6 (−18.6 to −10.8) | −5.3 (−8.5 to −2.0) | 77 of 171 | 40 of 208 |
  | 30B, API | −7.0 (−9.8 to −4.5) | −4.0 (−6.5 to −1.5) | 35 of 130 | 28 of 236 |
  | 30B, GPU | −5.8 (−8.8 to −3.0) | −4.5 (−7.3 to −1.8) | 33 of 140 | 29 of 225 |

- **The agent loop (A1 vs A0)** cuts false success (API −16.8, GPU −12.1) but also lowers EX: −7.3
  (−11.6 to −3.0) on the API and −8.5 (−12.8 to −4.3) on the GPU. The loss is largest on challenging
  questions, where EX falls from 45.1% to 23.2% (API) and from 48.8% to 26.8% (GPU). A1 hits the
  8-step limit on 24.1% (API) and 20.6% (GPU) of questions, usually holding a working query that it
  never submitted.
- **The context manager (A2 vs A1)** makes no consistent difference: EX 0.0 (−4.3 to +4.3) on the API
  and −4.5 (−8.8 to −0.3) on the GPU.
- **One run of this model is noisy.** The two runs gave the same outcome on 382, 311, 292 and 304 of the
  398 questions for A0, A1, A2 and A3, so a gap of a few points in a single run is not reliable.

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
| `harness/models.py` | One OpenAI-style client for Ollama, llama.cpp, Groq, Gemini, OpenRouter, Nebius, Amazon Bedrock |
| `eval/run_bird.py` | Resumable benchmark runner |
| `eval/score.py` | Ablation table with bootstrap 95% confidence intervals |
| `viewer/app.py` | Streamlit trace viewer |
| `demo/live.py` | Live demo: ask a question and watch the agent work, in the same page as the replay |
| `demo/app.py` | The older live demo, made with Streamlit |
| `demo/agent.py` | What both live demos share: model choice, limits, example questions |
| `demo/run_local.py` | Starts Ollama and the demo together |
| `demo/replay.py`, `demo/replay.html` | Replay demo: watch saved runs, no model or data needed |
| `demo/build_replay.py` | Picks the saved runs and writes `demo/replay_runs.json` |
| `demo/render.py` | How a run looks in the older live demo |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` on Linux
pip install -r requirements.txt
pytest                          # 88 tests, no model or API key needed
```

Get the data: see `data/README.md`.

## Demo

![The demo's opening page: 171 wrong answers before the verifier and 113 after, and how the harness works](docs/demo.png)

### Replay: no model, key or download

```bash
streamlit run demo/replay.py
```

It opens on a page about the project: how the harness works, the results, and four runs to start with. Then
pick any saved question and watch what the A3 agent really did, step by step: what it thought, the tables it
read, the queries it ran, the answer it wrote and what the verifier said, with its step, token and time
budget next to it. It ends with the agent's answer beside the reference answer. You can pause, change the
speed or jump to any step. The sun or moon button at the top switches between light and dark, and the button
next to it opens a recording view: larger text and no lists at the side. These are recorded runs from the
test split, not live answers. There are 15 from the Qwen3-30B API run and 15 from the Qwen3-4B run, drawn at
random with a fixed seed so that right, wrong, "not sure" and "no answer" keep the same shares as in the
full run (`pick()` in `demo/build_replay.py`; a test checks it against `results/`). q518 and q701 are left
out of the 4B draw because their reference query timed out on Kaggle.

"Thinking" is the text the model wrote before a tool call. It is shown only where the trace has some: in 10 of
the 15 Qwen3-30B runs and 2 of the 15 Qwen3-4B runs. The times are the recorded ones; long waits play faster.

The saved runs are one 264 KB file, `demo/replay_runs.json`. The steps, times and tokens come from the run's
trace. The result rows were not in the trace, so the saved queries were run again on the same databases to get
them.

**Data licence:** the questions, hints, reference queries and database rows in that file are from
[BIRD Mini-Dev](https://github.com/bird-bench/mini_dev) (Li et al., "Can LLM Already Serve as A Database
Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs", Advances in Neural Information
Processing Systems 36), licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: a
selection of questions, with recorded agent runs added; e-mail addresses and phone numbers hidden; results cut
to 200 rows. `demo/replay_runs.json` is shared under the same licence.

### Live: ask your own question

```bash
python demo/live.py
```

This opens the same page with a "Live" tab. Pick a database, choose one of the benchmark's dev questions or
write your own, and watch each step of the A3 agent as it happens. You can stop a run at any time. It ends
with an answer, "not sure" when the verifier rejects the answer, or "no answer" when the agent runs out of
steps. For the benchmark's own questions, the page also compares the answer with the reference answer. It
needs the benchmark data and a model: Ollama on your computer, or a provider's API key in `.env`. Hosted
providers receive your question and parts of the database, and may charge for it. The page uses Bedrock or
Nebius if its key is there, and Ollama if not; set `SQLPILOT_PROVIDER` in `.env` to use another one.

The page can use your API key, so only your own computer can open it. Do not put it online; the replay is the
one to share. The key itself is never sent to the page.

For Amazon Bedrock, put a Bedrock API key in `.env` as `AWS_BEARER_TOKEN_BEDROCK`. The demo then starts with
Qwen3 Next 80B in the Mumbai region. That model is not one of the benchmarked ones, so the results above do not
apply to it.

To run it free and offline, install [Ollama](https://ollama.com), download the model once, and start both
together:

```bash
ollama pull qwen3:4b-instruct   # 2.5 GB
python demo/run_local.py
```

This sets the 12K context the agent needs (Ollama's default on small GPUs is 4K) and gives each question 15
minutes instead of the benchmark's 3. It is slow and hard on a small laptop: on a GTX 1650 (4 GB), four
questions took 2 to 5 minutes each, with the GPU at about 93 °C and slowing itself down.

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

- [x] Harness, runner, scorer, tests
- [x] A0-A3 on the 100 dev questions with `qwen3:4b-instruct`
- [x] A0-A3 on the 398 test questions with `qwen3:4b-instruct` (Kaggle, 2x T4, Ollama)
- [x] A0-A3 on the 398 test questions with Qwen3-30B-A3B-Instruct-2507 (hosted API, and our own GPU server)
- [x] Results table
- [ ] Tune the context manager and the verifier on the dev split. The results above are for their first
      versions; the only change tried on dev, a different A1 prompt, was reverted.
- [ ] Write-up
