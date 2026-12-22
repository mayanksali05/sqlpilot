# Test-split runs: Qwen3-30B-A3B-Instruct-2507, A0–A3

The same 398 held-out questions, prompts and settings as the `qwen3:4b-instruct` run
([TEST_RUN_NOTES.md](TEST_RUN_NOTES.md)): `--max-tokens 2048 --request-timeout 300`, temperature 0. The
harness, configs and runner are unchanged since commit `95d54e6`.

| Run | Files | Server | Questions at a time |
| --- | --- | --- | --- |
| API | `A?_qwen3-30b-a3b_test_api.jsonl` | Nebius Token Factory (hosted API) | 1 per config |
| GPU | `A?_qwen3-30b-a3b_test_gpu.jsonl` | our own vLLM 0.35.0 on one rented H100 (Nebius) | 8 |

- **Why two runs:** this model does not repeat exactly on the API, even at temperature 0. Two API runs
  of A1 on the same 20 dev questions gave the same outcome on 16 and the same SQL on 5. The second full
  run was done on another server instead of repeating the API, so differences between the two runs mix
  chance with the server. They are reported side by side and are not averaged.
- **Order:** the API run was chosen as the main run before the GPU run was scored.
- **vLLM command:** `python3 -m vllm.entrypoints.openai.api_server --model
  Qwen/Qwen3-30B-A3B-Instruct-2507 --port 8000 --max-model-len 32768 --enable-auto-tool-choice
  --tool-call-parser hermes`. We do not know how the hosted API serves the model (for example its
  precision or tool-call parser).
- **Interruptions:** the API run of A1 stopped twice (a laptop restart, then a restart to run A1, A2
  and A3 at the same time) and continued from the last finished question. No question has two rows.
- **Speed is not comparable:** the GPU run took 0.8 / 4.3 / 4.2 / 5.6 minutes for A0 / A1 / A2 / A3, but
  with 8 questions at a time.
- `A3_*_first_answers.jsonl` holds the first SQL A3 submitted to the verifier on each question, written
  by `eval/verifier_effect.py` from the traces. Traces are not committed (see `.gitignore`).
