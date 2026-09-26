# CSIR-NET Baseline Eval

A plain "ask the model for a final answer, score against the official
answer key" benchmark over `csir_net_annotator/`'s output
(`../annotations/csir_net_2024/questions.jsonl`,
`../annotations/csir_net_2025/questions.jsonl`). No MathTypes type system
exists for this syllabus yet, so unlike `pipeline/` and
`eval/jee-adv-evals/`, there's no compile/verify/correction loop here —
this is meant to be the pre-MathTypes baseline that syllabus's future type
system gets measured against.

## Setup

```
pip install -r requirements.txt
```

### API keys

Set numbered keys per provider — as many as you want concurrent workers for
that provider. Numbering must start at 1 with no gaps (discovery stops at
the first missing index):

```
GEMINI_API_KEY_1=...
GEMINI_API_KEY_2=...
...
GEMINI_API_KEY_10=...

GROQ_API_KEY_1=...
GROQ_API_KEY_2=...
```

`gemma-4-31b` and `gemma-4-26b-a4b` both draw from the Gemini pool
(interleaved on one shared executor sized to that pool); `qwen-3-6-27b`
draws from the Groq pool on its own executor. A provider's concurrency is
exactly its key count — see `keys.py` / `run_eval.py`.

## Running

```
python -m csir_net_eval.run_eval --dry-run          # see what would run, no API calls
python -m csir_net_eval.run_eval                     # run everything missing
python -m csir_net_eval.run_eval --refresh            # also re-run stale cells (prompt changed)
python -m csir_net_eval.run_eval --models gemma-4-31b --papers csir_net_2024 --limit 10   # smoke test
python -m csir_net_eval.aggregate                     # print + save the summary tables
```

All run from `mathtypes_v0.2.0/` (uses relative package imports, like
`pilot/run_pilot.py`).

## Idempotency / resumption

Same shape as `pilot/run_pilot.py`'s grid: every `(model, question)` pair is
one result-cell file at
`results/<model_slug>/<paper_key>/<question_id>.json`. A cell's presence on
disk with a fingerprint matching the current `(PROMPT_VERSION, prompts.py
source, model litellm_id)` means done — re-running only executes
missing/stale cells, written via temp-file + `os.replace` so a crash or a
killed process never leaves a corrupt cell. Editing `prompts.py` marks
every existing cell stale automatically (via the fingerprint hash); those
are reported, not silently re-run, until you pass `--refresh`.

Because English and Hindi records have distinct `id`s
(`..._0001_en` / `..._0001_hi`), they're independent cells — you can run
English-only first and backfill Hindi later with the same command.

## Scoring

Each question's `correct_answer` is a comma-separated, 1-indexed option-
number set (e.g. `"3"` for MCQ, `"1,2,4"` for MSQ). The model is asked to
end its response with a `Final Answer: <numbers>` line; scoring normalizes
both sides to a sorted tuple and requires an **exact match** — no partial
credit for MSQ, matching the official UGC-CSIR marking scheme (confirmed
with the user), so MCQ and MSQ share one comparison path.

Three outcomes:
- `correct` — exact set match → `+correct_marks`
- `incorrect` — parsed an answer, but it doesn't match → `-wrong_marks`
- `no_answer` — no parseable `Final Answer:` line → `0` (scored as
  unattempted, not penalized — mirrors how the real exam scores a blank)

A failed API call (after `llm.py`'s backoff-retry budget is exhausted) is
recorded separately as `call.ok = false` and excluded from accuracy/score
math in `aggregate.py`, not folded into `no_answer`.

## Output layout

```
csir_net_eval/results/<model_slug>/<paper_key>/<question_id>.json
csir_net_eval/results/aggregate.json      # written by aggregate.py
```

Each result cell:

```json
{
  "_meta": {
    "fingerprint": "...", "model_slug": "gemma-4-31b",
    "litellm_id": "gemini/gemma-4-31b-it", "question_id": "csir_net_2024_0001_en",
    "ts": 1234567890.0, "wall_s": 4.2
  },
  "question": {
    "paper": "csir_net_2024", "year": 2024, "question_number": 1,
    "language": "English", "question_type": "MCQ",
    "correct_answer": "3", "correct_marks": 2.0, "wrong_marks": 0.5
  },
  "call": {
    "ok": true, "error": null, "prompt_tokens": 1500, "completion_tokens": 420,
    "litellm_cost_usd": null, "latency_s": 3.9, "raw_finish_reason": "stop"
  },
  "response_text": "...full model output, including its Final Answer: line...",
  "scoring": {"status": "correct", "extracted_answer": "3", "is_correct": true, "score": 2.0}
}
```

`litellm_cost_usd` is best-effort via `litellm.completion_cost()` and is
commonly `null` for these three model ids, since litellm's bundled price
table has no entry for brand-new releases — token counts (`prompt_tokens`/
`completion_tokens`) are always populated and are the reliable source for
cost accounting; add a static per-model price table (like
`pipeline/config.py`'s `ModelSpec.cost()`) if/when you have confirmed
pricing.

## Known simplifications

- Single-pass, no self-correction/retry-on-wrong-format loop — a response
  with no parseable `Final Answer:` line is scored `no_answer` and left
  there, not re-prompted. (Transient network/rate-limit errors *are*
  retried, in `llm.py`.)
- Temperature defaults to `0.0` (greedy) for reproducibility; override via
  `config.DEFAULT_TEMPERATURE` if you want multi-run variance sampling
  later (not implemented — there's no `--num-runs` here, unlike
  `eval/jee-adv-evals/jee_eval_runner.py`).
