# Prompting baselines for the Full-APE hard set

Four published prompting methods run over the same 160 hard-set questions as
`exam_eval/run_hardset.py` (direct inference) and
`eval/jee-adv-evals/hardset_mathtypes_runner.py` (MathTypes), so the
comparison table isolates the effect of the *scaffold*.

| method | paper | code |
|---|---|---|
| `pot` | Chen et al. 2022, [Program of Thoughts](https://arxiv.org/abs/2211.12588) | `third_party/Program-of-Thoughts/` |
| `ps` | Wang et al. ACL 2023, [Plan-and-Solve](https://arxiv.org/abs/2305.04091) | `third_party/Plan-and-Solve-Prompting/` |
| `pedcot` | Peng et al. IJCAI 2024, [PedCoT](https://arxiv.org/abs/2405.06705) | `third_party/PedCoT-IJCAI24/` (data only — no code published) |
| `selfcheck` | Miao et al. ICLR 2024, [SelfCheck](https://arxiv.org/abs/2308.00436) | `third_party/SelfCheck/` |
| `symcode` | Bagheri Nezhad et al., Findings of EACL 2026, [SymCode](https://arxiv.org/abs/2510.25975) | none published; prompt is the paper's Listing 1, with item 6's brace-escaping typo corrected (see `methods/symcode.py`) |

Chain-of-Thought is deliberately **not** included: the direct baseline's prompt
already says *"Work through the problem rigorously, showing your reasoning"*,
which is zero-shot CoT in all but name, so a CoT row would measure prompt
wording rather than a distinct method.

## Running

```bash
cd mathtypes_v0.2.0/

# See exactly what each method will send, without spending a call.
python -m baselines.runner --methods pot,ps,pedcot,selfcheck \
       --models qwen-3-8-27b --dry-run

# Cheap pair.
python -m baselines.runner --methods pot,ps \
       --models qwen-3-8-27b --run-tag bl-hardset-v1 --num-runs 3

# Verifier pair (~2x the cost).
python -m baselines.runner --methods pedcot,selfcheck \
       --models gemma-4-31b --run-tag bl-hardset-v1 --num-runs 3

# Comparison table (reads all three result trees).
python -m baselines.aggregate --run-tag bl-hardset-v1 --by-exam
```

`--models` has **no default** — a bare invocation errors rather than starting a
five-model sweep. Runs resume by file existence per
`(method, model, run, question)`, so re-running the same command only fills gaps.

Results land in `results_baselines/<run_tag>/<method>/<model>/run_<n>/<source>/<uid>.json`
(gitignored).

## Call budget

Measured over `results_hardset_mathtypes/mt-hardset-pp`, MathTypes uses **2.15–2.44
calls per question against a hard cap of 4** (1 solve + up to 3 corrections,
exiting early on a clean verifier report). Every baseline here is held to the
same cap, enforced centrally by `common.Session` and recorded per cell as
`method.calls_used`. `python -m baselines.aggregate` prints the measured mean
per method, so budget parity is shown rather than asserted.

| method | typical calls/q | breakdown |
|---|---|---|
| `pot` | ~1.6 | program (1) + option mapping (MCQ rows) + CoT fallback (~25%) |
| `ps` | ~1.6 | reasoning (1) + answer extraction (only when stage 1 states no answer) |
| `pedcot` | ~3.7 | solve + Stage-1 + Stage-2 + correction (only if a mistake was found) |
| `selfcheck` | ~3.3 | 2 samples + 1 check per sample (skipped when the samples agree) |
| `symcode` | 1–4 | SymPy script (1) + one debug round per failed run, up to 3 (paper: "e.g., 2–3") |

## Grading

Identical to `run_hardset.run_one`: `scoring.score_response(text, correct_answer,
q.answer_format, 1.0, 0.0)` — the manifest's `answer_format` **verbatim**, unit
marks, no negative marking.

In particular the 35 `jee_advanced` rows carry `answer_format == ""` and so are
graded by exact normalized string equality. **This is intended, not a bug:** JEE
Advanced requires a numerical answer as a decimal correct to two places, so `3/4`
is not an accepted response where the key is `0.75`. `QTYPE_TO_FORMAT` is
deliberately not imported here.

Two consequences of that rule, which apply equally to direct and to all four
baselines and are therefore not corrected for:

- **Trailing zeros matter.** Keys include both `0.5` and `1.20`/`2.40`, so a
  response of `1.2` is marked wrong against `1.20`. Nothing here reformats a
  computed value to chase the key — doing so would be fitting to the answer key.
- **Band and alternation keys are understood** (`scoring._parse_range` /
  `_split_alternatives`, added for this). `2.35 TO 2.37` and `0.2 to 0.3` are
  inclusive numeric bands — any value inside them is correct, which is what the
  official JEE key means by publishing a band. `0.83 OR 0.84` is two discrete
  acceptable values, not a band, so `0.835` is still wrong. Alternation only
  splits when every part parses as a number, so a prose key like
  `Rotation or reflection` is never weakened into accepting `Rotation` alone.

  Note the consequence: on the 8 band/alternation rows the comparison is
  numeric, so `3/4` is accepted against `0.7 to 0.8`. On the other 27 JEE rows
  it stays exact-string, so `3/4` is still rejected against `0.75`. That
  asymmetry is inherited from the answer key, which states a tolerance on some
  questions and a single value on others.

PoT needed one adjustment because of this: it is the only method that
*synthesizes* the answer string from a computed value rather than letting the
model write it, so a prompt nudge toward symbolic output would bias it away from
the decimal form the rule wants. The "return a sympy expression rather than a
rounded float" instruction is therefore scoped to `Expression` rows only.

### Known asymmetry with the MathTypes row

`hardset_mathtypes_runner.py:227` *does* backfill the empty format via
`QTYPE_TO_FORMAT`, grading those 35 rows with `_numbers_match` (rel_tol 1e-4)
instead of the exam's decimal rule. Re-scoring the stored direct-baseline
responses under the lenient rule moves the direct row by **+47.1 / +39.4 / +21.8
pp on JEE rows** (+10.3 / +8.5 / +4.7 pp over all 163) for gemma-4-31b /
qwen-3-6-27b / nemotron. So the choice of rule is worth up to 10 pp on the
headline number, and the `mathtypes` row is currently the lenient one on those
rows. State which rule each row used in any writeup; `--by-exam` keeps
`jee_advanced` separable for this reason.

Second: the MathTypes row is over a slightly **different question set**. Direct and
these baselines evaluate all **163** manifest rows; `hardset_mathtypes_runner`
evaluates **160**, because `load_exam_eval_problems` skips the three rows whose
`answer_format` is the literal string `"None"` (`cmi_2022_0015`, `cmi_2023_0017`,
`cmi_2023_0018`) as an unhandled format. It also sources its 35 JEE rows from
`jee_hard_questions_math.csv` rather than the manifest. Small, but it means
`n` differs by row.

Third: `jee_eval_runner.call_llm` never passes `temperature` (commented out at
lines 425/433), so MathTypes ran at provider default while direct and all four
baselines here run at `DEFAULT_TEMPERATURE = 0.0` — except SelfCheck's sampling
stage, which needs 1.0 by construction.

## Deviations from the published methods

Prompt text is verbatim wherever it exists; every departure is listed here.
`--dry-run` prints the fully rendered prompts to diff against `third_party/`.

### Shared

- **Questions are images.** All four reference implementations splice a question
  *string* into their templates. Hard-set questions are page crops, so every
  stage carries the image and the `{question}` slot reads *"the question shown in
  the attached image"*. A transcription step was rejected: it is lossy and costs
  a call against the budget.
- **Answer format instruction.** Each method appends the hard set's own
  `prompts.build_question_prompt` answer rule, so every row is asked for its
  answer in the same shape and is scored by the same comparators. Without it the
  baselines would be penalised for formatting rather than reasoning.
- **`temperature=0.0`** everywhere except SelfCheck's sampling stage.

### `pot`

- Prompt is `run_gsm8k_zs.py:38-47` verbatim, with `sympy` added to the import
  preamble (this corpus is symbolic far more often than GSM8K) and re-framed as a
  code block to complete. The reference targets `code-davinci-002`, a completion
  model that continues a half-written function; chat models will not. The
  contract — define `solver()`, final value in `ans` — is unchanged.
- **Execution is out-of-process.** `tool.py:138 safe_execute` runs LLM output with
  a bare in-process `exec()` under `func_timeout` (which is not installed here).
  `execute.py` instead runs the program in a child interpreter, in a scratch cwd,
  under a 10 s timeout, **with every credential stripped from its environment**.
  This is a robustness boundary, not a security boundary — a child process can
  still reach the filesystem.
- **Both numeric and symbolic renderings of `ans` are captured**, and the one
  matching the question's `answer_format` is graded. `tool.py:54 simplify_ans`
  collapses straight to `round(float(ans), 2)`, which turns `pi/4` into
  `0.785…` — that fails the Expression comparator, and Expression is the single
  largest format in this hard set (52 of 160).
- **MultiLetter option mapping** extends the paper's AQuA "Closest Option" prompt
  (verbatim, all 6 exemplars) to allow more than one label. AQuA is
  single-choice only, so the multi-answer wording has no upstream original.

### `ps`

- Uses `prompt_301` (PS+), the variant the paper reports for arithmetic, not
  `prompt_201` (plain PS).
- `ANSWER_TRIGGER` is `config.py:65` verbatim, missing space included.
- The stage-2 short-circuit follows `main.py:111`, extended to recognise
  `Final Answer:` since that is the marker the comparators read.
- `extracter.py`'s per-dataset regexes are replaced by
  `exam_eval.scoring.extract_raw_answer`, so PS+ is graded like every other row.

### `pedcot`

- **No upstream code exists** — the repo publishes data and a README only. `T1`
  and `T2` are transcribed from the paper's **Appendix B, Table 6**, which prints
  both templates in full.
- **PedCoT finds mistakes; it does not solve.** It is wrapped here in
  solve → verify → correct, which is the paper's own stated motivation (§3.2,
  *"transferred to instruct LLMs in mistake finding and self-correction"*) and
  the closest structural analogue to MathTypes' correction loop.
- **One TIP cycle per trace, not per step.** The paper runs Stage-1 + Stage-2 for
  each step (2·n calls); at a 4-call cap that is impossible. Stage-1 regenerates
  the expected concepts / analyses / calculations for the solution path as a
  whole — **still blind to the candidate's steps**, which is the property that
  stops the model from lazily restating what it was shown — and Stage-2 labels
  every step against it in one pass. The four-label vocabulary and the step rule
  (`L_step = 0 iff ∃k. L(k) = contradiction-found`) are unchanged, as is stopping
  at the first flagged step.
- Steps are capped at `--max-steps` (default 8); overflow is folded into the last
  step rather than truncated, so nothing is hidden from the checker.

### `selfcheck`

- **n = 2 samples**, not the paper's 10.
- **Single-stage checking.** Uses the authors' own ablation prompt
  (`ablation_single_stage.py:99-105`, verbatim) — one call checks a whole
  solution — instead of the 4-stage target-extraction / information-collection /
  step-regeneration / comparison pipeline in `run.py`. At paper defaults
  SelfCheck costs ≈330 calls/question (~790k across a 5-model × 3-run sweep).
- **Checks are batched** over a sample's steps (cap 5) rather than one call per
  step. Verdicts are read from a `CHECK step n:` summary block; an unreadable
  verdict counts as "not sure" (0), matching `ablation_single_stage.py`'s `else`.
- **Agreement short-circuit** (not in the paper): when both samples give the same
  answer, checking is skipped, since the weighted vote cannot change the outcome
  regardless of the weights. Recorded per cell as `method.agreed`.
- **`f1=0.5, f2=0.2` are pinned at the paper's defaults.** The repo's
  `evaluate-prediction.py:230-250` instead grid-searches both over the evaluation
  set and reports the argmax — that is test-set tuning, and it is not replicated
  here. This makes our SelfCheck numbers *lower* than a tuned reproduction would
  be, which is the conservative direction for a baseline.

## Layout

```
baselines/
  runner.py      CLI + scheduler (mirrors exam_eval/run_hardset.py)
  common.py      Session/call budget, step splitting, fingerprints
  execute.py     out-of-process Python sandbox for PoT
  aggregate.py   cross-method table over all three result trees
  methods/       pot.py  ps.py  pedcot.py  selfcheck.py
```

Everything model-facing is reused from `exam_eval/`: the model registry
(`config.MODELS`), the key pools (`keys.KeyPool`, N keys → N concurrent calls),
the LiteLLM wrapper (`llm.call_llm`), the image encoder
(`llm.build_user_message`), and the comparators (`scoring.score_response`).
The question list comes from `run_hardset.resolve_rows` directly, not
re-derived, so all rows see byte-identical inputs.
