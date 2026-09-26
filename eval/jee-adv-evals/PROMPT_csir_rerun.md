# Handoff prompt — complete the CSIR-NET results on the recut 40-question set

Paste everything below the line into a fresh Claude Code session started in `C:\full-ape`.

---

Complete the CSIR-NET evaluation on the recut 40-question hard subset and produce the
results table. Three runners, three result trees, then one table.

## Background you need (already done — do not redo)

The CSIR-NET hard subset was recut on 2026-09-19. Ten CSIR Part A questions (General
Aptitude — question_number <= 20, not mathematics) were dropped and ten mathematics
questions added, at a relaxed cutoff of >=10/30. The manifest
`datasets/fullape_final_eval_set.csv` is the source of truth: 171 rows, 40 of them
`exam == csir_net`.

Result cells for the ten dropped questions have been quarantined out of all three
result trees (900 cells) to
`eval/_quarantine/csir_net-20260919-201545/`, reversible with
`python eval/jee-adv-evals/quarantine_stale_cells.py --restore --tag csir_net-20260919-201545`.

So every existing CSIR run directory currently holds exactly **30 of the 40** questions,
with **0 stale** cells. Your job is to fill in the missing 10 everywhere, add two new
models to Full-APE, and report.

## What to run

All three runners resolve their work list from the manifest and skip a question whose
result file already exists. **The ten added questions are therefore picked up by an
ordinary rerun against the same `--run-tag` — no special flag.** `--fix` is a *different*
repair: it retries cells whose API call failed. Passing both is correct and is what you
want here; just don't expect `--fix` alone to add the new questions.

Run from the directory shown for each.

**1. CoT** — from `mathtypes_v0.2.0/`, 5 runs, existing models:
```
python -m exam_eval.run_hardset --exams csir --run-tag hardset-v1 --runs 5 --fix --dry-run
python -m exam_eval.run_hardset --exams csir --run-tag hardset-v1 --runs 5 --fix
```

**2. Baselines (PoT, PS, PedCoT, SelfCheck)** — from `mathtypes_v0.2.0/`, 3 runs:
```
python -m baselines.runner --exams csir --run-tag bl-hardset-v1 --num-runs 3 --fix --dry-run
python -m baselines.runner --exams csir --run-tag bl-hardset-v1 --num-runs 3 --fix
```
Per-model coverage is uneven in this tree by design (some cells are n=1). Do not try to
level it up unless asked — just complete what is already started.

**3. Full-APE** — from `eval/jee-adv-evals/`, 3 runs. First finish the two existing
models, then add the two new ones from scratch:
```
python hardset_mathtypes_runner.py --exams csir --run-tag mt-audited-csir \
    --models qwen-3-6-27b,qwen-3-8-27b --num-runs 3 --fix

python hardset_mathtypes_runner.py --exams csir --run-tag mt-audited-csir \
    --models glm-5.3-flash,muse-spark-1.3-contributor --num-runs 3
```

## Things that will bite you

- **Never run two invocations against the same Full-APE `--run-tag` at once.** The resume
  scan deletes question folders that have no `result.json`, which is indistinguishable
  from a folder another process is mid-write on. There is a grace window
  (`PARTIAL_FOLDER_GRACE_S`) but do not rely on it. One runner per tag.

- **Option labels.** CSIR-NET numbers its options `1/2/3/4`; every other exam letters them
  `A/B/C/D`, and its answer key is written in digits. This is handled — `ExamSpec.option_labels`
  in `mathtypes_v0.2.0/exam_eval/config.py` drives the prompt, and `score_claim` in
  `hardset_mathtypes_runner.py` realigns a letter claim onto a digit key. Do not "fix" a
  CSIR cell that answers in digits; that is correct. If CSIR graded accuracy comes back
  at exactly 0.0%, this is the first thing to check — it was the cause last time.

- **Error margins are 1 SE, not 95% CI.** Always pass `--interval se`.

- Baseline runs for other exams may be in flight. All three runners are per-exam, so
  `--exams csir` will not touch them. Do not run the quarantine tool while a pre-recut
  run is still working an affected exam; it refuses by default and reports what is live.

## When the runs finish

Regenerate the table:
```
cd eval/jee-adv-evals
python compute_intervals.py --exam csir_net --no-pooled --interval se
```

Sanity-check before reporting:
- Every row should read `Q=40`. A row with `Q=30` means that method/model did not pick up
  the new questions — re-run it rather than reporting the number.
- Full-APE should have four models: qwen-3-6-27b, qwen-3-8-27b, glm-5.3-flash,
  muse-spark-1.3-contributor.
- Compare Full-APE's `assay_final_confidence` (in `aggregate.json`) against its
  `graded_accuracy`. These measure different things — assay confidence is whether the
  type system accepted the derivation, graded accuracy is whether it matches the official
  key — and the gap between them is a reported result, not a bug.

Then present the table as: rows = CoT, PoT, PS, PedCoT, SelfCheck, Full-APE; columns =
Gemma 4 31B, Qwen 3.6 27B, Qwen 3.8 27B, Nemotron 3 Nano Omni 30B, Pareto 26.9
(slug `union-alpha`), GLM 5.3 Flash, Muse Spark 1.3. Mark single-run cells `(n=1)` and
reduced coverage `(Q=...)`.

## Worth checking if you have budget

On the previous set, CSIR MCQ-Single had shrunk to 4 questions, so there was effectively
no MCQ-Single measurement. The recut set has 10 SingleLetter / 30 MultiLetter. Once the
runs are complete, break CSIR accuracy down by `answer_format` — that is the comparison
that was impossible before and is the reason the set was recut.
