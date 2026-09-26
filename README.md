# MathTypes / Full-APE — code release

Clean, runnable code for the paper. This is a curated copy of the working
repository: source only, no stored model outputs, run logs, caches, or
vendor checkouts. See "What's excluded" below for what was left out and why.

## Layout

```
mathtypes_v0.2.0/
  registry.json, registries/          production type registries (JEE Advanced,
                                       + per-exam registries for the other 5 exams;
                                       registries/ablation_* are the seed/size/audit
                                       ablations reported in the paper)
  pipeline/                           the MathTypes compiler + verifier + registry
                                       induction pipeline (annotate -> correct ->
                                       verify -> merge). Entry points:
                                         python verifier.py <annotation.json> -v
                                         python -m pipeline.server      (review console)
                                         python run_seed_ablation.py    (seed ablation)
  baselines/                          CoT-registry control (C1) + the 5 reimplemented
                                       prompting/program baselines (PoT, PS, PedCoT,
                                       SelfCheck, SymCode) run over the hard set.
                                       See baselines/README.md.
  exam_eval/                          multi-exam LLM eval runner (CoT baseline, hard-set
                                       construction) for TMUA/CMI/IME/ITA/CSIR-NET.
                                       See exam_eval/README.md.
  exam_annotator/, csir_net_annotator/,
  annotations_tool/                   Tkinter tools used to turn exam PDFs into the
                                       annotations/ question bank below. Not needed to
                                       reproduce reported results, only to annotate a
                                       new exam.
  csir_net_eval/                      standalone pre-MathTypes CSIR-NET baseline
                                       (superseded by exam_eval/ + pipeline/, kept for
                                       provenance).
  annotations/                        the actual per-exam question bank (cropped page
                                       images + JSONL) that exam_eval/ and pipeline/
                                       read at runtime, for TMUA/CMI/IME/ITA/CSIR-NET.
  pilot/                              annotator/reviewer selection pilot (run_pilot.py,
                                       analyze.py).

eval/jee-adv-evals/                   the MathTypes correction-loop runner and every
                                       analysis script used in the paper: hard-set
                                       construction and MathTypes runs
                                       (hardset_mathtypes_runner.py), the CoT-registry
                                       and generic-feedback controls (C1/C2, via
                                       jee_eval_runner.py's --generic-feedback flag and
                                       baselines/methods/cot_registry.py), accuracy /
                                       failure-mode / cost intervals
                                       (compute_intervals.py), and the ablations
                                       (ablations.py).
eval/_stats.py                        shared statistics helpers.

datasets/                             the evaluation-set manifest: fullape_final_eval_set.csv/.jsonl
                                       (the 171-question hard set across all 6 exams),
                                       jee_hard_questions*.csv (JEE Advanced's hard-set
                                       filter), mmjee_eval/instructions.json.

tools/                                misc utilities (dependency graph, doc generation,
                                       the registry auditor's automation harness).
plots/                                paper figure scripts (accuracy/coverage by pass,
                                       informal-step usage, token Pareto frontier).
```

## Setup

Each module keeps its own `requirements.txt` (`pipeline/`, `exam_eval/`,
`exam_annotator/`, `csir_net_annotator/`, `csir_net_eval/`,
`annotations_tool/`). The common stack across all of them:

```
pip install litellm sympy fastapi uvicorn pydantic PyMuPDF Pillow matplotlib seaborn numpy pytest
```

LLM calls go through `litellm`; provider API keys are read as numbered env
vars per provider (see each module's README / `keys.py`) so N keys means N
concurrent workers to that provider.

## Running something

```bash
cd mathtypes_v0.2.0/

# Verify one annotated .mt-equivalent JSON program directly:
python pipeline/verifier.py path/to/annotation.json -v

# Dry-run the prompting baselines (no API calls):
python -m baselines.runner --methods pot,ps,pedcot,selfcheck,symcode --models qwen-3-8-27b --dry-run

cd ../eval/jee-adv-evals/

# MathTypes on the hard set:
python hardset_mathtypes_runner.py --models gemma-4-31b --limit 5

# The generic-feedback control (C2):
python hardset_mathtypes_runner.py --models gemma-4-31b --generic-feedback

# Accuracy / failure-mode / cost tables and intervals, exactly as reported:
python compute_intervals.py --metric both --pooled
```

## What's excluded, and why

- **Everything under any `results*`/`generic_results`/`logs`/`analysis_plots*`
  directory**: stored model outputs, verifier reports, and generated figures.
  These are what the paper's data-availability statement separately promises
  to release (they're what the numbers in the paper were computed from), but
  they're gigabytes of run history, not code — this package is the code that
  produced and can reproduce them, not the runs themselves.
- **`third_party/`**: the original PoT / Plan-and-Solve / PedCoT / SelfCheck
  repos. Not a runtime dependency — our reimplementations in
  `baselines/methods/*.py` cite the exact file/line they adapted from in a
  comment, but the code itself is self-contained. Left out to avoid
  redistributing someone else's repo; see `baselines/README.md` for links.
- **`mathtypes-v0.1.0/`**: an earlier, superseded prototype (a different
  system than the one in the paper).
- **`annotations_training/`, `type_annotations*/`, `datasets/` subfolders
  other than the manifests above**: raw source material (practice books,
  scanned papers, training-only annotations) used to originally induce the
  registries. Not needed to re-run evaluation against the registries already
  in `registries/`; only needed to rebuild a registry from scratch.
- **`paper/`**: the paper source, not code.
- **Backup/state files** (`*.bak*`, `*.stash*`, `*.sqlite3*`) and caches
  (`__pycache__`, `.pytest_cache`): editor/runtime artifacts, not source.
- **`eval/sat-evals/`**: an earlier SAT-hard exploration; dropped from the
  paper's exam list (SAT questions aren't hard enough for current models to
  show signal), kept in the working repo but not carried into this release.

## One external dependency

JEE Advanced's question bank (image + answer key lookup, not just the
35-question hard-set list) is `jee_data.py`'s `COMBINED_CSV_DEFAULT`, which
lives in a separate project (`Multilingual Dataset/final_dataset/`) and
isn't part of this release. The other five exams (TMUA, CMI, IME, ITA,
CSIR-NET) are fully self-contained under `annotations/`.
