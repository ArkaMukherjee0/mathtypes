<p align="center">
  <img src="https://mathtypes-lang.github.io/static/mathtypes-logo.png" alt="MathTypes logo" width="96">
</p>

<h1 align="center">MathTypes</h1>

<p align="center">
  <b>Towards Deterministic Step-level Checking for Reasoning in Math Exams</b><br>
  Arka Mukherjee, Shreya Ghosh &middot; ICLR 2027
</p>

<p align="center">
  <a href="https://mathtypes-lang.github.io">Project page</a> &middot;
  <a href="https://openreview.net/forum?id=G57p69ntUS">Paper</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

MathTypes is a typed language for mathematical reasoning. Instead of writing free-form text, an LLM writes each step as a call to a **registered type** (for example `solve_linear` or `substitute_value`) together with the result it *claims*. A deterministic, SymPy-backed verifier recomputes every claim and returns step-level diagnostics, which go back to the model so it can repair its solution, like compiler errors.

![MathTypes pipeline](https://mathtypes-lang.github.io/img/fig1_pipeline.png)

## Contents

- [Quick start (no API keys)](#quick-start-no-api-keys)
- [Installation](#installation)
- [API keys](#api-keys)
- [Data](#data)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Quick start (no API keys)

The verifier is deterministic and needs only SymPy. Two example solutions to
*"Solve 3x + 7 = 25, then find x² − 1"* are in [`examples/`](examples/): one correct, one with a wrong first step.

```bash
git clone https://github.com/ArkaMukherjee0/mathtypes.git
cd mathtypes
pip install sympy

cd mathtypes_v0.2.0
python pipeline/verifier.py ../examples/quickstart_correct.json   # VERDICT: CORRECT
python pipeline/verifier.py ../examples/quickstart_wrong.json     # VERDICT: INCORRECT, first failure: step 1
```

Each example is a list of typed steps. A step looks like this:

```json
{"step_number": 1, "type_id": "solve_linear",
 "inputs": {"equation": "3*x + 7 - 25", "solve_for": "x"},
 "claimed_result": "6"}
```

The verifier looks up `solve_linear` in the type registry (`mathtypes_v0.2.0/registry.json`), runs its SymPy strategy on the inputs, and compares the answer with `claimed_result`. Every step gets one of `PASS`, `FAIL`, `UNVERIFIED` (an escape-hatch step) or `ERROR`. Add `-v` for per-step details, or `--registry` to check against another exam's registry in `mathtypes_v0.2.0/registries/`.

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

This installs everything needed for the full pipeline, runners, baselines and plots. Each module also has its own `requirements.txt` if you only need one part.

## API keys

All LLM calls go through [LiteLLM](https://github.com/BerriAI/litellm). Keys are read from **numbered** environment variables, one variable per key; *N* keys means *N* concurrent workers for that provider. Numbering starts at 1 with no gaps.

| Provider | Variables |
|---|---|
| Google AI Studio (Gemini, Gemma) | `GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, ... |
| NVIDIA NIM | `NVIDIA_NIM_API_KEY_1`, ... |
| Groq | `GROQ_API_KEY_1`, ... |
| OpenRouter | `OPENROUTER_API_KEY_1`, ... |
| Vertex AI (Gemini 3.x) | `GOOGLE_APPLICATION_CREDENTIALS` (service-account JSON) and `VERTEX_PROJECT`; optional `VERTEX_LOCATION` (default `global`) |

Qwen models can be served by Groq or OpenRouter; set `QWEN_ROUTE=groq` or `QWEN_ROUTE=openrouter` to choose. Model IDs and routes are defined in `mathtypes_v0.2.0/exam_eval/config.py` and `mathtypes_v0.2.0/pipeline/config.py`.

## Data

| What | Where |
|---|---|
| Evaluation set: the 171-question hard set across all six exams | `datasets/mathtypes_hard_set.csv` / `.jsonl` |
| JEE Advanced hard-set filter | `datasets/jee_hard_questions*.csv` |
| Question bank for TMUA, CMI, IME, ITA and CSIR-NET (page images + JSONL) | `mathtypes_v0.2.0/annotations/` |
| Type registries: JEE Advanced, then one per exam family | `mathtypes_v0.2.0/registry.json`, `mathtypes_v0.2.0/registries/` |
| Registries used in the seed, size and audit ablations | `mathtypes_v0.2.0/registries/ablation_*` |

The practice-book question bank used to build the seed grammar and for the annotator/reviewer pilot (Wiley and Cengage books) is **not included**, because those page images are copyrighted. Their problem IDs still appear in the registries' provenance fields, and `annotations_tool/` can rebuild the bank from your own copies of the books.

JEE Advanced questions come from [mmJEE-Eval](https://mmjee-eval.github.io), which is not included here. Download it and point `MMJEE_DATASET_ROOT` at its `final_dataset/` folder (the one containing `jee_advanced_combined_fixed.csv`). By default the code looks in `data/mmjee_eval/final_dataset/`.

## Reproducing the paper

Runs write their outputs inside the repository (for example `eval/jee-adv-evals/results_hardset_mathtypes/`). Every runner supports `--limit N` for a small trial, and most support `--dry-run` to show what would be sent without making API calls.

| Paper result | Command |
|---|---|
| MathTypes on the hard set (Table 3) | `cd eval/jee-adv-evals` then `python hardset_mathtypes_runner.py --models gemma-4-31b --num-runs 5` |
| Generic-feedback control C2 (Table 4) | `python hardset_mathtypes_runner.py --models gemma-4-31b --generic-feedback` (same folder) |
| Prompting baselines: PoT, PS, PedCoT, SelfCheck, SymCode (Table 3) | `cd mathtypes_v0.2.0` then `python -m baselines.runner --methods pot,ps,pedcot,selfcheck,symcode --models qwen-3-8-27b` |
| CoT with the registry as plain text, control C1 (Table 4) | `baselines/methods/cot_registry.py`, run through `baselines.runner` |
| Direct CoT baseline | `cd mathtypes_v0.2.0` then `python -m exam_eval.run_hardset` |
| Accuracy tables with 95% confidence intervals | `cd eval/jee-adv-evals` then `python compute_intervals.py --metric both --pooled` |
| Correction-budget, registry-size and audit ablations (Figures 3–4, Table 5) | `cd eval/jee-adv-evals` then `python ablations.py --table --figures` |
| Seed ablation (Table 6) | `cd mathtypes_v0.2.0` then `python pipeline/run_seed_ablation.py --help` |
| PRM repeatability and anchoring probes (Table 7) | `cd mathtypes_v0.2.0` then `python -m baselines.prm_probe --help` |
| Annotator and reviewer selection pilot (Table 2) | `cd mathtypes_v0.2.0` then `python pilot/run_pilot.py --help`, followed by `python pilot/analyze.py` |
| Figures | `plots/plot_*.py` |
| Growing a registry from worked solutions (Section 3.2) | `cd mathtypes_v0.2.0` then `python -m pipeline.server` (review console) |

Module READMEs have more detail: [`baselines/`](mathtypes_v0.2.0/baselines/README.md), [`exam_eval/`](mathtypes_v0.2.0/exam_eval/README.md), [`exam_annotator/`](mathtypes_v0.2.0/exam_annotator/README.md).

## Repository layout

```
mathtypes_v0.2.0/
  pipeline/           verifier and the registry-induction pipeline
                      (annotate -> correct -> verify -> review -> merge)
  registry.json       JEE Advanced type registry
  registries/         per-exam registries and ablation registries
  baselines/          PoT, PS, PedCoT, SelfCheck, SymCode, CoT-registry control, PRM probes
  exam_eval/          multi-exam runner, hard-set construction, scoring
  annotations/        per-exam question bank read at runtime
  pilot/              annotator/reviewer selection pilot
  exam_annotator/, csir_net_annotator/, annotations_tool/
                      tools used to turn exam PDFs into the question bank
                      (only needed to add a new exam)
  csir_net_eval/      earlier standalone CSIR-NET baseline, kept for provenance
eval/
  jee-adv-evals/      MathTypes correction-loop runner and the paper's analysis scripts
  _stats.py           shared statistics helpers
datasets/             evaluation-set manifest
examples/             quick-start programs for the verifier
plots/                figure scripts
tools/                utilities (dependency graphs, docs generation, registry auditing)
```

## Citation

```bibtex
@inproceedings{mukherjee2027mathtypes,
  title     = {MathTypes: Towards Deterministic Step-level Checking for Reasoning in Math Exams},
  author    = {Mukherjee, Arka and Ghosh, Shreya},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
