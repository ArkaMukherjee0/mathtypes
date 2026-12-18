# exam_eval

Multi-exam baseline eval runner, built on LiteLLM (`litellm.completion`),
reading directly from `exam_annotator`'s output. Generalizes
`csir_net_eval/` (kept in place, not deleted) across every exam
`exam_annotator` produces data for: CMI Entrance MSc/PhD, CSIR-NET
Mathematical Sciences, Oxford TMUA, Brazilian IME, and Brazilian ITA.
Cambridge STEP II/III is set aside and not registered here (see
`config.py`'s `EXAMS`) -- add it back with one line whenever it's back in
scope.

## Install

```
pip install -r requirements.txt
```

Needs API keys as numbered env vars per provider (see `keys.py`):
`GEMINI_API_KEY_1`, `GEMINI_API_KEY_2`, ... and `GROQ_API_KEY_1`, ...
(numbering must start at 1 with no gaps -- N keys means N concurrent calls
to that provider).

`gemini-3.8-flash` (provider `vertex_gemini`) is the one exception: it calls
Vertex AI directly, which authenticates via a service-account JSON file, not
a bearer key. Set `GOOGLE_APPLICATION_CREDENTIALS` to that file's path (the
standard Google SDK env var); `keys.discover_keys` then manufactures
`config.VERTEX_DEFAULT_CONCURRENCY` (8) placeholder concurrency tokens on
its own. Set `VERTEX_GEMINI_API_KEY_1`, `_2`, ... explicitly (any
placeholder value) instead to raise/lower that concurrency. Set
`VERTEX_PROJECT` to your Google Cloud project (required) and, optionally,
`VERTEX_LOCATION` (default `global`).

## Usage

```
python -m exam_eval.run_eval --dry-run                       # see the plan, no API calls
python -m exam_eval.run_eval --dry-run --exclude-exams brazil_ita
python -m exam_eval.run_eval --runs 5                         # 5 repeats, all exams, all 3 models
python -m exam_eval.run_eval --exams oxford_tmua --models gemma-4-31b --limit 10
python -m exam_eval.run_eval --refresh                        # re-run cells whose fingerprint went stale
python -m exam_eval.aggregate                                 # summary table for config.CURRENT_RUN_TAG
python -m exam_eval.aggregate --run-tag run-v1 --exams brazil_ime
```

Run everything from `mathtypes_v0.2.0/` (so `-m exam_eval.xxx` resolves).

## Exam selection ("revokable via a CLI flag")

`--exams` defaults to every exam in `config.DEFAULT_EXAMS` (currently all
five). `--exclude-exams` revokes specific ones from that set -- e.g. while
Brazilian ITA annotation is still in progress:

```
python -m exam_eval.run_eval --exclude-exams brazil_ita
```

An exam with zero annotated questions just contributes zero cells, so
leaving an unfinished exam enabled costs nothing; `--exclude-exams` exists
for when you want a run's scope to be explicit rather than "whatever
happens to be annotated right now."

## Results layout

```
exam_eval/results/<run_tag>/<model_slug>/run_<n>/<exam>/<paper_key>/<question_id>.json
```

Two independent axes above the base (model, question) grid, same as
`csir_net_eval`:
- `run_tag` -- a run GENERATION/variant (a prompt change, a scoring change,
  a temperature sweep). Defaults to `config.CURRENT_RUN_TAG`, bumped by
  hand next to `PROMPT_VERSION`.
- `run_index` (`--runs N` / `--run-index n`) -- statistical REPEATS of the
  same configuration, which is what a hard-subset sampler (see
  `datasets/dataset_sampler.ipynb`) consumes to compute `num_incorrect`.

Neither enters the fingerprint (`config.fingerprint_for`) -- the
fingerprint only answers "is this cell stale for its prompt/model", the
tag+index are a path namespace.

## Scoring by `answer_format`

| `answer_format` | Comparator |
|---|---|
| `SingleLetter` / `MultiLetter` | exact-set match over labeled choices -- works whether a paper labels choices A/B/C (TMUA, STEP) or 1/2/3 (CSIR-NET) |
| `Number` | numeric comparison with a relative tolerance (`"3.5"` == `"7/2"`) |
| `Expression` | best-effort SymPy equivalence check, falling back to normalized string equality if either side fails to parse |

Proof/"show that" questions (`is_proof: true`) and any question missing a
`correct_answer` are excluded from `data.py`'s loader entirely -- there's
nothing to grade them against yet (see `exam_annotator/export.py`'s proof
split for where those are collected instead).

## Relationship to csir_net_eval

CSIR-NET's annotation data already lives in the unified
`annotations/csir_net/<paper_key>/` layout (migrated by
`exam_annotator/migrate_csir.py`), so this runner reads it like any other
exam. `csir_net_eval/results/run-v1/` remains in place as a standalone
historical baseline (the original 8000-max-tokens generation, before the
truncation-bug fix) -- this package starts its own fresh `results/` tree
rather than importing that history.
