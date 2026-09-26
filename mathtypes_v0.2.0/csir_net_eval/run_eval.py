"""CSIR-NET baseline eval runner.

Idempotent grid, same shape as pilot/run_pilot.py: each (run_tag, model,
run_index, question) tuple is a result-cell file at
    csir_net_eval/results/<run_tag>/<model_slug>/run_<n>/<paper_key>/<question_id>.json
Presence on disk with a matching fingerprint means done; re-running only
executes missing/stale cells, so adding a model, a paper, or a language
only costs the delta.

Two independent axes above the base (model, question) grid:
  --run-tag   a run GENERATION / variant label (a token-budget change, a
              prompt variant, a temperature sweep, later a MathTypes-vs-
              baseline comparison). Defaults to config.CURRENT_RUN_TAG, a
              constant you bump by hand next to PROMPT_VERSION.
  --runs/--run-index
              statistical REPEATS of the same configuration within one tag
              -- what dataset_sampler.ipynb's hard-subset method consumes to
              compute num_incorrect. --runs N executes run_1..run_N;
              --run-index n targets exactly one index (e.g. to retry a
              single failed repeat without re-running the rest).
`run_tag`/`run_index` do NOT enter the fingerprint (see
config.fingerprint_for) -- the fingerprint answers "is this cell stale for
its prompt/model", the tag+index are a path namespace, so two tags or two
repeat indices can legitimately hold cells with identical fingerprints and
the resume logic below still works unchanged *within* one (tag, index).

Concurrency: one API-key pool per provider (see keys.py), discovered from
GEMINI_API_KEY_1, GEMINI_API_KEY_2, ... and GROQ_API_KEY_1, GROQ_API_KEY_2,
... . Each provider gets its own ThreadPoolExecutor sized exactly to its
key count, so N keys really does mean N concurrent calls to that provider —
and a slow/rate-limited Gemini call can never stall a Groq call, since
they're on separate executors.

Run from mathtypes_v0.2.0/:
    python -m csir_net_eval.run_eval --dry-run
    python -m csir_net_eval.run_eval --runs 5
    python -m csir_net_eval.run_eval --models gemma-4-31b --papers csir_net_2024 --limit 10
    python -m csir_net_eval.run_eval --refresh
    python -m csir_net_eval.run_eval --run-tag run-v1 --run-index 1 --fix   # heal one legacy cell
"""

from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from . import config, data as data_mod, keys as keys_mod, llm, prompts, scoring

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


@dataclass
class Task:
    run_tag: str
    model_slug: str
    run_index: int
    question: "data_mod.Question"
    path: Path
    fingerprint: str
    exists: bool
    fresh: bool
    failed: bool  # cell exists but call.ok was False (or the cell is unreadable/corrupt)


def result_path(run_tag: str, model_slug: str, run_index: int, question: "data_mod.Question") -> Path:
    return config.RESULTS_DIR / run_tag / model_slug / f"run_{run_index}" / question.paper / f"{question.id}.json"


def classify(run_tag: str, model_slug: str, run_index: int, question: "data_mod.Question") -> Task:
    model = config.MODELS[model_slug]
    fp = config.fingerprint_for(model.litellm_id)
    path = result_path(run_tag, model_slug, run_index, question)
    exists = path.exists()
    fresh = False
    failed = False
    if exists:
        try:
            on_disk = config.load_json(path)
            fresh = on_disk.get("_meta", {}).get("fingerprint") == fp
            failed = on_disk.get("call", {}).get("ok") is not True
        except Exception:
            fresh = False
            failed = True  # unreadable/corrupt cell -- --fix should heal this too
    return Task(run_tag=run_tag, model_slug=model_slug, run_index=run_index, question=question, path=path,
                fingerprint=fp, exists=exists, fresh=fresh, failed=failed)


def build_all_tasks(run_tag: str, model_slugs: list[str], run_indices: list[int],
                     questions: list["data_mod.Question"]) -> list[Task]:
    return [classify(run_tag, m, ri, q) for ri in run_indices for m in model_slugs for q in questions]


def run_task(task: Task, pool: keys_mod.KeyPool) -> dict:
    model = config.MODELS[task.model_slug]
    q = task.question
    api_key = pool.acquire()
    t0 = time.time()
    try:
        prompt_text = prompts.build_question_prompt(q.question_type, q.language)
        messages = [llm.build_user_message(prompt_text, q.image_path)]
        result = llm.call_llm(model, messages, api_key)
    finally:
        pool.release(api_key)
    wall_s = time.time() - t0

    if result.ok:
        score = scoring.score_response(result.content, q.correct_answer, q.correct_marks, q.wrong_marks)
    else:
        score = {"status": "api_error", "extracted_answer": None, "is_correct": False, "score": 0.0}

    record = {
        "_meta": {
            "fingerprint": task.fingerprint,
            "run_tag": task.run_tag,
            "run_index": task.run_index,
            "model_slug": task.model_slug,
            "litellm_id": model.litellm_id,
            "question_id": q.id,
            "ts": time.time(),
            "wall_s": round(wall_s, 3),
        },
        "question": {
            "paper": q.paper, "year": q.year, "question_number": q.question_number,
            "language": q.language, "question_type": q.question_type,
            "correct_answer": q.correct_answer, "correct_marks": q.correct_marks,
            "wrong_marks": q.wrong_marks,
        },
        "call": {
            "ok": result.ok, "error": result.error,
            "prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens,
            "litellm_cost_usd": result.litellm_cost_usd, "latency_s": round(result.latency_s, 3),
            "raw_finish_reason": result.raw_finish_reason,
        },
        "response_text": result.content,
        "scoring": score,
    }
    config.save_json_atomic(task.path, record)
    return record


def run_all(tasks: list[Task]) -> None:
    if not tasks:
        _log("Nothing to run.")
        return

    by_provider: dict[str, list[Task]] = {}
    for t in tasks:
        provider = config.MODELS[t.model_slug].provider
        by_provider.setdefault(provider, []).append(t)

    pools = keys_mod.build_pools(set(by_provider))
    for provider, provider_tasks in by_provider.items():
        _log(f"=== {provider}: {len(provider_tasks)} task(s), {pools[provider].size} key(s) "
             f"-> {pools[provider].size} concurrent worker(s) ===")

    total = len(tasks)
    done = 0
    done_lock = threading.Lock()

    executors = {provider: ThreadPoolExecutor(max_workers=pools[provider].size) for provider in by_provider}
    try:
        futures = {}
        for provider, provider_tasks in by_provider.items():
            pool = pools[provider]
            executor = executors[provider]
            for t in provider_tasks:
                futures[executor.submit(run_task, t, pool)] = t

        for future in as_completed(futures):
            t = futures[future]
            with done_lock:
                done += 1
                n = done
            try:
                record = future.result()
                status = record["scoring"]["status"]
                score = record["scoring"]["score"]
                ok = record["call"]["ok"]
                tag = status if ok else f"API_ERROR ({record['call']['error']})"
                _log(f"[{n}/{total}] {t.run_tag}/run_{t.run_index} {t.model_slug:16s} {t.question.id:28s} {tag:30s} score={score:+.2f}")
            except Exception as e:
                _log(f"[{n}/{total}] {t.model_slug:16s} {t.question.id:28s} EXCEPTION: {e}")
    finally:
        for executor in executors.values():
            executor.shutdown(wait=True)


def select_to_run(tasks: list[Task], refresh: bool, fix: bool) -> list[Task]:
    return [t for t in tasks
            if not t.exists
            or (refresh and not t.fresh)
            or (fix and t.exists and t.failed)]


def print_dry_run(tasks: list[Task], refresh: bool, fix: bool) -> None:
    done = [t for t in tasks if t.exists and t.fresh and not t.failed]
    stale = [t for t in tasks if t.exists and not t.fresh and not t.failed]
    failed = [t for t in tasks if t.exists and t.failed]
    missing = [t for t in tasks if not t.exists]
    to_run = select_to_run(tasks, refresh, fix)

    _log(f"\n=== {len(tasks)} total cell(s) ===")
    _log(f"done (fresh, ok): {len(done)}   "
         f"stale: {len(stale)}" + (" (WILL be re-run: --refresh)" if refresh and stale else
            (" (reported only — pass --refresh to re-run)" if stale else "")) + "   "
         f"failed (call.ok=false or unreadable): {len(failed)}" + (" (WILL be re-run: --fix)" if fix and failed else
            (" (reported only — pass --fix to re-run)" if failed else "")) + "   "
         f"missing: {len(missing)}")

    by_group: dict[tuple, int] = {}
    for t in to_run:
        key = (t.run_tag, t.model_slug, t.run_index)
        by_group[key] = by_group.get(key, 0) + 1
    for (run_tag, slug, run_index), n in sorted(by_group.items()):
        _log(f"  would run: {run_tag}/{slug}/run_{run_index}  x{n}")
    _log(f"\nTotal cells to run this invocation: {len(to_run)}")
    _log("No API calls made. Re-run without --dry-run to execute.\n")


def main():
    ap = argparse.ArgumentParser(description="CSIR-NET Mathematical Sciences baseline eval runner")
    ap.add_argument("--models", default=",".join(config.DEFAULT_MODEL_SLUGS),
                     help=f"comma-separated model slugs. Known: {list(config.MODELS)}")
    ap.add_argument("--papers", default=",".join(config.PAPERS))
    ap.add_argument("--languages", default=",".join(config.LANGUAGES))
    ap.add_argument("--run-tag", default=config.CURRENT_RUN_TAG,
                     help="run generation/variant namespace (default: config.CURRENT_RUN_TAG)")
    ap.add_argument("--runs", type=int, default=1,
                     help="number of statistical repeats to run/check, as run_1..run_N (default: 1)")
    ap.add_argument("--run-index", type=int, default=None,
                     help="target exactly this one repeat index instead of 1..--runs "
                          "(e.g. to retry a single failed repeat)")
    ap.add_argument("--limit", type=int, default=0, help="cap total cells (0 = no cap), for smoke tests")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-run cells whose fingerprint is stale")
    ap.add_argument("--fix", action="store_true",
                     help="re-run cells that exist but failed (call.ok=false, e.g. a 500 that "
                          "exhausted the retry budget) or are unreadable/corrupt on disk")
    args = ap.parse_args()

    model_slugs = [s.strip() for s in args.models.split(",") if s.strip()]
    for s in model_slugs:
        if s not in config.MODELS:
            raise SystemExit(f"unknown model slug '{s}'. Known: {list(config.MODELS)}")
    papers = [s.strip() for s in args.papers.split(",") if s.strip()]
    languages = [s.strip() for s in args.languages.split(",") if s.strip()]
    run_indices = [args.run_index] if args.run_index is not None else list(range(1, args.runs + 1))

    questions = data_mod.load_all(papers, languages)
    _log(f"Loaded {len(questions)} question record(s) across {len(papers)} paper(s), "
         f"language(s)={languages}, run_tag={args.run_tag!r}, run_indices={run_indices}")

    tasks = build_all_tasks(args.run_tag, model_slugs, run_indices, questions)

    if args.dry_run:
        print_dry_run(tasks, args.refresh, args.fix)
        return

    to_run = select_to_run(tasks, args.refresh, args.fix)
    if args.limit > 0:
        to_run = to_run[:args.limit]
    _log(f"Running {len(to_run)} cell(s) ({len(tasks) - len(to_run)} already done and fresh)...")
    run_all(to_run)
    _log(f"\nDone. Results under {config.RESULTS_DIR / args.run_tag}. "
         f"Run `python -m csir_net_eval.aggregate --run-tag {args.run_tag}` for the summary table.")


if __name__ == "__main__":
    main()
