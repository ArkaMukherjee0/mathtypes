"""Multi-exam baseline eval runner.

Idempotent grid, same shape as csir_net_eval/run_eval.py: each (run_tag,
model, run_index, question) tuple is a result-cell file at
    exam_eval/results/<run_tag>/<model_slug>/run_<n>/<exam>/<paper>/<question_id>.json
Presence on disk with a matching fingerprint means done; re-running only
executes missing/stale cells, so adding a model, an exam, or a paper only
costs the delta.

Exam selection ("revokable via a CLI flag"): --exams defaults to every
known exam (config.DEFAULT_EXAMS); --exclude-exams revokes specific ones
from that set, e.g. `--exclude-exams brazil_ita` while ITA annotation is
still in progress. An exam with zero annotated questions just contributes
zero cells -- leaving it enabled costs nothing, so the default is "all in".

--run-tag / --runs / --run-index: same run-generation + repeat-index axes
as csir_net_eval -- see config.CURRENT_RUN_TAG and its docstring.

Retries, two layers: llm.call_llm already retries a single call inward
(TRANSIENT_RETRY_BUDGET, short exponential backoff) for rate limits/
connection blips. --retry-failed adds an OUTER layer, within this same
invocation: after a run, any cell that still came back with an API error
(call.ok=false) is automatically retried, waiting --retry-delay seconds
between passes, up to --retry-failed passes (default 3) -- never a cell
that was scored "incorrect", which is a real answer, not a failure. --fix
is the separate manual healer for a cell left failed from a PAST
invocation (e.g. you ran yesterday, some cells failed, and you're
re-running today without touching everything else).

Concurrency: one API-key pool per provider (see keys.py), discovered from
GEMINI_API_KEY_1, GEMINI_API_KEY_2, ... and GROQ_API_KEY_1, GROQ_API_KEY_2,
... . Each provider gets its own ThreadPoolExecutor sized exactly to its
key count.

Run from mathtypes_v0.2.0/:
    python -m exam_eval.run_eval --dry-run
    python -m exam_eval.run_eval --dry-run --exclude-exams brazil_ita
    python -m exam_eval.run_eval --runs 5
    python -m exam_eval.run_eval --exams cmi_entrance_msc_phd --models gemma-4-31b --limit 10
    python -m exam_eval.run_eval --refresh
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import Counter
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
    return (config.RESULTS_DIR / run_tag / model_slug / f"run_{run_index}"
            / question.exam / question.paper / f"{question.id}.json")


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
        prompt_text = prompts.build_question_prompt(q.paper_title, q.question_type, q.answer_format, q.language)
        messages = [llm.build_user_message(prompt_text, q.image_path)]
        result = llm.call_llm(model, messages, api_key)
    finally:
        pool.release(api_key)
    wall_s = time.time() - t0

    if result.ok:
        score = scoring.score_response(result.content, q.correct_answer, q.answer_format, q.marks, q.negative_marks)
    else:
        score = {"status": "api_error", "extracted_answer": None, "is_correct": False, "score": 0.0}

    record = {
        "_meta": {
            "fingerprint": task.fingerprint, "run_tag": task.run_tag, "run_index": task.run_index,
            "model_slug": task.model_slug, "litellm_id": model.litellm_id,
            "question_id": q.id, "ts": time.time(), "wall_s": round(wall_s, 3),
        },
        "question": {
            "exam": q.exam, "paper": q.paper, "paper_title": q.paper_title, "year": q.year,
            "question_number": q.question_number, "language": q.language,
            "question_type": q.question_type, "answer_format": q.answer_format,
            "correct_answer": q.correct_answer, "marks": q.marks, "negative_marks": q.negative_marks,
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


def run_all(tasks: list[Task]) -> "list[Task]":
    """Runs every task, writing a result cell for each. Returns the subset
    that ended up with call.ok=False (an API error survived the inner
    retry/backoff in llm.call_llm) or raised, so the caller can retry just
    those -- never the ones that came back `incorrect`, which are a real
    scored answer, not a failure."""
    if not tasks:
        _log("Nothing to run.")
        return []

    failed_tasks: "list[Task]" = []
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
                _log(f"[{n}/{total}] {t.run_tag}/run_{t.run_index} {t.model_slug:16s} "
                     f"{t.question.exam:24s} {t.question.id:28s} {tag:30s} score={score:+.2f}")
                if not ok:
                    failed_tasks.append(t)
            except Exception as e:
                _log(f"[{n}/{total}] {t.model_slug:16s} {t.question.id:28s} EXCEPTION: {e}")
                failed_tasks.append(t)
    finally:
        for executor in executors.values():
            executor.shutdown(wait=True)

    return failed_tasks


def select_to_run(tasks: list[Task], refresh: bool, fix: bool) -> list[Task]:
    return [t for t in tasks
            if not t.exists
            or (refresh and not t.fresh)
            or (fix and t.exists and t.failed)]


def print_dry_run(tasks: list[Task], refresh: bool, fix: bool,
                   questions: "list[data_mod.Question] | None" = None,
                   exam_keys: "list[str] | None" = None) -> None:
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

    if questions is not None:
        by_exam = Counter(q.exam for q in questions)
        shown_exams = exam_keys if exam_keys is not None else sorted(by_exam)
        _log(f"\nQuestions loaded, by exam ({len(questions)} unique question(s) total):")
        for exam in shown_exams:
            _log(f"  {exam:24s} {by_exam.get(exam, 0)}")

    by_group: dict[tuple, int] = {}
    for t in to_run:
        key = (t.run_tag, t.model_slug, t.run_index)
        by_group[key] = by_group.get(key, 0) + 1
    _log("\nWould run:")
    for (run_tag, slug, run_index), n in sorted(by_group.items()):
        _log(f"  {run_tag}/{slug}/run_{run_index}  x{n}")
    _log(f"\nTotal cells to run this invocation: {len(to_run)}")
    _log("No API calls made. Re-run without --dry-run to execute.\n")


def main():
    ap = argparse.ArgumentParser(description="Multi-exam baseline eval runner")
    ap.add_argument("--models", default=",".join(config.DEFAULT_MODEL_SLUGS),
                     help=f"comma-separated model slugs. Known: {list(config.MODELS)}")
    ap.add_argument("--exams", default=None,
                     help=f"comma-separated exam keys to include (default: all). Known: {config.SUPPORTED_EXAMS}")
    ap.add_argument("--exclude-exams", default=None,
                     help="comma-separated exam keys to REVOKE from --exams, e.g. brazil_ita")
    ap.add_argument("--papers", default=None,
                     help="optional comma-separated paper keys to further restrict (default: every paper "
                          "in the selected exams)")
    ap.add_argument("--languages", default=None,
                     help="optional comma-separated languages to restrict to (default: all)")
    ap.add_argument("--run-tag", default=config.CURRENT_RUN_TAG,
                     help="run generation/variant namespace (default: config.CURRENT_RUN_TAG)")
    ap.add_argument("--runs", type=int, default=10,
                     help="number of statistical repeats to run/check, as run_1..run_N (default: 10, "
                          "matching this repo's JEE/SAT/MMMU/MathVista hard-subset convention)")
    ap.add_argument("--run-index", type=int, default=None,
                     help="target exactly this one repeat index instead of 1..--runs")
    ap.add_argument("--limit", type=int, default=0, help="cap total cells (0 = no cap), for smoke tests")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-run cells whose fingerprint is stale")
    ap.add_argument("--fix", action="store_true",
                     help="re-run cells that exist but failed (call.ok=false) or are unreadable/corrupt on disk, "
                          "from a PAST invocation -- for a cell that fails during THIS invocation, see --retry-failed")
    ap.add_argument("--retry-failed", type=int, default=3,
                     help="automatic retry passes, within this invocation, for cells that come back with an "
                          "API error (call.ok=false) -- never for a scored 'incorrect' answer. 0 disables. "
                          "This is on top of llm.call_llm's own inner retry/backoff for transient errors; "
                          "this is the outer layer for whatever still failed after that (default: 3)")
    ap.add_argument("--retry-delay", type=float, default=10.0,
                     help="seconds to wait before each --retry-failed pass, to give a longer-lived outage "
                          "room to clear (default: 10)")
    args = ap.parse_args()

    model_slugs = [s.strip() for s in args.models.split(",") if s.strip()]
    for s in model_slugs:
        if s not in config.MODELS:
            raise SystemExit(f"unknown model slug '{s}'. Known: {list(config.MODELS)}")

    include = [s.strip() for s in args.exams.split(",") if s.strip()] if args.exams else None
    exclude = [s.strip() for s in args.exclude_exams.split(",") if s.strip()] if args.exclude_exams else None
    exam_keys = config.resolve_exams(include, exclude)

    paper_keys = [s.strip() for s in args.papers.split(",") if s.strip()] if args.papers else None
    languages = [s.strip() for s in args.languages.split(",") if s.strip()] if args.languages else None
    run_indices = [args.run_index] if args.run_index is not None else list(range(1, args.runs + 1))

    questions = data_mod.load_all(exam_keys, paper_keys, languages)
    _log(f"Loaded {len(questions)} question record(s) across exams={exam_keys} "
         f"(revoked: {exclude or []}), run_tag={args.run_tag!r}, run_indices={run_indices}")

    tasks = build_all_tasks(args.run_tag, model_slugs, run_indices, questions)

    if args.dry_run:
        print_dry_run(tasks, args.refresh, args.fix, questions=questions, exam_keys=exam_keys)
        return

    to_run = select_to_run(tasks, args.refresh, args.fix)
    if args.limit > 0:
        to_run = to_run[:args.limit]
    _log(f"Running {len(to_run)} cell(s) ({len(tasks) - len(to_run)} already done and fresh)...")
    failed = run_all(to_run)

    retry_pass = 0
    while failed and retry_pass < args.retry_failed:
        retry_pass += 1
        _log(f"\n--- retry pass {retry_pass}/{args.retry_failed}: {len(failed)} cell(s) hit an API error "
             f"(never a scored 'incorrect' answer) -- waiting {args.retry_delay:.0f}s ---")
        time.sleep(args.retry_delay)
        failed = run_all(failed)

    if failed:
        _log(f"\n{len(failed)} cell(s) STILL failing after {args.retry_failed} retry pass(es). "
             f"Re-run later with --fix once the underlying issue (rate limit, outage, bad key) clears:")
        for t in failed:
            _log(f"  {t.run_tag}/{t.model_slug}/run_{t.run_index}  {t.question.exam}/{t.question.paper}/{t.question.id}")

    _log(f"\nDone. Results under {config.RESULTS_DIR / args.run_tag}. "
         f"Run `python -m exam_eval.aggregate --run-tag {args.run_tag}` for the summary table.")


if __name__ == "__main__":
    main()
