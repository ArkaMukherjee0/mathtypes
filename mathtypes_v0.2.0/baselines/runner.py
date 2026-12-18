"""Run the published prompting baselines over the MathTypes hard set.

Deliberately a near-clone of exam_eval/run_hardset.py's scheduler: the same
question list (imported from it, not re-derived), the same per-provider key
pools and thread sizing, the same resume-by-file-existence semantics, the
same retry-the-API-errors loop, and the same result record shape. The only
structural difference is one extra path segment for the method.

That sameness is the point. Every difference between a baseline's number and
the direct baseline's number should come from the prompting scaffold, not
from a differently-configured runner.

Usage (from mathtypes_v0.2.0/):
    python -m baselines.runner --methods pot,ps --models qwen-3-8-27b \
           --run-tag bl-hardset-v1 --num-runs 3 --dry-run
    python -m baselines.runner --methods pedcot,selfcheck --models gemma-4-31b \
           --run-tag bl-hardset-v1 --num-runs 3
    python -m baselines.runner --run-tag bl-hardset-v1 --aggregate
"""

from __future__ import annotations

import argparse
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from exam_eval import config, keys as keys_mod, scoring
from exam_eval.run_hardset import (
    DEFAULT_JEE_IMAGE_ROOTS,
    HardQuestion,
    resolve_rows,
    resolve_exams,
)

from . import common
from .methods import METHOD_ORDER, METHODS, MethodConfig

RESULTS_DIR = Path(__file__).resolve().parent / "results_baselines"

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def result_path(run_tag: str, method: str, model_slug: str, run_index: int,
                q: HardQuestion) -> Path:
    safe = q.uid.replace(":", "__").replace("/", "_")
    return (RESULTS_DIR / run_tag / method / model_slug / f"run_{run_index}"
            / q.source / f"{safe}.json")


def is_api_failure(path: Path) -> bool:
    """True if this stored cell records a call that never produced a gradeable
    answer, as opposed to a real answer that happened to be wrong.

    Mirrors exam_eval/run_hardset.is_api_failure -- same flat schema, same
    criterion: call.ok is False. Here that covers provider errors
    (ServiceUnavailable / InternalServerError / APIError) and method-level
    aborts that yielded nothing ("no sample produced", BudgetExhausted).
    All are operational failures worth retrying, and none of them is a graded
    model result -- when a model answers badly, call.ok is True and
    scoring.status carries the verdict.

    One caveat: BudgetExhausted can be deterministic. If a method really does
    need more than --max-calls, retrying reproduces it. The per-error
    breakdown --fix prints is there so that is visible before you spend on it.
    """
    try:
        d = config.load_json(path)
    except Exception:
        return True  # unreadable/truncated JSON is debris, not a result
    return not (d.get("call", {}) or {}).get("ok", True)


def scan_api_failures(run_tag: str, methods: "list[str]", model_slugs: "list[str]",
                      run_indices: "list[int]", qs: "list[HardQuestion]"):
    """(cells to retry as (q, method, slug, run_index), Counter of error text,
    Counter keyed by method+model)."""
    failed, reasons, by_cell = [], Counter(), Counter()
    for ri in run_indices:
        for method in methods:
            for slug in model_slugs:
                for q in qs:
                    path = result_path(run_tag, method, slug, ri, q)
                    if not (path.exists() and is_api_failure(path)):
                        continue
                    failed.append((q, method, slug, ri))
                    by_cell[(method, slug)] += 1
                    try:
                        err = (config.load_json(path).get("call", {}) or {}).get("error")
                    except Exception:
                        err = "unreadable result.json"
                    reasons[str(err)[:110]] += 1
    return failed, reasons, by_cell


def run_one(q: HardQuestion, method: str, model: config.ModelSpec, run_tag: str,
            run_index: int, pool: keys_mod.KeyPool, cfg: MethodConfig, *,
            save: bool = True, transient_retries: "int | None" = None) -> dict:
    api_key = pool.acquire()
    t0 = time.time()
    session = common.Session(
        model=model, api_key=api_key, image_path=q.image_path, max_calls=cfg.max_calls,
        transient_retries=transient_retries)
    try:
        try:
            outcome = METHODS[method](q, session, cfg)
        except common.BudgetExhausted as e:
            outcome = common.MethodResult(ok=False, error=f"BudgetExhausted: {e}")
        except Exception as e:
            # One malformed model reply must not take down a sweep of
            # thousands of cells. Record it as a failed cell with the
            # traceback so it is debuggable after the fact, and let the
            # runner's retry loop have another go at it.
            outcome = common.MethodResult(
                ok=False, error=f"{type(e).__name__}: {e}",
                extras={"traceback": traceback.format_exc()[-4000:]})
    finally:
        pool.release(api_key)

    # Graded exactly as run_hardset.run_one grades the direct baseline:
    # q.answer_format straight off the manifest, unit marks, no negative
    # marking, no QTYPE_TO_FORMAT backfill. See README.
    # Resolved, never raw -- see exam_eval/scoring.py's ANSWER-FORMAT
    # RESOLUTION block. Every method in the comparison grades the empty
    # jee_advanced answer_format the same way or the comparison is void.
    # Outside the branch: the record below needs it for failed cells too.
    fmt = scoring.resolve_answer_format(q.answer_format, q.question_type)
    if outcome.ok:
        score = scoring.score_response(outcome.graded_text, q.correct_answer,
                                       fmt, 1.0, 0.0)
    else:
        score = {"status": "api_error", "extracted_answer": None,
                 "is_correct": False, "score": 0.0}

    totals = session.totals()
    rec = {
        "_meta": {
            "fingerprint": common.fingerprint_for(model.litellm_id, method),
            "run_tag": run_tag, "method": method, "run_index": run_index,
            "model_slug": model.slug, "litellm_id": model.litellm_id,
            "uid": q.uid, "ts": time.time(), "wall_s": round(time.time() - t0, 3),
        },
        "question": {
            "uid": q.uid, "source": q.source, "exam": q.exam, "question_id": q.question_id,
            "subject": q.subject, "language": q.language, "question_type": q.question_type,
            "answer_format": q.answer_format, "graded_as_format": fmt,
            "format_policy": scoring.format_policy(),
            "correct_answer": q.correct_answer,
            "prior_failure_rate": q.failure_rate,
        },
        "call": {
            "ok": outcome.ok, "error": outcome.error,
            "prompt_tokens": totals["prompt_tokens"],
            "completion_tokens": totals["completion_tokens"],
            "latency_s": totals["latency_s"],
            "raw_finish_reason": None,
        },
        "response_text": outcome.graded_text,
        "scoring": score,
        "method": {
            "name": method,
            "calls_used": session.calls_used,
            "max_calls": cfg.max_calls,
            "config": vars(cfg),
            "trace": [vars(t) for t in session.trace],
            **outcome.extras,
        },
    }
    if save:
        config.save_json_atomic(result_path(run_tag, method, model.slug, run_index, q), rec)
    return rec


# ---------------------------------------------------------------------------
# Hybrid Vertex -> OpenRouter (paper/ablations/HYBRID_ROUTING.md, via
# exam_eval.hybrid)
# ---------------------------------------------------------------------------

# $/1M tokens on OpenRouter, for the ledger and the budget. The user's billed
# rate for Gemini 3.8 Flash (jee_eval_runner._CUSTOM_MODEL_COSTS).
OPENROUTER_PRICE = {"gemini-3.8-flash": (0.75, 3.75)}
# One cell before any has been measured: pedcot's 4.7k in / 5.1k out is
# $0.023; SelfCheck runs more calls.
PRIOR_CELL_COST_USD = 0.03


def run_hybrid(todo: list, models: dict, cfg: MethodConfig, args) -> None:
    from exam_eval import hybrid, router

    for slug, m in models.items():
        if m.provider != "vertex_gemini" or "openrouter" not in config.EXPLICIT_ROUTES.get(slug, {}):
            raise SystemExit(f"--hybrid: {slug} needs a Vertex registration and an OpenRouter route "
                             "in exam_eval.config.EXPLICIT_ROUTES")
    models_o = config.resolve_model_specs(list(models), "openrouter")
    deadline_ts = router.parse_deadline(args.deadline)
    w_v = args.workers or config.VERTEX_DEFAULT_CONCURRENCY
    or_keys = keys_mod.discover_keys("openrouter")
    pools = {router.VERTEX: keys_mod.KeyPool("vertex_gemini",
                                              [f"vertex-worker-{n}" for n in range(1, w_v + 1)])}
    if or_keys:
        pools[router.OPENROUTER] = keys_mod.KeyPool(
            "openrouter", [or_keys[n % len(or_keys)] for n in range(router.MAX_O)])
    costs: "list[float]" = []
    last_failure: dict = {}
    lock = threading.Lock()

    def key(item):
        q, method, model, ri = item
        return f"{method}|{model.slug}|run_{ri}|{q.uid}"

    def est_cost() -> float:
        with lock:
            return sum(costs) / len(costs) if costs else PRIOR_CELL_COST_USD

    def work(route, item):
        q, method, model, ri = item
        spec = model if route == router.VERTEX else models_o[model.slug]
        # Vertex: no retries past the capacity gate's own wait, so a stalled
        # cell comes back to the queue where the OpenRouter lane can take it.
        rec = run_one(q, method, spec, args.run_tag, ri, pools[route], cfg, save=False,
                      transient_retries=0 if route == router.VERTEX else None)
        c = rec["call"]
        cost = 0.0
        if route == router.OPENROUTER:
            pin, pout = OPENROUTER_PRICE.get(model.slug, (0.0, 0.0))
            cost = c["prompt_tokens"] / 1e6 * pin + c["completion_tokens"] / 1e6 * pout
        if c["ok"]:
            config.save_json_atomic(result_path(args.run_tag, method, model.slug, ri, q), rec)
            if route == router.OPENROUTER and cost:
                with lock:
                    costs.append(cost)
        else:
            with lock:
                last_failure[key(item)] = rec
        capacity_out = router.classify_error(str(c["error"])) == router.R429
        tag = rec["scoring"]["status"] if c["ok"] else ""
        return hybrid.Outcome(
            ok=c["ok"], counts_attempt=not (route == router.VERTEX and capacity_out),
            cost_usd=cost, latency_s=c["latency_s"], in_tok=c["prompt_tokens"],
            out_tok=c["completion_tokens"], error=c["error"],
            line=f"run_{ri} {method:10s} {q.exam:22s} {q.uid[:36]:36s} "
                 f"calls={rec['method']['calls_used']} {tag}")

    def on_drop(item):
        # Out of attempts: store the failure the usual way, so --fix sees it.
        q, method, model, ri = item
        with lock:
            rec = last_failure.get(key(item))
        if rec:
            config.save_json_atomic(result_path(args.run_tag, method, model.slug, ri, q), rec)

    print(f"\nhybrid: {len(todo)} cell(s), deadline {router.clock(deadline_ts)} IST, Vertex lane "
          f"{w_v} worker(s), OpenRouter lane 0-{router.MAX_O} "
          f"({', '.join(m.litellm_id for m in models_o.values())}"
          f"{'' if or_keys else '; NO OPENROUTER KEY, lane disabled'})")
    summary = hybrid.run(
        todo, consumer=router.BASELINES, key_fn=key,
        stratum_fn=lambda it: (it[1], it[0].exam), work=work, deadline_ts=deadline_ts, w_v=w_v,
        provider_v="vertex_gemini", provider_o="openrouter", openrouter_ok=bool(or_keys),
        est_cost_usd=est_cost, yield_to_seed_reviewer=False, on_drop=on_drop, log=_log,
        label="cell")
    out = RESULTS_DIR / args.run_tag / "hybrid_summary.json"
    config.save_json_atomic(out, {"methods": sorted({it[1] for it in todo}),
                                  "models": sorted(models), **summary})
    print(f"\n{summary['state']}: {summary['done_by_route']}  OpenRouter "
          f"${summary['openrouter_spend_usd']:.2f}  dropped {len(summary['dropped_after_attempts'])}  "
          f"not started {summary['not_started']}")
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(run_tag: str) -> None:
    from .aggregate import print_report
    print_report(run_tag)


def main():
    ap = argparse.ArgumentParser(
        description="Run published prompting baselines on the MathTypes hard set")
    ap.add_argument("--methods", default=",".join(METHOD_ORDER),
                    help=f"comma-separated. Known: {METHOD_ORDER}")
    # No default: these sweeps are driven model by model, and a bare
    # invocation must never fan out across the whole registry.
    ap.add_argument("--models", default=None, required=False,
                    help=f"comma-separated model slugs (REQUIRED). Known: {list(config.MODELS)}")
    ap.add_argument("--api", choices=["openrouter", "gemini"], default=None,
                    help="reroute Gemma/Gemini-family models (e.g. gemma-4-31b) through "
                         "this serving path instead of their registered default -- "
                         "gemini/<id>-it (Gemini API) or openrouter/google/<id>-it "
                         "(OpenRouter). Non-Gemma/Gemini models are unaffected.")
    ap.add_argument("--sources", default=None, help="comma-separated: exam_eval,jee_advanced")
    ap.add_argument("--exams", default=None, help='comma-separated exam filter, e.g. "jee_advanced,oxford_tmua". Cuts across --sources (five exams live inside exam_eval). Aliases: tmua, jee, cmi, ime, ita, csir.')
    ap.add_argument("--min-failure-rate", type=float, default=None)
    ap.add_argument("--run-tag", default="bl-hardset-v1")
    ap.add_argument("--num-runs", "--runs", dest="num_runs", type=int, default=3)
    ap.add_argument("--run-index", type=int, default=None)
    ap.add_argument("--jee-images", default=None,
                    help="comma-separated roots to search recursively for JEE page crops "
                         f"(default: {[str(p) for p in DEFAULT_JEE_IMAGE_ROOTS]})")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fix", action="store_true",
                     help="delete and retry only the cells whose stored result was a "
                          "failed call (call.ok == false), then continue as normal. "
                          "Wrong / unparseable / no-answer results are real results and "
                          "are never retried. Use when a run reports 'cells to run: 0' "
                          "but the results are full of errors. Pair with --dry-run to "
                          "report what would be retried without deleting anything.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the rendered prompt for the first question of each method")
    ap.add_argument("--aggregate", action="store_true", help="summarize existing results and exit")
    ap.add_argument("--retry-failed", type=int, default=3)
    ap.add_argument("--retry-delay", type=float, default=10.0)
    ap.add_argument("--max-calls", type=int, default=common.DEFAULT_MAX_CALLS,
                    help="per-question LLM call cap (default 4, matching MathTypes)")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--selfcheck-samples", type=int, default=2)
    ap.add_argument("--selfcheck-max-steps", type=int, default=5)
    ap.add_argument("--exec-timeout", type=int, default=10, help="PoT program timeout, seconds")
    ap.add_argument("--hybrid", action="store_true",
                    help="Vertex lane plus an OpenRouter lane sized to Vertex's shortfall against "
                         "--deadline, within exam_eval.router's 'baselines' budget (last in "
                         "priority). Each cell runs wholly on one route; failed cells are requeued")
    ap.add_argument("--deadline", default=None,
                    help="with --hybrid: HH:MM (next, IST), +20m / +2h, or ISO")
    ap.add_argument("--workers", type=int, default=0,
                    help="with --hybrid: Vertex lane size (default VERTEX_DEFAULT_CONCURRENCY, 8)")
    args = ap.parse_args()
    if args.hybrid and not args.deadline:
        ap.error("--hybrid needs --deadline")
    if args.hybrid and args.api:
        ap.error("--hybrid picks the route per cell; drop --api")

    if args.aggregate:
        aggregate(args.run_tag)
        return

    if not args.models:
        raise SystemExit(
            "--models is required (no default, so a bare invocation can't start a "
            f"five-model sweep). Known: {list(config.MODELS)}")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in METHODS:
            raise SystemExit(f"unknown method '{m}'. Known: {METHOD_ORDER}")
    model_slugs = [s.strip() for s in args.models.split(",") if s.strip()]
    for s in model_slugs:
        if s not in config.MODELS:
            raise SystemExit(f"unknown model '{s}'. Known: {list(config.MODELS)}")
    models = config.resolve_model_specs(model_slugs, args.api)
    if args.api:
        rerouted = {s: m.litellm_id for s, m in models.items()
                    if m.litellm_id != config.MODELS[s].litellm_id}
        if rerouted:
            print(f"--api {args.api}: rerouted {rerouted}")
        else:
            print(f"--api {args.api}: no Gemma/Gemini model among {model_slugs}; no effect")

    cfg = MethodConfig(
        max_calls=args.max_calls, max_steps=args.max_steps,
        selfcheck_samples=args.selfcheck_samples,
        selfcheck_max_steps=args.selfcheck_max_steps,
        exec_timeout_s=args.exec_timeout,
    )

    sources = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else None
    run_indices = ([args.run_index] if args.run_index is not None
                   else list(range(1, args.num_runs + 1)))
    jee_roots = ([Path(p.strip()) for p in args.jee_images.split(",") if p.strip()]
                 if args.jee_images else DEFAULT_JEE_IMAGE_ROOTS)

    exams = resolve_exams(getattr(args, "exams", None))
    qs, skipped = resolve_rows(jee_roots, sources, args.min_failure_rate, exams)
    print(f"hard set: {len(qs)} question(s) resolved")
    for k, v in skipped.most_common():
        print(f"  skipped {v:4d}  {k}")
    print("  by source:", dict(Counter(q.source for q in qs)))
    print("  by exam  :", dict(Counter(q.exam for q in qs)))
    print(f"  methods  : {methods}")
    print(f"  budget   : max {cfg.max_calls} calls/question")

    # --dry-run alone previews prompts and stops. --fix --dry-run asks a
    # different question ("what would be retried?"), answered below, so that
    # combination falls through instead of printing prompts.
    if args.dry_run and not args.fix:
        _dry_run(qs, methods, cfg)
        return

    # --fix first: these cells exist on disk, so the existence check below
    # would skip them. Deleting them is what puts them back into `todo`.
    if args.fix:
        failed_cells, reasons, by_cell = scan_api_failures(
            args.run_tag, methods, model_slugs, run_indices, qs)
        if not failed_cells:
            print("\n--fix: no failed calls found; nothing to retry.")
        else:
            print(f"\n--fix: {len(failed_cells)} cell(s) recorded a failed call:")
            for err, n in reasons.most_common(10):
                print(f"  {n:>5}  {err}")
            for (method, slug), n in sorted(by_cell.items()):
                print(f"  {method:10s} {slug:28s} {n:>5}")
            if args.dry_run:
                print("  --dry-run: nothing deleted, nothing called.")
            else:
                for q, method, slug, ri in failed_cells:
                    result_path(args.run_tag, method, slug, ri, q).unlink(missing_ok=True)
                print(f"  deleted {len(failed_cells)} failed cell(s); queued below.")
        if args.dry_run:
            return

    todo = []
    for ri in run_indices:
        for method in methods:
            for slug in model_slugs:
                for q in qs:
                    if not result_path(args.run_tag, method, slug, ri, q).exists():
                        todo.append((q, method, models[slug], ri))
    if args.limit:
        todo = todo[:args.limit]
    planned = len(qs) * len(methods) * len(model_slugs) * len(run_indices)
    print(f"\ncells to run: {len(todo)}  ({planned - len(todo)} already done)")
    if not todo:
        aggregate(args.run_tag)
        return
    if args.hybrid:
        run_hybrid(todo, models, cfg, args)
        aggregate(args.run_tag)
        return

    def execute_batch(batch):
        by_provider = defaultdict(list)
        for item in batch:
            by_provider[item[2].provider].append(item)
        pools = keys_mod.build_pools(set(by_provider))
        failed, done, total = [], 0, len(batch)
        lock = threading.Lock()
        execs = {p: ThreadPoolExecutor(max_workers=pools[p].size) for p in by_provider}
        try:
            futs = {}
            for p, items in by_provider.items():
                for q, method, model, ri in items:
                    futs[execs[p].submit(run_one, q, method, model, args.run_tag,
                                         ri, pools[p], cfg)] = (q, method, model, ri)
            for fut in as_completed(futs):
                q, method, model, ri = futs[fut]
                with lock:
                    done += 1
                    n = done
                try:
                    rec = fut.result()
                    ok = rec["call"]["ok"]
                    tag = rec["scoring"]["status"] if ok else f"API_ERROR ({rec['call']['error']})"
                    _log(f"[{n}/{total}] run_{ri} {method:10s} {model.slug:16s} "
                         f"{q.exam:22s} {q.uid[:36]:36s} calls={rec['method']['calls_used']} {tag}")
                    if not ok:
                        failed.append((q, method, model, ri))
                except Exception as e:
                    _log(f"[{n}/{total}] {method:10s} {model.slug:16s} "
                         f"{q.uid[:36]:36s} EXCEPTION: {e}")
                    failed.append((q, method, model, ri))
        finally:
            for e in execs.values():
                e.shutdown(wait=True)
        return failed

    failed = execute_batch(todo)
    for attempt in range(1, args.retry_failed + 1):
        if not failed:
            break
        _log(f"\n--- retry {attempt}/{args.retry_failed}: {len(failed)} API-error cell(s); "
             f"waiting {args.retry_delay:.0f}s ---")
        time.sleep(args.retry_delay)
        failed = execute_batch(failed)
    if failed:
        _log(f"\n{len(failed)} cell(s) still failing after {args.retry_failed} retries.")

    aggregate(args.run_tag)


# A canned reply that satisfies every method's parser: numbered steps for
# PedCoT/SelfCheck's splitter, the label/verdict summary blocks their
# checkers read, a fenced program for PoT, and a Final Answer line. Lets a
# dry run walk all the way through each pipeline so every stage's prompt is
# rendered, instead of stopping at the first call.
_DRY_REPLY = """(step 1) First, set up the integral and note the domain.

(step 2) Next, substitute u = x^2 and simplify.

(step 3) Evaluate and collect terms.

```python
import sympy
def solver():
    return sympy.Rational(3, 4)
ans = solver()
```

1. Mathematical Concepts to Apply:
- placeholder concept

2. Key Analyses for the Next Step:
- placeholder analysis

3. Mathematical Expressions to Compute:
- placeholder calculation

LABELS step 1: correct-and-aligned | correct-and-aligned | nothing-extracted
LABELS step 2: contradiction-found | correct-and-aligned | nothing-extracted
LABELS step 3: correct-and-aligned | correct-and-aligned | correct-and-aligned

CHECK step 1: Correct
CHECK step 2: Wrong
CHECK step 3: Not Sure

Final Answer: 0.75"""


def _dry_run(qs, methods, cfg) -> None:
    """Render every stage's prompt for each method without spending a call.

    This is the check that a baseline is still the published baseline --
    diff what it prints against third_party/ and, for PedCoT, against the
    paper's Table 6. A silently paraphrased prompt is the one failure mode
    that makes these numbers unciteable and that no smoke test would catch.
    """
    import uuid
    from unittest.mock import patch

    from exam_eval import llm

    q = qs[0]
    for method in methods:
        print("\n" + "=" * 78)
        print(f"DRY RUN  method={method}  uid={q.uid}  "
              f"exam={q.exam}  answer_format={q.answer_format!r}")
        print("=" * 78)
        captured = []

        def fake_call(model, messages, api_key, **kw):
            text = messages[-1]["content"]
            if isinstance(text, list):
                text = "".join(p.get("text", "") for p in text if p.get("type") == "text")
            captured.append((kw.get("temperature"), text))
            return llm.LLMCallResult(call_id=uuid.uuid4().hex[:8], ok=True,
                                     content=_DRY_REPLY)

        session = common.Session(
            model=list(config.MODELS.values())[0], api_key="dry-run",
            image_path=q.image_path, max_calls=cfg.max_calls)
        with patch.object(llm, "call_llm", fake_call):
            try:
                outcome = METHODS[method](q, session, cfg)
            except Exception as e:
                print(f"!! method raised: {type(e).__name__}: {e}")
                outcome = None

        for (temp, text), entry in zip(captured, session.trace):
            print(f"\n--- stage {entry.stage!r} "
                  f"(temperature={temp if temp is not None else 'default 0.0'}) ---")
            print(text)
        print(f"\n--- would use {session.calls_used}/{cfg.max_calls} calls ---")
        if outcome is not None:
            extras = {k: v for k, v in outcome.extras.items()
                      if k not in ("stdout", "stderr", "program", "trace")}
            print(f"    extras: {extras}")
    print("\n(no API calls made)")


if __name__ == "__main__":
    main()
