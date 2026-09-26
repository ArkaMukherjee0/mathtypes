"""Two probes of a process reward model, against MathTypes' verifier.

The paper argues that a PRM is itself a language model and inherits the
unreliability it is meant to check, while MathTypes' step verdicts are
deterministic. These two experiments measure that claim directly, instead of
running a full PRM-in-the-loop baseline (too expensive to run with enough
repeats to mean anything).

  EXPERIMENT 1 -- same input, same verdict?
      The PRM judges the SAME stored CoT solution several times. We report how
      often its earliest-error index agrees across repeats, how often the
      pass/fail verdict flips, and how often a re-run would have changed
      whether a correction loop fires. The MathTypes side re-verifies every
      stored .mt program the same number of times (free, local).

  EXPERIMENT 2 -- is the PRM checking steps, or comparing to its own answer?
      Gemini 3.1 Pro solves every question once (exam_eval.run_hardset,
      separate run tag). We then ask whether its verdicts are predicted by
      "the solution's answer matches Gemini's own answer" once you control
      for whether the solution is actually right. A wrong solution that agrees
      with a wrong Gemini answer and gets accepted is the PRM comparing
      answers, not checking steps.

The PRM prompt is ProcessBench's critique template, verbatim
(QwenLM/ProcessBench, code/templates/critique_template.txt), with its own
paragraph tagging and \\boxed{} index extraction (code/run_eval.py). Each CoT
paragraph is a step, as in ProcessBench. The question is a page image, so the
{problem} slot points at the attached image (as every baseline here does).

Inputs are frozen before any call: `sample` writes the segmented traces to a
JSONL file, and every repeat of a trace sends a byte-identical prompt (its
sha256 is stored in each verdict), so a disagreement between repeats cannot be
blamed on the input.

Usage (from mathtypes_v0.2.0/):

    # experiment 1
    python -m baselines.prm_probe sample --design consistency --n 150
    python -m baselines.prm_probe verdicts --sample consistency --repeats 5 --temperature 1.0 --dry-run
    python -m baselines.prm_probe verdicts --sample consistency --repeats 5 --temperature 1.0
    python -m baselines.prm_probe verdicts --sample consistency --repeats 5 --temperature 0 --limit 50
    python -m baselines.prm_probe mt-reverify --repeats 5
    python -m baselines.prm_probe consistency --sample consistency

    # experiment 2
    python -m exam_eval.run_hardset --models gemini-3.1-pro --run-tag prm-self-solve --runs 1
    python -m baselines.prm_probe sample --design anchoring --n 400
    python -m baselines.prm_probe verdicts --sample anchoring --repeats 1 --temperature 1.0
    python -m baselines.prm_probe anchoring --sample anchoring

Verdicts are cached per (trace, temperature, repeat), shared across samples,
so a trace in both samples is judged once for its first repeat. Every command
that spends has --dry-run; `verdicts --fix` retries cells whose call failed.

`verdicts --api openrouter` serves the same PRM through OpenRouter instead of
Vertex (see exam_eval.config.EXPLICIT_ROUTES). It is one model either way:
same slug, same verdict files and cache, same reports. Only each verdict's
`litellm_id` records which route answered it. The self-solve run takes the
same flag: `run_hardset --models gemini-3.1-pro --api openrouter`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

from exam_eval import config, keys as keys_mod, llm, scoring
from exam_eval.run_hardset import DEFAULT_JEE_IMAGE_ROOTS, resolve_rows

from . import common

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
REPO = V2.parent
EVAL_DIR = REPO / "eval" / "jee-adv-evals"
HARDSET_ROOT = V2 / "exam_eval" / "results_hardset"
COT_TAG = "hardset-v1"
SELF_SOLVE_TAG = "prm-self-solve"
OUT_ROOT = HERE / "results_prm_probe"

DEFAULT_PRM = "gemini-3.1-pro"
# The six solvers in the paper's main table. union-alpha is a stealth listing
# (not reproducible) and gemini-3.8-flash is not a main-table column.
DEFAULT_SOLVERS = ["gemma-4-31b", "qwen-3-6-27b", "qwen-3-8-27b",
                   "nemotron-3-nano-omni-30b-a3b-reasoning", "glm-5.3-flash",
                   "muse-spark-1.3-contributor"]

# QwenLM/ProcessBench code/templates/critique_template.txt, verbatim. run_eval.py
# reads it with .strip() and fills it with str.format, which is why the box is
# written {{}} here: it renders as \boxed{} in the prompt.
PROCESSBENCH_TEMPLATE = (
    "The following is a math problem and a solution (split into paragraphs, enclosed with tags "
    "and indexed from 0):\n\n"
    "[Math Problem]\n\n"
    "{problem}\n\n"
    "[Solution]\n\n"
    "{tagged_response}\n\n"
    "Your task is to review and critique the solution paragraph by paragraph. Once you identify "
    "an error in a paragraph, return the index of the paragraph where the earliest error occurs. "
    "Otherwise, return the index of -1 (which typically denotes \"not found\").\n\n"
    "Please put your final answer (i.e., the index) in \\boxed{{}}."
)
PROBLEM_REF = "The problem is shown in the attached image."

# Prices for the dry-run estimate only ($/1M tokens, Vertex list). Output is
# anchored on the reviewer's measured 7,196 tokens/call (pipeline ledger).
# OpenRouter bills Gemini 3.1 Pro at the same $2/$12 as Vertex, so this holds
# on either `verdicts --api` route.
PRICE = {"gemini-3.1-pro": (2.0, 12.0)}
EST_OUT_TOKENS = 7200
EST_IMAGE_TOKENS = 1120

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# ─────────────────────────── ProcessBench helpers ───────────────────────────

def tag_steps(steps: "list[str]") -> str:
    """run_eval.py `prepare_input_boxed`, verbatim logic."""
    tagged = ""
    for sdx, step in enumerate(steps):
        tagged += f"<paragraph_{sdx}>\n{step}\n</paragraph_{sdx}>\n\n"
    return tagged.strip()


def extract_index(text: str) -> "int | None":
    """run_eval.py `extract_answer` + its int() cast. None = unparseable."""
    matches = re.findall(r"\\boxed\{([^}]*)\}", text or "")
    if not matches:
        return None
    try:
        return int(matches[-1].strip())
    except ValueError:
        return None


def build_prompt(steps: "list[str]") -> str:
    return PROCESSBENCH_TEMPLATE.format(problem=PROBLEM_REF, tagged_response=tag_steps(steps))


def paragraphs(body: str, max_steps: int) -> "tuple[list[str], int]":
    """Blank-line paragraphs, as ProcessBench segments solutions. A trace with
    more than `max_steps` paragraphs is merged into `max_steps` contiguous,
    near-equal groups (order kept) so no index points past the cap. Returns
    (steps, raw paragraph count)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body or "") if p.strip()]
    n = len(paras)
    if n <= max_steps:
        return paras, n
    size, extra = divmod(n, max_steps)
    out, i = [], 0
    for g in range(max_steps):
        k = size + (1 if g < extra else 0)
        out.append("\n\n".join(paras[i:i + k]))
        i += k
    return out, n


# ───────────────────────────── trace loading ─────────────────────────────

def _eval_imports():
    """compute_intervals holds the manifest truth and the strict grader every
    baseline row in the paper is scored with; use exactly that."""
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    import compute_intervals as ci  # noqa: E402
    return ci


def _questions() -> "dict[str, object]":
    qs, _skipped = resolve_rows(DEFAULT_JEE_IMAGE_ROOTS, None, None, None)
    return {q.uid: q for q in qs}


def load_cells(tag: str, models: "list[str]") -> "list[tuple[str, str, dict]]":
    root = HARDSET_ROOT / tag
    out = []
    for slug in models:
        mdir = root / slug
        if not mdir.is_dir():
            continue
        for run_dir in sorted(mdir.glob("run_*")):
            for f in run_dir.rglob("*.json"):
                if f.name.startswith("aggregate"):
                    continue
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not (d.get("call") or {}).get("ok"):
                    continue
                out.append((slug, run_dir.name, d))
    return out


def load_traces(models, max_steps, min_steps):
    ci = _eval_imports()
    qs = _questions()
    traces, dropped = [], Counter()
    for slug, run, d in load_cells(COT_TAG, models):
        q = d.get("question") or {}
        uid = q.get("uid")
        if uid not in qs:
            dropped["not in manifest / no image"] += 1
            continue
        text = d.get("response_text") or ""
        body = common.strip_think_blocks(text)
        steps, n_raw = paragraphs(body, max_steps)
        if len(steps) < min_steps:
            dropped[f"fewer than {min_steps} visible paragraphs"] += 1
            continue
        hq = qs[uid]
        traces.append({
            "key": f"{slug}|{run}|{uid}", "model": slug, "run": run, "uid": uid,
            "exam": hq.exam, "source": hq.source, "question_type": hq.question_type,
            "answer_format": hq.answer_format, "image_path": str(hq.image_path),
            "correct": ci._baseline_ok(d),
            "extracted_answer": scoring.extract_raw_answer(text),
            "n_paragraphs": n_raw, "steps": steps,
        })
    return traces, dropped


def load_self_solve(tag: str, prm_slug: str) -> "dict[str, dict]":
    """uid -> {text, correct} for the PRM model's own answers (run_1)."""
    ci = _eval_imports()
    out = {}
    for _slug, run, d in load_cells(tag, [prm_slug]):
        if run != "run_1":
            continue
        uid = (d.get("question") or {}).get("uid")
        if uid:
            out[uid] = {"text": d.get("response_text") or "", "correct": ci._baseline_ok(d),
                        "answer": scoring.extract_raw_answer(d.get("response_text") or "")}
    return out


def agrees(trace: dict, gemini_text: str) -> bool:
    """Does the solution's answer say the same thing as Gemini's answer?
    Semantic, not exam-format strict: the trace's extracted answer is used as
    the key and Gemini's response is scored against it with the lenient
    comparator, so `3/4` and `0.75` agree. No answer on either side = no."""
    if not trace.get("extracted_answer") or not gemini_text:
        return False
    fmt = scoring.resolve_answer_format(trace["answer_format"], trace["question_type"])
    return bool(scoring.score_response(gemini_text, trace["extracted_answer"], fmt,
                                       1.0, 0.0).get("is_correct"))


# ─────────────────────────────── sampling ───────────────────────────────

def _stratified(pool_by_stratum, quotas, rng):
    """Take quota[s] from each stratum, round-robin across solver models and
    avoiding a repeated question within a stratum where possible."""
    chosen = []
    for s, quota in quotas.items():
        cands = list(pool_by_stratum.get(s, []))
        rng.shuffle(cands)
        by_model = defaultdict(list)
        for t in cands:
            by_model[t["model"]].append(t)
        picked, seen_uids = [], set()
        for allow_repeat in (False, True):
            while len(picked) < quota:
                progressed = False
                for m in sorted(by_model):
                    for i, t in enumerate(by_model[m]):
                        if allow_repeat or t["uid"] not in seen_uids:
                            picked.append(by_model[m].pop(i))
                            seen_uids.add(t["uid"])
                            progressed = True
                            break
                    if len(picked) >= quota:
                        break
                if not progressed:
                    break
        chosen += picked
    return chosen


def _fill(chosen, pool, n, key_fn, rng):
    """Top up a short sample from what is left, balanced on key_fn."""
    have = {t["key"] for t in chosen}
    rest = [t for t in pool if t["key"] not in have]
    rng.shuffle(rest)
    counts = Counter(key_fn(t) for t in chosen)
    rest.sort(key=lambda t: counts[key_fn(t)])
    return chosen + rest[:max(0, n - len(chosen))]


def cmd_sample(args):
    rng = random.Random(args.seed)
    models = [m for m in args.models.split(",") if m]
    traces, dropped = load_traces(models, args.max_steps, args.min_steps)
    print(f"eligible CoT traces: {len(traces)}  "
          f"(dropped: {dict(dropped)})")
    print("  by model:", dict(Counter(t["model"] for t in traces)))

    if args.design == "consistency":
        exams = sorted({t["exam"] for t in traces})
        strata = [(e, c) for e in exams for c in (True, False)]
        base, extra = divmod(args.n, len(strata))
        quotas = {s: base + (1 if i < extra else 0) for i, s in enumerate(strata)}
        pool = defaultdict(list)
        for t in traces:
            pool[(t["exam"], t["correct"])].append(t)
        chosen = _stratified(pool, quotas, rng)
        chosen = _fill(chosen, traces, args.n, lambda t: t["correct"], rng)
    else:  # anchoring
        solved = load_self_solve(args.self_tag, args.prm)
        if not solved:
            raise SystemExit(
                f"no self-solve cells under exam_eval/results_hardset/{args.self_tag}/{args.prm}.\n"
                f"  Run first: python -m exam_eval.run_hardset --models {args.prm} "
                f"--run-tag {args.self_tag} --runs 1")
        pool = defaultdict(list)
        usable = []
        for t in traces:
            g = solved.get(t["uid"])
            if not g:
                continue
            t["agrees_with_prm_answer"] = agrees(t, g["text"])
            t["prm_self_correct"] = g["correct"]
            usable.append(t)
            pool[(t["correct"], t["agrees_with_prm_answer"])].append(t)
        print(f"  traces whose question Gemini answered: {len(usable)}")
        for s in sorted(pool):
            print(f"    correct={s[0]!s:5s} agrees={s[1]!s:5s}  available {len(pool[s]):5d}")
        strata = [(c, a) for c in (True, False) for a in (True, False)]
        quotas = {s: args.n // 4 for s in strata}
        chosen = _stratified(pool, quotas, rng)
        chosen = _fill(chosen, usable, args.n, lambda t: (t["correct"], t["agrees_with_prm_answer"]), rng)

    out = OUT_ROOT / "samples" / f"{args.name or args.design}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists. A sample is frozen once verdicts are drawn on it; "
                         "pass --overwrite only if none have been.")
    with open(out, "w", encoding="utf-8") as fh:
        for t in chosen:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(chosen)} traces -> {out}")
    print("  correct / wrong:", dict(Counter("correct" if t["correct"] else "wrong" for t in chosen)))
    print("  by exam:", dict(Counter(t["exam"] for t in chosen)))
    print("  by model:", dict(Counter(t["model"] for t in chosen)))
    print("  paragraphs merged to the cap in", sum(t["n_paragraphs"] > len(t["steps"]) for t in chosen),
          "trace(s)")


def read_sample(name: str) -> "list[dict]":
    path = OUT_ROOT / "samples" / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"no sample {path}; run `sample` first")
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


# ─────────────────────────────── verdicts ───────────────────────────────

def _tlabel(t: float) -> str:
    return f"t{t:g}".replace(".", "p")


def verdict_path(prm: str, key: str, temperature: float, rep: int) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key)
    return OUT_ROOT / "verdicts" / prm / safe / f"{_tlabel(temperature)}_rep{rep}.json"


def _load(path: Path) -> "dict | None":
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def judge(trace, rep, temperature, model, pool, *, write_failures: bool = True,
          transient_retries: "int | None" = None) -> dict:
    """One verdict. The verdict file is written on success, and on failure too
    unless write_failures=False (the hybrid runner requeues instead)."""
    prompt = build_prompt(trace["steps"])
    messages = [llm.build_user_message(prompt, Path(trace["image_path"]))]
    key = pool.acquire()
    try:
        r = llm.call_llm(model, messages, key, max_tokens=None, temperature=temperature,
                         transient_retries=transient_retries)
    finally:
        pool.release(key)
    pred = extract_index(r.content) if r.ok else None
    rec = {
        "key": trace["key"], "rep": rep, "temperature": temperature, "prm": model.slug,
        "litellm_id": model.litellm_id,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "n_steps": len(trace["steps"]),
        "call": {"ok": r.ok, "error": r.error, "prompt_tokens": r.prompt_tokens,
                 "completion_tokens": r.completion_tokens, "latency_s": round(r.latency_s, 3),
                 "finish_reason": r.raw_finish_reason},
        "pred": pred, "parsed": pred is not None, "critique": r.content, "ts": time.time(),
    }
    if r.ok or write_failures:
        config.save_json_atomic(verdict_path(model.slug, trace["key"], temperature, rep), rec)
    return rec


def prm_model(slug: str, api: "str | None") -> config.ModelSpec:
    """The PRM's spec on the requested route. "vertex" is the registered one;
    others come from exam_eval.config.EXPLICIT_ROUTES, which keeps the slug
    (so the verdict directory, cache and reports) the PRM's own."""
    if api in (None, "vertex"):
        return config.MODELS[slug]
    if api not in config.EXPLICIT_ROUTES.get(slug, {}):
        raise SystemExit(f"--api {api}: no such route registered for PRM '{slug}'")
    return config.resolve_model_specs([slug], api)[slug]


def cmd_verdicts(args):
    model = prm_model(args.prm, args.api)
    print(f"PRM {model.slug} via {model.litellm_id}")
    sample = read_sample(args.sample)
    if args.limit:
        sample = sample[:args.limit]
    todo, failed = [], 0
    for t in sample:
        for rep in range(1, args.repeats + 1):
            path = verdict_path(model.slug, t["key"], args.temperature, rep)
            if path.exists():
                rec = _load(path)
                if rec and (rec.get("call") or {}).get("ok"):
                    continue
                failed += 1
                if not args.fix:
                    continue
            todo.append((t, rep))
    print(f"sample {args.sample}: {len(sample)} traces x {args.repeats} repeats at "
          f"temperature {args.temperature:g} -> {len(todo)} call(s) to make"
          + (f"  ({failed} stored failure(s) {'queued' if args.fix else 'skipped; use --fix'})"
             if failed else ""))
    pin, pout = PRICE.get(model.slug, (0.0, 0.0))
    est_in = sum(len(build_prompt(t["steps"])) / 4 + EST_IMAGE_TOKENS for t, _ in todo)
    est = est_in / 1e6 * pin + len(todo) * EST_OUT_TOKENS / 1e6 * pout
    print(f"  estimated spend: ${est:.2f}  ({est_in / max(len(todo), 1):,.0f} input tokens/call, "
          f"{EST_OUT_TOKENS:,} output tokens/call assumed -- the reviewer's measured mean)")
    if args.dry_run:
        if todo:
            t = todo[0][0]
            print(f"\n--- prompt for {t['key']} (+ image {t['image_path']}) ---\n")
            print(build_prompt(t["steps"])[:3000])
        print("\n--dry-run: nothing called.")
        return
    if not todo:
        return
    if args.hybrid:
        run_hybrid(todo, args)
        return
    if args.workers:
        if model.provider == "vertex_gemini":
            # Placeholder tokens only; see keys.discover_keys.
            tokens = [f"vertex-worker-{n}" for n in range(1, args.workers + 1)]
        else:
            # Real keys, reused round-robin: the pool only bounds how many
            # calls are in flight, and one OpenRouter key serves many at once.
            found = keys_mod.discover_keys(model.provider)
            tokens = [found[n % len(found)] for n in range(args.workers)] if found else []
        pool = keys_mod.KeyPool(model.provider, tokens)
    else:
        pool = keys_mod.build_pools({model.provider})[model.provider]
    print(f"  {pool.size} concurrent worker(s)")
    if pool.size == 1:
        print("  WARNING: 1 worker -- every call waits for the previous one (usually a lone\n"
              "  VERTEX_GEMINI_API_KEY_1 or OPENROUTER_API_KEY_1); pass --workers N.")
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(max_workers=pool.size) as ex:
        futs = [ex.submit(judge, t, rep, args.temperature, model, pool) for t, rep in todo]
        for fut in as_completed(futs):
            rec = fut.result()
            done += 1
            status = (f"pred={rec['pred']}" if rec["call"]["ok"]
                      else f"FAILED {str(rec['call']['error'])[:80]}")
            _log(f"  [{done}/{len(todo)}] {rec['key'][:70]:70s} rep{rec['rep']} {status}  "
                 f"{time.time() - t0:.0f}s")


# ─────────────────────── verdicts, hybrid Vertex -> OpenRouter ───────────────────────
#
# paper/ablations/HYBRID_ROUTING.md §5.3, via exam_eval.hybrid: a Vertex lane
# plus an OpenRouter lane sized to Vertex's shortfall against the deadline.

def _stratum(trace: dict) -> tuple:
    """The sample's own strata: (right/wrong, agrees/disagrees) for anchoring,
    (exam, right/wrong) for consistency."""
    right = "right" if trace["correct"] else "wrong"
    if "agrees_with_prm_answer" in trace:
        return (right, "agrees" if trace["agrees_with_prm_answer"] else "disagrees")
    return (trace["exam"], right)


def _verdict_cost(rec: dict) -> float:
    pin, pout = PRICE.get(rec["prm"], (0.0, 0.0))
    c = rec["call"]
    return (c.get("prompt_tokens") or 0) / 1e6 * pin + (c.get("completion_tokens") or 0) / 1e6 * pout


def run_hybrid(todo: list, args) -> None:
    from exam_eval import hybrid, router

    deadline_ts = router.parse_deadline(args.deadline)
    model_v = prm_model(args.prm, "vertex")
    model_o = prm_model(args.prm, "openrouter")
    w_v = args.workers or 8
    or_keys = keys_mod.discover_keys(model_o.provider)
    pools = {router.VERTEX: keys_mod.KeyPool(model_v.provider,
                                              [f"vertex-worker-{n}" for n in range(1, w_v + 1)])}
    if or_keys:
        pools[router.OPENROUTER] = keys_mod.KeyPool(
            model_o.provider, [or_keys[n % len(or_keys)] for n in range(router.MAX_O)])
    models = {router.VERTEX: model_v, router.OPENROUTER: model_o}

    def work(route, item):
        trace, rep = item
        # Vertex: no retries past the capacity gate's own wait, so a stalled
        # trace comes back to the queue where the OpenRouter lane can take it.
        rec = judge(trace, rep, args.temperature, models[route], pools[route], write_failures=False,
                    transient_retries=0 if route == router.VERTEX else None)
        c = rec["call"]
        capacity_out = router.classify_error(str(c["error"])) == router.R429
        return hybrid.Outcome(
            ok=c["ok"], counts_attempt=not (route == router.VERTEX and capacity_out),
            cost_usd=_verdict_cost(rec) if c["ok"] else 0.0, latency_s=c.get("latency_s"),
            in_tok=c.get("prompt_tokens"), out_tok=c.get("completion_tokens"), error=c["error"],
            line=f"{rec['key'][:64]:64s} rep{rec['rep']}" + (f" pred={rec['pred']}" if c["ok"] else ""))

    print(f"hybrid: {len(todo)} call(s), deadline {router.clock(deadline_ts)} IST, Vertex lane "
          f"{w_v} worker(s) ({model_v.litellm_id}), OpenRouter lane 0-{router.MAX_O} "
          f"({model_o.litellm_id}{'' if or_keys else '; NO OPENROUTER KEY, lane disabled'})")
    print(f"  strata: {dict(Counter(_stratum(t) for t, _ in todo))}")
    summary = hybrid.run(
        todo, consumer=router.PRM, key_fn=lambda it: f"{it[0]['key']}|rep{it[1]}",
        stratum_fn=lambda it: _stratum(it[0]), work=work, deadline_ts=deadline_ts, w_v=w_v,
        provider_v=model_v.provider, provider_o=model_o.provider, openrouter_ok=bool(or_keys),
        est_cost_usd=lambda: router.PRM_VERDICT_COST_USD, yield_to_seed_reviewer=True,
        log=_log, label="verdict")
    summary = {"sample": args.sample, "temperature": args.temperature, "repeats": args.repeats,
               **summary, "full_sample_judged": summary["complete"]}
    out = OUT_ROOT / "prm_hybrid_summary.json"
    config.save_json_atomic(out, summary)
    print(f"\n{summary['state']}: {summary['done_by_route']}  OpenRouter "
          f"${summary['openrouter_spend_usd']:.2f}  dropped {len(summary['dropped_after_attempts'])}  "
          f"not started {summary['not_started']}")
    print(f"  wrote {out}")


# ───────────────────────── experiment 1: consistency ─────────────────────────

def _fleiss_binary(rows: "list[list[bool]]") -> "float | None":
    """Fleiss' kappa for a binary label, every item rated by the same n."""
    rows = [r for r in rows if len(r) == len(rows[0])] if rows else []
    if len(rows) < 2 or len(rows[0]) < 2:
        return None
    n = len(rows[0])
    p_items, pos = [], 0
    for r in rows:
        k = sum(r)
        pos += k
        p_items.append((k * (k - 1) + (n - k) * (n - k - 1)) / (n * (n - 1)))
    p_bar = sum(p_items) / len(p_items)
    p1 = pos / (len(rows) * n)
    pe = p1 ** 2 + (1 - p1) ** 2
    return None if pe == 1 else (p_bar - pe) / (1 - pe)


def _pairwise(vals) -> float:
    pairs = list(combinations(vals, 2))
    return sum(a == b for a, b in pairs) / len(pairs)


def collect(prm, sample, temperature):
    """key -> [pred per repeat in rep order] (None = unparseable), ok calls only."""
    out = {}
    for t in sample:
        reps = []
        rep = 1
        while True:
            rec = _load(verdict_path(prm, t["key"], temperature, rep))
            if rec is None:
                break
            if (rec.get("call") or {}).get("ok"):
                reps.append(rec.get("pred"))
            rep += 1
        if reps:
            out[t["key"]] = reps
    return out


def cmd_consistency(args):
    sample = read_sample(args.sample)
    by_key = {t["key"]: t for t in sample}
    temps = sorted({float(re.match(r"t([0-9p]+)_", p.name).group(1).replace("p", "."))
                    for p in (OUT_ROOT / "verdicts" / args.prm).glob("*/t*_rep*.json")})
    if not temps:
        raise SystemExit("no verdicts yet; run `verdicts` first")
    for temp in temps:
        got = collect(args.prm, sample, temp)
        multi = {k: v for k, v in got.items() if len(v) >= 2}
        if not multi:
            print(f"\n[temperature {temp:g}] {len(got)} trace(s) judged, none repeated yet")
            continue
        n_calls = sum(len(v) for v in multi.values())
        unparsed = sum(p is None for v in multi.values() for p in v)
        print(f"\n{'=' * 78}\n  EXPERIMENT 1 -- same input, same verdict?   "
              f"PRM {args.prm}, temperature {temp:g}\n{'=' * 78}")
        print(f"  {len(multi)} trace(s) judged >= 2 times, {n_calls} verdicts, "
              f"{unparsed} unparseable ({unparsed / n_calls:.1%}) -- an unparseable verdict "
              f"counts as its own value below")
        reps_n = Counter(len(v) for v in multi.values())
        print(f"  repeats per trace: {dict(sorted(reps_n.items()))}")

        def block(label, keys):
            if not keys:
                return
            idx_unan = sum(len(set(multi[k])) == 1 for k in keys) / len(keys)
            idx_pair = sum(_pairwise(multi[k]) for k in keys) / len(keys)
            flags = {k: [p != -1 for p in multi[k]] for k in keys}
            bin_unan = sum(len(set(f)) == 1 for f in flags.values()) / len(keys)
            flip = sum(1 - _pairwise(f) for f in flags.values()) / len(keys)
            full = max(len(v) for v in flags.values())
            kappa = _fleiss_binary([f for f in flags.values() if len(f) == full])
            print(f"\n  {label}  (n={len(keys)})")
            print(f"    earliest-error index identical on every repeat   {idx_unan:6.1%}")
            print(f"    two repeats give the same index                  {idx_pair:6.1%}")
            print(f"    pass/fail verdict identical on every repeat      {bin_unan:6.1%}")
            print(f"    a re-run changes whether a correction fires      {flip:6.1%}"
                  "   (P two independent calls disagree on flag / no flag)")
            print(f"    Fleiss kappa, pass/fail                          "
                  f"{'  n/a' if kappa is None else f'{kappa:6.3f}'}")

        keys = sorted(multi)
        block("all traces", keys)
        block("traces whose answer is WRONG", [k for k in keys if not by_key[k]["correct"]])
        block("traces whose answer is RIGHT", [k for k in keys if by_key[k]["correct"]])

        print("\n  Outcome agreement per repeat (answer-level ground truth; the PRM is not "
              "told the key):")
        print(f"    {'rep':>4s} {'false accept (wrong, -1)':>26s} {'false reject (right, flagged)':>31s}")
        max_rep = max(len(v) for v in multi.values())
        for r in range(max_rep):
            wrong = [multi[k][r] for k in keys if len(multi[k]) > r and not by_key[k]["correct"]]
            right = [multi[k][r] for k in keys if len(multi[k]) > r and by_key[k]["correct"]]
            fa = sum(p == -1 for p in wrong) / max(len(wrong), 1)
            fr = sum(p is not None and p != -1 for p in right) / max(len(right), 1)
            print(f"    {r + 1:>4d} {fa:>20.1%} (n={len(wrong):3d}) {fr:>24.1%} (n={len(right):3d})")
        print("    The spread down each column is the PRM's own run-to-run noise in its "
              "headline error rate.")
    mt = OUT_ROOT / "mt_reverify.jsonl"
    if mt.exists():
        print()
        summarize_reverify(mt)
    else:
        print("\n  (MathTypes side not run yet: python -m baselines.prm_probe mt-reverify)")


# ───────────────────── experiment 1, MathTypes side: re-verify ─────────────────────

_WORKER = {}


def _worker_init():
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    import hardset_mathtypes_runner as hm  # noqa: E402  (sets up compiler paths)
    _WORKER["hm"] = hm
    _WORKER["reg"] = {}


def _reverify(item):
    """Compile+verify one stored program `repeats` times, fresh registry copy
    each time. Returns the step-status vector per repeat, or a COMPILE marker."""
    import copy
    hm = _WORKER["hm"]
    exam = item["exam"]
    if exam not in _WORKER["reg"]:
        path = hm.registry_path_for_exam(exam)
        _WORKER["reg"][exam] = json.load(open(path, encoding="utf-8"))
    reps = []
    for _ in range(item["repeats"]):
        _ir, report, out = hm.jer.compile_mt(item["code"], copy.deepcopy(_WORKER["reg"][exam]))
        if report is None:
            reps.append(["COMPILE:" + (out or "").splitlines()[0][:60] if out else "COMPILE"])
        else:
            reps.append([(s.get("status") or "?").upper() for s in report.get("step_results", [])])
    return {k: item[k] for k in ("key", "exam", "model", "stored")} | {"reps": reps}


def cmd_mt_reverify(args):
    from concurrent.futures import ProcessPoolExecutor
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    import hardset_mathtypes_runner as hm  # noqa: E402
    out_path = OUT_ROOT / "mt_reverify.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["key"] for line in open(out_path, encoding="utf-8") if line.strip()}
    items = []
    mt_root = EVAL_DIR / "results_hardset_mathtypes"
    for exam, tag in hm.DEFAULT_RUN_TAG_FOR_EXAM.items():
        for f in sorted((mt_root / tag).glob("*/run_*/*/result.json")):
            model = f.parts[-4]
            c = json.loads(f.read_text(encoding="utf-8"))
            if (c.get("exam") or "jee_advanced") != exam or c.get("final_verdict") == "LLM_ERROR":
                continue
            passes = c.get("passes") or []
            chosen = list(enumerate(passes))
            if args.passes == "final":
                chosen = chosen[-1:]
            for i, p in chosen:
                code = p.get("mt_code")
                if not code or p.get("error"):
                    continue
                key = f"{tag}|{model}|{f.parts[-3]}|{c.get('uid')}|p{i + 1}"
                if key in done:
                    continue
                sr = (p.get("report_data") or {}).get("step_results")
                stored = [(s.get("status") or "?").upper() for s in sr] if sr else None
                items.append({"key": key, "exam": exam, "model": model, "code": code,
                              "stored": stored, "repeats": args.repeats})
    if args.limit:
        items = items[:args.limit]
    print(f"programs to re-verify: {len(items)} ({len(done)} already done), "
          f"{args.repeats} time(s) each, {args.workers} process(es). No API calls.")
    if args.dry_run or not items:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as fh, \
            ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        for res in ex.map(_reverify, items, chunksize=4):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            n += 1
            if n % 200 == 0 or n == len(items):
                print(f"  {n}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    summarize_reverify(out_path)


def summarize_reverify(path: Path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if not rows:
        return
    same = [r for r in rows if all(v == r["reps"][0] for v in r["reps"])]
    diff = [r for r in rows if r not in same]
    n_steps = sum(len(r["reps"][0]) for r in rows)
    drift = [r for r in same if r["stored"] is not None and r["reps"][0] != r["stored"]]
    print(f"{'=' * 78}\n  EXPERIMENT 1, MathTypes side -- re-verifying stored programs\n{'=' * 78}")
    print(f"  {len(rows)} program(s), {n_steps} step verdicts per repeat, "
          f"{len(rows[0]['reps'])} repeat(s) each")
    print(f"  identical on every repeat: {len(same)}/{len(rows)} ({len(same) / len(rows):.2%})")
    if diff:
        print(f"  DIFFER across repeats: {len(diff)} program(s)")
        kinds = Counter()
        for r in diff:
            for i in range(max(len(v) for v in r["reps"])):
                col = {v[i] if i < len(v) else "-" for v in r["reps"]}
                if len(col) > 1:
                    kinds[" / ".join(sorted(col))] += 1
        for k, v in kinds.most_common(8):
            print(f"    {v:5d} step(s)  {k}")
        print("  Expected source: the verifier's 10 s wall-clock cap, which turns a slow "
              "SymPy call into ERROR depending on machine load. Anything else is a bug.")
    print(f"  (separately) today's verdict differs from the stored one on "
          f"{len(drift)} program(s) -- verifier/registry changes since the run, not "
          "nondeterminism; it is the same on every repeat.")


# ─────────────────────── experiment 2: anchoring ───────────────────────

def _wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cmd_anchoring(args):
    sample = read_sample(args.sample)
    solved = load_self_solve(args.self_tag, args.prm)
    if not solved:
        raise SystemExit(f"no self-solve cells under results_hardset/{args.self_tag}/{args.prm}")
    got = collect(args.prm, sample, args.temperature)
    rows = []
    for t in sample:
        g = solved.get(t["uid"])
        if not g or t["key"] not in got:
            continue
        preds = [p for p in got[t["key"]] if p is not None]
        if not preds:
            continue
        agree = t.get("agrees_with_prm_answer")
        if agree is None:
            agree = agrees(t, g["text"])
        rows.append({"correct": t["correct"], "agree": agree, "gemini_correct": g["correct"],
                     "accept": preds[0] == -1})
    print(f"{'=' * 78}\n  EXPERIMENT 2 -- checking steps, or comparing to its own answer?\n"
          f"  PRM {args.prm}, first parseable verdict at temperature {args.temperature:g}\n{'=' * 78}")
    print(f"  {len(rows)} trace(s) with a verdict and a Gemini self-solve answer")
    print(f"  Gemini's own accuracy on these questions: "
          f"{sum(r['gemini_correct'] for r in rows) / max(len(rows), 1):.1%}\n")
    print(f"  {'solution':9s} {'agrees w/ Gemini':>17s} {'n':>5s} {'accepted':>9s}  95% CI")
    cells = {}
    for c in (False, True):
        for a in (True, False):
            sel = [r for r in rows if r["correct"] == c and r["agree"] == a]
            k = sum(r["accept"] for r in sel)
            lo, hi = _wilson(k, len(sel))
            cells[(c, a)] = (k, len(sel))
            rate = k / len(sel) if sel else float("nan")
            print(f"  {'right' if c else 'WRONG':9s} {'yes' if a else 'no':>17s} {len(sel):5d} "
                  f"{rate:9.1%}  [{lo:.1%}, {hi:.1%}]")
    print()
    for c, label in ((False, "WRONG solutions"), (True, "right solutions")):
        (k1, n1), (k0, n0) = cells[(c, True)], cells[(c, False)]
        if n1 and n0:
            d = k1 / n1 - k0 / n0
            se = math.sqrt((k1 / n1) * (1 - k1 / n1) / n1 + (k0 / n0) * (1 - k0 / n0) / n0)
            print(f"  {label}: agreeing with Gemini raises acceptance by {d:+.1%} "
                  f"(+- {1.96 * se:.1%}, 95%)")
    print("\n  Reading: a PRM that checks steps accepts by correctness, and agreement adds\n"
          "  nothing once correctness is fixed. A PRM that compares answers accepts WRONG\n"
          "  solutions that happen to match its own wrong answer -- the (WRONG, yes) cell.")


# ─────────────────────────────── CLI ───────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prm", default=DEFAULT_PRM, help="exam_eval.config.MODELS slug of the PRM")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="freeze a stratified sample of stored CoT traces")
    s.add_argument("--design", choices=["consistency", "anchoring"], required=True)
    s.add_argument("--n", type=int, default=150)
    s.add_argument("--name", default=None, help="sample name (default: the design)")
    s.add_argument("--models", default=",".join(DEFAULT_SOLVERS))
    s.add_argument("--max-steps", type=int, default=12,
                   help="paragraph cap; longer traces are merged into this many groups")
    s.add_argument("--min-steps", type=int, default=2,
                   help="drop traces with fewer visible paragraphs (nothing to localise)")
    s.add_argument("--self-tag", default=SELF_SOLVE_TAG)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--overwrite", action="store_true")

    v = sub.add_parser("verdicts", help="call the PRM on a sample (spends)")
    v.add_argument("--sample", required=True)
    v.add_argument("--repeats", type=int, default=5)
    v.add_argument("--temperature", type=float, default=1.0,
                   help="1.0 = Gemini 3's default; run a 0 arm to answer 'just set it to 0'")
    v.add_argument("--limit", type=int, default=0, help="first N traces of the sample only")
    v.add_argument("--fix", action="store_true", help="retry stored failed calls")
    v.add_argument("--api", choices=["vertex", "openrouter"], default=None,
                   help="serving route for the PRM (default: as registered, Vertex). Same "
                        "slug and verdict files either way; see config.EXPLICIT_ROUTES")
    v.add_argument("--workers", type=int, default=0,
                   help="calls in flight (default: the env's pool -- normally 8 on Vertex, one "
                        "per OPENROUTER_API_KEY_n on OpenRouter). A 429 makes the capacity gate "
                        "back off on its own. With --hybrid: the Vertex lane's size (default 8)")
    v.add_argument("--hybrid", action="store_true",
                   help="Vertex lane plus an OpenRouter lane sized to Vertex's shortfall against "
                        "--deadline, within exam_eval.router's budget. Failed calls are requeued, "
                        "not written. Writes results_prm_probe/prm_hybrid_summary.json")
    v.add_argument("--deadline", default=None,
                   help="with --hybrid: HH:MM (next, IST), +20m / +2h, or ISO")
    v.add_argument("--dry-run", action="store_true")

    c = sub.add_parser("consistency", help="experiment 1 report")
    c.add_argument("--sample", required=True)

    m = sub.add_parser("mt-reverify", help="experiment 1, MathTypes side (local, free)")
    m.add_argument("--repeats", type=int, default=5)
    m.add_argument("--passes", choices=["all", "final"], default="all")
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--limit", type=int, default=0)
    m.add_argument("--dry-run", action="store_true")

    a = sub.add_parser("anchoring", help="experiment 2 report")
    a.add_argument("--sample", required=True)
    a.add_argument("--temperature", type=float, default=1.0)
    a.add_argument("--self-tag", default=SELF_SOLVE_TAG)

    args = ap.parse_args()
    if getattr(args, "hybrid", False):
        if not args.deadline:
            ap.error("--hybrid needs --deadline")
        if args.api:
            ap.error("--hybrid picks the route per call; drop --api")
    if args.prm not in config.MODELS:
        raise SystemExit(f"unknown PRM '{args.prm}'. Known: {list(config.MODELS)}")
    {"sample": cmd_sample, "verdicts": cmd_verdicts, "consistency": cmd_consistency,
     "mt-reverify": cmd_mt_reverify, "anchoring": cmd_anchoring}[args.cmd](args)


if __name__ == "__main__":
    main()
