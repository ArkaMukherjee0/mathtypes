"""Price what is LEFT of the ablation plan, from measured tokens, workings shown.

As of 2026-09-22 experiments 2, 4, 5 and 6 are done. What remains:

  - the GLM backfill: glm-5.3-flash's shipped-registry arm stopped at 79 of 105
    cells (run_3 reached 9 of 35 problems), and experiment 2's glm row is not
    paired until it is filled;
  - experiment 1, the registry-size ladder (6 rungs, JEE Advanced);
  - experiment 3, seed sensitivity (the induction loop on Oxford TMUA).

BILLING SPLIT
-------------
The reviewer (gemini-3-1-pro) now runs on Vertex AI, off the OpenRouter key,
and its spend is NOT counted in the ablation budget. It is printed separately,
as is anything else that bills to Vertex (gemini-3.8-flash, if added to the
ladder). "Counted" below means OpenRouter + Groq.

EXPERIMENT 1: THE DECOMPOSITION
-------------------------------
Every number is anchored on `mt-audited-jee-22T75Th`, the JEE Advanced run
that already exists. An arm that differs only in its registry differs, to
first order, only in the size of the registry block in the system prompt:

    prompt tokens per cell  =  passes x registry-block tokens      <- moves
                            +  everything else                     <- fixed

    input tokens  = passes x (that arm's registry-block tokens) + fixed
    output tokens = measured, unchanged
    cost          = input/1e6 x price_in  +  output/1e6 x price_out

THE BAND IS BACKTESTED, NOT ASSUMED
-----------------------------------
Experiment 2's pre-audit arm (`mt-audit-jee-preaudit`, glm + muse, 105 cells
each) is a real run on a different registry, so the decomposition can be
checked against it. Two results:

  - the INPUT side holds. Paired pass-1 prompt tokens differ between the two
    registries by 3,739 (glm) and 3,265 (muse) against 3,721 predicted by the
    chars/4 rule, so registry-block sizing is fine;
  - the "passes and output do not move" assumption does NOT. Muse went from
    1.71 to 2.52 passes per cell on the pre-audit registry, and its cost came
    in 57% over the prediction; glm 14% over.

So the band's upper edge is the worst backtest miss (rounded up), not a flat
40%, and the lower edge stays at -20%. Smaller rungs than any registry run so
far should, if anything, push the pass count further up.

EXPERIMENT 3: WHY CONFIG PRICES ARE NOT USED FOR THE ANNOTATOR
--------------------------------------------------------------
`pipeline/config.py` prices qwen3-8-max at list ($2/$6 per M) and ignores
prompt caching, which correction turns hit heavily (every turn resends the
conversation). The ledger's `litellm_cost_usd` column is cache-aware. On
2026-09-22, OpenRouter's /api/v1/key reported $254.81 of September usage on
this key; the pipeline ledger's September calls come to $298.25 at config
prices -- more than the whole bill -- and $233.14 at litellm's. So litellm's
figure is the one to price with, and config prices overstate qwen3-8-max by
about 30%.

    python cost_estimate_ablations.py                   # full breakdown
    python cost_estimate_ablations.py --summary         # totals only
    python cost_estimate_ablations.py --per-call        # add a per-call view
    python cost_estimate_ablations.py --csv out.csv     # one row per (arm, model)
    python cost_estimate_ablations.py --models glm-5.3-flash,muse-spark-1.3-contributor
    python cost_estimate_ablations.py --with-gemini     # price gemini-3.8-flash on the ladder
"""

from __future__ import annotations

import argparse
import csv as csv_mod
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "mathtypes_v0.2.0"))

import generate_prompt as gp  # noqa: E402

MT_ROOT = HERE / "results_hardset_mathtypes"
ANCHOR_TAG = "mt-audited-jee-22T75Th"
BACKTEST_TAG = "mt-audit-jee-preaudit"
BACKTEST_REGISTRY = REPO / "mathtypes_v0.2.0/registries/ablation_audit/jee_preaudit_37T48Th.json"

# (input $/1M, output $/1M, billed to, provenance)
PRICES = {
    "glm-5.3-flash": (
        0.075, 0.25, "openrouter",
        "jee_eval_runner._CUSTOM_MODEL_COSTS override -- litellm's table says "
        "$0.15/$0.50, exactly 2x what this account is billed"),
    "muse-spark-1.3-contributor": (
        0.10, 0.20, "openrouter",
        "jee_eval_runner._CUSTOM_MODEL_COSTS -- litellm knows this model only "
        "under a bare id it cannot route, so the id we call carries no price"),
    "qwen-3-6-27b": (
        0.29, 0.59, "groq",
        "ESTIMATED -- groq/qwen/qwen3.6-27b is in NEITHER litellm's table nor the "
        "override dict. Confirm before budgeting"),
    "gemini-3.8-flash": (
        0.75, 3.75, "vertex",
        "user-supplied list price; Vertex AI route (exam_eval slug "
        "gemini-3.8-flash), so it bills to the Vertex project, not OpenRouter"),
}
COUNTED_BILLING = {"openrouter", "groq"}

EXP1_ARMS = [
    ("r04", "4T/0Th", REPO / "mathtypes_v0.2.0/registries/ablation_size/jee_r04.json"),
    ("r09", "7T/2Th", REPO / "mathtypes_v0.2.0/registries/ablation_size/jee_r09.json"),
    ("r19", "10T/9Th", REPO / "mathtypes_v0.2.0/registries/ablation_size/jee_r19.json"),
    ("r33", "14T/19Th", REPO / "mathtypes_v0.2.0/registries/ablation_size/jee_r33.json"),
    ("r56", "18T/38Th", REPO / "mathtypes_v0.2.0/registries/ablation_size/jee_r56.json"),
    ("r99", "24T/75Th", REPO / "mathtypes_v0.2.0/registries/ablation_size/jee_r99.json"),
]

BACKFILL_MODEL = "glm-5.3-flash"
LOW_BAND = 0.20            # judgement: a smaller prompt, a leaner program
MIN_HIGH_BAND = 0.40       # never tighter than the old flat band
SEED_SURCHARGE = (1.2, 1.5)
SEED_REVIEWER = "gemini-3-1-pro"


def measured(tag=ANCHOR_TAG):
    """model -> dict of per-cell measurements from one run tag."""
    acc = defaultdict(lambda: [0, 0, 0, 0])  # in, out, passes, cells
    base = MT_ROOT / tag
    if not base.is_dir():
        raise SystemExit(f"run tag not found: {base}")
    for model_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for result in model_dir.glob("run_*/*/result.json"):
            data = json.loads(result.read_text(encoding="utf-8"))
            row = acc[model_dir.name]
            row[3] += 1
            for ps in data.get("passes", []):
                usage = ps.get("usage") or {}
                row[0] += usage.get("prompt_tokens", 0) or 0
                row[1] += usage.get("completion_tokens", 0) or 0
                row[2] += 1
    return {m: {"in": v[0] / v[3], "out": v[1] / v[3],
                "passes": v[2] / v[3], "cells": v[3]}
            for m, v in acc.items() if v[3]}


def registry_block_tokens(path):
    """Tokens the system prompt costs for this registry, by the 4-chars-per-token
    rule `generate_prompt.py --stats` uses. Backtested: it predicts the paired
    pass-1 prompt difference between the pre-audit and shipped registries to
    within 1% on glm and 12% on muse."""
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    return len(gp.generate_system_prompt(registry)) // 4


def arm_tokens(stats_row, sys_tokens, anchor_sys_tokens):
    """(input, output, fixed part, registry part) tokens per cell for one arm."""
    passes = stats_row["passes"]
    fixed = max(0.0, stats_row["in"] - passes * anchor_sys_tokens)
    registry_part = passes * sys_tokens
    return fixed + registry_part, stats_row["out"], fixed, registry_part


def cell_cost(model, tin, tout):
    pin, pout, _b, _n = PRICES[model]
    return tin / 1e6 * pin, tout / 1e6 * pout


def money(x):
    return f"${x:,.2f}" if x >= 0.005 else ("$0.00" if x == 0 else f"${x:.4f}")


def _hm(seconds):
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def banner(title):
    print()
    print("=" * 96)
    print(f"  {title}")
    print("=" * 96)


# ── backtest ─────────────────────────────────────────────────────────────

def backtest(models, stats, anchor_sys, quiet=False):
    """Predicted vs. measured per-cell cost on the pre-audit arm. -> {model: ratio}."""
    if not (MT_ROOT / BACKTEST_TAG).is_dir() or not BACKTEST_REGISTRY.exists():
        return {}
    actual = measured(BACKTEST_TAG)
    sys_tok = registry_block_tokens(BACKTEST_REGISTRY)
    ratios = {}
    if not quiet:
        print(f"  Arm A of experiment 2 ({BACKTEST_TAG}, registry block {sys_tok:,} tok) was")
        print("  priced by this model BEFORE it ran. Here is the prediction against the bill:")
        print()
        print(f"  {'model':28s} {'cells':>6s} {'passes pred/act':>16s} {'out/cell pred/act':>20s} "
              f"{'c/cell pred':>12s} {'c/cell act':>11s} {'miss':>7s}")
    for model in models:
        if model not in actual or model not in stats:
            continue
        tin, tout, _f, _r = arm_tokens(stats[model], sys_tok, anchor_sys)
        pred = sum(cell_cost(model, tin, tout))
        a = actual[model]
        act = sum(cell_cost(model, a["in"], a["out"]))
        ratios[model] = act / pred
        if not quiet:
            print(f"  {model:28s} {a['cells']:6d} {stats[model]['passes']:7.2f} /{a['passes']:5.2f} "
                  f"{tout:10,.0f} /{a['out']:8,.0f} {pred * 100:12.3f} {act * 100:11.3f} "
                  f"{act / pred - 1:+7.0%}")
    if not quiet and ratios:
        print()
        print("  Input sizing held; pass count did not. The worst miss sets the band's upper")
        print("  edge below, rounded up to the next 10%.")
    return ratios


def high_band(ratios):
    worst = max(ratios.values(), default=1.0) - 1
    return max(MIN_HIGH_BAND, math.ceil(worst * 10 - 1e-9) / 10)


# ── throughput ───────────────────────────────────────────────────────────

def throughput(tag=ANCHOR_TAG):
    """model -> observed seconds per cell, robust to overnight resumes.

    A result.json carries no latency, only the timestamp it was written at, so
    throughput is read off the gaps between consecutive cell completions within
    a run, with gaps more than 10x the median treated as pauses and dropped.
    It is a completion rate under whatever key pool the anchor run had. Note
    that with only the plain OPENROUTER_API_KEY set (no _1, _2, ...) the
    runner runs an OpenRouter model strictly sequentially.
    """
    import datetime
    import statistics
    base = MT_ROOT / tag
    out = {}
    for model_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        gaps, cells = [], 0
        for run_dir in sorted(model_dir.glob("run_*")):
            stamps = []
            for result in run_dir.glob("*/result.json"):
                data = json.loads(result.read_text(encoding="utf-8"))
                if data.get("timestamp"):
                    stamps.append(datetime.datetime.fromisoformat(data["timestamp"]))
            if len(stamps) < 5:
                continue
            stamps.sort()
            cells += len(stamps)
            gaps += [(b - a).total_seconds() for a, b in zip(stamps, stamps[1:])]
        if not gaps:
            continue
        median = max(statistics.median(gaps), 1.0)
        kept = [g for g in gaps if g <= 10 * median]
        out[model_dir.name] = {"s_per_cell": sum(kept) / max(len(kept), 1),
                               "median_gap_s": median, "cells": cells}
    return out


# ── experiment 3 ─────────────────────────────────────────────────────────

def induction_rows(family_book="oxford_tmua"):
    import sqlite3
    db = REPO / "mathtypes_v0.2.0" / "pipeline_state.sqlite3"
    if not db.exists():
        return None
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT l.stage, l.model_slug, COUNT(*) n, "
            "       SUM(l.prompt_tokens) tin, SUM(l.completion_tokens) tout, "
            "       SUM(l.cost_usd) list_cost, "
            "       SUM(COALESCE(l.litellm_cost_usd, l.cost_usd)) cached_cost, "
            "       SUM(l.latency_s) latency "
            "FROM llm_calls l JOIN problems p ON p.problem_id = l.problem_id "
            "WHERE p.book = ? GROUP BY l.stage, l.model_slug ORDER BY list_cost DESC",
            (family_book,)).fetchall()
        done = con.execute("SELECT COUNT(*) n FROM problems WHERE book = ? AND status = 'DONE'",
                           (family_book,)).fetchone()["n"]
    finally:
        con.close()
    return rows, done


def print_induction(family_book="oxford_tmua", quiet=False):
    """-> dict with counted (OpenRouter) and Vertex (reviewer) cost bands and hours."""
    got = induction_rows(family_book)
    if not got or not got[0] or not got[1]:
        print(f"  no induction spend recorded for {family_book}")
        return None
    rows, done = got
    low, high = SEED_SURCHARGE
    counted = sum(r["cached_cost"] for r in rows if r["model_slug"] != SEED_REVIEWER)
    counted_list = sum(r["list_cost"] for r in rows if r["model_slug"] != SEED_REVIEWER)
    vertex = sum(r["list_cost"] for r in rows if r["model_slug"] == SEED_REVIEWER)
    hours = sum(r["latency"] or 0 for r in rows) / 3600
    if not quiet:
        print(f"  Priced from the REAL {family_book} run: {done} problems DONE. Flagged and")
        print("  pending attempts are in the numerator on purpose -- you pay for those too.")
        print()
        print(f"  {'stage':9s} {'model':15s} {'billed':>10s} {'calls':>6s} {'/prob':>6s} "
              f"{'in tok':>11s} {'out tok':>10s} {'list $':>8s} {'cached $':>9s} {'$/prob':>7s}")
        for r in rows:
            vx = r["model_slug"] == SEED_REVIEWER
            use = r["list_cost"] if vx else r["cached_cost"]
            print(f"  {r['stage']:9s} {r['model_slug']:15s} {'Vertex' if vx else 'OpenRouter':>10s} "
                  f"{r['n']:6d} {r['n'] / done:6.2f} {r['tin']:11,d} {r['tout']:10,d} "
                  f"{r['list_cost']:8.2f} {r['cached_cost']:9.2f} {use / done:7.3f}")
        print()
        print(f"  counted (OpenRouter, cache-aware)  ${counted:6.2f}  = ${counted / done:.3f}/problem"
              f"   (at list prices: ${counted_list:.2f} = ${counted_list / done:.3f})")
        print(f"  reviewer (Vertex, NOT counted)     ${vertex:6.2f}  = ${vertex / done:.3f}/problem")
        print()
        print(f"  Empty-seed surcharge {low}-{high}x (judgement). The only evidence on disk: this")
        print("  run's first quartile, when its registry was youngest, cost 1.13x the run")
        print("  average -- and it started from the published seed, not an empty one. So the")
        print("  1.2x floor is supported; the 1.5x ceiling is not contradicted.")
        print()
        print(f"  {'':34s} {'counted':>17s} {'Vertex (separate)':>19s}")
        print(f"  {done} problems, paired with control   "
              f"{money(counted * low) + ' - ' + money(counted * high):>17s} "
              f"{money(vertex * low) + ' - ' + money(vertex * high):>19s}")
        print()
        print(f"  Wall clock: {hours:.1f} h of model time for the control run "
              f"({hours * 60 / done:.1f} min/problem). The loop is STRICTLY")
        print("  serial, so that sum IS the wall clock: "
              f"{_hm(hours * 3600 * low)} - {_hm(hours * 3600 * high)} with the surcharge.")
    return {"counted": (counted * low, counted * high), "vertex": (vertex * low, vertex * high),
            "hours": (hours * low, hours * high), "done": done}


# ── main ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="glm-5.3-flash,muse-spark-1.3-contributor,qwen-3-6-27b")
    ap.add_argument("--with-gemini", action="store_true",
                    help="also price gemini-3.8-flash on the ladder (Vertex-billed)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--problems", type=int, default=35)
    ap.add_argument("--summary", action="store_true", help="totals only")
    ap.add_argument("--per-call", action="store_true", help="add a per-call unit view")
    ap.add_argument("--csv", default=None, help="write one row per (arm, model)")
    ap.add_argument("--seed-family", default="oxford_tmua")
    args = ap.parse_args()
    quiet = args.summary

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.with_gemini and "gemini-3.8-flash" not in models:
        models.append("gemini-3.8-flash")
    stats = measured()
    missing = [m for m in models if m not in stats]
    if missing:
        print(f"no cells in the anchor run for: {missing} -- cannot estimate these\n")
        models = [m for m in models if m in stats]
    anchor_sys = registry_block_tokens(REPO / "mathtypes_v0.2.0/registry.json")
    n_cells = args.problems * args.runs
    arms = [(label, shape, path, registry_block_tokens(path))
            for label, shape, path in EXP1_ARMS if Path(path).exists()]
    rates = throughput()

    if not quiet:
        banner("1. PRICES  ($ per 1M tokens)")
        import textwrap
        print(f"  {'model':28s} {'in':>6s} {'out':>6s} {'billed':>10s}  provenance")
        for model in models:
            pin, pout, billed, note = PRICES[model]
            wrapped = textwrap.wrap(note, 44) or [""]
            print(f"  {model:28s} {pin:6.3f} {pout:6.3f} {billed:>10s}  {wrapped[0]}")
            for extra in wrapped[1:]:
                print(f"  {'':28s} {'':6s} {'':6s} {'':10s}  {extra}")

        banner(f"2. MEASURED PER-CELL USAGE  (anchor {ANCHOR_TAG}, registry block {anchor_sys:,} tok)")
        print("  A 'cell' is one problem solved once: 1 initial pass + up to 3 corrections.")
        print(f"  {'model':28s} {'cells':>6s} {'passes':>7s} {'in/cell':>9s} {'out/cell':>9s} "
              f"{'registry':>9s} {'fixed':>8s} {'s/cell':>7s}")
        for model in models:
            row = stats[model]
            _i, _o, fixed, reg = arm_tokens(row, anchor_sys, anchor_sys)
            spc = rates.get(model, {}).get("s_per_cell", float("nan"))
            print(f"  {model:28s} {row['cells']:6d} {row['passes']:7.2f} {row['in']:9,.0f} "
                  f"{row['out']:9,.0f} {reg:9,.0f} {fixed:8,.0f} {spc:7.0f}")

        banner("3. BACKTEST -- THIS MODEL AGAINST AN ARM THAT HAS ALREADY RUN")
    ratios = backtest(models, stats, anchor_sys, quiet=quiet)
    hi_band = high_band(ratios)

    # ── GLM backfill ──
    bf = None
    if BACKFILL_MODEL in stats:
        missing_cells = n_cells - stats[BACKFILL_MODEL]["cells"]
        ci, co = cell_cost(BACKFILL_MODEL, stats[BACKFILL_MODEL]["in"], stats[BACKFILL_MODEL]["out"])
        spc = rates.get(BACKFILL_MODEL, {}).get("s_per_cell", 0)
        bf = {"cells": missing_cells, "cost": missing_cells * (ci + co),
              "hours": missing_cells * spc / 3600}
        if not quiet:
            banner(f"4. GLM BACKFILL  ({ANCHOR_TAG}, shipped registry)")
            print(f"  {stats[BACKFILL_MODEL]['cells']} of {n_cells} cells on disk -> "
                  f"{missing_cells} to run (run_3 stopped at 9 of 35 problems).")
            print(f"  {missing_cells} cells x {(ci + co) * 100:.3f}c/cell "
                  f"(measured on this very arm) = {money(bf['cost'])}")
            print(f"  {missing_cells} cells x {spc:.0f} s/cell = {_hm(bf['hours'] * 3600)}")
            print()
            print("    python hardset_mathtypes_runner.py --exams jee --models glm-5.3-flash \\")
            print("      --num-runs 3 --max-corrections 3 --fix      # add --dry-run first")
            print()
            print("  No new tag: it resumes the default JEE tag. Its dry-run confirms 26 never-run")
            print("  cells, 0 API failures.")

    # ── experiment 1 ──
    if not quiet:
        banner("5. EXPERIMENT 1 -- COST PER CELL BY RUNG  (US cents: in / out / total)")
        top = f"  {'arm':16s} {'sysblk':>7s} "
        for model in models:
            top += f"|{model[:22]:^23s}"
        print(top)
        print("  " + "-" * (25 + 24 * len(models)))
        for label, shape, _p, sys_tok in arms:
            line = f"  {label + ' ' + shape:16s} {sys_tok:7,d} "
            for model in models:
                tin, tout, _f, _r = arm_tokens(stats[model], sys_tok, anchor_sys)
                ci, co = cell_cost(model, tin, tout)
                line += f"|{ci * 100:7.3f}{co * 100:8.3f}{(ci + co) * 100:8.3f}"
            print(line)
        print("\n  Output is constant down each column by construction; see section 3 for why")
        print("  that is the weakest assumption here.")

        banner(f"6. EXPERIMENT 1 -- ARM TOTALS  ({n_cells} cells per model per rung)")
        print(f"  {'arm':16s} " + "".join(f"{m[:16]:>18s}" for m in models) + f"{'arm total':>12s}")

    rows_for_csv = []
    by_model = defaultdict(float)
    for label, shape, _p, sys_tok in arms:
        line, arm_total = f"  {label + ' ' + shape:16s} ", 0.0
        for model in models:
            tin, tout, _f, _r = arm_tokens(stats[model], sys_tok, anchor_sys)
            ci, co = cell_cost(model, tin, tout)
            ci, co = ci * n_cells, co * n_cells
            by_model[model] += ci + co
            arm_total += ci + co
            line += f"{money(ci + co):>18s}"
            pin, pout, billed, _n = PRICES[model]
            rows_for_csv.append({
                "experiment": "1", "arm": label, "registry": shape,
                "registry_block_tokens": sys_tok, "model": model, "billed_to": billed,
                "cells": n_cells, "passes_per_cell": round(stats[model]["passes"], 3),
                "input_tokens_per_cell": round(tin), "output_tokens_per_cell": round(tout),
                "price_in_per_1m": pin, "price_out_per_1m": pout,
                "input_cost_usd": round(ci, 4), "output_cost_usd": round(co, 4),
                "total_cost_usd": round(ci + co, 4),
            })
        if not quiet:
            print(line + f"{money(arm_total):>12s}")
    counted_models = [m for m in models if PRICES[m][2] in COUNTED_BILLING]
    vertex_models = [m for m in models if PRICES[m][2] not in COUNTED_BILLING]
    exp1_counted = sum(by_model[m] for m in counted_models)
    exp1_vertex = sum(by_model[m] for m in vertex_models)
    if not quiet:
        print(f"\n  {'BY MODEL':16s} " + "".join(f"{money(by_model[m]):>18s}" for m in models))
        print(f"\n  counted (OpenRouter + Groq): {money(exp1_counted)}"
              + (f"    Vertex, separate: {money(exp1_vertex)}" if vertex_models else ""))
        print(f"  band -{LOW_BAND:.0%} / +{hi_band:.0%} (upper edge from the backtest): "
              f"{money(exp1_counted * (1 - LOW_BAND))} - {money(exp1_counted * (1 + hi_band))}")

        banner("7. EXPERIMENT 1 -- WALL CLOCK")
        print(f"  {'model':28s} {'median gap':>11s} {'s/cell':>8s} {'per rung':>10s} "
              f"{'6 rungs in series':>18s}")
        for model in models:
            if model in rates:
                spc = rates[model]["s_per_cell"]
                print(f"  {model:28s} {rates[model]['median_gap_s']:10.0f}s {spc:8.0f} "
                      f"{_hm(spc * n_cells):>10s} {_hm(spc * n_cells * len(arms)):>18s}")
        print("\n  Models run in parallel, so the slowest one is the wall clock. 'In series' is")
        print("  one invocation per rung; launching all six at once (separate tags, no shared")
        print("  state) collapses that to one rung's time, rate limits permitting.")

    slow_all = max((rates[m]["s_per_cell"] for m in models if m in rates), default=0)
    slow_noglm = max((rates[m]["s_per_cell"] for m in models
                      if m in rates and m != "glm-5.3-flash"), default=0)
    exp1_time = (slow_all * n_cells / 3600, slow_all * n_cells * len(arms) / 3600)
    exp1_time_noglm = (slow_noglm * n_cells / 3600, slow_noglm * n_cells * len(arms) / 3600)

    # ── experiment 3 ──
    if not quiet:
        banner("8. EXPERIMENT 3 -- SEED SENSITIVITY  (the induction loop)")
    seed = print_induction(args.seed_family, quiet=quiet)

    # ── grand total ──
    banner("9. WHAT IS LEFT -- TOTALS")
    print(f"  {'item':34s} {'counted: low':>13s} {'point':>9s} {'high':>9s}  {'wall clock':>16s}")
    tot = [0.0, 0.0, 0.0]
    if bf:
        print(f"  {'GLM backfill (' + str(bf['cells']) + ' cells)':34s} {money(bf['cost'] * 0.8):>13s} "
              f"{money(bf['cost']):>9s} {money(bf['cost'] * 1.2):>9s}  {_hm(bf['hours'] * 3600):>16s}")
        tot = [tot[0] + bf["cost"] * 0.8, tot[1] + bf["cost"], tot[2] + bf["cost"] * 1.2]
    e1 = (exp1_counted * (1 - LOW_BAND), exp1_counted, exp1_counted * (1 + hi_band))
    print(f"  {'1  registry size (' + str(len(arms)) + ' rungs)':34s} {money(e1[0]):>13s} "
          f"{money(e1[1]):>9s} {money(e1[2]):>9s}  "
          f"{_hm(exp1_time[0] * 3600) + ' - ' + _hm(exp1_time[1] * 3600):>16s}")
    tot = [a + b for a, b in zip(tot, e1)]
    if seed:
        s = seed["counted"]
        print(f"  {'3  seed sensitivity (annotator)':34s} {money(s[0]):>13s} "
              f"{money(sum(s) / 2):>9s} {money(s[1]):>9s}  "
              f"{_hm(seed['hours'][0] * 3600) + ' - ' + _hm(seed['hours'][1] * 3600):>16s}")
        tot = [tot[0] + s[0], tot[1] + sum(s) / 2, tot[2] + s[1]]
    print(f"  {'':34s} {'-' * 13:>13s} {'-' * 9:>9s} {'-' * 9:>9s}")
    print(f"  {'TOTAL counted (OpenRouter + Groq)':34s} {money(tot[0]):>13s} {money(tot[1]):>9s} "
          f"{money(tot[2]):>9s}")
    print()
    print("  Billed to Vertex -- NOT in the total above:")
    if seed:
        v = seed["vertex"]
        print(f"    exp 3 reviewer, gemini-3-1-pro           {money(v[0])} - {money(v[1])}"
              f"   (point {money(sum(v) / 2)}; list price, before any implicit caching)")
    if vertex_models:
        print(f"    exp 1, {', '.join(vertex_models):30s}   {money(exp1_vertex * (1 - LOW_BAND))} - "
              f"{money(exp1_vertex * (1 + hi_band))}   (point {money(exp1_vertex)})")
    print()
    print(f"  Wall clock if run concurrently: exp 3 ({_hm(seed['hours'][1] * 3600) if seed else '?'}"
          f" at most) shares no model with exp 1 or the backfill,")
    print(f"  so the schedule is set by exp 1: {_hm(exp1_time[1] * 3600)} with glm, rungs in series; "
          f"{_hm(exp1_time[0] * 3600)} with rungs in parallel;")
    print(f"  {_hm(exp1_time_noglm[1] * 3600)} / {_hm(exp1_time_noglm[0] * 3600)} without glm.")

    if args.per_call and not quiet:
        banner("10. UNIT COSTS AT THE SHIPPED REGISTRY")
        print(f"  {'model':28s} {'$/call':>10s} {'$/cell':>10s} {'$/problem':>11s} {'$/rung':>9s}")
        for model in models:
            row = stats[model]
            per_cell = sum(cell_cost(model, row["in"], row["out"]))
            print(f"  {model:28s} {per_cell / row['passes']:10.5f} {per_cell:10.5f} "
                  f"{per_cell * args.runs:11.5f} {per_cell * n_cells:9.2f}")

    estimated = [m for m in counted_models if PRICES[m][3].startswith("ESTIMATED")]
    if estimated:
        share = sum(by_model[m] for m in estimated)
        print()
        print(f"  PRICE NOT CONFIRMED for {', '.join(estimated)}: {money(share)} of experiment 1 "
              f"rests on a stand-in rate.")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv_mod.DictWriter(fh, fieldnames=list(rows_for_csv[0]))
            writer.writeheader()
            writer.writerows(rows_for_csv)
        print(f"\n  wrote {args.csv} ({len(rows_for_csv)} rows)")


if __name__ == "__main__":
    main()
