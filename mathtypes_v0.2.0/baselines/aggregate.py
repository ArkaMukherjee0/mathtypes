"""Cross-method comparison table for the MathTypes hard set.

Reads three result trees that grew separately and have three different
shapes, and normalises them into one row type:

  direct     exam_eval/results_hardset/<tag>/<model>/run_N/<source>/<uid>.json
  baselines  baselines/results_baselines/<tag>/<method>/<model>/run_N/<source>/<uid>.json
  mathtypes  eval/jee-adv-evals/results_hardset_mathtypes/<tag>/<model>/run_N/<slug>/result.json

Reports accuracy with a bootstrap CI (eval/_stats.py), and -- the column that
makes the comparison legible -- the measured mean LLM calls per question.
Budget parity between methods is a claim this table has to actually show,
not one the README asserts.

Usage (from mathtypes_v0.2.0/):
    python -m baselines.aggregate --run-tag bl-hardset-v1
    python -m baselines.aggregate --run-tag bl-hardset-v1 --by-exam
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from exam_eval import config

from .methods import METHOD_ORDER

# Display-only relabeling. Internal method names ("direct", "mathtypes")
# stay as the on-disk source of truth and the key used everywhere else
# (result paths, --methods filters); this only changes how the table
# prints. "direct" prints as "CoT" because its prompt already asks the
# model to "work through the problem rigorously, showing your reasoning"
# -- it IS zero-shot CoT, the internal name just predates this repo having
# actual CoT-family baselines to distinguish it from.
DISPLAY_LABELS = {"direct": "CoT", "mathtypes": "MT"}

REPO_ROOT = config.BASE_DIR.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results_baselines"
DIRECT_DIR = config.BASE_DIR / "exam_eval" / "results_hardset"
MATHTYPES_DIR = REPO_ROOT / "eval" / "jee-adv-evals" / "results_hardset_mathtypes"

sys.path.insert(0, str(REPO_ROOT / "eval"))
try:
    from _stats import bootstrap_ci, fmt_pct_ci
except ImportError:  # pragma: no cover - stats module is optional for a plain table
    bootstrap_ci = None

    def fmt_pct_ci(point, ci, **kw):
        return "—" if point is None else f"{point * 100:.1f}%"


class Row:
    __slots__ = ("method", "model", "run", "uid", "exam", "correct", "status", "calls")

    def __init__(self, method, model, run, uid, exam, correct, status, calls):
        self.method, self.model, self.run = method, model, run
        self.uid, self.exam = uid, exam
        self.correct, self.status, self.calls = correct, status, calls


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_baselines(run_tag: str) -> "list[Row]":
    root = RESULTS_DIR / run_tag
    rows = []
    for f in root.rglob("*.json"):
        d = _load(f)
        if not d or "scoring" not in d:
            continue
        m = d["_meta"]
        rows.append(Row(
            m.get("method", "?"), m["model_slug"], m.get("run_index", 1),
            m["uid"], d["question"]["exam"],
            bool(d["scoring"].get("is_correct")),
            d["scoring"]["status"] if d["call"].get("ok") else "api_error",
            (d.get("method") or {}).get("calls_used"),
        ))
    return rows


def load_direct(run_tag: str) -> "list[Row]":
    """The direct baseline predates the `method` block and spends exactly one
    call per question, so `calls` is hard-coded to 1 rather than read."""
    root = DIRECT_DIR / run_tag
    rows = []
    for f in root.rglob("*.json"):
        d = _load(f)
        if not d or "scoring" not in d:
            continue
        m = d["_meta"]
        rows.append(Row(
            "direct", m["model_slug"], m.get("run_index", 1), m["uid"],
            d["question"]["exam"], bool(d["scoring"].get("is_correct")),
            d["scoring"]["status"] if d["call"].get("ok") else "api_error", 1,
        ))
    return rows


def load_mathtypes(run_tag: str) -> "list[Row]":
    """Adapter for the MathTypes tree.

    Different schema: no `_meta`, the verdict lives in `graded`, the run
    number is only in the path, and the call count is `num_passes`.

    NOTE the grading asymmetry recorded in the README -- this tree was graded
    with hardset_mathtypes_runner's QTYPE_TO_FORMAT backfill, so its 35
    jee_advanced rows used a numeric-tolerance comparator while every other
    row in this table used the manifest's own (empty -> exact-string) format.
    The two are not interchangeable on those rows; the `--by-exam` view keeps
    jee_advanced separable for exactly that reason.
    """
    root = MATHTYPES_DIR / run_tag
    rows = []
    for f in root.rglob("result.json"):
        d = _load(f)
        if not d or "graded" not in d:
            continue
        try:
            rel = f.relative_to(root).parts       # <model>/run_N/<slug>/result.json
            model, run = rel[0], int(rel[1].split("_")[1])
        except Exception:
            continue
        g = d["graded"]
        rows.append(Row(
            "mathtypes", model, run, d.get("uid") or d.get("problem_id", "?"),
            d.get("exam") or d.get("source", "?"),
            bool(g.get("is_correct")), g.get("status", "?"),
            d.get("num_passes") or len(d.get("passes", [])) or None,
        ))
    return rows


def _acc(rows: "list[Row]"):
    """Accuracy over *scored* cells (API errors excluded from the denominator,
    matching run_hardset.aggregate's acc(all) column), with a bootstrap CI
    over per-question correctness."""
    scored = [r for r in rows if r.status != "api_error"]
    if not scored:
        return None, {}, 0
    vals = [1.0 if r.correct else 0.0 for r in scored]
    if bootstrap_ci is None:
        return sum(vals) / len(vals), {}, len(scored)
    point, ci = bootstrap_ci(vals)
    return point, ci, len(scored)


def _mean_calls(rows):
    vals = [r.calls for r in rows if r.calls]
    return sum(vals) / len(vals) if vals else None


def print_report(run_tag: str, by_exam: bool = False,
                 direct_tag: str = "hardset-v1", mathtypes_tag: str = "mt-hardset-pp") -> None:
    rows = load_baselines(run_tag) + load_direct(direct_tag) + load_mathtypes(mathtypes_tag)
    if not rows:
        print(f"no results found for run tag {run_tag!r}")
        return

    order = ["direct"] + METHOD_ORDER + ["mathtypes"]
    present_methods = [m for m in order if any(r.method == m for r in rows)]
    present_methods += sorted({r.method for r in rows} - set(order))
    models = sorted({r.model for r in rows})

    by_key = defaultdict(list)
    for r in rows:
        by_key[(r.method, r.model)].append(r)

    print(f"\n=== HARD SET: accuracy by method x model "
          f"(baselines={run_tag}, direct={direct_tag}, mathtypes={mathtypes_tag}) ===")
    hdr = (f"{'method':11s} {'model':40s} {'cells':>6s} {'runs':>5s} "
           f"{'acc (95% CI)':>18s} {'no_ans':>7s} {'err':>5s} {'calls/q':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for method in present_methods:
        for model in models:
            rs = by_key.get((method, model))
            if not rs:
                continue
            point, ci, n = _acc(rs)
            mc = _mean_calls(rs)
            print(f"{DISPLAY_LABELS.get(method, method):11s} {model:40s} {len(rs):6d} "
                  f"{len({r.run for r in rs}):5d} {fmt_pct_ci(point, ci):>18s} "
                  f"{sum(1 for r in rs if r.status == 'no_answer'):7d} "
                  f"{sum(1 for r in rs if r.status == 'api_error'):5d} "
                  f"{(f'{mc:.2f}' if mc else '—'):>8s}")
        print()

    # Budget parity is the load-bearing claim of this whole comparison, so
    # print it on its own rather than leaving it to be eyeballed per row.
    print("=== budget check: mean LLM calls per question, by method ===")
    for method in present_methods:
        rs = [r for r in rows if r.method == method]
        mc = _mean_calls(rs)
        cap = max((r.calls for r in rs if r.calls), default=None)
        label = DISPLAY_LABELS.get(method, method)
        print(f"  {label:11s} mean={mc:.2f}  observed_max={cap}" if mc
              else f"  {label:11s} mean=—")

    if by_exam:
        exams = sorted({r.exam for r in rows})
        # Each cell is "acc% (n)" rather than accuracy alone -- with runs
        # still landing at different rates per method/model, a bare
        # percentage on n=3 reads the same as one on n=300. The cell count
        # is what tells you whether to trust it yet.
        col_w = 16
        print("\n=== accuracy by method x exam (pooled over models); n = scored cells ===")
        hdr2 = f"{'method':11s} " + " ".join(f"{e[:col_w-2]:>{col_w}s}" for e in exams)
        print(hdr2)
        print("-" * len(hdr2))
        for method in present_methods:
            cells = []
            for exam in exams:
                rs = [r for r in rows if r.method == method and r.exam == exam]
                point, _, n = _acc(rs)
                cells.append(f"{point*100:5.1f}% (n={n})" if point is not None else "—")
            print(f"{DISPLAY_LABELS.get(method, method):11s} " + " ".join(f"{c:>{col_w}s}" for c in cells))
        print("\nNote: jee_advanced is graded with the manifest's empty answer_format "
              "(exact string match, per the JEE 2-decimal rule) for every row EXCEPT "
              "mathtypes, which backfills a numeric comparator. See README.")


def main():
    ap = argparse.ArgumentParser(description="Compare baselines, direct and MathTypes")
    ap.add_argument("--run-tag", default="bl-hardset-v1")
    ap.add_argument("--direct-tag", default="hardset-v1")
    ap.add_argument("--mathtypes-tag", default="mt-hardset-pp")
    ap.add_argument("--by-exam", action="store_true")
    args = ap.parse_args()
    print_report(args.run_tag, by_exam=args.by_exam,
                 direct_tag=args.direct_tag, mathtypes_tag=args.mathtypes_tag)


if __name__ == "__main__":
    main()
