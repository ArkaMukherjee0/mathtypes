"""Plot how ANSWER ACCURACY evolves across correction passes, per model, faceted by exam.

Companion to plot_coverage_by_pass.py. That one asks "are the steps getting more
machine-checkable"; this one asks "is the answer getting more right" -- the two
turned out to be quite separable on CSIR-NET, which is the reason to plot both.

Each pass is graded INDEPENDENTLY here, against the official answer key, reusing
hardset_mathtypes_runner's own extraction + exam_eval.scoring comparators (not a
reimplementation) -- so a point on these axes means the same thing as the
headline `graded` number, just evaluated per pass instead of once at the end.
This is only possible because verify_annotation now carries `claimed_result`
onto every step of its report; cells written before that fix cannot be graded
per-pass and are skipped with a warning.

Two figures, two different questions:

  1. PER-PASS accuracy -- of the attempts made at pass k, what share were right?
     Carries a hard selection effect: a problem that converges at pass 1 leaves
     the loop, so pass 2+ is measured on the residue that already failed once.
     Later passes are a strictly harder population; the line falling is expected
     and does not by itself mean corrections hurt.

  2. CUMULATIVE convergence -- of ALL problems, what share had produced a
     correct answer by pass k. Fixed denominator, monotone, no selection
     effect: this is the one that answers "what is the correction loop actually
     buying us?". It is an upper bound on the final graded score, since a later
     pass can overwrite a correct answer with a wrong one.

Usage (from eval/jee-adv-evals/):
    python plot_accuracy_by_pass.py
    python plot_accuracy_by_pass.py --run-tags mt-hardset-pp
"""

from __future__ import annotations

# These scripts live in full-ape/plots/ but read the eval trees and reuse the
# eval code (hardset_mathtypes_runner's extraction, compute_intervals'
# comparators and bootstrap) rather than reimplementing any of it -- a plot that
# computes accuracy its own way will eventually disagree with the tables it sits
# beside. So the eval directory goes on the path here.
import sys as _sys
from pathlib import Path as _Path
_EVAL_DIR = _Path(__file__).resolve().parent.parent / "eval" / "jee-adv-evals"
if str(_EVAL_DIR) not in _sys.path:
    _sys.path.insert(0, str(_EVAL_DIR))

OUTPUTS = _Path(__file__).resolve().parent / "outputs"

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import ablations
from plot_coverage_by_pass import EXAM_LABEL, EXAM_ORDER

# The post-audit model set, as in paper/ablations/correction_budget_*.pdf:
# union-alpha is left out there too.
MODEL_ORDER = [m for m in ablations.MODEL_LABEL if m not in ablations.FIGURE_EXCLUDE]
MODEL_LABEL = ablations.MODEL_LABEL
MODEL_COLOR = ablations.MODEL_COLOR
_N_LABEL_OFFSET = {}



def collect(tags):
    """per_pass[(model, exam, k)] = [0/1 ...], cumulative likewise.

    Graded by ablations.correction_budget, the same code that draws
    paper/ablations/correction_budget_*.pdf and feeds compute_intervals'
    "MathTypes best pass" row, so the three cannot disagree."""
    rows = ablations.load_mathtypes(tags)
    per_pass, cumul, _cov, maxk, ungradeable, _unmatched, _ = ablations.correction_budget(rows)
    return per_pass, cumul, maxk, ungradeable


def make_figure(data_by, title, subtitle, ylabel, outstem, max_pass, annotate_n=True):
    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey=True)
    xticks = list(range(1, max_pass + 1))

    for ax, exam in zip(axes.flat, EXAM_ORDER):
        for model in MODEL_ORDER:
            xs, ys, ns = [], [], []
            for k in xticks:
                vals = data_by.get((model, exam, k))
                if vals:
                    xs.append(k)
                    ys.append(100.0 * sum(vals) / len(vals))
                    ns.append(len(vals))
            if not xs:
                continue
            ax.plot(xs, ys, marker="o", markersize=5.5, linewidth=2,
                    color=MODEL_COLOR[model], label=MODEL_LABEL[model], zorder=3)
            if annotate_n:
                dy = _N_LABEL_OFFSET.get(model, -14)
                for x, y, n in zip(xs, ys, ns):
                    ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, dy),
                                ha="center", fontsize=6.5, color=MODEL_COLOR[model],
                                alpha=0.9, zorder=4)

        ax.set_title(EXAM_LABEL.get(exam, exam), fontsize=10.5, pad=8, loc="left")
        ax.set_ylim(0, 112)
        ax.set_xticks(xticks)
        ax.set_xlabel("correction pass", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=0.25, linewidth=0.7)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    seen = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center",
               ncol=len(seen), frameon=False, bbox_to_anchor=(0.5, -0.005), fontsize=10)
    # No figure title or subtitle: the paper caption carries them.
    fig.tight_layout(rect=[0, 0.045, 1, 1])

    for ext in ("png", "pdf"):
        path = f"{outstem}.{ext}"
        fig.savefig(path, dpi=170 if ext == "png" else None, bbox_inches="tight")
        print("wrote", path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Accuracy-per-correction-pass plots")
    ap.add_argument("--run-tags", default=",".join(ablations.AUDITED_TAGS),
                    help="comma-separated MathTypes run tags (default: post-audit)")
    ap.add_argument("--out", default=str(OUTPUTS))
    args = ap.parse_args()

    tags = [t for t in args.run_tags.split(",") if t]
    per_pass, cumulative, max_pass, ungradeable = collect(tags)
    stem = "post_audit" if tags == list(ablations.AUDITED_TAGS) else "_".join(tags)
    if ungradeable:
        print(f"note: {ungradeable} cell(s) produced no gradeable answer on any pass "
              f"(compile/LLM failures, or written before the claimed_result fix)")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    make_figure(
        per_pass,
        "Answer accuracy at each correction pass",
        "% of attempts AT pass k that were right  ·  selection effect: problems that converge leave the loop, "
        "so pass 2+ is the residue that already failed",
        "correct (% of attempts at that pass)",
        str(outdir / f"accuracy_by_pass_{stem}"),
        max_pass,
    )

    make_figure(
        cumulative,
        "Cumulative convergence: solved by pass k",
        "% of ALL problems with a correct answer by pass k  ·  fixed denominator, no selection effect  ·  "
        "upper bound on the final score (a later pass can overwrite a right answer)",
        "solved by this pass (% of problems)",
        str(outdir / f"cumulative_solved_by_pass_{stem}"),
        max_pass,
        annotate_n=False,
    )

    print("\nper-pass accuracy -- n in brackets")
    for exam in EXAM_ORDER:
        print(f"\n{exam}")
        for model in MODEL_ORDER:
            cells = []
            for k in range(1, max_pass + 1):
                vals = per_pass.get((model, exam, k))
                cells.append(f"P{k} {100*sum(vals)/len(vals):5.1f}% [{len(vals):3d}]" if vals else f"P{k}     -      ")
            print(f"  {MODEL_LABEL[model]:22s} " + "  ".join(cells))

    print("\ncumulative solved-by-pass (all problems)")
    for exam in EXAM_ORDER:
        print(f"\n{exam}")
        for model in MODEL_ORDER:
            cells = []
            for k in range(1, max_pass + 1):
                vals = cumulative.get((model, exam, k))
                cells.append(f"P{k} {100*sum(vals)/len(vals):5.1f}% [{len(vals):3d}]" if vals else f"P{k}     -      ")
            print(f"  {MODEL_LABEL[model]:22s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
