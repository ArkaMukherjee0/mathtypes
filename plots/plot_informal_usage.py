"""Plot how heavily models lean on the type system's escape hatches, per exam.

Two registry types have `verify.method: "none"` -- nothing ever checks them:

  informal_step       the documented last resort ("a genuine conceptual leap
                      with no algebraic or named-rule structure at all")
  translate_to_formal reserved for turning ambiguous natural language into
                      formal math, and explicitly NOT for reading notation
                      that is already mathematical

Both are counted here, stacked, because "share of steps nothing can check" is
the honest quantity -- reporting informal_step alone would undercount the
unverifiable fraction wherever a model reaches for the other hatch instead.

Relationship to coverage (plot_coverage_by_pass.py): coverage is 1 - (these two
/ total steps), so these charts are that metric's complement, decomposed by
which hatch was used. Plotted separately because "the model went vague" and
"the model wrote unverifiable steps for some other reason" are worth telling
apart, and because the split between the two hatches is itself informative.

Usage (from eval/jee-adv-evals/):
    python plot_informal_usage.py
    python plot_informal_usage.py --run-tag mt-hardset-pp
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
import numpy as np
import seaborn as sns

from plot_coverage_by_pass import (
    EXAM_LABEL,
    EXAM_ORDER,
    MODEL_COLOR,
    MODEL_LABEL,
    MODEL_ORDER,
    _N_LABEL_OFFSET,
)

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_ROOT = HERE / "results_hardset_mathtypes"

HATCHES = ("informal_step", "translate_to_formal")


def collect(results_root: Path, run_tag: str):
    """by_pass[(model, exam, k)]  = [informal_share, ...]  (per compiled pass)
       overall[(model, exam)]     = {"informal": [...], "translate": [...], "any": [...]}"""
    by_pass = defaultdict(list)
    overall = defaultdict(lambda: {"informal": [], "translate": [], "any": []})
    max_pass_seen = 1

    root = results_root / run_tag
    if not root.is_dir():
        raise SystemExit(f"no results at {root}")

    for model in MODEL_ORDER:
        model_root = root / model
        if not model_root.is_dir():
            continue
        for run_dir in sorted(model_root.iterdir()):
            if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
                continue
            for prob_dir in run_dir.iterdir():
                rp = prob_dir / "result.json"
                if not rp.is_file():
                    continue
                try:
                    d = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                exam = d.get("exam") or ("jee_advanced" if d.get("source") == "jee_advanced" else None)
                if exam is None:
                    continue
                for p in d.get("passes", []):
                    k = p.get("pass_number")
                    report = p.get("report_data")
                    if not isinstance(k, int) or not report:
                        continue
                    steps = report.get("step_results", [])
                    if not steps:
                        continue
                    total = len(steps)
                    n_informal = sum(1 for s in steps if s.get("type") == "informal_step")
                    n_translate = sum(1 for s in steps if s.get("type") == "translate_to_formal")
                    by_pass[(model, exam, k)].append(100.0 * n_informal / total)
                    max_pass_seen = max(max_pass_seen, k)

                    o = overall[(model, exam)]
                    o["informal"].append(100.0 * n_informal / total)
                    o["translate"].append(100.0 * n_translate / total)
                    o["any"].append(100.0 * (n_informal + n_translate) / total)

    return by_pass, overall, max_pass_seen


def figure_by_pass(by_pass, max_pass, outstem):
    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey=True)
    xticks = list(range(1, max_pass + 1))

    for ax, exam in zip(axes.flat, EXAM_ORDER):
        for model in MODEL_ORDER:
            xs, ys, ns = [], [], []
            for k in xticks:
                vals = by_pass.get((model, exam, k))
                if vals:
                    xs.append(k)
                    ys.append(sum(vals) / len(vals))
                    ns.append(len(vals))
            if not xs:
                continue
            ax.plot(xs, ys, marker="o", markersize=5.5, linewidth=2,
                    color=MODEL_COLOR[model], label=MODEL_LABEL[model], zorder=3)
            dy = _N_LABEL_OFFSET.get(model, -14)
            for x, y, n in zip(xs, ys, ns):
                ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, dy),
                            ha="center", fontsize=6.5, color=MODEL_COLOR[model], alpha=0.9, zorder=4)

        ax.set_title(EXAM_LABEL.get(exam, exam), fontsize=10.5, pad=8, loc="left")
        ax.set_ylim(0, 100)
        ax.set_xticks(xticks)
        ax.set_xlabel("correction pass", fontsize=9)
        ax.set_ylabel("informal_step (% of steps)", fontsize=9)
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
    fig.suptitle("informal_step usage across correction passes", fontsize=15, x=0.5, y=0.985, weight="semibold")
    fig.text(0.5, 0.938,
             "mean % of a solution's steps typed informal_step  ·  does compiler feedback push a model toward the escape hatch?",
             ha="center", fontsize=9.5, color="#555")
    fig.tight_layout(rect=[0, 0.045, 1, 0.925])
    for ext in ("png", "pdf"):
        fig.savefig(f"{outstem}.{ext}", dpi=170 if ext == "png" else None, bbox_inches="tight")
        print("wrote", f"{outstem}.{ext}")
    plt.close(fig)


def figure_overall(overall, outstem):
    """Grouped bars per exam, each bar stacked into the two unverifiable types."""
    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, ax = plt.subplots(figsize=(14, 6.2))

    bar_w = 0.26
    x_base = np.arange(len(EXAM_ORDER))

    for mi, model in enumerate(MODEL_ORDER):
        informal_means, translate_means, labels_n = [], [], []
        for exam in EXAM_ORDER:
            o = overall.get((model, exam))
            if not o or not o["informal"]:
                informal_means.append(0.0)
                translate_means.append(0.0)
                labels_n.append(0)
            else:
                informal_means.append(sum(o["informal"]) / len(o["informal"]))
                translate_means.append(sum(o["translate"]) / len(o["translate"]))
                labels_n.append(len(o["informal"]))

        xs = x_base + (mi - 1) * bar_w
        color = MODEL_COLOR[model]
        ax.bar(xs, informal_means, bar_w * 0.92, color=color,
               label=f"{MODEL_LABEL[model]} — informal_step", zorder=3)
        ax.bar(xs, translate_means, bar_w * 0.92, bottom=informal_means, color=color,
               alpha=0.42, hatch="///", edgecolor="white", linewidth=0.6,
               label=f"{MODEL_LABEL[model]} — translate_to_formal", zorder=3)

        for x, a, b, n in zip(xs, informal_means, translate_means, labels_n):
            if not n:
                continue
            ax.annotate(f"{a + b:.0f}%", (x, a + b), textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=7.5, color="#333")
            # n goes INSIDE the bar foot, not below the axis -- below the axis it
            # lands on top of the exam tick label and neither stays readable.
            if a + b >= 10:
                ax.annotate(f"n={n}", (x, 0), textcoords="offset points", xytext=(0, 5),
                            ha="center", fontsize=6.5, color="white", alpha=0.95, zorder=5)
            else:
                ax.annotate(f"n={n}", (x, a + b), textcoords="offset points", xytext=(0, 12),
                            ha="center", fontsize=6.5, color=color, alpha=0.9, zorder=5)

    ax.set_xticks(x_base)
    ax.set_xticklabels([EXAM_LABEL.get(e, e).split("  (")[0] for e in EXAM_ORDER], fontsize=10)
    ax.set_ylabel("share of steps nothing can verify (%)", fontsize=10)
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Escape-hatch usage per exam", fontsize=15, y=0.99, weight="semibold")
    fig.text(0.5, 0.925,
             "mean share of steps typed with one of the two unverifiable types  ·  solid = informal_step, hatched = translate_to_formal",
             ha="center", fontsize=9.5, color="#555")
    fig.tight_layout(rect=[0, 0.06, 1, 0.90])
    for ext in ("png", "pdf"):
        fig.savefig(f"{outstem}.{ext}", dpi=170 if ext == "png" else None, bbox_inches="tight")
        print("wrote", f"{outstem}.{ext}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="informal_step / escape-hatch usage plots")
    ap.add_argument("--run-tag", default="mt-hardset-pp")
    ap.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    ap.add_argument("--out", default=str(OUTPUTS))
    args = ap.parse_args()

    by_pass, overall, max_pass = collect(Path(args.results_root), args.run_tag)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    figure_by_pass(by_pass, max_pass, str(outdir / f"informal_by_pass_{args.run_tag}"))
    figure_overall(overall, str(outdir / f"escape_hatch_by_exam_{args.run_tag}"))

    print("\nescape-hatch usage per exam (mean % of steps; n = compiled passes)")
    hdr = f"  {'model':22s} {'informal':>10s} {'translate':>10s} {'either':>8s} {'n':>5s}"
    for exam in EXAM_ORDER:
        print(f"\n{exam}")
        print(hdr)
        for model in MODEL_ORDER:
            o = overall.get((model, exam))
            if not o or not o["informal"]:
                print(f"  {MODEL_LABEL[model]:22s} {'-':>10s} {'-':>10s} {'-':>8s} {0:5d}")
                continue
            n = len(o["informal"])
            mi = sum(o["informal"]) / n
            mt = sum(o["translate"]) / n
            ma = sum(o["any"]) / n
            print(f"  {MODEL_LABEL[model]:22s} {mi:9.1f}% {mt:9.1f}% {ma:7.1f}% {n:5d}")


if __name__ == "__main__":
    main()
