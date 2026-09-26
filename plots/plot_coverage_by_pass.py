"""Plot how formal coverage evolves across correction passes, per model, faceted by exam.

Coverage = share of a solution's steps that are deterministically SymPy-checkable
(i.e. NOT informal_step and not left UNVERIFIED) -- verifier.py's `coverage`
field, carried onto each pass by jee_eval_runner._build_pass_result.

The question this answers: does the self-correction loop push a model to
formalize harder, or does it retreat into prose the checker can't touch?

IMPORTANT -- two selection effects, both surfaced on the plot rather than
smoothed over:

  1. Only problems that did NOT converge at pass k get a pass k+1. So the
     population behind pass 4 is "problems still failing after three tries",
     not the same set as pass 1. n is annotated per point for this reason;
     a rising line at high pass numbers may be composition, not improvement.

  2. A pass that failed to COMPILE has no verification report at all, so its
     coverage is undefined rather than zero. Those passes are excluded from
     the coverage means (figure 1) and counted separately as a compile rate
     (figure 2) -- lumping them in as 0% would make a model that merely broke
     the syntax look like one that fled to informal_step, which is a
     different behavior entirely.

Usage (from eval/jee-adv-evals/):
    python plot_coverage_by_pass.py
    python plot_coverage_by_pass.py --run-tag mt-hardset-pp   # -> plots/outputs/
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
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_ROOT = HERE / "results_hardset_mathtypes"

MODEL_ORDER = ["gemma-4-31b", "qwen-3-6-27b", "nemotron-3-nano-omni-30b-a3b-reasoning"]
MODEL_LABEL = {
    "gemma-4-31b": "gemma-4-31b",
    "qwen-3-6-27b": "qwen-3-6-27b",
    "nemotron-3-nano-omni-30b-a3b-reasoning": "nemotron-reasoning",
}
# Categorical slots 1-3 of the validated reference palette (blue / orange / aqua).
MODEL_COLOR = {
    "gemma-4-31b": "#2a78d6",
    "qwen-3-6-27b": "#eb6834",
    "nemotron-3-nano-omni-30b-a3b-reasoning": "#1baf7a",
}

EXAM_ORDER = ["jee_advanced", "brazil_ime", "brazil_ita", "cmi_entrance_msc_phd", "csir_net", "oxford_tmua"]
EXAM_LABEL = {
    "jee_advanced": "JEE Advanced  (in-sample: grammar was built on these)",
    "brazil_ime": "Brazilian IME",
    "brazil_ita": "Brazilian ITA",
    "cmi_entrance_msc_phd": "CMI Entrance MSc/PhD",
    "csir_net": "CSIR-NET",
    "oxford_tmua": "Oxford TMUA",
}


def collect(results_root: Path, run_tag: str):
    """-> (coverage_by[(model, exam, pass_no)] = [cov, ...],
           compiled_by[(model, exam, pass_no)] = [0/1, ...])"""
    coverage_by = defaultdict(list)
    compiled_by = defaultdict(list)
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
                    pass_no = p.get("pass_number")
                    if not isinstance(pass_no, int):
                        continue
                    # An LLM_ERROR pass produced no program at all -- neither a
                    # compile attempt nor a coverage number. Skip entirely.
                    if p.get("verdict") == "LLM_ERROR" or ("verdict" not in p and "error" in p):
                        continue
                    compiled = "coverage" in p
                    compiled_by[(model, exam, pass_no)].append(1 if compiled else 0)
                    if compiled:
                        coverage_by[(model, exam, pass_no)].append(p["coverage"] * 100.0)
    return coverage_by, compiled_by


# Per-model vertical offsets for the n= annotations. Without staggering these,
# two models whose lines run close (IME pass 2, JEE pass 2, ITA pass 3) print
# their counts on top of each other and neither is readable.
_N_LABEL_OFFSET = {
    "gemma-4-31b": -12,
    "qwen-3-6-27b": -27,
    "nemotron-3-nano-omni-30b-a3b-reasoning": 10,
}


def _facet(ax, exam, series_by_model, ylabel, ylim, annotate_n):
    for model in MODEL_ORDER:
        pts = series_by_model.get(model, {})
        if not pts:
            continue
        xs = sorted(pts)
        ys = [pts[x][0] for x in xs]
        ns = [pts[x][1] for x in xs]
        ax.plot(xs, ys, marker="o", markersize=5.5, linewidth=2,
                color=MODEL_COLOR[model], label=MODEL_LABEL[model], zorder=3)
        if annotate_n:
            dy = _N_LABEL_OFFSET.get(model, -14)
            for x, y, n in zip(xs, ys, ns):
                ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, dy),
                            ha="center", fontsize=6.5, color=MODEL_COLOR[model], alpha=0.9,
                            zorder=4)

    ax.set_title(EXAM_LABEL.get(exam, exam), fontsize=10.5, pad=8, loc="left")
    ax.set_ylim(*ylim)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("correction pass", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def make_figure(data_by, title, subtitle, ylabel, ylim, outstem, annotate_n=True):
    sns.set_theme(style="whitegrid", font_scale=0.95)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey=True)

    for ax, exam in zip(axes.flat, EXAM_ORDER):
        series_by_model = {}
        for model in MODEL_ORDER:
            pts = {}
            for pass_no in range(1, 9):
                vals = data_by.get((model, exam, pass_no))
                if vals:
                    pts[pass_no] = (sum(vals) / len(vals), len(vals))
            if pts:
                series_by_model[model] = pts
        _facet(ax, exam, series_by_model, ylabel, ylim, annotate_n)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    if not handles:  # first facet may be empty for a model; gather from all
        seen = {}
        for ax in axes.flat:
            for h, l in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(l, h)
        labels, handles = list(seen.keys()), list(seen.values())

    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, -0.005), fontsize=10)
    fig.suptitle(title, fontsize=15, x=0.5, y=0.985, weight="semibold")
    fig.text(0.5, 0.938, subtitle, ha="center", fontsize=9.5, color="#555")
    fig.tight_layout(rect=[0, 0.045, 1, 0.925])

    for ext in ("png", "pdf"):
        path = f"{outstem}.{ext}"
        fig.savefig(path, dpi=170 if ext == "png" else None, bbox_inches="tight")
        print("wrote", path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Coverage-per-correction-pass plots")
    ap.add_argument("--run-tag", default="mt-hardset-pp")
    ap.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    ap.add_argument("--out", default=str(OUTPUTS))
    args = ap.parse_args()

    coverage_by, compiled_by = collect(Path(args.results_root), args.run_tag)
    if not coverage_by:
        raise SystemExit("no coverage data found")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    make_figure(
        coverage_by,
        "Formal coverage across correction passes",
        "mean % of steps that are SymPy-checkable, among passes that compiled  ·  "
        "n shrinks with pass number: only unconverged problems get another pass",
        "coverage (% of steps verifiable)",
        (0, 112),
        str(outdir / f"coverage_by_pass_{args.run_tag}"),
    )

    compile_rate = {k: [100.0 * sum(v) / len(v)] for k, v in compiled_by.items()}
    make_figure(
        compile_rate,
        "Compile rate across correction passes",
        "% of attempts at each pass that produced a compilable .mt program  ·  "
        "guards the coverage plot: a failed compile has no coverage, it is not 0% coverage",
        "compiled (% of attempts)",
        (0, 112),
        str(outdir / f"compile_rate_by_pass_{args.run_tag}"),
        annotate_n=False,
    )

    # console summary
    print("\nmean coverage by (exam, model, pass) -- n in brackets")
    for exam in EXAM_ORDER:
        print(f"\n{exam}")
        for model in MODEL_ORDER:
            row = []
            for pass_no in range(1, 5):
                vals = coverage_by.get((model, exam, pass_no))
                row.append(f"P{pass_no} {sum(vals)/len(vals):5.1f}% [{len(vals):3d}]" if vals else f"P{pass_no}     -      ")
            print(f"  {MODEL_LABEL[model]:22s} " + "  ".join(row))


if __name__ == "__main__":
    main()
