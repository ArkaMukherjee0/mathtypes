"""Cost/performance Pareto: pooled accuracy against tokens spent per question.

Accuracy alone cannot say what a right answer COSTS. Every method here may
spend up to 4 LLM calls per question -- the baselines through
common.Session(max_calls), MathTypes through its correction loop -- so a method
that buys accuracy by spending several times the tokens should have to show
that on the same axes.

    x  mean total tokens per question, LOG scale (the range is ~30x, so a
       linear axis would pile every cheap method into one column)
    y  pooled graded accuracy across every exam, taken from
       compute_intervals.pooled_accuracy_rows -- the same number the pooled
       table prints, not a second computation of it

MathTypes is one point per model: its dropped-header run where the model has
one, its production run otherwise (see collect). Say so in the caption.

Read it as: up is better, LEFT is better. A point is on the frontier when
nothing is both cheaper and better, and the dotted line joins those points.
The shaded region is the quadrant bounded by the cheapest frontier point's
cost and the best frontier point's accuracy: everything inside it is a
defensible choice, everything below-right of it is dominated.

Every point is directly labelled. That is not decoration -- six categorical
hues on a scatter put every pair adjacent, and the validated palette clears
the all-pairs floors only in the 6-8 CVD band, which is legal *only* with
secondary encoding. The labels are that encoding, so identity never rests on
colour alone.

A cell is plotted only when it has both an accuracy (>= half the questions of
each exam it covers, per MIN_QUESTION_COVERAGE) and token data. `exams=` in the
legend matters: a row covering 2 exams and one covering 6 are not the same
measurement, and a model run only on the exams it is good at will sit too high.

Usage (from eval/jee-adv-evals/):
    python plot_token_pareto.py
    python plot_token_pareto.py --min-exams 6      # only fully-covered cells
    python plot_token_pareto.py --per-correct      # x = tokens per CORRECT answer
    python plot_token_pareto.py --basis completion # x = completion tokens only

Writes PNG + PDF to full-ape/plots/outputs/ (working copy) and
full-ape/plots/outputs_pub/ (publication copy: no header, white background,
larger fonts) on every run.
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
# Publication copies: same data, no header text, pure white background, larger
# fonts -- this figure gets shrunk to column width in the paper, and text that
# reads fine at native size turns to mush at that scale unless it starts big.
OUTPUTS_PUB = _Path(__file__).resolve().parent / "outputs_pub"

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import compute_intervals as ci

# Six slots of the reference categorical palette, chosen as the subset that
# PASSES the all-pairs validator (scatter puts every pair adjacent, so the
# default adjacent-only order does not apply):
#   node scripts/validate_palette.js "#2a78d6,#1baf7a,#eda100,#e87ba4,#008300,#4a3aa7" \
#        --mode light --pairs all
#   -> lightness PASS, chroma PASS, normal-vision floor PASS (15.6 >= 15),
#      CVD WARN 6.1 (legal in the 6-8 band with secondary encoding = the
#      direct labels below), contrast WARN (same relief).
METHOD_COLOR = {
    "CoT": "#2a78d6",        # blue
    "PoT": "#1baf7a",        # aqua
    "PS": "#eda100",         # yellow
    "PedCoT": "#e87ba4",     # magenta
    "SelfCheck": "#008300",  # green
    "SymCode": "#9a5b2e",    # brown (added for the SymCode baseline; not in the CVD check above)
    "MathTypes": "#4a3aa7",   # violet; dropped-header run where a model has one (see collect)
}

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8985"
QUADRANT = "#1baf7a"

SHORT_MODEL = {
    "gemma-4-31b": "Gemma 4 31B",
    "qwen-3-6-27b": "Qwen 3.6",
    "qwen-3-8-27b": "Qwen 3.8",
    "nemotron-3-nano-omni-30b-a3b-reasoning": "Nemotron 3",
    "glm-5.3-flash": "GLM 5.3",
    "muse-spark-1.3-contributor": "Muse Spark 1.3",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
}

# union-alpha ("Pareto 26.9") is retired and no longer run -- excluded from
# this plot's data entirely rather than just hidden, so it can't reappear via
# a stale label mapping.
EXCLUDED_MODELS = {"union-alpha"}

# Two renders per run: the working copy (outputs/) and the publication copy
# (outputs_pub/). Same points, no header text in either -- the pub copy is
# just styled to survive being shrunk to column width in the paper.
#   font_scale       -- the per-point data labels (annotate calls). Capped at
#                        1.55 (see plot_token_pareto docs/history): past that
#                        the greedy collision-avoidance starts dropping labels
#                        faster than it gains legibility.
#   axis_font_scale  -- xlabel/ylabel/ticks/legend. Not bottlenecked by label
#                        collision, so it can go bigger independently -- these
#                        are the "how do I read this chart at all" text.
STYLES = {
    "dev": {"out_dir": OUTPUTS, "facecolor": SURFACE, "font_scale": 1.0, "axis_font_scale": 1.0},
    "pub": {"out_dir": OUTPUTS_PUB, "facecolor": "#ffffff", "font_scale": 1.55, "axis_font_scale": 2.2},
}


def pareto_front(points):
    """Points not dominated on (low x, high y). Returned left to right."""
    front = []
    for p in sorted(points, key=lambda d: (d["x"], -d["y"])):
        if not front or p["y"] > front[-1]["y"]:
            front.append(p)
    return front


def _usable(a, cells, args):
    return bool(cells) and a["exams"] >= args.min_exams and len(cells) >= args.min_cells


def collect(args):
    exams = ci.EXAMS
    acc = ci.pooled_accuracy_rows(exams, B=args.bootstrap)
    tok = ci._token_rows(exams)
    # One MathTypes point per model: the dropped-header run where that model
    # has one that clears the filters, the production run otherwise. Chosen per
    # model, never mixed per exam, so a point is always one run's variant.
    # Either way it plots cumulative accuracy (correct at any correction pass,
    # the k=4 point of correction_budget_cumulative.pdf) read from that
    # variant's own tags, over the exams its final-answer row covers. That is
    # an upper bound, so it sits higher than the baselines' final-answer points.
    for (method, model), a in list(acc.items()):
        if method != ci.NOHEADER_LABEL:
            continue
        del acc[(method, model)]
        cells = tok.pop((method, model), None) or []
        if not _usable(a, cells, args):
            continue
        acc[("MathTypes", model)] = dict(a, variant="dropped header")
        tok[("MathTypes", model)] = cells
    for (method, model), a in list(acc.items()):
        if method != "MathTypes":
            continue
        variant = a.get("variant", "production")
        _label, tags = ci.CUMUL_FOR[ci.NOHEADER_LABEL if variant == "dropped header" else "MathTypes"]
        cp = ci.cumulative_pooled(model, a["exam_list"], B=args.bootstrap, tags=tags)
        acc[(method, model)] = dict(a, variant=variant,
                                    **({"acc": cp["acc"], "se": cp["se"]} if cp else {}))

    points = []
    for (method, model), a in acc.items():
        if model in EXCLUDED_MODELS:
            continue
        cells = tok.get((method, model)) or []
        if not _usable(a, cells, args):
            continue
        spent = sum(c[args.basis] for c in cells)
        ncorrect = sum(1 for c in cells if c["ok"])
        if args.per_correct:
            if not ncorrect:
                continue
            x = spent / ncorrect
        else:
            x = spent / len(cells)
        points.append({
            "method": method, "model": model, "x": x, "y": a["acc"] * 100,
            "se": a["se"] * 100, "exams": a["exams"], "calls": sum(c["calls"] for c in cells) / len(cells),
            "label": f"{SHORT_MODEL.get(model, model)}", "variant": a.get("variant", ""),
        })
    return points


def _place_labels(ax, fig, points, front, font_scale=1.0):
    """Direct-label every point, greedily choosing an offset that does not
    collide with a label already placed or with any marker.

    The labels are load-bearing, not decoration: six categorical hues on a
    scatter put every pair adjacent, and the palette clears the all-pairs
    floors only in the 6-8 CVD band, which is legal ONLY with secondary
    encoding. If a label is unplaceable it is dropped rather than left
    overlapping -- an unreadable label is worse than none, and the table view
    (`--metric tokens`) carries the same numbers.

    font_scale also widens the candidate offsets and marker clearance --
    bigger text needs more room to dodge into, or it just collides sooner and
    gets dropped instead of actually reading larger.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    marker_boxes = []
    for p in points:
        x, y = ax.transData.transform((p["x"], p["y"]))
        r = (11 if p in front else 9) * font_scale
        marker_boxes.append(matplotlib.transforms.Bbox.from_bounds(
            x - r, y - r, 2 * r, 2 * r))
    # Axis labels/ticks are obstacles too -- at larger font sizes a leftward
    # label on a point near the left edge reaches past the axes into the
    # y-axis title (e.g. "Gemma 4 31B (PS)" onto "...accuracy (%)"), and
    # nothing above catches that because it isn't a marker or another label.
    marker_boxes.append(ax.yaxis.label.get_window_extent(renderer))
    marker_boxes.append(ax.xaxis.label.get_window_extent(renderer))
    marker_boxes += [t.get_window_extent(renderer) for t in ax.get_yticklabels()]
    marker_boxes += [t.get_window_extent(renderer) for t in ax.get_xticklabels()]

    CANDIDATES = [(12, 4), (12, -12), (-12, 4), (-12, -12), (12, 14), (-12, 14),
                  (0, 16), (0, -20), (22, 0), (-22, 0), (12, 26), (-12, 26),
                  (12, -26), (-12, -26), (30, 10), (-30, 10), (30, -14),
                  (-30, -14), (0, 30), (0, -32), (40, 0), (-40, 0)]
    CANDIDATES = [(dx * font_scale, dy * font_scale) for dx, dy in CANDIDATES]
    placed, dropped = [], 0
    # Frontier first, then by accuracy: the points a reader looks for get the
    # good positions, and anything dropped is a dominated point.
    for p in sorted(points, key=lambda d: (d not in front, -d["y"])):
        on_front = p in front
        ann = ax.annotate(f"{p['label']} ({p['method']})", (p["x"], p["y"]),
                          xytext=(12, 4), textcoords="offset points",
                          fontsize=8.4 * font_scale,
                          color=INK if on_front else INK_2,
                          fontweight="bold" if on_front else "normal",
                          ha="left", zorder=6)
        for dx, dy in CANDIDATES:
            ann.set_ha("right" if dx < 0 else "left")
            ann.xyann = (dx, dy)
            bb = ann.get_window_extent(renderer).expanded(1.04, 1.18)
            if any(bb.overlaps(o) for o in placed):
                continue
            if any(bb.overlaps(mb) for mb in marker_boxes):
                continue
            placed.append(bb)
            break
        else:
            ann.remove()
            dropped += 1
    return dropped


def draw(points, args, style):
    face = style["facecolor"]
    fs = style["font_scale"]
    axis_fs = style["axis_font_scale"]
    front = pareto_front(points)
    fig, ax = plt.subplots(figsize=(15.0, 9.0))
    fig.patch.set_facecolor(face)
    ax.set_facecolor(face)
    ax.set_xscale("log")

    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    ax.set_xlim(min(xs) * 0.62, max(xs) * 2.4)
    ax.set_ylim(min(ys) - 6, max(ys) + 9)

    # The attractive quadrant: cheaper than the median AND better than the
    # median. Medians rather than the frontier's own extremes, because a
    # frontier-bounded box degenerates -- the cheapest and the best point are
    # both ON the frontier, so the box then covers the entire chart and says
    # nothing. With medians it always marks a real upper-left quarter.
    med_x = sorted(xs)[len(xs) // 2]
    med_y = sorted(ys)[len(ys) // 2]
    ax.axvspan(ax.get_xlim()[0], med_x, ymin=0, ymax=1,
               color=QUADRANT, alpha=0.06, lw=0, zorder=0)
    ax.axhspan(med_y, ax.get_ylim()[1], color=QUADRANT, alpha=0.06, lw=0, zorder=0)
    ax.axvline(med_x, color=QUADRANT, lw=1, ls="--", alpha=0.45, zorder=1)
    ax.axhline(med_y, color=QUADRANT, lw=1, ls="--", alpha=0.45, zorder=1)

    if len(front) > 1:
        ax.plot([p["x"] for p in front], [p["y"] for p in front],
                ls=":", lw=2, color=INK_2, zorder=2)

    for p in points:
        on_front = p in front
        ax.scatter(p["x"], p["y"], s=200 if on_front else 120,
                   color=METHOD_COLOR[p["method"]],
                   edgecolors=face, linewidths=2,
                   zorder=5 if on_front else 4)

    basis_word = {"total": "Tokens", "completion": "Completion tokens",
                  "prompt": "Prompt tokens"}[args.basis]
    ax.set_xlabel(f"{basis_word} per correct answer (log scale)" if args.per_correct
                  else f"Mean {basis_word.lower()} per question (log scale)",
                  fontsize=11 * axis_fs, color=INK, labelpad=10 * axis_fs)
    ax.set_ylabel("Pooled graded accuracy (%)", fontsize=11 * axis_fs, color=INK, labelpad=10 * axis_fs)
    # No title/subtitle by design: this figure is embedded in the paper at
    # column width, and a wordy header just turns into illegible mush at that
    # scale (see the Sept 2026 Figure 1 crop) -- the caption carries that text
    # instead.

    ax.grid(True, which="major", ls="-", lw=0.6, color="#e6e5e1", zorder=1)
    ax.grid(True, which="minor", ls="-", lw=0.4, color="#f3f2ef", zorder=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d8d7d3")
    ax.tick_params(colors=INK_2, labelsize=9 * axis_fs)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v/1000:,.0f}k" if v >= 1000 else f"{v:,.0f}"))

    handles = [Line2D([], [], marker="o", ls="", markersize=9 * axis_fs,
                      markerfacecolor=METHOD_COLOR[m], markeredgecolor=face,
                      label=m) for m in ci.METHODS if any(p["method"] == m for p in points)]
    handles.append(Line2D([], [], ls=":", lw=2, color=INK_2, label="Pareto frontier"))
    # matplotlib's legend grid fills column-major (down each column, then the
    # next), so handing it the reading order top-to-bottom would scramble the
    # two rows (e.g. CoT/PS/SelfCheck/frontier on row one). Pre-permute into
    # the column-major slot order so the RENDERED grid reads left-to-right,
    # top-to-bottom instead.
    ncol = -(-len(handles) // 2)
    handles = [handles[r * ncol + c] for c in range(ncol) for r in range(2)
               if r * ncol + c < len(handles)]
    # Anchored below the xlabel's own rendered bbox (not a fixed axes-fraction
    # offset) -- a fixed offset is blind to how tall the xlabel actually is,
    # so scaling axis_font_scale up used to walk the legend straight into it.
    # This holds a fixed pixel gap under the xlabel at any font size instead.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xlabel_bottom = ax.xaxis.label.get_window_extent(renderer).y0
    legend_top_fig = (xlabel_bottom - 14 * axis_fs) / fig.bbox.height
    leg = ax.legend(handles=handles, loc="upper center",
                    bbox_to_anchor=(0.5, legend_top_fig), bbox_transform=fig.transFigure,
                    frameon=False, fontsize=10 * axis_fs, ncol=ncol,
                    handletextpad=0.5, columnspacing=1.8, labelcolor=INK_2)
    leg.set_zorder(7)

    dropped = _place_labels(ax, fig, points, front, font_scale=fs)

    out_dir = style["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "token_pareto" + ("" if args.basis == "total" else f"_{args.basis}")
    stem += "_per_correct" if args.per_correct else ""
    for ext in ("png", "pdf"):
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=180 if ext == "png" else None,
                    bbox_inches="tight", facecolor=face)
        print(f"  wrote {path}")
    if dropped:
        print(f"  note: {dropped} label(s) had no collision-free position and were "
              f"dropped; the numbers are in `compute_intervals.py --metric tokens`")
    plt.close(fig)
    return front



# The five ways of charging for a run, and why all five are worth seeing at
# once: MathTypes' quadrant share swings from 0% to 67% depending only on which
# tokens it is charged for, so any single column is a partial answer. Ordered
# cheapest-basis-first so the swing reads left to right.
CENSUS_BASES = [
    ("total", False, "total /q"),
    ("completion", False, "compl /q"),
    ("completion", True, "compl /correct"),
    ("total", True, "total /correct"),
    ("prompt", False, "prompt /q"),
]


def quadrant_share(points):
    """(method -> (in_quadrant, n, on_frontier), median_x, median_y).

    The quadrant is defined RELATIVE to the corpus -- cheaper than the median
    cell and better than the median cell -- not at a fixed threshold. So a
    method's share can move as runs land without any of its own cells changing.
    Track the frontier count alongside it for a figure that only moves when a
    cell is genuinely dominated or un-dominated.
    """
    front = pareto_front(points)
    xs = sorted(p["x"] for p in points)
    ys = sorted(p["y"] for p in points)
    med_x, med_y = xs[len(xs) // 2], ys[len(ys) // 2]
    per = {}
    for p in points:
        c = per.setdefault(p["method"], {"n": 0, "q": 0, "f": 0, "who": []})
        c["n"] += 1
        c["f"] += p in front
        if p["x"] <= med_x and p["y"] >= med_y:
            c["q"] += 1
            c["who"].append(p["label"])
    return per, med_x, med_y


def print_census_all(args):
    """The quadrant share for every basis at once, in one process so the
    collectors' cache is shared (a cold run walks the whole results tree)."""
    cols, detail = [], {}
    for basis, per_correct, title in CENSUS_BASES:
        args.basis, args.per_correct = basis, per_correct
        pts = collect(args)
        if not pts:
            continue
        per, mx, my = quadrant_share(pts)
        cols.append((title, per, mx, my, len(pts)))
        detail[title] = per

    print("\n  LUCRATIVE QUADRANT SHARE -- cheaper than median AND better than median")
    print("  (the quadrant moves with the corpus; see quadrant_share's docstring)\n")
    head = "  {:11s}".format("method") + "".join(f"{t:>16s}" for t, *_ in cols)
    print(head)
    print("  " + "-" * (len(head) - 2))
    for m in ci.METHODS:
        row = f"  {m:11s}"
        for _t, per, *_ in cols:
            c = per.get(m)
            row += (f"{c['q']}/{c['n']} ({c['q']/c['n']*100:.0f}%)".rjust(16)
                    if c else "-".rjust(16))
        print(row)
    row = f"  {'ALL':11s}"
    for _t, per, *_ in cols:
        tn = sum(c["n"] for c in per.values())
        tq = sum(c["q"] for c in per.values())
        row += f"{tq}/{tn} ({tq/tn*100:.0f}%)".rjust(16)
    print(row)

    print(f"\n  {'basis':16s} {'median cost':>14s} {'median acc':>11s} {'cells':>6s}")
    for t, _per, mx, my, n in cols:
        print(f"  {t:16s} {mx:14,.0f} {my:10.1f}% {n:6d}")

    print("\n  frontier membership (only moves when a cell is genuinely "
          "dominated / un-dominated)\n")
    row = "  {:11s}".format("method") + "".join(f"{t:>16s}" for t, *_ in cols)
    print(row)
    for m in ci.METHODS:
        row = f"  {m:11s}"
        for _t, per, *_ in cols:
            c = per.get(m)
            row += (str(c["f"]).rjust(16) if c else "-".rjust(16))
        print(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--min-exams", type=int, default=2,
                    help="drop cells covering fewer exams than this (default 2). A row "
                         "covering 2 exams and one covering 6 are not the same measurement.")
    ap.add_argument("--min-cells", type=int, default=20,
                    help="drop cells measured on fewer than this many attempts (default 20). "
                         "Without it a 2-attempt cell can sit on the frontier purely because "
                         "it is cheap -- Pareto 26.9 SelfCheck did, at 0.5%% accuracy.")
    ap.add_argument("--basis", default="total",
                    choices=["total", "completion", "prompt"],
                    help="which tokens to charge on the x-axis. 'total' is the bill. "
                         "'completion' is how much the model actually had to WRITE, which "
                         "is the fairer axis here: MathTypes' cost is overwhelmingly "
                         "re-sent registry prompt (20k-50k/question) while its completions "
                         "are shorter than most baselines'. 'prompt' isolates that overhead.")
    ap.add_argument("--per-correct", action="store_true",
                    help="x becomes total tokens spent divided by correct answers, i.e. "
                         "what a RIGHT answer costs rather than what an attempt costs")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--census-all", action="store_true",
                    help="print the quadrant share for EVERY token basis at once "
                         "(total/completion/prompt per question, and per correct answer) "
                         "and skip plotting. One process, so the tree is walked once.")
    args = ap.parse_args()

    if args.census_all:
        print_census_all(args)
        return

    points = collect(args)
    if not points:
        raise SystemExit("no cells had both an accuracy and token data")
    print("  MathTypes variant per model:")
    for p in sorted((p for p in points if p["method"] == "MathTypes"), key=lambda d: d["model"]):
        print(f"    {p['model']:40s} {p['variant']:15s} {p['y']:5.1f}%  {p['x']:9,.0f} tok")
    for name, style in STYLES.items():
        print(f"  [{name}]")
        front = draw(points, args, style)

    # Quadrant census. The frontier says who is un-dominated; this says how much
    # of each method's spread sits in the good corner at all. A method can own
    # the frontier while most of its points are in the expensive half -- which
    # is exactly what MathTypes does on total tokens and does not do on
    # completion tokens, so the two bases answer the question differently.
    xs = sorted(p["x"] for p in points)
    ys = sorted(p["y"] for p in points)
    med_x, med_y = xs[len(xs) // 2], ys[len(ys) // 2]
    per: dict = {}
    for p in points:
        c = per.setdefault(p["method"], {"n": 0, "q": 0, "f": 0, "who": []})
        c["n"] += 1
        c["f"] += p in front
        if p["x"] <= med_x and p["y"] >= med_y:
            c["q"] += 1
            c["who"].append(p["label"])
    print(f"\n  LUCRATIVE QUADRANT  (<= {med_x:,.0f} tokens AND >= {med_y:.1f}% accuracy)\n")
    print(f"  {'method':11s} {'points':>7s} {'quadrant':>9s} {'share':>7s} {'frontier':>9s}   "
          f"models in quadrant")
    for m in ci.METHODS:
        c = per.get(m)
        if not c:
            continue
        print(f"  {m:11s} {c['n']:7d} {c['q']:9d} {c['q']/c['n']*100:6.0f}% "
              f"{c['f']:9d}   {', '.join(c['who']) or '-'}")
    tn = sum(c["n"] for c in per.values())
    tq = sum(c["q"] for c in per.values())
    print(f"  {'ALL':11s} {tn:7d} {tq:9d} {tq/tn*100:6.0f}%")

    print(f"\n  {len(points)} cell(s) plotted; {len(front)} on the frontier:\n")
    print(f"  {'method':10s} {'model':28s} {'x':>10s} {'acc':>8s} {'exams':>6s} {'calls':>6s}")
    for p in sorted(front, key=lambda d: d["x"]):
        print(f"  {p['method']:10s} {p['model']:28s} {p['x']:10,.0f} "
              f"{p['y']:7.1f}% {p['exams']:6d} {p['calls']:6.1f}")


if __name__ == "__main__":
    main()
