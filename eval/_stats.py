"""
_stats.py — Shared statistical utilities for MathTypes analysis scripts.

Sections:
  A. Per-question verdict loading (MathTypes, DI, LaaJ)
  B. Percentile bootstrap CI — no BCa
  C. Compact formatting helpers
  D. Terminal gradient bar renderer (Unicode + ANSI, no extra deps)
  E. Matplotlib gradient forest plot (PNG + PDF)
"""

import json
import math
import random
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# A. PER-QUESTION VERDICT LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_mathtypes_verdicts(slug, pipeline_dir):
    """Read per-run accuracy from MathTypes aggregate.json.

    Uses aggregate.assay_final_confidence.values / assay_sp_confidence.values —
    the exact same list of run-level floats that the aggregate mean was computed
    from. This ensures the bootstrap CI population is consistent with the
    point estimates shown in tables.

    These were `final_accuracy` / `single_pass_accuracy` until the rename; both
    spellings are read so aggregates written before it still load. NOTE what
    they measure: the share of cells whose derivation the type system accepted,
    NOT the share that match the official key. That is `graded_accuracy`, and
    the gap between the two is the point.

    Returns:
        {"sp": {"run_1": float, ...}, "final": {"run_1": float, ...}}
    """
    agg_path = Path(pipeline_dir) / slug / "aggregate.json"
    if not agg_path.exists():
        return {"sp": {}, "final": {}}
    try:
        d = json.loads(agg_path.read_text(encoding="utf-8"))
    except Exception:
        return {"sp": {}, "final": {}}

    agg = d.get("aggregate", {})

    def vals(new_key, old_key):
        got = agg.get(new_key, {}).get("values", [])
        return got if got else agg.get(old_key, {}).get("values", [])

    sp_vals = vals("assay_sp_confidence", "single_pass_accuracy")
    fin_vals = vals("assay_final_confidence", "final_accuracy")

    sp_vec  = {f"run_{i}": v for i, v in enumerate(sp_vals, 1)}
    final_vec = {f"run_{i}": v for i, v in enumerate(fin_vals, 1)}
    return {"sp": sp_vec, "final": final_vec}


def load_di_verdicts(slug, pipeline_dir):
    """Read per-run accuracy from DI aggregate.json → run_accuracies.

    Uses run_accuracies list (one float per run) so the bootstrap population
    matches the aggregate point estimate exactly.

    Returns:
        {"run_1": float, ...}
    """
    agg_path = Path(pipeline_dir) / slug / "aggregate.json"
    if not agg_path.exists():
        return {}
    try:
        d = json.loads(agg_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    run_accs = d.get("run_accuracies", [])
    if run_accs:
        return {f"run_{i}": v for i, v in enumerate(run_accs, 1)}

    # Fallback: compute per-run accuracy from per_question.results_per_run
    pq = d.get("per_question", {})
    if not pq:
        return {}
    run_buckets: dict[int, list[bool]] = {}
    for info in pq.values():
        for run_i, correct in enumerate(info.get("results_per_run", []), 1):
            run_buckets.setdefault(run_i, []).append(bool(correct))
    return {
        f"run_{i}": sum(bools) / len(bools)
        for i, bools in run_buckets.items() if bools
    }


def load_laaj_verdicts(slug, pipeline_dir):
    """Walk run_K/<qid>/judge_result.json and return per-question mean correctness.

    Supports an extra judge-name layer (e.g. laaj_results/gemini-3-flash-judge/<slug>/).
    Returns:
        {"adj": {qid: float}, "faith": {qid: float}}
    """
    base = Path(pipeline_dir) / slug
    if not base.exists():
        # try judge-layer subdirectory
        p = Path(pipeline_dir)
        if p.exists():
            for child in sorted(p.iterdir()):
                if child.is_dir() and (child / slug).exists():
                    base = child / slug
                    break

    if not base.exists():
        return {"adj": {}, "faith": {}}

    adj_runs = {}
    faith_runs = {}

    for run_dir in sorted(base.iterdir()):
        if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
            continue
        for qid_dir in run_dir.iterdir():
            if not qid_dir.is_dir():
                continue
            qid = qid_dir.name
            jf = qid_dir / "judge_result.json"
            if not jf.exists():
                continue
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            verif = d.get("verification", {})
            adj = verif.get("adjusted_correct")
            faith = verif.get("reasoning_faithful")
            if adj is None:
                continue
            adj_runs.setdefault(qid, []).append(bool(adj))
            faith_runs.setdefault(qid, []).append(bool(faith) if faith is not None else False)

    adj_vec = {qid: sum(v) / len(v) for qid, v in adj_runs.items() if v}
    faith_vec = {qid: sum(v) / len(v) for qid, v in faith_runs.items() if v}
    return {"adj": adj_vec, "faith": faith_vec}


def load_all_verdicts(all_data, mathtypes_dir, direct_dir, laaj_dir):
    """Load per-question verdict vectors for all model slugs.

    Returns:
        {slug: {
            "sp":         {qid: float},
            "final":      {qid: float},
            "di":         {qid: float},
            "laaj_adj":   {qid: float},
            "laaj_faith": {qid: float},
        }}
    """
    result = {}
    for slug in all_data:
        ape = load_mathtypes_verdicts(slug, mathtypes_dir)
        di = load_di_verdicts(slug, direct_dir)
        laaj = load_laaj_verdicts(slug, laaj_dir)
        result[slug] = {
            "sp":         ape["sp"],
            "final":      ape["final"],
            "di":         di,
            "laaj_adj":   laaj["adj"],
            "laaj_faith": laaj["faith"],
        }
    return result


# ─────────────────────────────────────────────────────────────────────────────
# B. PERCENTILE BOOTSTRAP CI  (no BCa)
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_LEVELS = (0.95, 0.99, 0.999)
_N_ITER = 10_000
_SEED = 42


def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def bootstrap_ci(values, levels=_DEFAULT_LEVELS, n_iter=_N_ITER, seed=_SEED):
    """Percentile bootstrap CI. No BCa. Pure stdlib.

    Args:
        values: list of floats (per-question correctness, 0.0–1.0).
        levels: tuple of confidence levels (e.g. (0.95, 0.99, 0.999)).
        n_iter: bootstrap resamples (default 10_000).
        seed:   RNG seed for reproducibility (default 42).

    Returns:
        (point_estimate, {level: (ci_low, ci_high)})
        Returns (None, {}) when len(values) < 2.
    """
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return (None, {})

    n = len(vals)
    point = _mean(vals)
    rng = random.Random(seed)

    boot = []
    for _ in range(n_iter):
        s = [vals[rng.randrange(n)] for _ in range(n)]
        boot.append(_mean(s))
    boot.sort()

    ci = {}
    for level in levels:
        lo_idx = max(0, int((1 - level) / 2 * n_iter))
        hi_idx = min(n_iter - 1, int((1 + level) / 2 * n_iter) - 1)
        ci[level] = (boot[lo_idx], boot[hi_idx])

    return (point, ci)


def paired_bootstrap_ci(vec_a, vec_b, stat_pair=None,
                         levels=_DEFAULT_LEVELS, n_iter=_N_ITER, seed=_SEED):
    """Percentile bootstrap CI for a paired statistic over two qid-keyed dicts.

    Resamples a single index vector applied to both arrays, so the pairing is
    preserved. stat_pair defaults to mean(a) − mean(b).

    Returns:
        (point_estimate, {level: (ci_low, ci_high)})
        Returns (None, {}) when fewer than 2 common qids.
    """
    if stat_pair is None:
        stat_pair = lambda a, b: _mean(a) - _mean(b)

    common = sorted(set(vec_a) & set(vec_b))
    if len(common) < 2:
        return (None, {})

    a_vals = [vec_a[q] for q in common]
    b_vals = [vec_b[q] for q in common]
    point = stat_pair(a_vals, b_vals)

    n = len(common)
    rng = random.Random(seed)

    boot = []
    for _ in range(n_iter):
        idxs = [rng.randrange(n) for _ in range(n)]
        sa = [a_vals[i] for i in idxs]
        sb = [b_vals[i] for i in idxs]
        boot.append(stat_pair(sa, sb))
    boot.sort()

    ci = {}
    for level in levels:
        lo_idx = max(0, int((1 - level) / 2 * n_iter))
        hi_idx = min(n_iter - 1, int((1 + level) / 2 * n_iter) - 1)
        ci[level] = (boot[lo_idx], boot[hi_idx])

    return (point, ci)


def get_metric_ci(verdicts, slug, metric, seed=_SEED):
    """Convenience: bootstrap_ci on verdicts[slug][metric].values().

    Returns (point, ci_dict) or (None, {}) if no data.
    """
    vec = (verdicts or {}).get(slug, {}).get(metric, {})
    vals = list(vec.values())
    if not vals:
        return (None, {})
    return bootstrap_ci(vals, seed=seed)


def get_paired_ci(verdicts, slug, metric_a, metric_b, stat_pair=None, seed=_SEED):
    """Convenience: paired_bootstrap_ci between two verdict vectors for a slug."""
    vd = (verdicts or {}).get(slug, {})
    vec_a = vd.get(metric_a, {})
    vec_b = vd.get(metric_b, {})
    return paired_bootstrap_ci(vec_a, vec_b, stat_pair=stat_pair, seed=seed)


# ─────────────────────────────────────────────────────────────────────────────
# C. FORMATTING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def fmt_pct_ci(point, ci, digits=1, ci_digits=1):
    """'XX.X ± Y.Y%' format using the 95% CI half-width.

    Examples:
        fmt_pct_ci(0.523, {0.95: (0.402, 0.644)}) -> "52.3 ± 6.1%"
        fmt_pct_ci(None, {})                       -> "—"
    """
    if point is None:
        return "—"
    pct = point * 100
    if ci and 0.95 in ci:
        lo, hi = ci[0.95]
        half = (hi - lo) / 2 * 100
        return f"{pct:.{digits}f} ± {half:.{ci_digits}f}%"
    return f"{pct:.{digits}f}%"


def fmt_diff_ci(point, ci, digits=1, ci_digits=1):
    """'+XX.X ± Y.Ypp' format (percentage-point delta) using 95% CI half-width."""
    if point is None:
        return "—"
    pct = point * 100
    sign = "+" if pct >= 0 else ""
    if ci and 0.95 in ci:
        lo, hi = ci[0.95]
        half = (hi - lo) / 2 * 100
        return f"{sign}{pct:.{digits}f} ± {half:.{ci_digits}f}pp"
    return f"{sign}{pct:.{digits}f}pp"


def sample_size_tag(n, unit="runs"):
    """Warning tag for tables based on bootstrap population size.

    Thresholds are calibrated for run-level resampling (unit='runs').
    With 10 runs (the standard), no tag is shown — the CI is as reliable
    as the data allows.
    """
    if n == 0:
        return " [NO DATA]"
    if n < 3:
        return f" [⚠ N={n} {unit}, CI unreliable]"
    if n < 6:
        return f" (N={n} {unit})"
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# D. TERMINAL GRADIENT BAR RENDERER
# ─────────────────────────────────────────────────────────────────────────────

_USE_COLOR = sys.stdout.isatty()


def _a(code):
    return f"\033[{code}m" if _USE_COLOR else ""


_RST  = _a("0")
_BOLD = _a("1")
_DIM  = _a("2")

_B_FULL = "█"   # inside 95% CI
_B_DARK = "▓"   # 95–99% band
_B_MED  = "▒"   # 99–99.9% band
_DOT    = "·"   # beyond 99.9%
_MEAN_M = "●"
_GRAND  = "│"


def render_gradient_bar(point, ci_levels, axis_min=0.0, axis_max=1.0,
                         width=44, grand_mean=None):
    """Return a `width`-char terminal gradient bar.

    Opacities (via Unicode density):
      Inside 95% CI  → full block (█)
      95%–99% band   → dark shade (▓)
      99%–99.9% band → medium shade (▒)
      Beyond 99.9%   → dot (·)
    Point estimate marked with ●; grand mean with │.
    """
    if point is None or not ci_levels:
        return _DOT * width

    ci95  = ci_levels.get(0.95,  (point, point))
    ci99  = ci_levels.get(0.99,  ci95)
    ci999 = ci_levels.get(0.999, ci99)

    span = axis_max - axis_min or 1.0
    bar = []
    for i in range(width):
        x = axis_min + (i + 0.5) / width * span
        if ci95[0] <= x <= ci95[1]:
            bar.append(_BOLD + _B_FULL + _RST)
        elif ci99[0] <= x <= ci99[1]:
            bar.append(_DIM + _B_DARK + _RST)
        elif ci999[0] <= x <= ci999[1]:
            bar.append(_DIM + _B_MED + _RST)
        else:
            bar.append(_DOT)

    mean_pos = max(0, min(width - 1, int((point - axis_min) / span * width)))
    bar[mean_pos] = _BOLD + _MEAN_M + _RST

    if grand_mean is not None:
        gp = max(0, min(width - 1, int((grand_mean - axis_min) / span * width)))
        if gp != mean_pos:
            bar[gp] = _GRAND

    return "".join(bar)


def print_forest_section(title, rows, axis_min=0.0, axis_max=1.0, bar_width=44):
    """Print a terminal gradient forest plot section.

    rows: [(label, point, ci_levels), ...]
    """
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"  axis: [{axis_min:.3f}, {axis_max:.3f}]  "
          f"(· ±1σ,  ▒▓█ CI [99.9%/99%/95%],  ● mean,  │ grand mean)")
    print(f"{'='*80}")

    points = [p for _, p, _ in rows if p is not None]
    grand_mean = _mean(points) if points else None

    col_w = bar_width
    print(f"  {'Model':<22s}  {'Interval Plot':<{col_w}s}   {'Mean':>6s}  {'CI Low':>6s}  {'CI High':>7s}")
    print("  " + "─" * (22 + 2 + col_w + 2 + 27))

    for label, point, ci_levels in rows:
        bar = render_gradient_bar(point, ci_levels, axis_min, axis_max,
                                  bar_width, grand_mean)
        if point is not None and ci_levels and 0.95 in ci_levels:
            lo, hi = ci_levels[0.95]
            m_s  = f"{point*100:5.1f}%"
            lo_s = f"{lo*100:5.1f}%"
            hi_s = f"{hi*100:5.1f}%"
        else:
            m_s = lo_s = hi_s = "    —"
        print(f"  {label:<22s}  {bar}   {m_s}  {lo_s}  {hi_s}")

    print("  " + "─" * (22 + 2 + col_w + 2 + 27))
    if grand_mean is not None:
        print(f"  Grand mean: {grand_mean*100:.1f}%")
    print(f"{'='*80}")


# ─────────────────────────────────────────────────────────────────────────────
# E. MATPLOTLIB GRADIENT FOREST PLOT
# ─────────────────────────────────────────────────────────────────────────────

def _try_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        return plt, PdfPages
    except ImportError:
        return None, None


def _draw_forest_ax(ax, rows, title, axis_label, axis_min=0.0, axis_max=1.0):
    """Draw one gradient forest plot axis (shared helper)."""
    n = len(rows)
    points = [p for _, p, _ in rows if p is not None]
    gm = _mean(points) if points else None

    for i, (label, point, ci_levels) in enumerate(rows):
        y = n - 1 - i
        if point is None or not ci_levels:
            continue
        ci95  = ci_levels.get(0.95,  (point, point))
        ci99  = ci_levels.get(0.99,  ci95)
        ci999 = ci_levels.get(0.999, ci99)

        # gradient bands: 99.9% → 99% → 95%
        ax.barh(y, ci999[1] - ci999[0], left=ci999[0], height=0.65,
                color="#3b82f6", alpha=0.08, zorder=2)
        ax.barh(y, ci99[1]  - ci99[0],  left=ci99[0],  height=0.65,
                color="#3b82f6", alpha=0.20, zorder=3)
        ax.barh(y, ci95[1]  - ci95[0],  left=ci95[0],  height=0.65,
                color="#3b82f6", alpha=1.00, zorder=4)

        # point estimate dot
        ax.plot(point, y, "o", color="white",   markersize=5.5, zorder=5)
        ax.plot(point, y, "o", color="#1d4ed8", markersize=3.5, zorder=6)

    if gm is not None:
        ax.axvline(gm, color="#374151", lw=0.9, ls="--", alpha=0.55, zorder=1,
                   label=f"Grand mean {gm*100:.1f}%")
        ax.legend(fontsize=8, framealpha=0.7)

    ax.set_yticks(range(n))
    ax.set_yticklabels([lbl for lbl, _, _ in reversed(rows)], fontsize=9)
    ax.set_xlim(axis_min - 0.03, axis_max + 0.03)
    ax.set_xlabel(axis_label, fontsize=9)

    import matplotlib.pyplot as plt
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="x", color="#e5e7eb", lw=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)


def _save_fig(fig, out_png, out_pdf, PdfPages):
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  Saved: {out_png}")
    print(f"  Saved: {out_pdf}")


def save_forest_plots(verdicts, all_data, model_display, plots_dir,
                      n_iter=_N_ITER, seed=_SEED):
    """Generate terminal previews + PNG/PDF for all accuracy metrics.

    Produces 5 plots: one per metric + one combined 4-panel figure.
    """
    plots_dir = Path(plots_dir)
    plt, PdfPages = _try_import_matplotlib()

    metric_specs = [
        ("sp",       "MathTypes Single-Pass Accuracy", "Single-pass accuracy"),
        ("final",    "MathTypes Final Accuracy",        "Final accuracy"),
        ("di",       "Direct Inference Accuracy",      "DI accuracy"),
        ("laaj_adj", "LaaJ Adjusted Accuracy",         "LaaJ adjusted accuracy"),
    ]

    all_plot_rows = {}

    for metric_key, title, axis_label in metric_specs:
        rows = []
        for slug, vecs in verdicts.items():
            vec = vecs.get(metric_key, {})
            vals = list(vec.values())
            if len(vals) < 2:
                continue
            label = model_display.get(slug, slug[:22])
            point, ci = bootstrap_ci(vals, n_iter=n_iter, seed=seed)
            if point is None:
                continue
            rows.append((label, point, ci))

        rows.sort(key=lambda r: r[1], reverse=True)
        all_plot_rows[metric_key] = (title, axis_label, rows)

        if not rows:
            continue

        # terminal preview
        print_forest_section(title, rows)

        if plt is None:
            continue

        # individual plot
        n = len(rows)
        fig_h = max(2.5, 0.55 * n + 1.5)
        fig, ax = plt.subplots(figsize=(9, fig_h))
        _draw_forest_ax(ax, rows, title, axis_label)
        fig.tight_layout()
        _save_fig(fig, str(plots_dir / f"forest_{metric_key}.png"),
                  str(plots_dir / f"forest_{metric_key}.pdf"), PdfPages)

    # combined 4-panel plot
    if plt is not None and all_plot_rows:
        n_panels = len(all_plot_rows)
        all_labels = set()
        for _, _, rows in all_plot_rows.values():
            for lbl, _, _ in rows:
                all_labels.add(lbl)
        n_m = len(all_labels)
        fig_h = max(4.0, 0.55 * n_m + 1.5)

        fig, axes = plt.subplots(1, n_panels, figsize=(8 * n_panels, fig_h),
                                  sharey=True)
        if n_panels == 1:
            axes = [axes]

        for ax, (mk, (title, al, rows)) in zip(axes, all_plot_rows.items()):
            _draw_forest_ax(ax, rows, title, al)

        fig.suptitle("Combined Gradient Forest Plot — All Accuracy Metrics",
                     fontsize=12, fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, str(plots_dir / "forest_combined.png"),
                  str(plots_dir / "forest_combined.pdf"), PdfPages)
