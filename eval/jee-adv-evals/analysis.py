"""
JEE Advanced Comparative Analysis

Loads results from three evaluation pipelines and produces:
  1. Cross-pipeline comparison table (DI vs MathTypes vs LaaJ)
  2. Per-model analysis of where methods disagree
  3. "Correct but unfaithful" analysis (DI answers that are right for wrong reasons)
  4. Verification premium calculation (value of formal verification)

Expected directory structure:
  eval/jee-adv-evals/results/<model_slug>/aggregate.json                    (MathTypes)
  eval/jee-adv-evals/generic_results/hard/<model_slug>/aggregate.json       (Direct Inference)
  eval/jee-adv-evals/laaj_results/<model_slug>/aggregate.json               (LaaJ)

Usage:
    python analysis.py
    python analysis.py --output-csv jee_results_table.csv
    python analysis.py --models openai_gpt-5 gemini_gemma-4-31b-it
    python analysis.py --skip-models nvidia_nim_moonshotai_kimi-k2.6 openrouter_moonshotai_kimi-k2.6
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import json
import argparse
from pathlib import Path
from collections import defaultdict

# _stats.py lives one level up in eval/
sys.path.insert(0, str(Path(__file__).parent.parent))
from _stats import (
    load_all_verdicts,
    bootstrap_ci, paired_bootstrap_ci,
    get_metric_ci, get_paired_ci,
    fmt_pct_ci, fmt_diff_ci, sample_size_tag,
    print_forest_section, save_forest_plots,
)

# ─── Configuration ──────────────────────────────────────────────────

_HERE = Path(__file__).resolve().parent
MATHTYPES_DIR = str(_HERE / "results")
DIRECT_DIR = str(_HERE / "generic_results" / "hard")
LAAJ_DIR = str(_HERE / "laaj_results")

# Add display names as JEE runs accumulate
MODEL_DISPLAY = {
    "openai_gpt-5.5-2026-04-23": "GPT-5.5",
    "openai_gpt-5.4-mini-2026-03-17": "GPT-5.4 Mini",
    "gemini_gemma-4-31b-it": "Gemma 4 31B",
    "gemini_gemma-4-26b-a4b-it": "Gemma 4 26B A4B",
    "groq_llama-3.3-70b-versatile": "Llama 3.3 70B",
    "groq_meta-llama_llama-4-scout-17b-16e-instruct": "Llama 4 Scout",
    "nvidia_nim_meta_llama-4-maverick-17b-128e-instruct": "Llama 4 Maverick",
    "nvidia_nim_qwen_qwen3.5-122b-a10b": "Qwen 3.5 122B A10B",
    "openrouter_anthropic_claude-sonnet-4.6": "Claude Sonnet 4.6",
}

# NOTE: These are MMLU-Pro baselines from a SAT-context evaluation.
# Consider replacing with JEE Advanced-relevant external benchmark scores
# as JEE runs accumulate.
MMLU_PRO = {
    "openai_gpt-5": 90.0,
    "gemini_gemma-4-31b-it": 85.2,
    "gemini_gemma-4-26b-a4b-it": 82.6,
    "groq_llama-3.1-8b-instant": 48.3,
    "groq_llama-3.3-70b-versatile": 68.9,
    "groq_meta-llama_llama-4-scout-17b-16e-instruct": 74.3,
    "groq_qwen_qwen3-32b": 65.5,
}


# ─── Data Loading ───────────────────────────────────────────────────

def load_json_safe(path):
    """Load JSON, return None if file doesn't exist."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except (json.JSONDecodeError, Exception):
        return None


def load_all_results(models=None, mathtypes_dir=MATHTYPES_DIR,
                     direct_dir=DIRECT_DIR, laaj_dir=LAAJ_DIR):
    """Load results from all three pipelines for each model.

    Returns dict: {model_slug: {mathtypes: {...}, direct: {...}, laaj: {...}}}
    """
    all_data = {}

    if models is None:
        model_slugs = set()
        for d in [mathtypes_dir, direct_dir, laaj_dir]:
            p = Path(d)
            if p.exists():
                for item in p.iterdir():
                    if item.is_dir():
                        model_slugs.add(item.name)
        models = sorted(model_slugs)

    for slug in models:
        data = {}

        mathtypes_agg = load_json_safe(Path(mathtypes_dir) / slug / "aggregate.json")
        if mathtypes_agg is None:
            mathtypes_agg = load_json_safe(Path(mathtypes_dir) / slug / "summary.json")
        data["mathtypes"] = mathtypes_agg

        direct_agg = load_json_safe(Path(direct_dir) / slug / "aggregate.json")
        data["direct"] = direct_agg

        laaj_agg = load_json_safe(Path(laaj_dir) / slug / "aggregate.json")
        data["laaj"] = laaj_agg

        all_data[slug] = data

    return all_data


# ─── Metric Extraction Helpers ──────────────────────────────────────

def get_metric(data, *keys, default=None):
    """Safely navigate nested dicts to extract a metric."""
    current = data
    for key in keys:
        if current is None or not isinstance(current, dict):
            return default
        current = current.get(key, None)
    return current if current is not None else default


def fmt_pct(val, digits=1):
    """Format a value as percentage string."""
    if val is None:
        return "—"
    if isinstance(val, (int, float)):
        return f"{val * 100:.{digits}f}%"
    return str(val)


def fmt_num(val, digits=1):
    """Format a number."""
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def get_di_accuracy(data):
    """Extract direct inference accuracy from various JSON formats."""
    di = data.get("direct")
    if di is None:
        return None

    val = get_metric(di, "aggregate", "final_accuracy", "mean")
    if val is not None:
        return val

    val = get_metric(di, "summary", "mean_accuracy")
    if val is not None:
        return val

    val = di.get("mean_accuracy")
    if val is not None:
        return val

    return None


# ===================================================================
# ANALYSIS 1: Cross-Pipeline Comparison Table
# ===================================================================

def analysis_comparison_table(all_data, verdicts=None, seed=42):
    """Print the master comparison table across all three pipelines."""
    W = 152
    print("\n" + "=" * W)
    print("  CROSS-PIPELINE COMPARISON TABLE (JEE Advanced)")
    print("  Mean shown as XX.X ± Y.Y% (95% bootstrap CI half-width, percentile method)")
    print("=" * W)

    header = (
        f"{'Model':<20s} │ {'MMLU-Pro':>8s} │ "
        f"{'DI Acc':>14s} │ {'LaaJ Adj':>14s} │ {'LaaJ Faith':>14s} │ "
        f"{'APE SP':>14s} │ {'APE Final':>14s} │ "
        f"{'Form.Tax':>17s} │ {'Verif.Prem':>17s}"
    )
    print(header)
    print("─" * W)

    rows = []
    for slug in sorted(all_data.keys(), key=lambda s: MMLU_PRO.get(s, 0), reverse=True):
        data = all_data[slug]
        name = MODEL_DISPLAY.get(slug, slug[:20])
        mmlu = MMLU_PRO.get(slug)

        di_acc = get_di_accuracy(data)
        laaj_adj = get_metric(data, "laaj", "aggregate", "adjusted_accuracy", "mean")
        laaj_faith = get_metric(data, "laaj", "aggregate", "faithful_rate", "mean")
        ape_sp = get_metric(data, "mathtypes", "aggregate", "single_pass_accuracy", "mean")
        ape_final = get_metric(data, "mathtypes", "aggregate", "final_accuracy", "mean")

        formalization_tax = (di_acc - ape_final) if (di_acc is not None and ape_final is not None) else None
        verification_premium = (ape_final - laaj_adj) if (laaj_adj is not None and ape_final is not None) else None

        # Bootstrap CIs
        di_ci     = get_metric_ci(verdicts, slug, "di",         seed=seed)[1]
        ladj_ci   = get_metric_ci(verdicts, slug, "laaj_adj",   seed=seed)[1]
        lfaith_ci = get_metric_ci(verdicts, slug, "laaj_faith", seed=seed)[1]
        sp_ci     = get_metric_ci(verdicts, slug, "sp",         seed=seed)[1]
        fin_ci    = get_metric_ci(verdicts, slug, "final",      seed=seed)[1]

        ft_ci   = get_paired_ci(verdicts, slug, "di",    "final", seed=seed)[1]
        vp_ci   = get_paired_ci(verdicts, slug, "final", "laaj_adj", seed=seed)[1]

        # N for sample-size tag
        n_final = len((verdicts or {}).get(slug, {}).get("final", {}))

        row = {
            "slug": slug, "name": name, "mmlu": mmlu,
            "di_acc": di_acc, "laaj_adj": laaj_adj, "laaj_faith": laaj_faith,
            "ape_sp": ape_sp, "ape_final": ape_final,
            "form_tax": formalization_tax, "verif_prem": verification_premium,
        }
        rows.append(row)

        tag = sample_size_tag(n_final)
        print(
            f"{(name + tag):<20s} │ {fmt_num(mmlu):>8s} │ "
            f"{fmt_pct_ci(di_acc, di_ci):>14s} │ "
            f"{fmt_pct_ci(laaj_adj, ladj_ci):>14s} │ "
            f"{fmt_pct_ci(laaj_faith, lfaith_ci):>14s} │ "
            f"{fmt_pct_ci(ape_sp, sp_ci):>14s} │ "
            f"{fmt_pct_ci(ape_final, fin_ci):>14s} │ "
            f"{fmt_diff_ci(formalization_tax, ft_ci):>17s} │ "
            f"{fmt_diff_ci(verification_premium, vp_ci):>17s}"
        )

    print("─" * W)
    print("  DI Acc = Direct Inference accuracy (unverified)")
    print("  LaaJ Adj = DI adjusted for reasoning faithfulness (LLM judge)")
    print("  LaaJ Faith = % of DI solutions with fully faithful reasoning")
    print("  MT SP = MathTypes single-pass accuracy (formally verified)")
    print("  MT Final = MathTypes after correction loop (formally verified)")
    print("  Form.Tax = DI Acc - APE Final (cost of formalization)")
    print("  Verif.Prem = APE Final - LaaJ Adj (value of formal over LLM-judge verification)")
    print("  CIs: 95% percentile bootstrap, seed=42. Format: mean ± half-width%")
    print("=" * W)

    return rows


# ===================================================================
# ANALYSIS 2: Faithfulness Gap Analysis
# ===================================================================

def analysis_faithfulness_gap(all_data, verdicts=None, seed=42):
    """Analyze the gap between reported accuracy and faithful accuracy."""
    W = 115
    print("\n" + "=" * W)
    print("  FAITHFULNESS GAP ANALYSIS")
    print("  How much of 'correct' direct inference involves flawed reasoning?")
    print("=" * W)

    header = (
        f"{'Model':<20s} │ {'DI Acc':>14s} │ {'Faithful':>14s} │ "
        f"{'Gap':>17s} │ {'% Unfaithful':>14s} │ {'C+U':>5s}"
    )
    print(header)
    print("─" * W)

    for slug in sorted(all_data.keys(), key=lambda s: MMLU_PRO.get(s, 0), reverse=True):
        data = all_data[slug]
        name = MODEL_DISPLAY.get(slug, slug[:20])

        di_acc = get_di_accuracy(data)
        laaj_adj = get_metric(data, "laaj", "aggregate", "adjusted_accuracy", "mean")
        laaj_faith = get_metric(data, "laaj", "aggregate", "faithful_rate", "mean")

        gap = (di_acc - laaj_adj) if (di_acc is not None and laaj_adj is not None) else None
        unfaithful_pct = (1.0 - laaj_faith) if laaj_faith is not None else None

        di_ci     = get_metric_ci(verdicts, slug, "di",         seed=seed)[1]
        lfaith_ci = get_metric_ci(verdicts, slug, "laaj_faith", seed=seed)[1]
        gap_ci    = get_paired_ci(verdicts, slug, "di", "laaj_adj", seed=seed)[1]

        # unfaithful_pct CI: complement of faith CI (swap bounds)
        unf_ci = {}
        if lfaith_ci:
            for lv, (lo, hi) in lfaith_ci.items():
                unf_ci[lv] = (1.0 - hi, 1.0 - lo)

        cbu = get_metric(data, "laaj", "aggregate", "correct_but_unfaithful_frequency")
        cbu_count = len(cbu) if cbu else 0

        print(
            f"{name:<20s} │ "
            f"{fmt_pct_ci(di_acc, di_ci):>14s} │ "
            f"{fmt_pct_ci(laaj_faith, lfaith_ci):>14s} │ "
            f"{fmt_diff_ci(gap, gap_ci):>17s} │ "
            f"{fmt_pct_ci(unfaithful_pct, unf_ci):>14s} │ "
            f"{cbu_count:>5d}"
        )

    print("─" * W)
    print("  Gap = DI Acc - LaaJ Adjusted (answers correct but reasoning flawed)")
    print("  % Unfaithful = fraction of solutions with at least one reasoning error")
    print("  C+U = questions where answer is right but reasoning is wrong (count)")
    print("=" * W)


# ===================================================================
# ANALYSIS 3: Correction Loop Effectiveness
# ===================================================================

def analysis_correction_loop(all_data, verdicts=None, seed=42):
    """Analyze the correction loop's effectiveness across models."""
    W = 140
    print("\n" + "=" * W)
    print("  CORRECTION LOOP EFFECTIVENESS")
    print("=" * W)

    header = (
        f"{'Model':<20s} │ {'SP Acc':>14s} │ {'Final':>14s} │ "
        f"{'Δ Abs':>17s} │ {'Δ Rel':>14s} │ "
        f"{'Recovery%':>14s} │ {'CompErr':>7s} │ {'Corrected':>9s}"
    )
    print(header)
    print("─" * W)

    for slug in sorted(all_data.keys(), key=lambda s: MMLU_PRO.get(s, 0), reverse=True):
        data = all_data[slug]
        name = MODEL_DISPLAY.get(slug, slug[:20])

        sp    = get_metric(data, "mathtypes", "aggregate", "single_pass_accuracy", "mean")
        final = get_metric(data, "mathtypes", "aggregate", "final_accuracy", "mean")
        comp_err  = get_metric(data, "mathtypes", "aggregate", "compile_errors", "mean")
        corrected = get_metric(data, "mathtypes", "aggregate", "corrected_after_feedback", "mean")

        delta_abs = None
        delta_rel = None
        recovery  = None
        if sp is not None and final is not None:
            delta_abs = final - sp
            delta_rel = delta_abs / sp if sp > 0 else None
            remaining_gap = 1.0 - sp
            recovery = delta_abs / remaining_gap if remaining_gap > 0 else None

        sp_ci  = get_metric_ci(verdicts, slug, "sp",    seed=seed)[1]
        fin_ci = get_metric_ci(verdicts, slug, "final", seed=seed)[1]

        dabs_ci = get_paired_ci(verdicts, slug, "final", "sp", seed=seed)[1]
        drel_ci = get_paired_ci(
            verdicts, slug, "final", "sp",
            stat_pair=lambda a, b: (
                (sum(a)/len(a) - sum(b)/len(b)) / (sum(b)/len(b))
                if b and sum(b)/len(b) > 0 else 0.0
            ),
            seed=seed,
        )[1]
        rec_ci = get_paired_ci(
            verdicts, slug, "final", "sp",
            stat_pair=lambda a, b: (
                (sum(a)/len(a) - sum(b)/len(b)) / (1 - sum(b)/len(b))
                if b and (1 - sum(b)/len(b)) > 0 else 0.0
            ),
            seed=seed,
        )[1]

        print(
            f"{name:<20s} │ "
            f"{fmt_pct_ci(sp, sp_ci):>14s} │ "
            f"{fmt_pct_ci(final, fin_ci):>14s} │ "
            f"{fmt_diff_ci(delta_abs, dabs_ci):>17s} │ "
            f"{fmt_pct_ci(delta_rel, drel_ci):>14s} │ "
            f"{fmt_pct_ci(recovery, rec_ci):>14s} │ "
            f"{fmt_num(comp_err):>7s} │ {fmt_num(corrected):>9s}"
        )

    print("─" * W)
    print("  Δ Abs = Final - SP (absolute improvement)")
    print("  Δ Rel = Δ / SP (relative improvement)")
    print("  Recovery% = Δ / (100% - SP) (fraction of remaining gap closed)")
    print("=" * W)


# ===================================================================
# ANALYSIS 4: Coverage vs Accuracy Analysis
# ===================================================================

def analysis_coverage_accuracy(all_data, verdicts=None, seed=42):
    """Analyze the relationship between type coverage and accuracy."""
    W = 100
    print("\n" + "=" * W)
    print("  COVERAGE vs ACCURACY (Calibration Analysis)")
    print("=" * W)

    header = (
        f"{'Model':<20s} │ {'Coverage':>8s} │ {'APE Final':>14s} │ "
        f"{'Direction':>10s} │ {'Interpretation':>25s}"
    )
    print(header)
    print("─" * W)

    for slug in sorted(all_data.keys(), key=lambda s: MMLU_PRO.get(s, 0), reverse=True):
        data = all_data[slug]
        name = MODEL_DISPLAY.get(slug, slug[:20])

        coverage = get_metric(data, "mathtypes", "aggregate", "avg_coverage", "mean")
        final    = get_metric(data, "mathtypes", "aggregate", "final_accuracy", "mean")
        fin_ci   = get_metric_ci(verdicts, slug, "final", seed=seed)[1]

        direction = "—"
        interpretation = "—"
        if coverage is not None and final is not None:
            if coverage > 0.85 and final < 0.60:
                direction = "↑cov ↓acc"
                interpretation = "Over-formalizing (miscalib.)"
            elif coverage < 0.75 and final > 0.80:
                direction = "↓cov ↑acc"
                interpretation = "Well-calibrated (honest)"
            elif coverage > 0.80 and final > 0.80:
                direction = "↑cov ↑acc"
                interpretation = "Strong all-around"
            else:
                direction = "mixed"
                interpretation = "Moderate calibration"

        print(
            f"{name:<20s} │ {fmt_pct(coverage):>8s} │ "
            f"{fmt_pct_ci(final, fin_ci):>14s} │ "
            f"{direction:>10s} │ {interpretation:>25s}"
        )

    print("─" * W)
    print("  High coverage + low accuracy = model over-formalizes")
    print("  Low coverage + high accuracy = model is well-calibrated (honest about informal steps)")
    print("=" * W)


# ===================================================================
# ANALYSIS 5: Correct-but-Unfaithful Deep Dive
# ===================================================================

def analysis_unfaithful_deep_dive(all_data):
    """Identify which questions most often have correct answers with flawed reasoning."""
    print("\n" + "=" * 80)
    print("  CORRECT-BUT-UNFAITHFUL: Which questions fool direct inference?")
    print("=" * 80)

    global_cbu = defaultdict(lambda: {"models": [], "total_freq": 0})

    for slug, data in all_data.items():
        name = MODEL_DISPLAY.get(slug, slug[:20])
        cbu = get_metric(data, "laaj", "aggregate", "correct_but_unfaithful_frequency")
        if cbu:
            for qid, freq in cbu.items():
                global_cbu[qid]["models"].append((name, freq))
                global_cbu[qid]["total_freq"] += freq

    if not global_cbu:
        print("  No correct-but-unfaithful cases found.")
        print("=" * 80)
        return

    sorted_cbu = sorted(global_cbu.items(), key=lambda x: -x[1]["total_freq"])

    print(f"\n  {'Question':<35s} │ {'Total Freq':>10s} │ {'Models affected'}")
    print("  " + "─" * 80)

    for qid, info in sorted_cbu[:15]:
        models_str = ", ".join(f"{m}({f})" for m, f in info["models"])
        print(f"  {qid:<35s} │ {info['total_freq']:>10d} │ {models_str}")

    print("  " + "─" * 80)
    print("  These questions produce correct final answers through flawed reasoning.")
    print("  They are invisible to standard accuracy metrics but caught by LaaJ + MathTypes.")
    print("=" * 80)


# ===================================================================
# ANALYSIS 6: Three-Way Verdict Comparison
# ===================================================================

def analysis_three_way_verdicts(all_data, verdicts=None, seed=42):
    """Compare what each pipeline says about each model's real capability."""
    W = 130
    print("\n" + "=" * W)
    print("  THREE-WAY CAPABILITY ASSESSMENT")
    print("  What does each pipeline tell us about real reasoning ability?")
    print("=" * W)

    header = (
        f"{'Model':<20s} │ {'DI Says':>14s} │ {'LaaJ Says':>14s} │ "
        f"{'APE Says':>14s} │ {'True Floor':>14s} │ {'Assessment'}"
    )
    print(header)
    print("─" * W)

    for slug in sorted(all_data.keys(), key=lambda s: MMLU_PRO.get(s, 0), reverse=True):
        data = all_data[slug]
        name = MODEL_DISPLAY.get(slug, slug[:20])

        di_acc    = get_di_accuracy(data)
        laaj_adj  = get_metric(data, "laaj",    "aggregate", "adjusted_accuracy", "mean")
        ape_final = get_metric(data, "mathtypes", "aggregate", "final_accuracy",   "mean")

        verified_measures = [x for x in [laaj_adj, ape_final] if x is not None]
        true_floor = min(verified_measures) if verified_measures else None

        di_ci   = get_metric_ci(verdicts, slug, "di",       seed=seed)[1]
        ladj_ci = get_metric_ci(verdicts, slug, "laaj_adj", seed=seed)[1]
        fin_ci  = get_metric_ci(verdicts, slug, "final",    seed=seed)[1]

        assessment = "—"
        if di_acc is not None and true_floor is not None:
            inflation = di_acc - true_floor
            if inflation < 0.05:
                assessment = "Accurate self-report"
            elif inflation < 0.15:
                assessment = "Mildly inflated"
            elif inflation < 0.30:
                assessment = "Significantly inflated"
            else:
                assessment = "Severely inflated"

        print(
            f"{name:<20s} │ "
            f"{fmt_pct_ci(di_acc, di_ci):>14s} │ "
            f"{fmt_pct_ci(laaj_adj, ladj_ci):>14s} │ "
            f"{fmt_pct_ci(ape_final, fin_ci):>14s} │ "
            f"{fmt_pct(true_floor):>14s} │ "
            f"{assessment}"
        )

    print("─" * W)
    print("  DI Says = what the model claims (unverified)")
    print("  LaaJ Says = DI adjusted by LLM judge (semi-verified)")
    print("  APE Says = formally verified accuracy")
    print("  True Floor = min(LaaJ Adjusted, APE Final) — most conservative estimate")
    print("=" * W)


# ===================================================================
# ANALYSIS 7: Summary Statistics
# ===================================================================

def analysis_summary_stats(all_data, seed=42):
    """Compute aggregate statistics across all models with bootstrap CIs."""
    print("\n" + "=" * 75)
    print("  AGGREGATE STATISTICS ACROSS ALL MODELS")
    print("  CIs bootstrapped over the per-model means (cross-model uncertainty)")
    print("=" * 75)

    di_accs = []
    laaj_adjs = []
    ape_finals = []
    ape_sps = []
    form_taxes = []
    faith_rates = []

    for slug, data in all_data.items():
        di    = get_di_accuracy(data)
        laaj  = get_metric(data, "laaj",    "aggregate", "adjusted_accuracy",    "mean")
        ape_f = get_metric(data, "mathtypes", "aggregate", "final_accuracy",        "mean")
        ape_s = get_metric(data, "mathtypes", "aggregate", "single_pass_accuracy", "mean")
        faith = get_metric(data, "laaj",    "aggregate", "faithful_rate",         "mean")

        if di    is not None: di_accs.append(di)
        if laaj  is not None: laaj_adjs.append(laaj)
        if ape_f is not None: ape_finals.append(ape_f)
        if ape_s is not None: ape_sps.append(ape_s)
        if faith is not None: faith_rates.append(faith)
        if di is not None and ape_f is not None:
            form_taxes.append(di - ape_f)

    def stats(vals, label):
        if not vals:
            print(f"  {label:<38s}: no data")
            return
        mean = sum(vals) / len(vals)
        point, ci = bootstrap_ci(vals, seed=seed)
        ci_str = fmt_pct_ci(point, ci) if point is not None else f"{mean*100:5.1f}%"
        print(f"  {label:<38s}: {ci_str}  (n={len(vals)})")

    stats(di_accs,    "Mean DI Accuracy")
    stats(laaj_adjs,  "Mean LaaJ Adjusted Accuracy")
    stats(faith_rates,"Mean Faithfulness Rate")
    stats(ape_sps,    "Mean MathTypes SP Accuracy")
    stats(ape_finals, "Mean MathTypes Final Accuracy")
    stats(form_taxes, "Mean Formalization Tax")

    if di_accs and laaj_adjs:
        mean_di   = sum(di_accs)   / len(di_accs)
        mean_laaj = sum(laaj_adjs) / len(laaj_adjs)
        print(f"\n  Avg accuracy inflation (DI - LaaJ): {(mean_di - mean_laaj)*100:.1f}pp")
        print(f"  -> {((mean_di - mean_laaj) / mean_di)*100:.1f}% of reported accuracy is inflated")

    print("=" * 75)


# ===================================================================
# EXPORT
# ===================================================================

def export_csv(rows, path):
    """Export comparison table to CSV."""
    import csv
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model", "MMLU-Pro", "DI_Accuracy", "LaaJ_Adjusted",
            "LaaJ_Faithful_Rate", "APE_SinglePass", "APE_Final",
            "Formalization_Tax_pp", "Verification_Premium_pp"
        ])
        for r in rows:
            writer.writerow([
                r["name"],
                r.get("mmlu", ""),
                f"{r['di_acc']:.4f}" if r.get("di_acc") else "",
                f"{r['laaj_adj']:.4f}" if r.get("laaj_adj") else "",
                f"{r['laaj_faith']:.4f}" if r.get("laaj_faith") else "",
                f"{r['ape_sp']:.4f}" if r.get("ape_sp") else "",
                f"{r['ape_final']:.4f}" if r.get("ape_final") else "",
                f"{r['form_tax']*100:.1f}" if r.get("form_tax") else "",
                f"{r['verif_prem']*100:.1f}" if r.get("verif_prem") else "",
            ])
    print(f"\nCSV exported to: {path}")


# ===================================================================
# FOREST PLOTS
# ===================================================================

def analysis_forest_plots(all_data, verdicts, plots_dir, seed=42):
    """Generate gradient forest plots for all four accuracy metrics."""
    from pathlib import Path as _Path
    pd = _Path(plots_dir)
    pd.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating forest plots → {pd}")
    save_forest_plots(
        verdicts=verdicts,
        all_data=all_data,
        model_display=MODEL_DISPLAY,
        plots_dir=pd,
        n_iter=10_000,
        seed=seed,
    )


# ===================================================================
# MAIN
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="JEE Advanced Comparative Analysis")
    parser.add_argument("--models", nargs="*", help="Specific model slugs to analyze")
    parser.add_argument("--skip-models", nargs="*", default=[],
                        help="Model slugs to exclude from analysis (matches folder names in results/generic_results/hard)")
    parser.add_argument("--mathtypes-dir", default=MATHTYPES_DIR)
    parser.add_argument("--direct-dir", default=DIRECT_DIR)
    parser.add_argument("--laaj-dir", default=LAAJ_DIR)
    parser.add_argument("--output-csv", help="Export comparison table to CSV")
    parser.add_argument("--skip", nargs="*", default=[],
                        help="Analyses to skip (table, faith, correction, coverage, unfaithful, threeway, summary, plots)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip gradient forest plot generation")
    parser.add_argument("--seed", type=int, default=42,
                        help="Bootstrap RNG seed (default: 42)")
    parser.add_argument("--plots-dir",
                        default=str(Path(__file__).parent / "analysis_plots"),
                        help="Output directory for forest plot PNG/PDF files")

    args = parser.parse_args()
    seed = args.seed

    mathtypes_dir = args.mathtypes_dir
    direct_dir  = args.direct_dir
    laaj_dir    = args.laaj_dir

    skip_models = set(args.skip_models or [])

    print("Loading results...")
    all_data = load_all_results(
        models=args.models,
        mathtypes_dir=mathtypes_dir,
        direct_dir=direct_dir,
        laaj_dir=laaj_dir,
    )
    if skip_models:
        all_data = {k: v for k, v in all_data.items() if k not in skip_models}
        print(f"  Skipping: {', '.join(sorted(skip_models))}")
    print(f"  Found {len(all_data)} model(s)")

    for slug, data in all_data.items():
        sources = []
        if data["mathtypes"]: sources.append("MathTypes")
        if data["direct"]:  sources.append("DI")
        if data["laaj"]:    sources.append("LaaJ")
        name = MODEL_DISPLAY.get(slug, slug)
        print(f"  {name}: {', '.join(sources) or 'no data found'}")

    print("\nLoading per-question verdicts for bootstrap CI...")
    verdicts = load_all_verdicts(all_data, mathtypes_dir, direct_dir, laaj_dir)
    n_with_data = sum(
        1 for v in verdicts.values() if any(v[m] for m in v)
    )
    print(f"  Verdict data found for {n_with_data}/{len(all_data)} model(s)")

    skip = set(args.skip or [])

    rows = None
    if "table" not in skip:
        rows = analysis_comparison_table(all_data, verdicts=verdicts, seed=seed)
    if "faith" not in skip:
        analysis_faithfulness_gap(all_data, verdicts=verdicts, seed=seed)
    if "correction" not in skip:
        analysis_correction_loop(all_data, verdicts=verdicts, seed=seed)
    if "coverage" not in skip:
        analysis_coverage_accuracy(all_data, verdicts=verdicts, seed=seed)
    if "unfaithful" not in skip:
        analysis_unfaithful_deep_dive(all_data)
    if "threeway" not in skip:
        analysis_three_way_verdicts(all_data, verdicts=verdicts, seed=seed)
    if "summary" not in skip:
        analysis_summary_stats(all_data, seed=seed)

    if not args.no_plots and "plots" not in skip:
        analysis_forest_plots(all_data, verdicts, args.plots_dir, seed=seed)

    if args.output_csv and rows:
        export_csv(rows, args.output_csv)


if __name__ == "__main__":
    main()
