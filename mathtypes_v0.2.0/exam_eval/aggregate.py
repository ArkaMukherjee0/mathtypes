"""Summarizes exam_eval/results/<run_tag>/ into accuracy + score tables,
plus (when a run_tag has more than one repeat) cross-repeat mean/std/CI and
per-question pass rates -- the input datasets/dataset_sampler.ipynb-style
hard-subset method needs.

Run from mathtypes_v0.2.0/:
    python -m exam_eval.aggregate                          # config.CURRENT_RUN_TAG
    python -m exam_eval.aggregate --run-tag run-v1
    python -m exam_eval.aggregate --exams oxford_tmua,brazil_ime
    python -m exam_eval.aggregate --models gemma-4-31b,qwen-3-6-27b
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict

from . import config


def load_all_results(run_tag: str, model_slugs: "list[str] | None" = None,
                      exams: "list[str] | None" = None) -> "list[dict]":
    rows = []
    run_tag_dir = config.RESULTS_DIR / run_tag
    if not run_tag_dir.exists():
        return rows
    for model_dir in sorted(run_tag_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        if model_slugs is not None and model_dir.name not in model_slugs:
            continue
        for run_dir in sorted(model_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            for exam_dir in sorted(run_dir.iterdir()):
                if not exam_dir.is_dir():
                    continue
                if exams is not None and exam_dir.name not in exams:
                    continue
                for paper_dir in sorted(exam_dir.iterdir()):
                    if not paper_dir.is_dir():
                        continue
                    for f in sorted(paper_dir.glob("*.json")):
                        try:
                            rows.append(config.load_json(f))
                        except Exception:
                            continue
    return rows


def _new_bucket() -> dict:
    return {"n": 0, "correct": 0, "incorrect": 0, "no_answer": 0, "api_error": 0,
            "score": 0.0, "max_score": 0.0}


def _accumulate(bucket: dict, row: dict) -> None:
    bucket["n"] += 1
    status = row["scoring"]["status"] if row["call"]["ok"] else "api_error"
    bucket[status] = bucket.get(status, 0) + 1
    bucket["score"] += row["scoring"]["score"]
    bucket["max_score"] += row["question"]["marks"]


def _finalize(bucket: dict) -> dict:
    attempted = bucket["correct"] + bucket["incorrect"]
    scored_n = bucket["n"] - bucket["api_error"]
    return {
        **bucket,
        "accuracy_of_all": bucket["correct"] / scored_n if scored_n else 0.0,
        "accuracy_of_attempted": bucket["correct"] / attempted if attempted else 0.0,
        "score_pct": bucket["score"] / bucket["max_score"] if bucket["max_score"] else 0.0,
    }


def build_summary(rows: "list[dict]") -> dict:
    overall: "dict[str, dict]" = defaultdict(_new_bucket)
    by_exam: "dict[tuple, dict]" = defaultdict(_new_bucket)
    by_paper: "dict[tuple, dict]" = defaultdict(_new_bucket)
    by_language: "dict[tuple, dict]" = defaultdict(_new_bucket)
    by_qtype: "dict[tuple, dict]" = defaultdict(_new_bucket)
    by_answer_format: "dict[tuple, dict]" = defaultdict(_new_bucket)

    for row in rows:
        model = row["_meta"]["model_slug"]
        q = row["question"]
        _accumulate(overall[model], row)
        _accumulate(by_exam[(model, q["exam"])], row)
        _accumulate(by_paper[(model, q["exam"], q["paper"])], row)
        _accumulate(by_language[(model, q["language"])], row)
        _accumulate(by_qtype[(model, q["question_type"])], row)
        _accumulate(by_answer_format[(model, q["answer_format"])], row)

    return {
        "overall": {k: _finalize(v) for k, v in overall.items()},
        "by_exam": {f"{k[0]} / {k[1]}": _finalize(v) for k, v in by_exam.items()},
        "by_paper": {f"{k[0]} / {k[1]} / {k[2]}": _finalize(v) for k, v in by_paper.items()},
        "by_language": {f"{k[0]} / {k[1]}": _finalize(v) for k, v in by_language.items()},
        "by_question_type": {f"{k[0]} / {k[1]}": _finalize(v) for k, v in by_qtype.items()},
        "by_answer_format": {f"{k[0]} / {k[1]}": _finalize(v) for k, v in by_answer_format.items()},
    }


def build_repeat_stats(rows: "list[dict]") -> dict:
    """Cross-repeat statistics within one run_tag: per-model run-to-run
    accuracy (mean/std/95% CI) and per-question pass rate across the
    repeats actually present."""
    by_model_run: "dict[tuple, dict]" = defaultdict(_new_bucket)
    by_model_question: "dict[tuple, list]" = defaultdict(list)

    for row in rows:
        meta = row["_meta"]
        model = meta["model_slug"]
        run_index = meta.get("run_index", 1)
        qid = meta["question_id"]
        _accumulate(by_model_run[(model, run_index)], row)
        status = row["scoring"]["status"] if row["call"]["ok"] else "api_error"
        by_model_question[(model, qid)].append(status)

    models = sorted({m for m, _ in by_model_run})
    repeats: "dict[str, dict]" = {}
    for model in models:
        run_indices = sorted(ri for m, ri in by_model_run if m == model)
        accuracies = [_finalize(by_model_run[(model, ri)])["accuracy_of_all"] for ri in run_indices]
        n = len(accuracies)
        mean = sum(accuracies) / n if n else 0.0
        std = math.sqrt(sum((a - mean) ** 2 for a in accuracies) / n) if n else 0.0
        half_width = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
        repeats[model] = {
            "n_runs": n, "run_indices": run_indices, "run_accuracies": accuracies,
            "mean_accuracy": mean, "std_accuracy": std, "ci_95": [mean - half_width, mean + half_width],
        }

    per_question: "dict[str, dict]" = {}
    for (model, qid), statuses in sorted(by_model_question.items()):
        total = len(statuses)
        passes = sum(1 for s in statuses if s == "correct")
        per_question[f"{model}/{qid}"] = {
            "pass_rate": passes / total if total else 0.0,
            "passes": passes, "total_runs": total,
            "num_incorrect": sum(1 for s in statuses if s == "incorrect"),
            "num_no_answer": sum(1 for s in statuses if s == "no_answer"),
        }

    return {"repeats": repeats, "per_question": per_question}


def print_repeat_stats(repeats: dict) -> None:
    if not repeats:
        return
    print("\n=== Cross-repeat accuracy (per model) ===")
    header = f"{'model':20s} {'n_runs':>6s} {'mean_acc':>9s} {'std':>7s} {'ci_95_lo':>9s} {'ci_95_hi':>9s}"
    print(header)
    print("-" * len(header))
    for model, s in sorted(repeats.items()):
        lo, hi = s["ci_95"]
        print(f"{model:20s} {s['n_runs']:>6d} {s['mean_accuracy']*100:>8.1f}% {s['std_accuracy']*100:>6.1f}% "
              f"{lo*100:>8.1f}% {hi*100:>8.1f}%")


def print_table(title: str, section: dict) -> None:
    print(f"\n=== {title} ===")
    header = f"{'key':48s} {'n':>5s} {'correct':>8s} {'wrong':>6s} {'no_ans':>7s} {'err':>4s} {'acc(all)':>9s} {'acc(att)':>9s} {'score':>9s} {'score%':>8s}"
    print(header)
    print("-" * len(header))
    for key, s in sorted(section.items()):
        print(f"{key:48s} {s['n']:>5d} {s['correct']:>8d} {s['incorrect']:>6d} "
              f"{s['no_answer']:>7d} {s['api_error']:>4d} {s['accuracy_of_all']*100:>8.1f}% "
              f"{s['accuracy_of_attempted']*100:>8.1f}% {s['score']:>9.2f} {s['score_pct']*100:>7.1f}%")


def main():
    ap = argparse.ArgumentParser(description="Summarize multi-exam eval results")
    ap.add_argument("--models", default=None, help="comma-separated model slugs to include (default: all)")
    ap.add_argument("--exams", default=None, help="comma-separated exam keys to include (default: all)")
    ap.add_argument("--run-tag", default=config.CURRENT_RUN_TAG, help="run generation/variant to summarize")
    args = ap.parse_args()

    model_slugs = [s.strip() for s in args.models.split(",")] if args.models else None
    exams = [s.strip() for s in args.exams.split(",")] if args.exams else None
    rows = load_all_results(args.run_tag, model_slugs, exams)
    if not rows:
        print(f"No result cells found under {config.RESULTS_DIR / args.run_tag}")
        return

    summary = build_summary(rows)
    print_table("Overall, by model", summary["overall"])
    print_table("By model x exam", summary["by_exam"])
    print_table("By model x paper", summary["by_paper"])
    print_table("By model x language", summary["by_language"])
    print_table("By model x question type", summary["by_question_type"])
    print_table("By model x answer format", summary["by_answer_format"])

    repeat_stats = build_repeat_stats(rows)
    print_repeat_stats(repeat_stats["repeats"])
    summary.update(repeat_stats)

    out_path = config.RESULTS_DIR / args.run_tag / "aggregate.json"
    config.save_json_atomic(out_path, summary)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
