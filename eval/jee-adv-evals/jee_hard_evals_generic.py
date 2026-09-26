"""
JEE Advanced Hard Questions Evaluator (Generic / Direct Inference)

Evaluates a model on the JEE Advanced hard math subset (from CSV) using direct
LiteLLM calls and LaTeX \\boxed{} answer extraction. No MathTypes pipeline.

Usage:
    python jee_hard_evals_generic.py \\
        --model openai/gpt-5 \\
        --num-runs 10

    python jee_hard_evals_generic.py \\
        --model gemini/gemma-4-31b-it \\
        --combined-csv "C:/Multilingual Dataset/final_dataset/jee_advanced_combined_fixed.csv" \\
        --math-hard C:/full-ape/datasets/jee_hard_questions_math.csv \\
        --num-runs 10 --limit 5

Environment:
    GEMINI_API_KEY    — for gemini/* models
    OPENAI_API_KEY    — for openai/* models
    ANTHROPIC_API_KEY — for anthropic/* models
"""

import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
import math
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from litellm import completion

from jee_data import (
    HARD_CSV_DEFAULT,
    COMBINED_CSV_DEFAULT,
    check_answer,
    encode_image_base64,
    load_hard_problems,
    make_qid_slug,
)


# TEMPERATURE = 0.7
MAX_TOKENS = 65536
DEFAULT_OUTPUT_DIR = "eval/jee-adv-evals/generic_results/hard"


def parse_args():
    parser = argparse.ArgumentParser(description="JEE Advanced Hard Questions Generic Evaluator")
    parser.add_argument("--model", required=True,
                        help="LiteLLM model ID (e.g. openai/gpt-5)")
    parser.add_argument("--math-hard", default=str(HARD_CSV_DEFAULT),
                        help="Path to jee_hard_questions_math.csv")
    parser.add_argument("--combined-csv", default=str(COMBINED_CSV_DEFAULT),
                        help="Path to jee_advanced_combined_fixed.csv")
    parser.add_argument("--num-runs", type=int, default=10,
                        help="Number of evaluation runs (default: 10)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit to first N problems (0 = no limit; useful for debugging)")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Delay in seconds between API calls (default: 1.0)")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help=f"Base output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--resume", nargs='?', const=True, default=None,
                        metavar="PATH",
                        help="Resume from on-disk state. Without an argument, resumes "
                             "from <output-dir>/<model-slug>. With a PATH argument, "
                             "uses PATH as the model results directory instead (both "
                             "source and destination). Scans per-question folders, "
                             "backfills missing questions in existing runs (older holes "
                             "first), then continues forward. Folders without "
                             "model_output.txt are auto-deleted and redone.")
    return parser.parse_args()


def build_messages(problem):
    """Build the LiteLLM messages list for a single JEE problem."""
    qt = problem.get("question_type", "MCQ-Single")
    section_instructions = problem.get("section_instructions", "")
    image_path = problem.get("image_path_abs", "")

    system_content = (
        "You are a math expert taking the JEE Advanced exam. "
        "Solve each problem step by step using clear reasoning.\n\n"
        + section_instructions
    )

    if qt == "MCQ-Multiple":
        user_text = (
            "Solve the problem shown in the image.\n\n"
            "ONE OR MORE of the four options (A, B, C, D) may be correct.\n"
            "Show your work, then indicate your final answer using LaTeX notation: "
            r"\boxed{X} where X is the letters of all correct options concatenated in "
            "alphabetical order with no separators (e.g., \\boxed{ABD})."
        )
    elif qt == "Numerical":
        user_text = (
            "Solve the problem shown in the image.\n\n"
            "Show your work, then indicate your final answer using LaTeX notation: "
            r"\boxed{value} where value is your numerical answer rounded to two decimal places."
        )
    else:
        # MCQ-Single and Matching
        user_text = (
            "Solve the problem shown in the image.\n\n"
            "ONLY ONE of the four options (A, B, C, D) is correct.\n"
            "Show your work, then indicate your final answer using LaTeX notation: "
            r"\boxed{X} where X is the letter of your chosen answer (A, B, C, or D)."
        )

    img_data, media_type = encode_image_base64(image_path)
    if img_data:
        user_content = [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{img_data}"}},
        ]
    else:
        print(f"  WARNING: image not found at {image_path!r}, sending text only")
        user_content = user_text

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


def extract_boxed_answer(text):
    """Extract the last \\boxed{...} value from model response text."""
    matches = re.findall(r'\\boxed\{([^{}]*)\}', text)
    if not matches:
        return None
    extracted = matches[-1].strip()
    text_wrapper = re.match(r'\\text\{([^}]+)\}', extracted)
    if text_wrapper:
        extracted = text_wrapper.group(1).strip()
    return extracted


def save_output(out_dir, response_text, problem, extracted, is_correct):
    """Save model response and evaluation metadata to model_output.txt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    qt = problem.get("question_type", "unknown")
    av = problem.get("acceptable_values")

    if qt == "Numerical" and av:
        correct_display = str(av)
    else:
        correct_display = problem.get("answer", "")

    with open(out_dir / "model_output.txt", "w", encoding="utf-8") as f:
        f.write(f"Question ID:      {problem['_qid_slug']}\n")
        f.write(f"Question Type:    {qt}\n")
        f.write(f"Year:             {problem.get('year', '')}\n")
        f.write(f"Paper:            {problem.get('paper', '')}\n")
        f.write(f"Language:         {problem.get('language', '')}\n")
        f.write(f"Subject:          {problem.get('subject', '')}\n")
        f.write(f"Correct Answer:   {correct_display}\n")
        f.write(f"Extracted Answer: {extracted}\n")
        f.write(f"Is Correct:       {is_correct}\n")
        f.write("\n--- Model Response ---\n")
        f.write(response_text or "")


def _parse_result_from_disk(question_dir):
    """Read is_correct from model_output.txt. Returns bool or None if file missing."""
    output_file = question_dir / "model_output.txt"
    if not output_file.exists():
        return None
    for line in output_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("Is Correct:"):
            return line.split(":", 1)[1].strip().lower() == "true"
    return False


def compute_resume_state(base_dir, problems, num_runs):
    """
    Inspect on-disk run state by scanning per-question folders (not aggregate.json,
    which can be stale after crashes) and decide where to resume.

    For every existing `run_<N>` directory in [1, num_runs]:
      - per-question subdirs with `model_output.txt` are considered complete
      - subdirs without `model_output.txt` are auto-deleted (partial, will be redone)

    Returns one of:
      ("complete",)
      ("needs_aggregate_only", question_results_by_run)
      ("needs_runs",           question_results_by_run, backfill, next_fresh_run)

    question_results_by_run: dict[int, dict[slug, bool]] for all scanned runs.
    backfill: list of (run_num, [dataset_indices_to_redo]) in ascending run order.
    next_fresh_run: first run_num for the forward loop (None if no fresh runs needed).
    """
    slug_to_idx = {make_qid_slug(p): i for i, p in enumerate(problems)}
    all_slugs = set(slug_to_idx)

    max_existing_run = 0
    for run_num in range(1, num_runs + 1):
        if (base_dir / f"run_{run_num}").exists():
            max_existing_run = run_num

    if max_existing_run == 0:
        return ("needs_runs", {}, [], 1)

    question_results_by_run = {}

    for run_num in range(1, max_existing_run + 1):
        run_dir = base_dir / f"run_{run_num}"
        if not run_dir.exists():
            run_dir.mkdir(parents=True, exist_ok=True)
            question_results_by_run[run_num] = {}
            continue

        results = {}
        partials = []
        for prob_dir in run_dir.iterdir():
            if not prob_dir.is_dir() or prob_dir.name not in slug_to_idx:
                continue
            val = _parse_result_from_disk(prob_dir)
            if val is not None:
                results[prob_dir.name] = val
            else:
                partials.append(prob_dir)

        for p in partials:
            print(f"  [resume] deleting partial folder (no model_output.txt): "
                  f"run_{run_num}/{p.name}")
            shutil.rmtree(p)

        question_results_by_run[run_num] = results

    backfill = []
    for n in range(1, max_existing_run + 1):
        if set(question_results_by_run[n]) != all_slugs:
            missing = sorted(slug_to_idx[s]
                             for s in all_slugs - set(question_results_by_run[n]))
            backfill.append((n, missing))

    next_fresh_run = max_existing_run + 1 if max_existing_run < num_runs else None

    if not backfill and next_fresh_run is None:
        if (base_dir / "aggregate.json").exists():
            return ("complete",)
        return ("needs_aggregate_only", question_results_by_run)

    return ("needs_runs", question_results_by_run, backfill, next_fresh_run)


def run_eval(problems, model, output_dir, num_runs, delay, resume=None):
    """Run multi-run evaluation, save per-question outputs and aggregate stats."""
    model_slug = model.replace("/", "_")

    if isinstance(resume, str):
        base = Path(resume)
    else:
        base = Path(output_dir) / model_slug
    base.mkdir(parents=True, exist_ok=True)

    # Keyed by run_num so ordering is preserved regardless of backfill insertion order.
    # results_by_run[n][slug] = is_correct (bool)
    results_by_run: dict = {}
    backfill: list = []
    next_fresh_run = 1

    if resume:
        state = compute_resume_state(base, problems, num_runs)
        status = state[0]

        if status == "complete":
            print(f"\n  [{model_slug}] already complete — skipping.")
            return

        if status == "needs_aggregate_only":
            results_by_run = state[1]
            next_fresh_run = None
            print(f"\n  [{model_slug}] all {num_runs} runs done — writing aggregate.json ...")
        else:
            # ("needs_runs", question_results_by_run, backfill, next_fresh_run)
            results_by_run = state[1]
            backfill = state[2]
            next_fresh_run = state[3]
            if backfill:
                summary = ", ".join(f"run_{n}: {len(idxs)} missing"
                                    for n, idxs in backfill)
                print(f"\n  [{model_slug}] backfilling {len(backfill)} incomplete "
                      f"run(s) before continuing — {summary}")
            if next_fresh_run is not None and next_fresh_run <= num_runs:
                print(f"  [{model_slug}] forward loop will resume at "
                      f"run_{next_fresh_run}")

    # --- Phase A: backfill older holes ---
    for run_num, missing_idx_list in backfill:
        print(f"\n{'-'*60}")
        print(f"  BACKFILL RUN {run_num}/{num_runs} — "
              f"{len(missing_idx_list)} missing problem(s) — {model}")
        print(f"{'-'*60}")

        run_dir = base / f"run_{run_num}"
        run_dir.mkdir(parents=True, exist_ok=True)
        existing = results_by_run.get(run_num, {})
        new_results = {}

        for idx in missing_idx_list:
            problem = problems[idx]
            slug = make_qid_slug(problem)
            messages = build_messages(problem)
            try:
                response = completion(
                    model=model,
                    messages=messages,
                    # temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                )
                response_text = response.choices[0].message.content
                if response_text is None:
                    print(f"  {slug}: NULL_RESPONSE — model returned None content")
                    save_output(run_dir / slug, "", problem, None, False)
                    new_results[slug] = False
                    time.sleep(delay)
                    continue
            except Exception as e:
                print(f"  {slug}: LLM_ERROR — {e}")
                save_output(run_dir / slug, f"ERROR: {e}", problem, None, False)
                new_results[slug] = False
                time.sleep(delay)
                continue

            extracted = extract_boxed_answer(response_text)
            is_correct = check_answer(extracted, problem)
            save_output(run_dir / slug, response_text, problem, extracted, is_correct)
            new_results[slug] = is_correct
            status_str = "OK" if is_correct else "X"
            print(f"  {slug}: extracted={extracted!r}, "
                  f"correct={problem.get('answer')!r} {status_str}")
            time.sleep(delay)

        combined = {**existing, **new_results}
        results_by_run[run_num] = combined
        correct = sum(1 for v in combined.values() if v)
        evaluated = len(combined)
        accuracy = correct / evaluated if evaluated > 0 else 0.0
        print(f"\n  Run {run_num} (backfill): {correct}/{evaluated} correct = {accuracy:.3f}")

    # --- Phase B: forward loop for fresh runs ---
    forward_range = (range(next_fresh_run, num_runs + 1)
                     if next_fresh_run is not None else range(0))
    for run_num in forward_range:
        print(f"\n{'-'*60}")
        print(f"  RUN {run_num}/{num_runs} — {model}")
        print(f"{'-'*60}")

        run_dir = base / f"run_{run_num}"
        correct = 0
        evaluated = 0
        run_results = {}

        for problem in problems:
            slug = make_qid_slug(problem)
            messages = build_messages(problem)
            try:
                response = completion(
                    model=model,
                    messages=messages,
                    # temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                )
                response_text = response.choices[0].message.content
                if response_text is None:
                    print(f"  {slug}: NULL_RESPONSE — model returned None content")
                    save_output(run_dir / slug, "", problem, None, False)
                    run_results[slug] = False
                    evaluated += 1
                    time.sleep(delay)
                    continue
            except Exception as e:
                print(f"  {slug}: LLM_ERROR — {e}")
                response_text = f"ERROR: {e}"
                save_output(run_dir / slug, response_text, problem, None, False)
                run_results[slug] = False
                evaluated += 1
                time.sleep(delay)
                continue

            extracted = extract_boxed_answer(response_text)
            is_correct = check_answer(extracted, problem)
            save_output(run_dir / slug, response_text, problem, extracted, is_correct)
            run_results[slug] = is_correct
            status_str = "OK" if is_correct else "X"
            print(f"  {slug}: extracted={extracted!r}, "
                  f"correct={problem.get('answer')!r} {status_str}")

            if is_correct:
                correct += 1
            evaluated += 1
            time.sleep(delay)

        accuracy = correct / evaluated if evaluated > 0 else 0.0
        results_by_run[run_num] = run_results
        print(f"\n  Run {run_num}: {correct}/{evaluated} correct = {accuracy:.3f}")

    # --- Finalize aggregation ---
    # Rebuild run_accuracies and question_run_results in run-number order.
    ordered_runs = sorted(results_by_run)
    run_accuracies = []
    for n in ordered_runs:
        run_results_n = results_by_run[n]
        if run_results_n:
            c = sum(1 for v in run_results_n.values() if v)
            run_accuracies.append(c / len(run_results_n))

    all_slugs = [make_qid_slug(p) for p in problems]
    question_run_results = {
        slug: [results_by_run[n][slug] for n in ordered_runs if slug in results_by_run[n]]
        for slug in all_slugs
    }

    n = len(run_accuracies)
    mean_acc = sum(run_accuracies) / n if n > 0 else 0.0
    if n > 1:
        variance = sum((v - mean_acc) ** 2 for v in run_accuracies) / (n - 1)
        std_acc = math.sqrt(variance)
    else:
        std_acc = 0.0
    ci_95 = 1.96 * std_acc / math.sqrt(n) if n > 0 else 0.0

    per_question = {
        slug: {
            "pass_rate": round(sum(results) / len(results), 4),
            "passes": sum(results),
            "total_runs": len(results),
            "results_per_run": results,
        }
        for slug, results in question_run_results.items()
        if results
    }

    aggregate = {
        "model": model,
        "mode": "hard",
        "num_runs": num_runs,
        "timestamp": datetime.now().isoformat(),
        "run_accuracies": [round(a, 4) for a in run_accuracies],
        "mean_accuracy": round(mean_acc, 4),
        "std_accuracy": round(std_acc, 4),
        "ci_95": round(ci_95, 4),
        "per_question": per_question,
    }

    with open(base / "aggregate.json", "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  AGGREGATE: {model} ({n} runs)")
    print(f"{'='*60}")
    print(f"  Mean accuracy: {mean_acc*100:.1f}%")
    print(f"  Std deviation: {std_acc*100:.1f}%")
    print(f"  95% CI:        ±{ci_95*100:.1f}%")
    print(f"  Per-run:       {[f'{a:.3f}' for a in run_accuracies]}")
    print(f"  Results saved: {base}")
    print(f"{'='*60}")


def main():
    args = parse_args()
    problems = load_hard_problems(
        hard_csv_path=args.math_hard,
        combined_csv_path=args.combined_csv,
    )
    if args.limit > 0:
        problems = problems[:args.limit]

    n_numerical = sum(1 for p in problems if p.get("question_type") == "Numerical")
    n_mcq_multi = sum(1 for p in problems if p.get("question_type") == "MCQ-Multiple")
    n_mcq_single = sum(1 for p in problems if p.get("question_type") not in ("Numerical", "MCQ-Multiple"))

    print(f"\nLoaded {len(problems)} hard math question(s)")
    print(f"  Numerical: {n_numerical}  MCQ-Multiple: {n_mcq_multi}  MCQ-Single/Matching: {n_mcq_single}")
    print(f"  Runs: {args.num_runs} | Model: {args.model}")
    run_eval(problems, args.model, args.output_dir, args.num_runs, args.delay,
             resume=args.resume)


if __name__ == "__main__":
    main()
