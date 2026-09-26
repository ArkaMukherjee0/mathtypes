"""
JEE Advanced Full Math Evaluator (Generic / Direct Inference)

Evaluates a model on all JEE Advanced Mathematics questions (both languages,
all question types) using direct LiteLLM calls and LaTeX \\boxed{} answer
extraction. No MathTypes pipeline.

Usage:
    python jee_full_evals_generic.py \\
        --model openai/gpt-5 \\
        --num-runs 3

    python jee_full_evals_generic.py \\
        --model gemini/gemma-4-31b-it \\
        --combined-csv "C:/Multilingual Dataset/final_dataset/jee_advanced_combined_fixed.csv" \\
        --num-runs 3 --limit 10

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
import time
from datetime import datetime
from pathlib import Path

from litellm import completion

from jee_data import (
    COMBINED_CSV_DEFAULT,
    check_answer,
    encode_image_base64,
    load_full_problems,
    make_qid_slug,
)


TEMPERATURE = 0.7
MAX_TOKENS = 4096
DEFAULT_OUTPUT_DIR = "eval/jee-adv-evals/generic_results/full"


def parse_args():
    parser = argparse.ArgumentParser(description="JEE Advanced Full Math Generic Evaluator")
    parser.add_argument("--model", required=True,
                        help="LiteLLM model ID (e.g. openai/gpt-5)")
    parser.add_argument("--combined-csv", default=str(COMBINED_CSV_DEFAULT),
                        help="Path to jee_advanced_combined_fixed.csv")
    parser.add_argument("--num-runs", type=int, default=3,
                        help="Number of evaluation runs (default: 3)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit to first N problems (0 = no limit; useful for debugging)")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Delay in seconds between API calls (default: 1.0)")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help=f"Base output directory (default: {DEFAULT_OUTPUT_DIR})")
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


def run_eval(problems, model, output_dir, num_runs, delay):
    """Run multi-run evaluation, save per-question outputs and aggregate stats."""
    model_slug = model.replace("/", "_")
    base = Path(output_dir) / model_slug
    base.mkdir(parents=True, exist_ok=True)

    run_accuracies = []
    question_run_results = {make_qid_slug(p): [] for p in problems}

    for run_idx in range(1, num_runs + 1):
        print(f"\n{'-'*60}")
        print(f"  RUN {run_idx}/{num_runs} — {model}")
        print(f"{'-'*60}")

        run_dir = base / f"run_{run_idx}"
        correct = 0
        evaluated = 0

        for problem in problems:
            slug = make_qid_slug(problem)

            messages = build_messages(problem)

            try:
                response = completion(
                    model=model,
                    messages=messages,
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                )
                response_text = response.choices[0].message.content
            except Exception as e:
                print(f"  {slug}: LLM_ERROR — {e}")
                response_text = f"ERROR: {e}"
                save_output(run_dir / slug, response_text, problem, None, False)
                question_run_results[slug].append(False)
                evaluated += 1
                time.sleep(delay)
                continue

            extracted = extract_boxed_answer(response_text)
            is_correct = check_answer(extracted, problem)

            save_output(run_dir / slug, response_text, problem, extracted, is_correct)
            question_run_results[slug].append(is_correct)

            status = "OK" if is_correct else "X"
            print(
                f"  {slug}: extracted={extracted!r}, "
                f"correct={problem.get('answer')!r} {status}"
            )

            if is_correct:
                correct += 1
            evaluated += 1
            time.sleep(delay)

        accuracy = correct / evaluated if evaluated > 0 else 0.0
        run_accuracies.append(accuracy)
        print(f"\n  Run {run_idx}: {correct}/{evaluated} correct = {accuracy:.3f}")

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
        "mode": "full",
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
    problems = load_full_problems(combined_csv_path=args.combined_csv)
    if args.limit > 0:
        problems = problems[:args.limit]

    from collections import Counter
    qt_counts = Counter(p.get("question_type") for p in problems)
    lang_counts = Counter(p.get("language") for p in problems)

    print(f"\nLoaded {len(problems)} JEE Advanced Math question(s)")
    print(f"  Question types: {dict(qt_counts)}")
    print(f"  Languages: {dict(lang_counts)}")
    print(f"  Runs: {args.num_runs} | Model: {args.model}")
    run_eval(problems, args.model, args.output_dir, args.num_runs, args.delay)


if __name__ == "__main__":
    main()
