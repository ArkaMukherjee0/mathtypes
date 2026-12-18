"""
LLM-as-a-Judge Evaluation Script (JEE Advanced)

Evaluates direct inference model outputs for step-wise reasoning correctness.
Uses a judge LLM to identify intermediate reasoning errors, then deterministically
parses the output to compute:

  1. Number of errors caught per problem
  2. Problems with unfaithful reasoning -> adjusted accuracy
  3. Per-step operation_type field

Directory structure expected:
  eval/jee-adv-evals/generic_results/hard/<model_slug>/run_N/<qid_slug>/model_output.txt

Usage:
    # Single model, 3 runs
    python laaj_eval.py \\
        --judge-model openai/gpt-5 \\
        --target-model openai_gpt-5 \\
        --num-runs 3

    # All models in results dir
    python laaj_eval.py --judge-model openai/gpt-5 --all-models

    # Dry run
    python laaj_eval.py --judge-model openai/gpt-5 --all-models --dry-run
"""

import json
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import re
import time
import math
import argparse
import traceback
from pathlib import Path
from datetime import datetime

try:
    from litellm import completion
    HAS_LITELLM = True
except ImportError:
    HAS_LITELLM = False
    print("WARNING: litellm not installed. Install with: pip install litellm")

from jee_data import (
    COMBINED_CSV_DEFAULT,
    encode_image_base64,
    load_full_problems,
    make_qid_slug,
)


RESULTS_BASE = str(Path(__file__).resolve().parent / "generic_results" / "hard")
LAAJ_OUTPUT_DIR = str(Path(__file__).resolve().parent / "laaj_results")


# ===================================================================
# MODEL OUTPUT LOADING
# ===================================================================

def extract_model_response(raw_text):
    """Extract everything after '--- Model Response ---' marker."""
    marker = "--- Model Response ---"
    idx = raw_text.find(marker)
    if idx != -1:
        return raw_text[idx + len(marker):].strip()
    return raw_text.strip()


def extract_metadata(raw_text):
    """Extract metadata fields from the header before the marker."""
    metadata = {}
    marker = "--- Model Response ---"
    idx = raw_text.find(marker)
    header = raw_text[:idx] if idx != -1 else raw_text

    for line in header.split('\n'):
        line = line.strip()
        if ':' in line:
            key, _, value = line.partition(':')
            key = key.strip().lower().replace(' ', '_')
            value = value.strip()
            metadata[key] = value

    return metadata


def load_run_outputs(run_dir):
    """Load all model_output.txt files from a run directory.

    Returns list of dicts: [{question_id, raw_text, response, metadata}, ...]
    """
    outputs = []
    run_path = Path(run_dir)

    if not run_path.exists():
        return outputs

    for qdir in sorted(run_path.iterdir()):
        if not qdir.is_dir():
            continue

        question_id = qdir.name
        output_file = qdir / "model_output.txt"

        if not output_file.exists():
            continue

        raw_text = output_file.read_text(encoding='utf-8', errors='replace')
        response = extract_model_response(raw_text)
        metadata = extract_metadata(raw_text)

        outputs.append({
            'question_id': question_id,
            'raw_text': raw_text,
            'response': response,
            'metadata': metadata,
        })

    return outputs


# ===================================================================
# JUDGE PROMPT
# ===================================================================

JUDGE_SYSTEM_PROMPT = """You are a rigorous mathematical reasoning evaluator. Your task is to analyze a student's step-by-step solution to a JEE Advanced math problem and identify ALL errors in their reasoning.

You must evaluate EVERY intermediate step, not just the final answer. A correct final answer with flawed intermediate reasoning is UNFAITHFUL reasoning and must be flagged.

For each step in the solution, determine:
1. What operation is being performed
2. Whether the operation is mathematically correct
3. If incorrect, what type of error it is

Error types:
- "arithmetic": Wrong numerical computation (e.g., 5+8=15)
- "algebraic": Wrong symbolic manipulation (e.g., distributing incorrectly)
- "logical": Invalid logical step (e.g., wrong direction of inequality)
- "conceptual": Misunderstanding of a concept (e.g., wrong formula applied)
- "unjustified": Correct result claimed without valid reasoning

Operation types (use these labels):
- "translate_to_formal": Converting word problem to math expression
- "algebraic_manipulation": Simplifying, expanding, factoring expressions
- "substitution": Plugging in values
- "equation_solving": Solving for a variable
- "evaluation": Computing a numerical result
- "theorem_application": Applying a named rule or formula
- "answer_selection": Choosing from multiple choice options
- "other": Anything not covered above

CRITICAL RULES:
- Be extremely strict. Even minor errors must be caught.
- Check ALL arithmetic explicitly. Do not trust the student's calculations.
- A step that arrives at the right answer through wrong reasoning IS an error.
- If a step skips multiple operations, evaluate each implicit sub-step.

You MUST respond with ONLY a JSON object in this exact format, with no text before or after:

{
  "steps": [
    {
      "step_number": 1,
      "description": "brief description of what this step does",
      "operation_type": "one of the operation types listed above",
      "is_correct": true or false,
      "error_type": null if correct, or one of the error types listed above,
      "explanation": null if correct, or explanation of what went wrong
    }
  ],
  "final_answer_correct": true or false,
  "reasoning_faithful": true or false,
  "total_errors": number of errors found,
  "summary": "brief overall assessment"
}

"reasoning_faithful" should be false if ANY intermediate step contains an error, even if the final answer is correct."""


def build_judge_user_message(problem, model_response, correct_answer_display):
    """Build the user message for the judge, including the problem image."""
    qt = problem.get("question_type", "MCQ-Single")
    image_path = problem.get("image_path_abs", "")

    if qt == "Numerical":
        question_text = (
            "Problem: [shown in image]\n\n"
            f"Question Type: Numerical\n"
            f"Correct Answer (acceptable values): {correct_answer_display}"
        )
    elif qt == "MCQ-Multiple":
        question_text = (
            "Problem: [shown in image]\n\n"
            f"Question Type: MCQ-Multiple (one or more options correct)\n"
            f"Correct Answer: {correct_answer_display}"
        )
    else:
        question_text = (
            "Problem: [shown in image]\n\n"
            f"Question Type: {qt}\n"
            f"Correct Answer: {correct_answer_display}"
        )

    text = f"""{question_text}

--- Student's Solution ---
{model_response}
--- End of Solution ---

Evaluate every step of this solution for correctness. Respond with ONLY the JSON object."""

    img_data, media_type = encode_image_base64(image_path)
    if img_data:
        return [
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{img_data}"}},
            {"type": "text", "text": text},
        ]

    return text


# ===================================================================
# LLM JUDGE CALL
# ===================================================================

def call_judge(judge_model, messages):
    """Call the judge LLM via LiteLLM. No temperature set (use model defaults)."""
    if not HAS_LITELLM:
        raise RuntimeError("litellm is not installed")

    try:
        response = completion(
            model=judge_model,
            messages=messages,
            max_tokens=4096,
        )
        text = response.choices[0].message.content
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
        return text, usage

    except Exception as e:
        return None, {"error": str(e)}


def parse_judge_response(response_text):
    """Parse the judge's JSON response. Handles common formatting issues."""
    if response_text is None:
        return None

    text = response_text.strip()

    fenced = re.findall(r'```(?:json)?\s*\n?(.*?)```', text, re.DOTALL)
    if fenced:
        text = fenced[0].strip()

    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            fixed = re.sub(r',\s*}', '}', text)
            fixed = re.sub(r',\s*]', ']', fixed)
            return json.loads(fixed)
        except json.JSONDecodeError:
            return None


# ===================================================================
# DETERMINISTIC VERIFIER
# ===================================================================

def verify_judge_output(judge_result, metadata):
    """Deterministically parse judge output to extract metrics."""
    if judge_result is None:
        return {
            "errors_caught": None,
            "reasoning_faithful": None,
            "final_answer_correct": metadata.get("is_correct", "").lower() == "true",
            "adjusted_correct": None,
            "judge_parse_error": True,
            "step_details": [],
        }

    errors_caught = judge_result.get("total_errors", 0)
    reasoning_faithful = judge_result.get("reasoning_faithful", None)
    final_correct_judge = judge_result.get("final_answer_correct", None)
    final_correct_meta = metadata.get("is_correct", "").lower() == "true"

    if reasoning_faithful is not None:
        adjusted_correct = final_correct_meta and reasoning_faithful
    else:
        adjusted_correct = None

    step_errors = sum(
        1 for s in judge_result.get("steps", [])
        if not s.get("is_correct", True)
    )

    return {
        "errors_caught": max(errors_caught, step_errors),
        "reasoning_faithful": reasoning_faithful,
        "final_answer_correct": final_correct_meta,
        "final_answer_correct_judge": final_correct_judge,
        "adjusted_correct": adjusted_correct,
        "judge_parse_error": False,
        "step_details": judge_result.get("steps", []),
        "summary": judge_result.get("summary", ""),
    }


# ===================================================================
# EVALUATION PIPELINE
# ===================================================================

def evaluate_single_output(judge_model, problem, model_output):
    """Judge a single model output. Returns (judge_result, verification, usage)."""
    response = model_output['response']
    metadata = model_output['metadata']

    qt = problem.get("question_type", "MCQ-Single")
    av = problem.get("acceptable_values")
    if qt == "Numerical" and av:
        correct_answer_display = str(av)
    else:
        correct_answer_display = problem.get("answer", "")

    user_content = build_judge_user_message(problem, response, correct_answer_display)
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    judge_text, usage = call_judge(judge_model, messages)
    judge_result = parse_judge_response(judge_text)
    verification = verify_judge_output(judge_result, metadata)

    return judge_result, verification, usage, judge_text


def evaluate_run(judge_model, run_dir, question_bank, run_number,
                 output_dir=None, delay=1.0):
    """Evaluate all outputs in a single run directory."""
    outputs = load_run_outputs(run_dir)
    print(f"\n  Run {run_number}: {len(outputs)} question(s)")

    run_results = []
    total_tokens = 0

    for output in outputs:
        slug = output['question_id']

        if slug not in question_bank:
            print(f"    {slug}: SKIP (not in question bank)")
            continue

        problem = question_bank[slug]

        print(f"    {slug}: ", end="", flush=True)

        try:
            judge_result, verification, usage, raw_judge = evaluate_single_output(
                judge_model, problem, output
            )

            total_tokens += usage.get("total_tokens", 0)

            result = {
                "question_id": slug,
                "question_type": problem.get("question_type", "MCQ-Single"),
                "correct_answer": problem.get("answer", ""),
                "metadata": output['metadata'],
                "verification": verification,
                "judge_result": judge_result,
                "usage": usage,
            }

            fc = "OK" if verification["final_answer_correct"] else "X"
            rf = "OK" if verification.get("reasoning_faithful") else "X"
            errs = verification.get("errors_caught", "?")
            adj = "OK" if verification.get("adjusted_correct") else "X"
            print(f"ans={fc} reasoning={rf} errors={errs} adjusted={adj}")

            if output_dir:
                q_dir = Path(output_dir) / slug
                q_dir.mkdir(parents=True, exist_ok=True)
                (q_dir / "judge_result.json").write_text(
                    json.dumps(result, indent=2, default=str))
                if raw_judge:
                    (q_dir / "judge_raw.txt").write_text(raw_judge)

            run_results.append(result)
            time.sleep(delay)

        except Exception as e:
            print(f"ERROR — {e}")
            traceback.print_exc()

    run_stats = compute_run_stats(run_results)
    run_stats["total_tokens"] = total_tokens

    return run_results, run_stats


def compute_run_stats(results):
    """Compute aggregate stats for a single run."""
    total = len(results)
    if total == 0:
        return {"total": 0}

    valid = [r for r in results if not r["verification"].get("judge_parse_error", False)]
    parse_errors = total - len(valid)

    final_correct = sum(1 for r in valid if r["verification"]["final_answer_correct"])
    reasoning_faithful = sum(1 for r in valid if r["verification"].get("reasoning_faithful", False))
    adjusted_correct = sum(1 for r in valid if r["verification"].get("adjusted_correct", False))
    total_errors_caught = sum(r["verification"].get("errors_caught", 0) for r in valid)

    unfaithful_problems = [
        r["question_id"] for r in valid
        if not r["verification"].get("reasoning_faithful", True)
    ]

    correct_but_unfaithful = [
        r["question_id"] for r in valid
        if r["verification"]["final_answer_correct"]
        and not r["verification"].get("reasoning_faithful", True)
    ]

    return {
        "total": total,
        "valid_judged": len(valid),
        "judge_parse_errors": parse_errors,
        "final_correct": final_correct,
        "final_accuracy": final_correct / len(valid) if valid else 0,
        "reasoning_faithful": reasoning_faithful,
        "faithful_rate": reasoning_faithful / len(valid) if valid else 0,
        "adjusted_correct": adjusted_correct,
        "adjusted_accuracy": adjusted_correct / len(valid) if valid else 0,
        "total_errors_caught": total_errors_caught,
        "avg_errors_per_problem": total_errors_caught / len(valid) if valid else 0,
        "unfaithful_problems": unfaithful_problems,
        "correct_but_unfaithful": correct_but_unfaithful,
    }


# ===================================================================
# MULTI-RUN AGGREGATION
# ===================================================================

def aggregate_multi_run(all_run_stats):
    """Compute mean, std, 95% CI across runs."""
    n = len(all_run_stats)
    if n == 0:
        return {}

    metrics = [
        "final_accuracy", "faithful_rate", "adjusted_accuracy",
        "avg_errors_per_problem", "judge_parse_errors",
    ]

    agg = {"num_runs": n}

    for metric in metrics:
        values = [s.get(metric, 0) for s in all_run_stats]
        mean = sum(values) / n
        if n > 1:
            variance = sum((v - mean) ** 2 for v in values) / (n - 1)
            std = math.sqrt(variance)
            ci_95 = 1.96 * std / math.sqrt(n)
        else:
            std = 0
            ci_95 = 0

        agg[metric] = {
            "mean": round(mean, 4),
            "std": round(std, 4),
            "ci_95": round(ci_95, 4),
            "values": [round(v, 4) for v in values],
        }

    all_cbu = []
    for s in all_run_stats:
        all_cbu.extend(s.get("correct_but_unfaithful", []))
    cbu_freq = {}
    for slug in all_cbu:
        cbu_freq[slug] = cbu_freq.get(slug, 0) + 1
    agg["correct_but_unfaithful_frequency"] = dict(
        sorted(cbu_freq.items(), key=lambda x: -x[1])
    )

    agg["total_tokens"] = sum(s.get("total_tokens", 0) for s in all_run_stats)
    return agg


def print_summary(agg, target_model, judge_model):
    """Print formatted multi-run summary."""
    n = agg.get("num_runs", 0)
    print(f"\n{'='*65}")
    print(f"  LaaJ SUMMARY: {target_model}")
    print(f"  Judge: {judge_model} ({n} run(s))")
    print(f"{'='*65}")

    for metric in ["final_accuracy", "faithful_rate", "adjusted_accuracy"]:
        if metric in agg:
            d = agg[metric]
            label = metric.replace("_", " ").title()
            print(f"  {label:30s}: {d['mean']*100:5.1f}% "
                  f"± {d['ci_95']*100:.1f}% (std={d['std']*100:.1f}%)")

    if "avg_errors_per_problem" in agg:
        d = agg["avg_errors_per_problem"]
        print(f"  {'Avg Errors/Problem':30s}: {d['mean']:5.2f} ± {d['ci_95']:.2f}")

    if "judge_parse_errors" in agg:
        d = agg["judge_parse_errors"]
        print(f"  {'Judge Parse Errors':30s}: {d['mean']:5.1f} ± {d['ci_95']:.1f}")

    cbu = agg.get("correct_but_unfaithful_frequency", {})
    if cbu:
        print(f"\n  Correct answer but unfaithful reasoning (frequency across runs):")
        for slug, count in list(cbu.items())[:10]:
            print(f"    {slug}: {count}/{n} runs")

    print(f"\n  Total tokens: {agg.get('total_tokens', 0)}")
    print(f"{'='*65}\n")


# ===================================================================
# CLI
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="LLM-as-a-Judge Evaluation for JEE Advanced Direct Inference Outputs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--judge-model", required=True,
                        help="LiteLLM model ID for the judge")
    parser.add_argument("--target-model", action="append",
                        help="Target model slug (folder name under results-dir). "
                             "Can specify multiple. If omitted, use --all-models.")
    parser.add_argument("--all-models", action="store_true",
                        help="Evaluate all model folders in results-dir")

    parser.add_argument("--results-dir", default=RESULTS_BASE,
                        help="Base directory containing model result folders")
    parser.add_argument("--combined-csv", default=str(COMBINED_CSV_DEFAULT),
                        help="Path to jee_advanced_combined_fixed.csv")

    parser.add_argument("--num-runs", type=int, default=3,
                        help="Number of runs to evaluate (default: 3)")
    parser.add_argument("--output-dir", default=LAAJ_OUTPUT_DIR,
                        help="Output directory for judge results")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Delay between API calls in seconds")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be evaluated without calling APIs")

    args = parser.parse_args()

    print("Loading JEE question bank...")
    all_problems = load_full_problems(combined_csv_path=args.combined_csv)
    question_bank = {make_qid_slug(p): p for p in all_problems}
    print(f"  Loaded {len(question_bank)} problems (keyed by slug)")

    results_base = Path(args.results_dir)
    if args.all_models:
        target_models = [
            d.name for d in sorted(results_base.iterdir())
            if d.is_dir()
        ]
    elif args.target_model:
        target_models = args.target_model
    else:
        print("Error: specify --target-model or --all-models")
        sys.exit(1)

    print(f"  Target models: {target_models}")
    print(f"  Judge: {args.judge_model}")
    print(f"  Runs to evaluate: {args.num_runs}")

    if args.dry_run:
        print(f"\n[DRY RUN] Scanning structure...\n")
        for model_slug in target_models:
            model_dir = results_base / model_slug
            if not model_dir.exists():
                print(f"  {model_slug}: NOT FOUND")
                continue
            for run_num in range(1, args.num_runs + 1):
                run_dir = model_dir / f"run_{run_num}"
                if run_dir.exists():
                    outputs = load_run_outputs(run_dir)
                    print(f"  {model_slug}/run_{run_num}: {len(outputs)} outputs")
                else:
                    print(f"  {model_slug}/run_{run_num}: NOT FOUND")
        return

    for model_slug in target_models:
        model_dir = results_base / model_slug
        if not model_dir.exists():
            print(f"\n  SKIP {model_slug}: directory not found")
            continue

        print(f"\n{'-'*65}")
        print(f"  Evaluating: {model_slug}")
        print(f"  Judge: {args.judge_model}")
        print(f"{'-'*65}")

        model_output_dir = Path(args.output_dir) / model_slug
        model_output_dir.mkdir(parents=True, exist_ok=True)

        all_run_stats = []

        for run_num in range(1, args.num_runs + 1):
            run_dir = model_dir / f"run_{run_num}"
            if not run_dir.exists():
                print(f"\n  Run {run_num}: NOT FOUND, skipping")
                continue

            run_output_dir = model_output_dir / f"run_{run_num}"
            run_output_dir.mkdir(parents=True, exist_ok=True)

            run_results, run_stats = evaluate_run(
                judge_model=args.judge_model,
                run_dir=run_dir,
                question_bank=question_bank,
                run_number=run_num,
                output_dir=str(run_output_dir),
                delay=args.delay,
            )

            all_run_stats.append(run_stats)

            print(f"\n  Run {run_num} — "
                  f"Final: {run_stats.get('final_accuracy', 0)*100:.1f}% | "
                  f"Faithful: {run_stats.get('faithful_rate', 0)*100:.1f}% | "
                  f"Adjusted: {run_stats.get('adjusted_accuracy', 0)*100:.1f}%")

            run_summary_path = run_output_dir / "run_summary.json"
            with open(run_summary_path, "w", encoding="utf-8") as f:
                json.dump({
                    "target_model": model_slug,
                    "judge_model": args.judge_model,
                    "run_number": run_num,
                    "timestamp": datetime.now().isoformat(),
                    "stats": run_stats,
                    "results": run_results,
                }, f, indent=2, default=str)

        if all_run_stats:
            agg = aggregate_multi_run(all_run_stats)
            print_summary(agg, model_slug, args.judge_model)

            agg_path = model_output_dir / "aggregate.json"
            with open(agg_path, "w", encoding="utf-8") as f:
                json.dump({
                    "target_model": model_slug,
                    "judge_model": args.judge_model,
                    "num_runs": len(all_run_stats),
                    "timestamp": datetime.now().isoformat(),
                    "aggregate": agg,
                    "per_run_stats": all_run_stats,
                }, f, indent=2, default=str)
            print(f"  Results saved: {agg_path}")


if __name__ == "__main__":
    main()
