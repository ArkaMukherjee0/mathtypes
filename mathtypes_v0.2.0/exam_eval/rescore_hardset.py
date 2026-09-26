"""Re-grade stored hard-set responses in place, without calling any API.

A sibling of rescore.py, which cannot be pointed at this tree: it is
hard-wired to config.RESULTS_DIR (run_eval's `results/`) and reads
question["marks"] / ["negative_marks"], fields the hard-set record schema
does not carry.

Use this after a scoring.py change that should apply retroactively -- e.g.
teaching the comparators that a JEE key of "2.35 TO 2.37" is an inclusive
band rather than a literal string. The stored `response_text` is the
model's actual output, so re-grading it is free and loses nothing.

What it does NOT do is change how a question is graded: `answer_format` is
read from the stored record exactly as run_hardset wrote it, so the JEE
2-decimal rule and everything else is preserved.

Usage (from mathtypes_v0.2.0/):
    python -m exam_eval.rescore_hardset --run-tag hardset-v1              # dry run
    python -m exam_eval.rescore_hardset --run-tag hardset-v1 --apply
    python -m exam_eval.rescore_hardset --run-tag hardset-v1 --apply --backup
"""

from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

from . import config, scoring
from .run_hardset import RESULTS_DIR


def rescore(run_tag: str, apply: bool = False, backup: bool = False,
            verbose: int = 12) -> None:
    root = RESULTS_DIR / run_tag
    if not root.exists():
        raise SystemExit(f"no results at {root}")

    if apply and backup:
        dest = root.with_name(f"{root.name}_prerescore-{int(__import__('time').time())}")
        shutil.copytree(root, dest)
        print(f"backup written to {dest}")

    stats = defaultdict(lambda: defaultdict(int))
    shown = 0
    for f in sorted(root.rglob("*.json")):
        try:
            d = config.load_json(f)
        except Exception:
            continue
        if "scoring" not in d or "response_text" not in d:
            continue
        if not d.get("call", {}).get("ok"):
            continue

        q = d["question"]
        model = d["_meta"]["model_slug"]
        old = d["scoring"]
        fmt = scoring.resolve_answer_format(q.get("answer_format", ""),
                                            q.get("question_type", ""))
        new = scoring.score_response(
            d["response_text"], q["correct_answer"], fmt, 1.0, 0.0)

        stats[model]["n"] += 1
        if new["is_correct"] == old.get("is_correct") and new["status"] == old.get("status"):
            continue

        stats[model]["changed"] += 1
        if new["is_correct"] and not old.get("is_correct"):
            stats[model]["to_correct"] += 1
        elif old.get("is_correct") and not new["is_correct"]:
            stats[model]["to_incorrect"] += 1

        if shown < verbose:
            shown += 1
            print(f"  {model:26s} {q['uid'][:46]:46s} key={q['correct_answer']!r:16s} "
                  f"answered={str(new['extracted_answer'])[:14]!r:16s} "
                  f"{old.get('status')} -> {new['status']}")

        if apply:
            d["scoring"] = new
            d["graded_as_format"] = fmt
            d["format_policy"] = scoring.format_policy()
            # Record that this cell's verdict came from a re-grade rather than
            # from the run that produced it, so the provenance isn't silently
            # lost when the numbers are read back months later.
            d["_meta"]["rescored_fingerprint"] = config.fingerprint_for(d["_meta"]["litellm_id"])
            config.save_json_atomic(f, d)

    print(f"\n{'model':42s} {'cells':>7s} {'changed':>8s} {'->correct':>10s} {'->incorrect':>12s}")
    tot = defaultdict(int)
    for m in sorted(stats):
        s = stats[m]
        print(f"{m:42s} {s['n']:7d} {s['changed']:8d} {s['to_correct']:10d} {s['to_incorrect']:12d}")
        for k, v in s.items():
            tot[k] += v
    print(f"{'TOTAL':42s} {tot['n']:7d} {tot['changed']:8d} {tot['to_correct']:10d} "
          f"{tot['to_incorrect']:12d}")
    if not apply:
        print("\nDRY RUN -- nothing written. Re-run with --apply (add --backup to copy the tree first).")


def main():
    ap = argparse.ArgumentParser(description="Re-grade stored hard-set responses (no API calls)")
    ap.add_argument("--run-tag", default="hardset-v1")
    ap.add_argument("--apply", action="store_true", help="write the new verdicts back")
    ap.add_argument("--backup", action="store_true", help="copy the tree before writing")
    ap.add_argument("--verbose", type=int, default=12, help="how many changed cells to print")
    ap.add_argument("--format-policy", choices=scoring.FORMAT_POLICIES, default=None,
                    help="how to grade a row whose manifest answer_format is empty -- the "
                         "35 jee_advanced rows. 'exam-native' (the default) derives the "
                         "format from question_type, which is the rule the exam itself "
                         "uses and the rule every path now shares; 'strict-string' grades "
                         "them by exact normalised string equality, for the appendix. "
                         "Whichever is chosen must be used for EVERY method's tree in the "
                         "same pass -- see exam_eval/scoring.py.")
    args = ap.parse_args()
    if args.format_policy:
        scoring.set_format_policy(args.format_policy)
    print(f"format policy: {scoring.format_policy()}")
    rescore(args.run_tag, apply=args.apply, backup=args.backup, verbose=args.verbose)


if __name__ == "__main__":
    main()
