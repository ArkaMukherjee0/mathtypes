"""Re-score existing result cells in place, without re-running any model.

Every cell already stores the model's full `response_text`, so a change to
the extraction/comparison logic in scoring.py can be applied retroactively
for free -- no API calls, no cost, no waiting. Use this whenever scoring.py
changes in a way that only affects GRADING of an existing response (not the
prompt, and not what the model would say).

It also refreshes each cell's `_meta.fingerprint`. config.fingerprint_for()
hashes scoring.py's source, so editing that file marks every cell stale;
without the refresh the next run_eval invocation would consider all of them
`--refresh`-eligible and want to re-call the API for answers it already has.

The original scoring block is preserved as `scoring_before_rescore` (only on
the first rescore of a given cell, so repeated runs don't lose the true
original), alongside `_meta.rescored_at`.

Usage (from mathtypes_v0.2.0/):
    python -m exam_eval.rescore --run-tag hard-subset --dry-run
    python -m exam_eval.rescore --run-tag hard-subset --apply
    python -m exam_eval.rescore --run-tag hard-subset --apply --exams cmi_entrance_msc_phd
"""

from __future__ import annotations

import argparse
import shutil
import time
from collections import Counter
from pathlib import Path

from . import config, scoring


def iter_cells(run_tag: str, exams: "list[str] | None"):
    root = config.RESULTS_DIR / run_tag
    if not root.exists():
        return
    for f in sorted(root.rglob("*.json")):
        if f.name == "aggregate.json":
            continue
        try:
            d = config.load_json(f)
        except Exception:
            continue
        if "scoring" not in d or "question" not in d:
            continue
        if exams is not None and d["question"].get("exam") not in exams:
            continue
        yield f, d


def main():
    ap = argparse.ArgumentParser(description="Re-score existing result cells with current scoring.py")
    ap.add_argument("--run-tag", default=config.CURRENT_RUN_TAG)
    ap.add_argument("--exams", default=None, help="comma-separated exam keys (default: all)")
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="explicit no-op; this is the default")
    ap.add_argument("--no-backup", action="store_true", help="skip copying the run-tag tree before writing")
    args = ap.parse_args()
    apply = args.apply and not args.dry_run

    exams = [s.strip() for s in args.exams.split(",") if s.strip()] if args.exams else None
    root = config.RESULTS_DIR / args.run_tag

    transitions = Counter()
    changed = []
    total = 0
    api_error_cells = 0

    for f, d in iter_cells(args.run_tag, exams):
        total += 1
        # An api_error cell has no model response to re-grade -- leave it
        # alone so --fix still sees it as a failure needing a real re-run.
        if d["call"].get("ok") is not True:
            api_error_cells += 1
            continue
        q = d["question"]
        old = d["scoring"]
        new = scoring.score_response(
            d.get("response_text", ""), q["correct_answer"], q["answer_format"],
            q["marks"], q["negative_marks"],
        )
        if new["status"] != old["status"] or new["is_correct"] != old["is_correct"]:
            transitions[(old["status"], new["status"])] += 1
            changed.append((f, d, old, new, q))

    print(f"run-tag        : {args.run_tag}")
    print(f"cells scanned  : {total}")
    print(f"api_error cells: {api_error_cells} (skipped -- no response to re-grade)")
    print(f"cells changing : {len(changed)}")
    print()
    if transitions:
        print("status transitions:")
        for (a, b), n in transitions.most_common():
            print(f"  {n:5d}  {a} -> {b}")
        print()
        by_exam = Counter(q["exam"] for _f, _d, _o, _n, q in changed)
        print("changes by exam:")
        for exam, n in by_exam.most_common():
            print(f"  {n:5d}  {exam}")
        print()
        print("sample (first 12):")
        for f, d, old, new, q in changed[:12]:
            print(f"  {d['_meta']['question_id']:22s} {q['answer_format']:12s} "
                  f"key={str(q['correct_answer'])[:18]:18s} ext={str(old['extracted_answer'])[:22]:22s} "
                  f"{old['status']} -> {new['status']}")
        print()

    if not apply:
        print("DRY RUN -- nothing written. Re-run with --apply to commit.")
        return

    if not args.no_backup and root.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bak = config.RESULTS_DIR / f"_prerescore-{args.run_tag}-{stamp}"
        shutil.copytree(root, bak)
        print(f"backed up {root} -> {bak}")

    # Refresh the fingerprint on EVERY cell (not just changed ones): editing
    # scoring.py invalidated all of them, and the response text is still
    # valid, so they should read as fresh rather than as pending re-runs.
    n_written = 0
    for f, d in iter_cells(args.run_tag, exams):
        if d["call"].get("ok") is not True:
            continue
        q = d["question"]
        new = scoring.score_response(
            d.get("response_text", ""), q["correct_answer"], q["answer_format"],
            q["marks"], q["negative_marks"],
        )
        if new != d["scoring"]:
            d.setdefault("scoring_before_rescore", d["scoring"])
            d["scoring"] = new
        d["_meta"]["fingerprint"] = config.fingerprint_for(d["_meta"]["litellm_id"])
        d["_meta"]["rescored_at"] = time.time()
        config.save_json_atomic(f, d)
        n_written += 1

    print(f"rewrote {n_written} cell(s) with refreshed scoring + fingerprint.")
    print(f"Run `python -m exam_eval.aggregate --run-tag {args.run_tag}` for updated numbers.")


if __name__ == "__main__":
    main()
