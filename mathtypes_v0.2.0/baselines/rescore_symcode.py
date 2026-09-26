"""Re-grade stored SymCode cells under the paper-faithful rules.

HISTORICAL: superseded on 2026-09-24 by correcting the prompt typo instead
(methods/symcode.py); the cells this re-graded were archived and re-run. Kept
because the archived cells carry its `rescored` marker.

Cells written before 2026-09-24 ran under two deviations that favoured SymCode:

  1. `_boxed` also accepted the brace-less `\\boxedX` that the paper's own
     `print(r"\\boxed{}".format(final_answer))` emits. The paper's evaluation
     reads `\\boxed{...}`; a script that prints `\\boxedX` has given no answer.
  2. A script that exited cleanly but printed no `\\boxed{}` answer was sent
     back for a debug round. SymCode+ debugs only on a raised error or failed
     assertion (§3.2); a clean exit ends the loop.

Both are removed in methods/symcode.py. This replays each stored cell under the
current rules WITHOUT any model call -- every attempt's exit status and stdout
are stored -- by walking the attempts in order and stopping at the first one
that exited cleanly (status "ok"). Attempts after that point only exist because
of deviation 2; they are dropped, and calls_used, the trace and the token
totals are cut back to what the faithful run would have spent.

    python -m baselines.rescore_symcode --run-tag bl-hardset-v1            # dry run
    python -m baselines.rescore_symcode --run-tag bl-hardset-v1 --apply --backup
"""

from __future__ import annotations

import argparse
import shutil
import time
from collections import Counter
from pathlib import Path

from exam_eval import config, scoring

from . import common
from .methods import symcode

RESULTS = Path(__file__).resolve().parent / "results_baselines"
RULES_VERSION = "symcode-faithful-2026-09-24"


def replay(d: dict) -> "dict | None":
    """The cell as the faithful loop would have written it, or None if the
    cell is an API failure / has no attempts (left untouched)."""
    if not (d.get("call") or {}).get("ok"):
        return None
    m = d.get("method") or {}
    attempts = m.get("attempts") or []
    if not attempts:
        return None
    stop = next((i for i, a in enumerate(attempts) if a.get("status") == "ok"), None)
    kept = attempts if stop is None else attempts[:stop + 1]
    answer = symcode._boxed(kept[-1].get("stdout") or "") if stop is not None else None

    trace = (m.get("trace") or [])[:len(kept)]
    q = d.get("question") or {}
    fmt = q.get("graded_as_format") or scoring.resolve_answer_format(
        q.get("answer_format", ""), q.get("question_type", ""))
    graded_text = common.final_answer_text(answer) if answer else ""
    score = scoring.score_response(graded_text, q.get("correct_answer", ""), fmt, 1.0, 0.0)

    new = dict(d)
    new["response_text"] = graded_text
    new["scoring"] = score
    new["call"] = dict(d["call"],
                       prompt_tokens=sum(t.get("prompt_tokens", 0) for t in trace),
                       completion_tokens=sum(t.get("completion_tokens", 0) for t in trace),
                       latency_s=round(sum(t.get("latency_s", 0) for t in trace), 3))
    new["method"] = dict(m, attempts=kept, trace=trace, calls_used=len(trace),
                         debug_rounds=len(kept) - 1, boxed=answer,
                         rescored={"rules": RULES_VERSION, "at": time.time(),
                                   "dropped_attempts": len(attempts) - len(kept),
                                   "before": {"status": d["scoring"].get("status"),
                                              "extracted_answer": d["scoring"].get("extracted_answer"),
                                              "calls_used": m.get("calls_used")}})
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-tag", default="bl-hardset-v1")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--backup", action="store_true")
    args = ap.parse_args()

    root = RESULTS / args.run_tag / "symcode"
    files = sorted(root.rglob("*.json"))
    if not files:
        raise SystemExit(f"no SymCode cells under {root}")
    if args.apply and args.backup:
        # Outside the run tag, so nothing that walks a tag's method dirs sees it.
        dst = RESULTS / "_backups" / f"{args.run_tag}__symcode_{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.copytree(root, dst)
        print(f"backed up {len(files)} cells -> {dst}")

    stats, flips, per_model = Counter(), Counter(), Counter()
    for f in files:
        d = config.load_json(f)
        if (d.get("method") or {}).get("rescored", {}).get("rules") == RULES_VERSION:
            stats["already re-graded"] += 1
            continue
        new = replay(d)
        if new is None:
            stats["api failure / no attempts (untouched)"] += 1
            continue
        stats["replayed"] += 1
        before, after = d["scoring"].get("is_correct"), new["scoring"].get("is_correct")
        dropped = new["method"]["rescored"]["dropped_attempts"]
        if dropped:
            stats["had no-boxed debug rounds (dropped)"] += 1
            stats["calls saved"] += dropped
        if d["scoring"].get("extracted_answer") != new["scoring"].get("extracted_answer"):
            stats["answer changed"] += 1
        if before != after:
            flips[f"{'correct' if before else 'wrong'} -> {'correct' if after else 'wrong'}"] += 1
            per_model[f.relative_to(root).parts[0]] += 1
        if args.apply:
            config.save_json_atomic(f, new)

    print(f"{len(files)} SymCode cell(s) under {root}")
    for k, v in stats.most_common():
        print(f"  {v:5d}  {k}")
    print("  verdict flips:", dict(flips) or "none")
    if per_model:
        print("  flips by model:", dict(per_model))
    print("\nwritten." if args.apply else "\ndry run -- nothing written. Re-run with --apply --backup.")


if __name__ == "__main__":
    main()
