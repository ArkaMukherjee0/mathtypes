"""Move MathTypes result cells into the run tag their exam belongs to.

WHY
---
`--run-tag` used to apply to a whole invocation, so a run launched without
`--exams` (or with the previous exam's tag still on the command line) filed one
exam's cells under another exam's tag. Those cells are valid -- the registry is
resolved per EXAM, not per tag, so a CSIR question in the JEE tag still compiled
against the CSIR registry -- but nothing that reads results by tag can find
them, and that tag's aggregate.json silently averages two exams.

hardset_mathtypes_runner now assigns one tag per exam and refuses a tag that
does not name the exams in scope (see resolve_run_tags). This script brings the
cells already on disk into line with that.

WHAT IT TOUCHES, AND WHAT IT LEAVES ALONE
-----------------------------------------
Only the CURRENT per-exam tags in DEFAULT_RUN_TAG_FOR_EXAM are destinations, and
only cells already inside one of those tags are candidates. The historical tags
-- mt-hardset-pp, mt-hardset-pp-old, mt-hardset-pp_old_v2, mt-re-audited-*,
mt-audited-21T69Th -- are separate experimental generations, NOT misfilings, and
merging them into per-exam tags would destroy the distinction between registry
generations that several results in this repo rest on. They are never read and
never written.

Two moves result:
  * a cell whose exam has its own tag, sitting in a different current tag
    (the CSIR cells in the JEE tag, the TMUA cells in the CSIR tag)
  * the CMI/IME/ITA cells in the shared mt-audited-cmi-ime-ita tag, split into
    mt-audited-cmi / mt-audited-ime / mt-audited-ita -- the shared tag is the
    "one tag, several exams" shape that made misfiling invisible in the first
    place

Nothing is deleted. Every move is recorded in migration_manifest.json next to
the tree, and --undo reverses it exactly.

A stale aggregate.json is REMOVED from any tag this touches rather than moved:
it describes a set of cells that no longer live there, and the runner rewrites
it on the next run (or `--aggregate-only`).

Usage (from eval/jee-adv-evals/):
    python migrate_run_tags.py --dry-run
    python migrate_run_tags.py
    python migrate_run_tags.py --undo
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import hardset_mathtypes_runner as hm

ROOT = hm.RESULTS_ROOT
LEDGER = ROOT / "migration_manifest.json"

# Only these are destinations, and only cells inside one of them are candidates.
CURRENT_TAGS = set(hm.DEFAULT_RUN_TAG_FOR_EXAM.values()) | {"mt-audited-cmi-ime-ita"}


def scan():
    """(cell_dir, exam, from_tag, to_tag) for every cell filed under the wrong tag."""
    moves = []
    for tag_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        if tag_dir.name not in CURRENT_TAGS:
            continue
        for result in tag_dir.rglob("result.json"):
            cell = result.parent
            try:
                exam = json.loads(result.read_text(encoding="utf-8")).get("exam")
            except Exception:
                continue
            if not exam:
                continue
            want = hm.DEFAULT_RUN_TAG_FOR_EXAM.get(exam)
            if not want or want == tag_dir.name:
                continue
            moves.append((cell, exam, tag_dir.name, want))
    return moves


def _run_offsets(moves):
    """How far to shift each (from_tag, to_tag, model) run series on arrival.

    A model can have an independent run_1..run_N in BOTH tags -- qwen-3-6 has
    five TMUA runs in the CSIR tag and five more in the TMUA tag, 60 cells whose
    destination path already exists. Those are separate samples of the same
    model on the same questions, so the incoming series is appended after the
    resident one (run_1 -> run_6, ...) rather than overwriting it. Overwriting
    would destroy results AND silently merge two run series into one, which is
    the opposite of what a per-run tree is for.
    """
    offsets = {}
    for _cell, _exam, from_tag, to_tag in moves:
        for model_dir in (ROOT / to_tag).glob("*"):
            if not model_dir.is_dir():
                continue
            key = (from_tag, to_tag, model_dir.name)
            if key in offsets:
                continue
            existing = [int(p.name.split("_")[1]) for p in model_dir.glob("run_*")
                        if p.name.split("_")[-1].isdigit()]
            offsets[key] = max(existing, default=0)
    return offsets


def apply(moves, dry: bool):
    offsets = _run_offsets(moves)
    recorded, touched, shifted = [], set(), Counter()
    for cell, exam, from_tag, to_tag in moves:
        rel = cell.relative_to(ROOT / from_tag)
        model, run, slug = rel.parts[0], rel.parts[1], rel.parts[2]
        dest = ROOT / to_tag / rel
        if dest.exists() and run.split("_")[-1].isdigit():
            off = offsets.get((from_tag, to_tag, model), 0)
            new_run = f"run_{int(run.split('_')[1]) + off}"
            dest = ROOT / to_tag / model / new_run / slug
            shifted[(to_tag, model, run, new_run)] += 1
        recorded.append({"exam": exam, "from": str(cell), "to": str(dest)})
        touched.add(from_tag)
        touched.add(to_tag)
        if dry:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise SystemExit(
                f"refusing to overwrite an existing cell: {dest}\n"
                "  The run-number offset did not clear the collision; stop and look.")
        shutil.move(str(cell), str(dest))

    if shifted:
        print("\n  run series appended rather than merged (both tags had this model):")
        for (tt, model, old, new), n in sorted(shifted.items()):
            print(f"    {tt:24s} {model:40s} {old} -> {new}  ({n} cells)")

    stale = []
    for tag in sorted(touched):
        for agg in (ROOT / tag).rglob("aggregate.json"):
            stale.append(str(agg))
            if not dry:
                agg.unlink()
        for summary in (ROOT / tag).rglob("run_summary.json"):
            stale.append(str(summary))
            if not dry:
                summary.unlink()
    return recorded, stale


def undo(dry: bool) -> int:
    if not LEDGER.exists():
        raise SystemExit(f"no migration ledger at {LEDGER}")
    rec = json.loads(LEDGER.read_text(encoding="utf-8"))["moves"]
    n = 0
    for m in rec:
        src, back = Path(m["to"]), Path(m["from"])
        if not src.exists():
            print(f"  missing, skipped: {src}")
            continue
        if not dry:
            back.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(back))
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", action="store_true")
    args = ap.parse_args()

    if args.undo:
        n = undo(args.dry_run)
        print(f"{'[DRY RUN] would restore' if args.dry_run else 'restored'} {n} cell(s)")
        return

    moves = scan()
    if not moves:
        print("every cell is already in its exam's tag; nothing to do.")
        return

    by = Counter((f, t, e) for _, e, f, t in moves)
    print("cells filed under the wrong tag:\n")
    print(f"  {'from':30s} {'to':24s} {'exam':24s} {'cells':>6s}")
    for (f, t, e), n in sorted(by.items()):
        print(f"  {f:30s} {t:24s} {e:24s} {n:6d}")
    print(f"  {'':30s} {'':24s} {'TOTAL':24s} {len(moves):6d}")

    models = defaultdict(set)
    for cell, exam, _f, to_tag in moves:
        models[to_tag].add(cell.parent.parent.name)
    print("\n  destination tags and the models landing in them:")
    for t in sorted(models):
        print(f"    {t:24s} {', '.join(sorted(models[t]))}")

    recorded, stale = apply(moves, args.dry_run)
    if args.dry_run:
        print(f"\n[DRY RUN] would move {len(recorded)} cell(s) and drop "
              f"{len(stale)} stale aggregate/summary file(s). Nothing written.")
        return

    LEDGER.write_text(json.dumps({
        "created": datetime.now().isoformat(),
        "n_cells": len(recorded),
        "stale_removed": stale,
        "moves": recorded,
    }, indent=2), encoding="utf-8")
    print(f"\nmoved {len(recorded)} cell(s); dropped {len(stale)} stale "
          f"aggregate/summary file(s) (the runner rewrites them).")
    print(f"ledger: {LEDGER}")
    print("undo with:  python migrate_run_tags.py --undo")


if __name__ == "__main__":
    main()
