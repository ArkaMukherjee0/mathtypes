"""Move result cells for questions the manifest no longer lists out of the
active result trees, so a rerun rebuilds the set cleanly.

WHY THIS EXISTS
---------------
Recutting the hard subset (exam_eval.build_final_set) changes WHICH questions
are evaluated, but every result tree on disk still holds cells for the old set.
Those stale cells are not merely clutter:

  * They contaminate any aggregate that walks the tree instead of joining
    against the manifest. compute_intervals.py filters on the manifest (both
    for baselines and, since the CSIR recut, for Full-APE too), but
    `runner.py --aggregate`, `run_hardset.py --aggregate` and every ad-hoc
    analysis script do not.
  * They make "is this run finished?" unanswerable by eye: a run_N directory
    holding 40 cells looks complete whether those are the right 40 or not.

What the runners do NOT need this for is resumption. All three resolve their
work list from the manifest and skip a question whose result file already
exists, so the questions ADDED by a recut are picked up by an ordinary rerun
against the same --run-tag -- no flag required. `--fix` is a different repair:
it retries cells whose API call failed. Running both together is fine and is
what you want after a recut; just know they fix different things.

WHAT IT DOES NOT DO
-------------------
Nothing is deleted. Cells are MOVED, preserving their path relative to the tree
root, under a quarantine directory alongside a `quarantine_manifest.json`
recording every move. `--restore` puts them back. A recut that gets reverted
therefore costs nothing.

It also never touches a cell whose uid IS in the manifest, so the questions
that survived a recut keep their existing runs.

SAFETY WITH RUNS IN FLIGHT
--------------------------
A live runner writes a cell only for uids in ITS work list, resolved from the
manifest when it started. Two cases:

  * Started AFTER the recut -- its list is the new set, which by definition
    excludes every uid this tool moves. Safe.
  * Started BEFORE the recut -- its list is the OLD set, so it may still write
    a cell this tool wants to move. Moving one out from under it does not
    corrupt anything (the write is a fresh create, not an append), but the cell
    would be re-created and quarantined again on the next pass.

Either way nothing breaks, but to keep the tree tidy prefer to quarantine when
no pre-recut run is still working the affected exam. `--check-live` reports any
cell written in the last N minutes for an exam being quarantined, so that is
visible before the move rather than after.

Usage (from eval/jee-adv-evals/):
    python quarantine_stale_cells.py --exam csir_net --dry-run
    python quarantine_stale_cells.py --exam csir_net
    python quarantine_stale_cells.py --exam csir_net --restore
    python quarantine_stale_cells.py --all-exams --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
V2 = REPO_ROOT / "mathtypes_v0.2.0"

MANIFEST = REPO_ROOT / "datasets" / "fullape_final_eval_set.csv"
QUARANTINE_ROOT = REPO_ROOT / "eval" / "_quarantine"

# (label, tree root, layout). "flat" = <model>/run_N/<source>/<uid>.json,
# optionally with a method level above the model. "celldir" = the MathTypes
# tree, <model>/run_N/<slug>/ holding result.json and the pass artifacts.
TREES = [
    ("CoT", V2 / "exam_eval" / "results_hardset" / "hardset-v1", "flat"),
    ("baselines", V2 / "baselines" / "results_baselines" / "bl-hardset-v1", "flat"),
    ("Full-APE", HERE / "results_hardset_mathtypes", "celldir"),
]


def manifest_uids() -> "set[str]":
    if not MANIFEST.exists():
        raise SystemExit(f"manifest not found: {MANIFEST}\n"
                         "Run `python -m exam_eval.build_final_set --apply` first.")
    return {r["uid"] for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))}


def manifest_exams() -> "dict[str, str]":
    return {r["uid"]: r["exam"] for r in csv.DictReader(open(MANIFEST, encoding="utf-8"))}


def _uid_of(path: Path, layout: str) -> "str | None":
    """The uid a cell belongs to, read from the cell itself rather than parsed
    out of its filename -- the two spellings differ (`exam_eval__x` on disk vs
    `exam_eval:x` in the manifest) and the file is authoritative."""
    try:
        if layout == "celldir":
            d = json.loads((path / "result.json").read_text(encoding="utf-8"))
            return d.get("uid")
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    q = d.get("question") or {}
    return q.get("uid") or d.get("uid") or (d.get("_meta") or {}).get("uid")


def _exam_of(path: Path, layout: str) -> "str | None":
    try:
        if layout == "celldir":
            d = json.loads((path / "result.json").read_text(encoding="utf-8"))
            return d.get("exam")
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    q = d.get("question") or {}
    return q.get("exam") or d.get("exam")


def iter_cells(root: Path, layout: str):
    if not root.exists():
        return
    if layout == "celldir":
        for result in root.rglob("result.json"):
            yield result.parent
    else:
        for f in root.rglob("*.json"):
            if f.name in ("aggregate.json", "run_summary.json"):
                continue
            yield f


def scan(exams: "set[str] | None", keep: "set[str]",
         uids: "set[str] | None" = None, trees: "set[str] | None" = None):
    """Cells to quarantine.

    Two modes, because there are two reasons a stored cell should stop counting:

      * default -- the question is no longer in the manifest (a recut dropped
        it). `keep` is the manifest, and anything outside it goes.
      * `uids`  -- these specific questions must be RE-RUN, even though they are
        still in the corpus. That is the case after a change to the grammar or
        the prompt that only affects some questions: the old cells answered a
        different question than the new run will, so leaving them in place would
        mix two generations of method in one accuracy.

    `trees` limits which result trees are touched, so a MathTypes-only change
    does not force an expensive baseline re-run for questions the baselines
    already handle correctly.
    """
    found = []
    for label, root, layout in TREES:
        if trees is not None and label not in trees:
            continue
        for cell in iter_cells(root, layout):
            uid = _uid_of(cell, layout)
            if uid is None:
                continue
            if uids is not None:
                if uid not in uids:
                    continue
            elif uid in keep:
                continue
            exam = _exam_of(cell, layout)
            if exams is not None and exam not in exams:
                continue
            found.append((label, root, layout, cell, uid, exam))
    return found


def check_live(found, minutes: int) -> "list[tuple[Path, float]]":
    """Cells in scope touched recently -- a pre-recut run may still be working
    this exam. Reported, never acted on."""
    cutoff = datetime.now().timestamp() - minutes * 60
    live = []
    for _, _, layout, cell, _, _ in found:
        try:
            if layout == "celldir":
                mt = max((f.stat().st_mtime for f in cell.rglob("*") if f.is_file()),
                         default=cell.stat().st_mtime)
            else:
                mt = cell.stat().st_mtime
        except OSError:
            continue
        if mt >= cutoff:
            live.append((cell, mt))
    return live


def do_quarantine(found, dest: Path, dry: bool) -> "list[dict]":
    moves = []
    for label, root, layout, cell, uid, exam in found:
        rel = cell.relative_to(root)
        target = dest / label / rel
        moves.append({"tree": label, "root": str(root), "layout": layout,
                      "rel": str(rel), "uid": uid, "exam": exam,
                      "from": str(cell), "to": str(target)})
        if dry:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        shutil.move(str(cell), str(target))
    return moves


def do_restore(dest: Path, dry: bool) -> int:
    mf = dest / "quarantine_manifest.json"
    if not mf.exists():
        raise SystemExit(f"no quarantine manifest at {mf}")
    moves = json.loads(mf.read_text(encoding="utf-8"))["moves"]
    n = 0
    for m in moves:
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
    ap = argparse.ArgumentParser(
        description="Quarantine result cells for questions the manifest no longer lists")
    ap.add_argument("--exam", action="append", default=[],
                    help="limit to this exam (repeatable), e.g. --exam csir_net")
    ap.add_argument("--all-exams", action="store_true",
                    help="every exam, not just the named ones")
    ap.add_argument("--uid", action="append", default=[],
                    help="quarantine THESE questions specifically (repeatable), even though "
                         "they are still in the manifest. For re-running a subset after a "
                         "grammar or prompt change, where the stored cells answered a "
                         "different question than the re-run will.")
    ap.add_argument("--tree", action="append", default=[],
                    choices=[t[0] for t in TREES],
                    help="limit to these result trees (repeatable). Use when a change affects "
                         "only one method, so the others are not needlessly re-run.")
    ap.add_argument("--tag", default=None,
                    help="name for the quarantine directory (default: derived from scope + date)")
    ap.add_argument("--restore", action="store_true",
                    help="put a previous quarantine back, using its manifest")
    ap.add_argument("--live-window", type=int, default=30,
                    help="minutes; warn about cells touched this recently (default 30)")
    ap.add_argument("--force", action="store_true",
                    help="quarantine even when recently-written cells are in scope")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.exam and not args.all_exams and not args.restore and not args.uid:
        raise SystemExit("pass --exam <name> (repeatable), --all-exams, --uid <uid>, or --restore")

    if args.tag:
        tag = args.tag
    else:
        scope_name = ("uids" if args.uid else
                      "-".join(sorted(args.exam)) if args.exam else "all-exams")
        tag = scope_name + "-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = QUARANTINE_ROOT / tag

    if args.restore:
        if args.tag is None:
            cands = sorted(p for p in QUARANTINE_ROOT.glob("*")
                           if (p / "quarantine_manifest.json").exists())
            if not cands:
                raise SystemExit(f"nothing to restore under {QUARANTINE_ROOT}")
            dest = cands[-1]
            print(f"restoring most recent quarantine: {dest.name}")
        n = do_restore(dest, args.dry_run)
        print(f"{'[DRY RUN] would restore' if args.dry_run else 'restored'} {n} cell(s)")
        return

    keep = manifest_uids()
    exams = None if (args.all_exams or (args.uid and not args.exam)) else set(args.exam)
    uids = set(args.uid) or None
    trees = set(args.tree) or None
    if uids:
        missing = uids - keep
        if missing:
            print("  NOTE: not in the manifest (already out of the corpus): "
                  + ", ".join(sorted(missing)))
    found = scan(exams, keep, uids=uids, trees=trees)

    by = Counter((f[0], f[5]) for f in found)
    uids = defaultdict(set)
    for label, _, _, _, uid, exam in found:
        uids[(label, exam)].add(uid)

    print(f"manifest: {len(keep)} question(s)")
    print(f"scope   : {'all exams' if exams is None else ', '.join(sorted(exams))}")
    print("\ncells selected for quarantine ("
          + ("named questions, to be re-run" if uids else "uid not in the manifest")
          + "):")
    if not found:
        print("  (none -- every cell on disk belongs to a listed question)")
        return
    for (label, exam), n in sorted(by.items()):
        print(f"  {label:10s} {str(exam):24s} {n:5d} cells  "
              f"({len(uids[(label, exam)])} distinct questions)")
    print(f"  {'TOTAL':10s} {'':24s} {len(found):5d} cells")

    allq = sorted({u for s in uids.values() for u in s})
    print(f"\ndistinct questions being quarantined ({len(allq)}):")
    for u in allq:
        print(f"    {u}")

    live = check_live(found, args.live_window)
    if live:
        print(f"\n  WARNING: {len(live)} cell(s) in scope were written in the last "
              f"{args.live_window} min.")
        print("  A run started before the recut may still be working this exam. Moving")
        print("  these is not corrupting -- the cell would simply be re-created and need")
        print("  quarantining again. Wait for that run to pass the exam, or pass --force.")
        for cell, mt in sorted(live, key=lambda x: -x[1])[:5]:
            print(f"    {datetime.fromtimestamp(mt):%H:%M}  {cell}")
        if not args.force and not args.dry_run:
            raise SystemExit("\nrefusing to move while cells are live; re-run with --force "
                             "once the run has moved on.")

    moves = do_quarantine(found, dest, args.dry_run)
    if args.dry_run:
        print(f"\n[DRY RUN] would move {len(moves)} cell(s) to {dest}")
        return

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "quarantine_manifest.json").write_text(json.dumps({
        "created": datetime.now().isoformat(),
        "manifest": str(MANIFEST),
        "scope": sorted(exams) if exams else "all-exams",
        "n_cells": len(moves),
        "questions": allq,
        "moves": moves,
    }, indent=2), encoding="utf-8")
    print(f"\nmoved {len(moves)} cell(s) -> {dest}")
    print(f"restore with:  python quarantine_stale_cells.py --restore --tag {dest.name}")


if __name__ == "__main__":
    main()
