"""Migrate the pre-run-tag flat results tree

    csir_net_eval/results/<model_slug>/<paper_key>/<question_id>.json

(1,440 cells: 3 models x 480 records, the original DEFAULT_MAX_TOKENS=8000
run) into the run-tag'd + repeat-indexed layout every other run now uses:

    csir_net_eval/results/run-v1/<model_slug>/run_1/<paper_key>/<question_id>.json

This preserves the original truncated 8k-budget results as a named
generation ("run-v1") rather than deleting them, giving the fix for the
truncation bug (see config.py / llm.py) a direct before/after: run-v1 is the
old capped run, run-v2 (config.CURRENT_RUN_TAG) is the uncapped re-run the
CSIR-NET hard subset is actually built from.

Copies rather than moves, matching exam_annotator/migrate_csir.py's
reasoning: the original flat files are left in place until
`python -m csir_net_eval.aggregate --run-tag run-v1` has been checked
against the original `results/aggregate.json` and confirmed to reproduce
the same numbers exactly.

Usage:
    python -m csir_net_eval.migrate_results --dry-run
    python -m csir_net_eval.migrate_results --apply
"""

import argparse

from . import config

LEGACY_TAG = "run-v1"


def main():
    ap = argparse.ArgumentParser(description="Migrate legacy flat results/ tree into the run-tag'd layout")
    ap.add_argument("--apply", action="store_true", help="actually write the migrated copy (default: dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="explicit no-op -- this is the default; kept for symmetry with --apply")
    args = ap.parse_args()
    apply = args.apply and not args.dry_run

    old_root = config.RESULTS_DIR
    new_root = config.RESULTS_DIR / LEGACY_TAG

    if not old_root.exists():
        print(f"No results directory at {old_root}.")
        return

    # Only bare <model_slug>/<paper>/<id>.json trees directly under results/
    # are legacy -- anything already living under a run-tag directory (e.g.
    # "run-v1", "run-v2") is left untouched.
    model_dirs = [d for d in old_root.iterdir() if d.is_dir() and d.name in config.MODELS]
    if not model_dirs:
        print(f"No legacy flat model directories found directly under {old_root} -- nothing to migrate.")
        return

    total = 0
    for model_dir in model_dirs:
        model_slug = model_dir.name
        for paper_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            for f in sorted(paper_dir.glob("*.json")):
                new_path = new_root / model_slug / "run_1" / paper_dir.name / f.name
                total += 1
                if not apply:
                    continue
                data = config.load_json(f)
                data.setdefault("_meta", {})
                data["_meta"]["run_tag"] = LEGACY_TAG
                data["_meta"]["run_index"] = 1
                config.save_json_atomic(new_path, data)

    print(f"{'Migrated' if apply else 'Would migrate'} {total} result cell(s) "
          f"from {old_root}/<model>/<paper>/*.json into {new_root}/<model>/run_1/<paper>/*.json")
    if apply:
        print(f"\nOriginal flat files under {old_root}/<model>/<paper>/*.json were left in place. "
              f"Run `python -m csir_net_eval.aggregate --run-tag {LEGACY_TAG}` and confirm it reproduces "
              f"the original results/aggregate.json numbers exactly before deleting them by hand.")


if __name__ == "__main__":
    main()
