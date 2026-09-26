"""Move every registry type/theorem whose `source_problem` is an eval-set
problem out of registry.json and into a quarantine file.

The v0.2.0 registry was seeded opportunistically, which left 52 of its 85
entries sourced from problems in datasets/jee_hard_questions_math.csv — the
same problems the type system is scored against. The training-corpus plan
(CLAUDE.md: registry built on one set, evaluated on another) only means
anything if those entries don't ship in the registry the pilot starts from.

Entries are stowed, never deleted. registry_quarantine_eval_sourced.json
keeps each removed definition verbatim, original `source_problem` included,
so any of them can be merged back by hand if the call changes. Re-running is
idempotent: already-quarantined entries are left alone and the stow file
accumulates rather than being overwritten.

    python -m pipeline.quarantine_eval_sourced --dry-run
    python -m pipeline.quarantine_eval_sourced
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import date

from . import config, registry_io


def eval_problem_ids() -> set[str]:
    """`image_filename` is the only column that matches what the annotator
    recorded as `source_problem` — question_id alone is ambiguous across
    years/papers, and a couple of rows have a question_id that disagrees with
    the id embedded in their own filename, so the filename is authoritative."""
    with open(config.EVAL_SET_CSV, encoding="utf-8") as f:
        return {row["image_filename"] for row in csv.DictReader(f)}


def partition(registry: dict, eval_ids: set[str]) -> tuple[dict, dict]:
    """-> ({type_id: def}, {theorem_id: def}) for entries to quarantine."""
    types = {k: v for k, v in registry["types"].items()
             if v.get("source_problem") in eval_ids}
    theorems = {k: v for k, v in registry.get("known_theorems", {}).items()
                if v.get("source_problem") in eval_ids}
    return types, theorems


def dangling_refs(registry: dict, doomed_type_ids: set[str]) -> dict[str, list[str]]:
    """Retained types whose `depends_on` points at a type being removed.
    Quarantining one of these would leave the registry internally broken, so
    the caller refuses rather than writing it. `["*"]` is informal_step's
    wildcard, not a real reference."""
    out = {}
    for type_id, typedef in registry["types"].items():
        if type_id in doomed_type_ids:
            continue
        deps = typedef.get("depends_on", [])
        if deps == ["*"]:
            continue
        bad = [d for d in deps if d in doomed_type_ids]
        if bad:
            out[type_id] = bad
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="report, write nothing")
    args = ap.parse_args()

    eval_ids = eval_problem_ids()
    registry = registry_io.load_registry()
    q_types, q_theorems = partition(registry, eval_ids)

    n_types_before = len(registry["types"])
    n_theorems_before = len(registry.get("known_theorems", {}))

    print(f"Eval set: {len(eval_ids)} problems ({config.EVAL_SET_CSV.name})")
    print(f"Registry: {n_types_before} types, {n_theorems_before} theorems")
    print(f"\nTo quarantine: {len(q_types)} types, {len(q_theorems)} theorems "
          f"(from {len({v['source_problem'] for v in {**q_types, **q_theorems}.values()})} distinct eval problems)")
    for type_id in sorted(q_types):
        print(f"  type     {type_id:34s} <- {q_types[type_id]['source_problem']}")
    for theorem_id in sorted(q_theorems):
        print(f"  theorem  {theorem_id:34s} <- {q_theorems[theorem_id]['source_problem']}")

    if not q_types and not q_theorems:
        print("\nNothing to do — registry carries no eval-set provenance.")
        return

    broken = dangling_refs(registry, set(q_types))
    if broken:
        print("\nREFUSING: these retained types depend on a type being quarantined, so "
              "removing it would leave registry.json internally inconsistent:")
        for type_id, deps in sorted(broken.items()):
            print(f"  {type_id} -> {deps}")
        print("Resolve by hand (re-source the dependency, or quarantine the dependent too).")
        raise SystemExit(1)

    if args.dry_run:
        print(f"\nWould leave {n_types_before - len(q_types)} types, "
              f"{n_theorems_before - len(q_theorems)} theorems.")
        print("No files written. Re-run without --dry-run to apply.")
        return

    stow = (config.load_json(config.REGISTRY_QUARANTINE_PATH)
            if config.REGISTRY_QUARANTINE_PATH.exists() else
            {"reason": "source_problem is a problem in the JEE-Hard eval set; removed so the "
                       "registry the training pilot starts from carries no eval-set provenance",
             "restore_by": "merge an entry's definition back under registry.json's `types` / "
                           "`known_theorems` — the definitions here are verbatim and complete",
             "quarantined": []})

    stow["quarantined"].append({
        "date": date.today().isoformat(),
        "eval_set_csv": str(config.EVAL_SET_CSV.relative_to(config.REPO_ROOT)).replace("\\", "/"),
        "eval_set_sha256": hashlib.sha256(config.EVAL_SET_CSV.read_bytes()).hexdigest(),
        "registry_generation_before": registry.get("registry_generation", 0),
        "types": q_types,
        "known_theorems": q_theorems,
    })
    config.save_json_atomic(config.REGISTRY_QUARANTINE_PATH, stow)

    for type_id in q_types:
        del registry["types"][type_id]
    for theorem_id in q_theorems:
        del registry["known_theorems"][theorem_id]
    registry["last_updated"] = date.today().isoformat()
    registry["registry_generation"] = registry.get("registry_generation", 0) + 1
    registry_io.save_registry(registry)

    print(f"\nStowed to {config.REGISTRY_QUARANTINE_PATH}")
    print(f"Registry now: {len(registry['types'])} types, "
          f"{len(registry['known_theorems'])} theorems "
          f"(generation {registry['registry_generation']})")


if __name__ == "__main__":
    main()
