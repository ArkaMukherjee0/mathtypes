"""Build the type/theorem-count ladder for the registry-size sensitivity ablation.

THE QUESTION
------------
Every headline MathTypes number is measured against ONE registry size -- whatever
the induction loop happened to grow. That leaves the obvious reviewer question
unanswered: are the gains a property of *having a typed language at all*, or do
they scale with how much vocabulary is in it? If a 4-type registry already buys
most of the effect, the induction loop of section 4 is doing much less work than
the paper claims. If the curve is still climbing at 99 entries, the shipped
registry is undersized and that is worth saying.

So: hold the exam (JEE Advanced), the models, the problems, the prompt template
and the correction budget fixed, and sweep registry size on a log ladder.

WHAT THIS SCRIPT DOES NOT DO
----------------------------
It does not re-induce a grammar at each size. Re-running the induction loop six
times would measure "a small loop's output" rather than "a small registry", and
would cost six inductions. Instead each rung is a PREFIX of the real registry in
arrival order: the first N entries the loop actually produced. Rung N is
therefore literally "the registry as it stood after N entries had landed",
which is the counterfactual a reader cares about.

ARRIVAL ORDER
-------------
Two sources, combined:

  - `registry_log` in pipeline_state.sqlite3 timestamps every entry the v0.2.0
    induction loop merged, per problem. Rows with `session IS NULL` are the
    pre-split JEE run, which is this registry's lineage.
  - Entries with no log row are the S0 seed (the post-quarantine v0.1.0 remnant)
    plus entries written by the audits, which merge and generalise rather than
    add and so are not logged as arrivals.

An unlogged entry inherits the timestamp of the last logged entry ABOVE it in
the registry file, and ties break on file position. registry.json is written by
`registry_io.save_registry` in insertion order, so file position is itself an
arrival signal -- checked here, not assumed: `--check-order` reports how often
file order and log timestamp disagree (27 inverted pairs out of 1326 on the
theorem namespace at time of writing, 0 of 10 on types).

THE LADDER
----------
Six rungs, roughly log-spaced in total entry count, with the two real registry
waypoints pinned onto it so the sweep passes through configurations that
actually existed:

    rung   types  theorems   N   note
    r04        4         0    4  bare bones: the terminals and the escape hatches
    r09        7         2    9
    r19       10         9   19
    r33       14        19   33  S0, the seed JEE Advanced bootstrapped from
    r56       18        38   56
    r99       24        75   99  the shipped registry -- the main-results arm

r04 is the floor the ablation needs: `select_answer` / `select_multiple_answers`
to terminate a program at all, `informal_step` and `translate_to_formal` as the
escape hatches. `apply_theorem` is deliberately NOT in r04 -- with zero theorems
it can only ever produce ERROR, which would burn correction attempts on a type
that cannot succeed and confound "small registry" with "registry containing a
trap". It enters at r09, with the first theorems.

r99 is written too, rather than reusing the existing `mt-audited-jee-22T75Th`
run as the top arm. The reason is prompt hygiene: under the ablation flag,
`generate_prompt` requires every id the prompt names to resolve, which removes
six dangling references the main-results prompt carries (four theorem ids and
two type ids that are in no registry). Reading the top rung off the audited run
would put those six back at r99 and nowhere else, so a drop from r56 to r99
could be prompt quality rather than registry size. Six arms are run; the
audited run stays what it is, the main result.

WHAT IS HELD FIXED, AND THE ONE THING THAT CANNOT BE
----------------------------------------------------
Same problems, same models, same correction budget, same prompt template. What
necessarily moves with N is the prompt itself -- a registry block listing four
types is shorter than one listing ninety-nine. That is not a confound to remove;
it is half of what the ablation measures (the registry is a prompt-length tax as
well as a vocabulary), and section 4.6 already reports cost per problem doubling
as the registry grew. Reported per rung so it stays visible.

Two prompt details DO need to follow the registry or the small rungs are
unfairly handicapped, and `generate_prompt.py` handles both: the static
"When to Use Each Type" advice is filtered to types that exist, and the few-shot
examples are rewritten so calls to unavailable types become `informal_step`.
Without that, r04's prompt would instruct the model to use `evaluate_expression`
and then reject it as a semantic error. That adaptation is opt-in and keys off
the `size_ablation` field written below, so no production registry is affected;
`eval/jee-adv-evals/test_generate_prompt.py` holds both halves of that.

USAGE
-----
    python build_subset_registries.py --list            # print the ladder, write nothing
    python build_subset_registries.py --check-order     # audit arrival order vs file order
    python build_subset_registries.py                   # write the registries
    python build_subset_registries.py --out-dir <dir>   # somewhere other than the default

Registries land in mathtypes_v0.2.0/registries/ablation_size/jee_r<NN>.json.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MT_ROOT = REPO_ROOT / "mathtypes_v0.2.0"
REGISTRY_PATH = MT_ROOT / "registry.json"
DB_PATH = MT_ROOT / "pipeline_state.sqlite3"
DEFAULT_OUT_DIR = MT_ROOT / "registries" / "ablation_size"

# The floor. Ordered, and this order overrides arrival order for these four --
# the ablation's smallest rung is defined by what a program structurally needs,
# not by which of them the v0.1.0 registry happened to gain first.
KERNEL_TYPES = [
    "select_answer",            # terminal for MCQ-Single / Matching
    "select_multiple_answers",  # terminal for MCQ-Multiple
    "informal_step",            # the general escape hatch (always UNVERIFIED)
    "translate_to_formal",      # the statement-to-notation escape hatch
]

# apply_theorem is the gateway to the theorem namespace, so it is pulled forward
# to the first rung that HAS theorems rather than waiting for its arrival slot.
THEOREM_GATEWAY_TYPE = "apply_theorem"

# (rung label, n_types, n_theorems). See the module docstring for the spacing
# argument. Keep r99 last and equal to the full registry.
LADDER = [
    ("r04", 4, 0),
    ("r09", 7, 2),
    ("r19", 10, 9),
    ("r33", 14, 19),
    ("r56", 18, 38),
    ("r99", 24, 75),
]

RUNG_NOTE = {
    "r04": "bare bones: terminals + escape hatches, no theorem namespace",
    "r33": "S0 -- the post-quarantine v0.1.0 remnant JEE Advanced bootstrapped from",
    "r99": "the full shipped JEE Advanced registry -- same vocabulary as the "
           "main-results arm, re-run so the whole ladder shares one prompt rule",
}


def load_registry() -> dict:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def log_timestamps() -> dict[str, float]:
    """entry_id -> first arrival timestamp, JEE lineage only.

    `session IS NULL` is the pre-split run. The per-family sessions that came
    later grew their own registry files and never touched this one, so
    including them would interleave another exam's arrivals into this order.
    """
    if not DB_PATH.exists():
        raise SystemExit(f"pipeline state DB not found: {DB_PATH}")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT types_added_json, theorems_added_json, ts FROM registry_log "
            "WHERE session IS NULL ORDER BY ts").fetchall()
    finally:
        con.close()
    out: dict[str, float] = {}
    for types_json, theorems_json, ts in rows:
        for entry_id in json.loads(types_json or "[]") + json.loads(theorems_json or "[]"):
            out.setdefault(entry_id, ts)
    return out


def arrival_order(entries: dict, stamps: dict[str, float],
                  pinned: list[str] | None = None) -> list[str]:
    """Registry ids in the order they landed.

    An unlogged entry carries the timestamp of the last logged entry above it
    in file order, so the seed sorts to the front (nothing logged precedes it)
    and an audit-era entry sorts next to the arrivals it was written among.
    File position is the tiebreaker, which makes the whole thing a stable
    refinement of file order rather than a reshuffle of it.
    """
    keys: list[tuple[float, int, str]] = []
    last_ts = float("-inf")
    for idx, entry_id in enumerate(entries):
        if entry_id in stamps:
            last_ts = stamps[entry_id]
        keys.append((last_ts, idx, entry_id))
    ordered = [entry_id for _ts, _idx, entry_id in sorted(keys)]

    if pinned:
        head = [e for e in pinned if e in entries]
        ordered = head + [e for e in ordered if e not in set(head)]
    return ordered


def order_inversions(entries: dict, stamps: dict[str, float]) -> tuple[int, int]:
    """(inverted pairs, comparable pairs) between file order and log time."""
    logged = [(idx, stamps[e]) for idx, e in enumerate(entries) if e in stamps]
    inv = sum(1 for a in range(len(logged)) for b in range(a + 1, len(logged))
              if logged[a][1] > logged[b][1])
    return inv, len(logged) * (len(logged) - 1) // 2


def prune_dangling_deps(types: dict) -> int:
    """Drop `depends_on` targets that fell outside the subset.

    `depends_on` is documentation -- the compiler resolves a call by type id
    alone and never walks it (mathtypes-v0.1.0/compiler.py:377) -- so a dangling
    reference would not break a run. It is pruned anyway so each rung is a
    self-consistent registry that `quarantine_eval_sourced.dangling_refs` and
    the CI provenance test can be pointed at without special-casing.
    `["*"]` is informal_step's wildcard, not a reference.
    """
    dropped = 0
    for typedef in types.values():
        deps = typedef.get("depends_on")
        if not isinstance(deps, list) or deps == ["*"]:
            continue
        kept = [d for d in deps if d in types]
        dropped += len(deps) - len(kept)
        typedef["depends_on"] = kept
    return dropped


def prune_absorbed(entries: dict, surviving: set[str]) -> int:
    """Drop `absorbed` alias records whose survivor is outside the subset.

    An alias chain pointing at an id this rung does not contain would make
    `build_verifier_dispatch` map a step onto a strategy the rung is supposed
    not to have -- i.e. it would leak vocabulary back in through the alias
    layer. The aliases themselves are kept where their survivor is present.
    """
    dropped = 0
    for entry_id, entry in entries.items():
        if entry_id not in surviving:
            continue
        records = entry.get("absorbed")
        if not isinstance(records, list):
            continue
        # An `absorbed` record names an id that was merged INTO this entry, so
        # it only stays meaningful while this entry survives -- which it does.
        # What must go is a record naming an id that is itself a surviving,
        # separately-listed entry at this rung, which would be a live id
        # shadowed by an alias.
        kept = [r for r in records
                if (r.get("type_id") if isinstance(r, dict) else r) not in surviving]
        dropped += len(records) - len(kept)
        entry["absorbed"] = kept
    return dropped


def build_rung(registry: dict, label: str, n_types: int, n_theorems: int,
               type_order: list[str], theorem_order: list[str]) -> dict:
    types = {t: json.loads(json.dumps(registry["types"][t]))
             for t in type_order[:n_types]}
    theorems = {t: json.loads(json.dumps(registry["known_theorems"][t]))
                for t in theorem_order[:n_theorems]}

    dangling = prune_dangling_deps(types)
    aliases = prune_absorbed(types, set(types)) + prune_absorbed(theorems, set(theorems))

    out = dict(registry)
    out["types"] = types
    out["known_theorems"] = theorems
    out["scope"] = f"{registry.get('scope', 'jee_advanced')}__size_ablation_{label}"
    out["last_updated"] = date.today().isoformat()
    out["size_ablation"] = {
        "rung": label,
        "n_types": len(types),
        "n_theorems": len(theorems),
        "n_entries": len(types) + len(theorems),
        "derived_from": "mathtypes_v0.2.0/registry.json",
        "rule": "prefix of the shipped registry in arrival order "
                "(registry_log session IS NULL, file order as tiebreaker); "
                f"kernel {KERNEL_TYPES} pinned to the front of the type order, "
                f"{THEOREM_GATEWAY_TYPE} pinned to the first rung carrying theorems",
        "note": RUNG_NOTE.get(label, ""),
        "pruned_depends_on_refs": dangling,
        "pruned_absorbed_aliases": aliases,
    }
    # Provenance fields that describe the FULL registry's history would be
    # misread on a prefix of it, so they are dropped rather than carried.
    for stale in ("registry_generation", "theorem_consolidation", "session", "split_history"):
        out.pop(stale, None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--list", action="store_true",
                    help="print the ladder and each rung's vocabulary; write nothing")
    ap.add_argument("--check-order", action="store_true",
                    help="report file-order vs log-timestamp disagreement; write nothing")
    ap.add_argument("--skip-full", action="store_true",
                    help="do not write the r99 rung. Off by default: the top rung is "
                         "run as its own arm so the whole ladder shares one prompt "
                         "rule (see the module docstring).")
    args = ap.parse_args()

    registry = load_registry()
    stamps = log_timestamps()

    type_order = arrival_order(registry["types"], stamps, pinned=KERNEL_TYPES)
    theorem_order = arrival_order(registry["known_theorems"], stamps)

    # apply_theorem is useless without theorems and harmful with none, so it
    # sits immediately after the kernel -- i.e. it is the 5th type, arriving
    # exactly when the theorem namespace does.
    if THEOREM_GATEWAY_TYPE in type_order:
        type_order.remove(THEOREM_GATEWAY_TYPE)
        type_order.insert(len(KERNEL_TYPES), THEOREM_GATEWAY_TYPE)

    if args.check_order:
        for label, entries in (("types", registry["types"]),
                               ("theorems", registry["known_theorems"])):
            inv, total = order_inversions(entries, stamps)
            logged = sum(1 for e in entries if e in stamps)
            print(f"{label:10s} {len(entries):3d} entries, {logged:3d} logged, "
                  f"{len(entries) - logged:3d} unlogged (seed + audit-era)")
            print(f"{'':10s} file order vs log time: {inv} inverted pairs of {total} "
                  f"({inv / total * 100:.1f}%)" if total else "")
        return

    full_types, full_theorems = len(registry["types"]), len(registry["known_theorems"])
    if LADDER[-1][1] != full_types or LADDER[-1][2] != full_theorems:
        print(f"WARNING: the top rung is {LADDER[-1][1]}T/{LADDER[-1][2]}Th but the "
              f"registry now has {full_types}T/{full_theorems}Th. The registry grew "
              f"or shrank since the ladder was fixed -- update LADDER, and re-run the "
              f"whole sweep rather than mixing rungs built against different registries.")

    out_dir = Path(args.out_dir)
    print(f"registry: {REGISTRY_PATH.relative_to(REPO_ROOT)}  "
          f"({full_types} types, {full_theorems} theorems)")
    print(f"out dir:  {out_dir.relative_to(REPO_ROOT)}\n")

    for label, n_types, n_theorems in LADDER:
        rung = build_rung(registry, label, n_types, n_theorems, type_order, theorem_order)
        meta = rung["size_ablation"]
        note = f"  <- {meta['note']}" if meta["note"] else ""
        print(f"{label}  {n_types:3d}T {n_theorems:3d}Th  N={meta['n_entries']:3d}{note}")

        if args.list:
            print(f"      types:    {', '.join(type_order[:n_types])}")
            if n_theorems:
                shown = theorem_order[:n_theorems]
                print(f"      theorems: {', '.join(shown[:6])}"
                      + (f", ... (+{len(shown) - 6} more)" if len(shown) > 6 else ""))
            print()
            continue

        if label == LADDER[-1][0] and args.skip_full:
            print("      skipped (use registry.json directly for this arm)\n")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"jee_{label}.json"
        path.write_text(json.dumps(rung, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"      wrote {path.name}  "
              f"(pruned {meta['pruned_depends_on_refs']} depends_on refs, "
              f"{meta['pruned_absorbed_aliases']} absorbed aliases)\n")


if __name__ == "__main__":
    main()
