"""One-off: split the single shared registry.json into five per-exam registries.

Why: `{{THEOREMS_BLOCK}}` is injected into both annotate_fused.md and review.md,
so every theorem in the shared registry taxes every call for every exam. The
theorem count reached 93 while the type count moved only +5, and measured cost
per problem roughly doubled ($0.67 -> $1.33 across time-ordered quartiles of the
first 85 DONE problems) with prompt tokens per call up 88%. Splitting per exam
family means CMI, CSIR-NET and ITA/IME start from a 9-theorem seed instead of
inheriting JEE Advanced's 93.

Design (see the approved plan): STANDALONE SEEDED COPIES, not core+overlay.
Each output file is a complete, self-contained registry. registry.json keeps its
current path and becomes the JEE Advanced registry, so
eval/jee-adv-evals/generate_prompt.py:32 and hardset_mathtypes_runner.py:429 --
which hardcode that path -- keep working untouched.

Entries are deep-copied VERBATIM. Several carry audit metadata beyond the fields
merge_types_into_registry/merge_theorems_into_registry write (`absorbed`,
`consolidation_note`, `generalised_from`, `pilot_convergence`), and the
`absorbed` alias lists are what let a stale annotation's old theorem name still
resolve -- reconstructing entries from known fields would silently drop them.

NB when this was written that last clause was aspirational: nothing read those
lists, `verify_theorem_lookup` did a plain dict miss, and 52 saved JEE steps
cited ids that no longer resolved. It became true on 2026-09-16, when
`verifier.resolve_theorem_alias` was added and the audit that needed it
(audit_registry_v3) merged against it.

Dry-run by default; --apply writes. registry.json is backed up to
.bak.{timestamp} first, the same idiom as audit_registry_v2.py:2007-2008.

    python -m pipeline.split_registries            # dry run
    python -m pipeline.split_registries --apply
"""

from __future__ import annotations

import argparse
import copy
import shutil
import time
from datetime import date
from pathlib import Path

from . import config, registry_io

# ---------------------------------------------------------------- the seed
# Derived from the CURRENT post-audit registry, not restored from git. The
# git-history seed was 14 types / 19 theorems, but the 2026-09-15 audit merged,
# demoted or stashed 1 of those types and 13 of those theorems for cause (see
# registry_stash.json); resurrecting them would reintroduce known-defective
# entries such as factor_theorem, whose body verified the remainder identity
# while declining to assert P(r) == 0.
#
# Classification is by `source_problem` prefix: `M-S2-*` or null/absent -> SEED
# (the original hand-built core), `registry-audit-*` -> AUDIT (introduced by the
# audit as generalisations of demoted theorems), wiley/cengage -> BOOK (general
# facts that happen to have entered via a textbook problem).

SEED_TYPE_IDS = [
    # SEED (13): source_problem is an M-S2-* mock marker or absent
    "apply_theorem",
    "evaluate_expression",
    "extract_coefficients",
    "extract_term_coefficient",
    "factor_polynomial",
    "informal_step",
    "rearrange_equation",
    "rewrite_expression",
    "select_answer",
    "solve_linear",
    "substitute_into_equation",
    "substitute_value",
    "translate_to_formal",
    # AUDIT (4): generalisations the 2026-09-15 audit promoted out of theorems
    "extract_curve_features",
    "filter_set_by_predicate",
    "integers_in_interval",
    "solve_inequality",
]

SEED_THEOREM_IDS = [
    # SEED (4)
    "discriminant_sign_rule",
    "theoretical_probability_formula",
    "translation_invariance_of_statistics",
    "two_line_system_solution_count",
    # AUDIT (1)
    "arithmetic_series_sum",
    # BOOK (4): exam-agnostic facts that entered via wiley_objective
    "common_tangent_count_by_centre_distance",
    "law_of_sines",
    "parabola_focal_distance_parametric",
    "pythagorean_theorem",
]

# ------------------------------------------------------------ TMUA specifics
# Entries whose source_problem is a train_tmua_* problem.
TMUA_OWN_TYPE_IDS = ["solve_polynomial"]

TMUA_OWN_THEOREM_IDS = [
    "cos_strictly_decreasing_on_zero_pi",
    "exponential_log_inverse",
    "law_of_cosines",
    "log_quotient_rule",
    "perpendicular_lines_slope_product",
    "recurrence_cycle_periodicity",
    "reflection_in_horizontal_line",
    "regular_polygon_inscribed_in_circle",
    "remainder_theorem",
    "triangle_inequality",
]

# Usage closure: seeded by what TMUA's 13 finished annotations actually cite,
# not just by source_problem. Without these, re-verifying those annotations
# against their own registry would raise on a missing type/theorem -- the same
# failure mode as the audit orphans, but self-inflicted.
TMUA_USED_TYPE_IDS = ["replace_subexpression_in_equation"]

TMUA_USED_THEOREM_IDS = [
    "arithmetic_progression_nth_term",
    "positive_derivative_implies_increasing",
    "strictly_convex_function_below_chord",
    "transitivity_of_equality",
    "triangle_area_coordinates",
]

# TMUA-sourced entries that JEE annotations ALSO use, so they stay in
# registry.json as well as being copied into the TMUA registry. Removing them
# would break finished JEE work: `solve_polynomial` is cited directly, and JEE
# reaches `exponential_log_inverse` through its absorbed alias
# `same_base_power_injectivity`.
SHARED_WITH_JEE_TYPE_IDS = ["solve_polynomial"]
SHARED_WITH_JEE_THEOREM_IDS = ["exponential_log_inverse"]


def _new_registry_meta(source: dict, session_key: str, scope: str) -> dict:
    """Top-level metadata for a freshly split registry. Generation restarts at
    0: each file now has its own independent lineage, and registry_log rows are
    tagged with the session so the growth series stays readable."""
    return {
        "mathtypes_version": source.get("mathtypes_version", "0.2.0-alpha"),
        "scope": scope,
        "session": session_key,
        "last_updated": date.today().isoformat(),
        "split_from": {
            "registry": config.REGISTRY_PATH.name,
            "registry_generation": source.get("registry_generation", 0),
            "date": date.today().isoformat(),
        },
        "registry_generation": 0,
    }


def _subset(source: dict, session_key: str, scope: str,
            type_ids: list[str], theorem_ids: list[str]) -> dict:
    """A complete standalone registry holding exactly the named entries.

    `categories`, `annotation_schema` and `theorem_consolidation` are copied
    whole: none is injected into a prompt (format_registry_for_prompt reads only
    `types`, format_theorems_for_prompt only `known_theorems`), they are small,
    and theorem_consolidation documents merges that seed entries themselves
    underwent -- pythagorean_theorem absorbed pythagorean_converse, for one."""
    out = _new_registry_meta(source, session_key, scope)
    out["types"] = {tid: copy.deepcopy(source["types"][tid]) for tid in sorted(type_ids)}
    out["categories"] = copy.deepcopy(source.get("categories", {}))
    out["annotation_schema"] = copy.deepcopy(source.get("annotation_schema", {}))
    out["known_theorems"] = {
        thid: copy.deepcopy(source["known_theorems"][thid]) for thid in sorted(theorem_ids)
    }
    if source.get("theorem_consolidation"):
        out["theorem_consolidation"] = copy.deepcopy(source["theorem_consolidation"])
    return out


def build_split(source: dict) -> tuple[dict[str, dict], list[str], list[str]]:
    """Returns (session_key -> registry dict, removed_theorem_ids, problems).

    `problems` is non-empty when a named id is absent from the source registry,
    which means this script's hardcoded lists have drifted from reality; the
    caller refuses to write in that case rather than silently emitting a
    registry with a hole in it.
    """
    problems: list[str] = []
    have_types = set(source.get("types", {}))
    have_theorems = set(source.get("known_theorems", {}))

    named_types = (SEED_TYPE_IDS + TMUA_OWN_TYPE_IDS + TMUA_USED_TYPE_IDS)
    named_theorems = (SEED_THEOREM_IDS + TMUA_OWN_THEOREM_IDS + TMUA_USED_THEOREM_IDS)
    for tid in named_types:
        if tid not in have_types:
            problems.append(f"type `{tid}` named by this script is not in {config.REGISTRY_PATH.name}")
    for thid in named_theorems:
        if thid not in have_theorems:
            problems.append(f"theorem `{thid}` named by this script is not in {config.REGISTRY_PATH.name}")
    if problems:
        return {}, [], problems

    out: dict[str, dict] = {}

    # --- the three seed-only families
    for key, scope in (
        ("cmi", "cmi_entrance_msc_phd"),
        ("csir_net", "csir_net"),
        ("brazil_ita_ime", "brazil_ita_and_ime_pooled"),
    ):
        out[key] = _subset(source, key, scope, SEED_TYPE_IDS, SEED_THEOREM_IDS)

    # --- TMUA: seed + its own entries + the usage closure
    out["oxford_tmua"] = _subset(
        source, "oxford_tmua", "oxford_tmua",
        SEED_TYPE_IDS + TMUA_OWN_TYPE_IDS + TMUA_USED_TYPE_IDS,
        SEED_THEOREM_IDS + TMUA_OWN_THEOREM_IDS + TMUA_USED_THEOREM_IDS,
    )

    # --- JEE: the current file, minus TMUA-only theorems. Kept in place and
    # otherwise untouched (same scope, same registry_generation) so the eval
    # runners that hardcode this path see no behavioural change beyond the
    # 9 theorems they never used.
    removed = [t for t in TMUA_OWN_THEOREM_IDS if t not in SHARED_WITH_JEE_THEOREM_IDS]
    jee = copy.deepcopy(source)
    for thid in removed:
        jee["known_theorems"].pop(thid, None)
    jee["session"] = "jee_advanced"
    jee["last_updated"] = date.today().isoformat()
    jee.setdefault("split_history", []).append({
        "date": date.today().isoformat(),
        "action": "per_exam_registry_split",
        "theorems_moved_out": removed,
        "retained_tmua_sourced": {
            "types": SHARED_WITH_JEE_TYPE_IDS,
            "theorems": SHARED_WITH_JEE_THEOREM_IDS,
        },
        "note": "TMUA-sourced entries retained here are cited by finished JEE "
                "annotations; they are duplicated into registries/oxford_tmua.json, "
                "not moved.",
    })
    out["jee_advanced"] = jee

    return out, removed, []


def _theorem_block_chars(registry: dict) -> int:
    """Size of what actually lands in the annotator's prompt, as the cheapest
    available proxy for the token cost this split is meant to cut."""
    return len(registry_io.format_theorems_for_prompt(registry, include_verification=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="actually write the files (default is a dry run)")
    args = ap.parse_args()

    source = registry_io.load_registry()
    split, removed, problems = build_split(source)

    if problems:
        print("REFUSING TO SPLIT -- this script's entry lists have drifted:")
        for p in problems:
            print("  -", p)
        return 1

    src_types, src_thms = len(source["types"]), len(source["known_theorems"])
    src_block = _theorem_block_chars(source)
    print(f"source {config.REGISTRY_PATH.name}: {src_types} types / {src_thms} theorems, "
          f"generation {source.get('registry_generation', 0)}, "
          f"theorem block {src_block:,} chars\n")

    print(f"{'session':16} {'types':>6} {'theorems':>9} {'thm block':>12} {'vs source':>10}  path")
    print("-" * 78)
    for key in ("jee_advanced", "oxford_tmua", "brazil_ita_ime", "cmi", "csir_net"):
        reg = split[key]
        path = config.SESSION_REGISTRY_PATHS[key]
        block = _theorem_block_chars(reg)
        pct = block / src_block if src_block else 1.0
        rel = path.relative_to(config.BASE_DIR)
        print(f"{key:16} {len(reg['types']):>6} {len(reg['known_theorems']):>9} "
              f"{block:>12,} {pct:>9.0%}  {rel}")

    print(f"\nmoved out of {config.REGISTRY_PATH.name} ({len(removed)} TMUA-only theorems):")
    for t in removed:
        print("   -", t)
    print("\nretained in BOTH registry.json and oxford_tmua.json (cited by finished JEE work):")
    for t in SHARED_WITH_JEE_TYPE_IDS:
        print(f"   type    {t}")
    for t in SHARED_WITH_JEE_THEOREM_IDS:
        print(f"   theorem {t}")

    if not args.apply:
        print("\nDRY RUN -- nothing written. Re-run with --apply.")
        return 0

    backup = Path(str(config.REGISTRY_PATH) + f".bak.{int(time.time())}")
    shutil.copy2(config.REGISTRY_PATH, backup)
    print(f"\nbacked up {config.REGISTRY_PATH.name} -> {backup.name}")

    config.REGISTRIES_DIR.mkdir(parents=True, exist_ok=True)
    for key, reg in split.items():
        path = config.SESSION_REGISTRY_PATHS[key]
        registry_io.save_registry(reg, path)
        print(f"wrote {path.relative_to(config.BASE_DIR)}")

    print("\nDone. Each file is a complete standalone registry; they diverge from here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
