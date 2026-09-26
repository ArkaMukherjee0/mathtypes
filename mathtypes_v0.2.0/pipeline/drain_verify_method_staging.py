"""Drain staging/needs_new_verify_method/ into the per-exam registries.

Thirteen types had been sitting in that quarantine since 2026-09-14, and
nothing had ever been promoted out of it. Types land there when their
`verify.method` is the `NEEDS_NEW_METHOD` sentinel: merging one would put a
type in the prompt whose dispatch fails on every use, so registry_io routes it
here and `promote_verify_method.py` is the explicit step that takes it out once
the method has actually been written.

Three things had to be true before any of them could move:

  1. `promote_verify_method.py` targeted `registry.json` unconditionally. That
     was right before the 2026-09-16 per-exam split and wrong after it — nine
     of the thirteen came from TMUA, ITA, CSIR-NET or CMI, and promoting them
     would have merged them into JEE Advanced's vocabulary. Fixed there with
     `session_for()` / `--session`.
  2. Five new strategies exist in verifier.py, each tested against a true and a
     false instance by test_drain_verify_method_staging.py.
  3. Three of the thirteen turned out to need no method at all — see COVERED.

What this pass concluded about each of the thirteen:

COVERED (3) -- the capability already exists; the staged file is paperwork.
  * `solve_inequality` is in all five registries with a working
    `sympy_solve_inequality` and 114 citing steps. The 2026-09-15 audit created
    it directly and nobody cleared the staged copy.
  * `substitute_contextual_equality` is TMUA's existing
    `replace_subexpression_in_equation` (`sympy_subs_equation`), which already
    substitutes compound subexpressions into both sides of an equation.
  * `rewrite_equation` is `rearrange_equation` once `sympy_equivalence` accepts
    a rewrite that scales both sides by a nonzero constant — which preserves
    the solution set, so it was a gap in the strategy, not a missing type.
    Widened in verifier.py instead of adding a second equation-rewriting type.

ABSORBED (2) -- the same operation as a sibling landing in the same registry.
  * `substitute_into_inequality` into `replace_subexpression_in_inequality`
    (both TMUA): one substitutes into an inequality, the other does the same
    and carries the solution set through the same replacement. The survivor
    does both.
  * `square_equation` into `apply_function_to_both_sides` (ITA): squaring is
    that operation at f(t) = t**2. The survivor keeps what squaring added —
    the nonnegativity certificate that makes it an equivalence rather than a
    one-way implication — as an `equivalence` input.

PROMOTED (8 files, 9 registry entries: apply_function_to_both_sides serves two
exams, since CSIR-NET and ITA proposed the same operation independently).

Nothing is deleted. All thirteen staged proposals are written verbatim to
registry_stash.json first, tagged with what happened to them.

    python -m pipeline.drain_verify_method_staging            # dry run
    python -m pipeline.drain_verify_method_staging --apply
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config, registry_io, validate  # noqa: E402
from pipeline import promote_verify_method as promote_mod  # noqa: E402
from pipeline import verifier as v1_verifier  # noqa: E402

# ── what happens to each staged proposal ─────────────────────────────────
# id -> (session, method, note). `session` None means "infer from source_problem".
PROMOTE: dict[str, tuple[list[str], str, str]] = {
    "apply_function_to_both_sides": (
        ["csir_net", "brazil_ita_ime"], "verify_apply_to_both_sides",
        "Applying a function to both sides is not additive rearrangement, which is why "
        "rearrange_equation could not serve it. CSIR-NET and ITA proposed the same "
        "operation independently (the ITA proposal named it square_equation), so it is "
        "promoted into both. Two saved CSIR-NET steps cite it and have been returning "
        "ERROR ('Type not found in registry') since 2026-09-17."),
    "rewrite_inequality": (
        ["csir_net"], "verify_relational_rewrite",
        "The inequality analogue of rearrange_equation. The direction is the "
        "mathematics: the relation survives a positive factor and must flip for a "
        "negative one."),
    "scale_inequality": (
        ["oxford_tmua"], "verify_relational_rewrite",
        "The same operation as rewrite_inequality, in the other registry and under the "
        "name TMUA's annotator proposed; one strategy serves both. Chained inequalities "
        "are handled link by link."),
    "replace_subexpression_in_inequality": (
        ["oxford_tmua"], "verify_relational_substitution",
        "Every existing substitution strategy takes an Equality as the target and "
        "compares Equalities afterwards; none accepts a Relational or preserves its "
        "relation symbol. Absorbs substitute_into_inequality."),
    "solve_inequality_system": (
        ["oxford_tmua"], "sympy_solve_inequality",
        "No new strategy needed after all: a system is the conjunction of its "
        "constraints, which is the same computation verify_solve_inequality already did "
        "for the links of a chained inequality. Widened there to accept a list."),
    "extract_series_coefficient": (
        ["jee_advanced"], "verify_series_coefficient",
        "sympy_poly_coeffs and sympy_coeff need a polynomial in standard form; a "
        "coefficient of an unexpanded product with negative powers is only defined "
        "through a truncated Laurent expansion."),
    "compare_series_coefficients": (
        ["jee_advanced"], "verify_series_coefficient",
        "The comparison mode of the same strategy. Kept as its own type because a "
        "congruence step states neither coefficient's value, so it cannot be decomposed "
        "into two extractions and an equality."),
    "evaluate_contour_integral": (
        ["cmi"], "verify_contour_integral",
        "No strategy performed a path integral. This one parametrises and integrates "
        "rather than invoking the residue theorem, so it checks the arithmetic the step "
        "claims instead of re-deriving it — the residue theorem stays in "
        "known_theorems, where its hypotheses can fail."),
}

COVERED: dict[str, tuple[str, str]] = {
    "solve_inequality": (
        "solve_inequality",
        "Already in all five registries with method sympy_solve_inequality and 114 "
        "citing steps; the 2026-09-15 audit created it directly and the staged copy was "
        "never cleared. Nothing to promote."),
    "substitute_contextual_equality": (
        "replace_subexpression_in_equation",
        "TMUA already has replace_subexpression_in_equation (sympy_subs_equation), "
        "which substitutes a compound subexpression into both sides of an equation "
        "given a previously established equality — the same operation under a different "
        "name."),
    "rewrite_equation": (
        "rearrange_equation",
        "Scaling both sides of an equation by a nonzero constant preserves its solution "
        "set, so it is a rearrangement. verify_sympy_equivalence compared lhs-rhs "
        "differences for exact equality only and rejected it; widened to allow a "
        "nonzero constant factor, which closes the gap without a second "
        "equation-rewriting type."),
}

ABSORBED: dict[str, tuple[str, str, str]] = {
    "substitute_into_inequality": (
        "replace_subexpression_in_inequality", "oxford_tmua",
        "Both substitute a subexpression into a relational and leave the relation "
        "symbol alone; this one additionally carries the known solution set through the "
        "same replacement, which the survivor now does via its optional solution_set / "
        "transformed_solution_set inputs."),
    "square_equation": (
        "apply_function_to_both_sides", "brazil_ita_ime",
        "Squaring both sides is apply_function_to_both_sides at f(t) = t**2. What it "
        "added — that the move is an EQUIVALENCE when both sides are provably "
        "nonnegative, not merely a forward implication — survives as the survivor's "
        "`equivalence` input, which FAILS when the certificate does not hold."),
}

# Edits applied to a proposal on its way into the registry.
PATCH: dict[str, dict] = {
    "replace_subexpression_in_inequality": {
        "description": (
            "Replace a subexpression occurring in an inequality with a provably equal "
            "expression, substituting it into whichever side it occurs in, keeping the "
            "relation symbol unchanged. The justifying equality is supplied as an input "
            "and is CHECKED to assert old_expr = new_expr rather than taken on trust. "
            "Absorbs substitute_into_inequality: supply `solution_set` and "
            "`transformed_solution_set` to carry a known solution set through the same "
            "replacement, which is verified link by link. Distinct from the "
            "equation-shaped strategies, which take an Equality as the target and "
            "cannot preserve a relation symbol."),
        "signature": {
            "inputs": {
                "inequality": "Relational",
                "old_expr": "Expression",
                "new_expr": "Expression",
                "equality": "Equality",
                "solution_set": "Relational",
                "transformed_solution_set": "Relational",
            },
            "output": "Relational",
        },
        "absorbed": [{"type_id": "substitute_into_inequality", "why": ABSORBED["substitute_into_inequality"][2]}],
    },
    "apply_function_to_both_sides": {
        "description": (
            "Apply a function or operation to both sides of an equation: a = b becomes "
            "f(a) = f(b). Required for operations that do not preserve additive "
            "equivalence — squaring, exponentiating, taking reciprocals — where "
            "rearrange_equation does not apply. Applying f is always a valid FORWARD "
            "implication; it is an equivalence only when f is injective on the values "
            "involved. Set `equivalence` = true to claim the equivalence, and the "
            "verification demands the certificate: for squaring, both sides provably "
            "nonnegative once the free symbols are real. Claiming it without the "
            "certificate FAILS, because the next step will use it backwards. Absorbs "
            "square_equation, which is this operation at f(t) = t**2; with no "
            "function_expr given, squaring is assumed."),
        "signature": {
            "inputs": {
                "equation": "Equality",
                "function_expr": "Expression",
                "var": "Symbol",
                "equivalence": "Boolean",
            },
            "output": "Equality",
        },
        "preconditions": [
            "equation is a valid Equality",
            "both sides lie in the domain of the function",
            "equivalence is claimed only when the function is injective on those values",
        ],
    },
    "solve_inequality_system": {
        "description": (
            "Solve a system (conjunction) of two or more inequalities in one variable "
            "simultaneously and return the combined solution set — the intersection of "
            "the individual solution sets, i.e. the number-line overlap step. Shares "
            "sympy_solve_inequality with solve_inequality, of which it is the "
            "many-constraint case: verification compares solution SETS, so any correct "
            "description of the overlap passes and a wrong boundary does not."),
    },
}


def _stash_record(staged: dict, action: str, reason: str, replaced_by=None) -> dict:
    return {
        "id": staged["type_proposal"]["id"],
        "namespace": "types",
        "action": action,
        "reason": reason,
        "replaced_by": replaced_by,
        "source_problem": staged.get("source_problem"),
        "approved_by": None,
        "staged_date": staged.get("staged_date"),
        "definition": copy.deepcopy(staged["type_proposal"]),
    }


def build(apply: bool) -> int:
    staging = config.NEEDS_NEW_METHOD_STAGING_DIR
    files = sorted(staging.glob("*.json"))
    if not files:
        print("staging/needs_new_verify_method/ is empty — nothing to drain.")
        return 0

    staged = {}
    for f in files:
        d = config.load_json(f)
        staged[d["type_proposal"]["id"]] = (f, d)

    unknown = set(staged) - set(PROMOTE) - set(COVERED) - set(ABSORBED)
    if unknown:
        print("REFUSING: staging holds proposals this script has no decision for:")
        for u in sorted(unknown):
            print("  -", u)
        return 1

    # every method named here must actually exist before anything moves
    for tid, (_sessions, method, _why) in PROMOTE.items():
        if method not in v1_verifier.STRATEGY_TABLE:
            print(f"REFUSING: '{method}' (for {tid}) is not in verifier.STRATEGY_TABLE")
            return 1
        if method not in validate._KNOWN_VERIFY_METHODS:
            print(f"REFUSING: '{method}' (for {tid}) is not in validate._KNOWN_VERIFY_METHODS")
            return 1

    regs = {k: registry_io.load_registry(p) for k, p in config.SESSION_REGISTRY_PATHS.items()}
    before = {k: len(r["types"]) for k, r in regs.items()}
    records: list[dict] = []

    print(f"{'type':38} {'action':9} {'exam(s)':30} method")
    print("-" * 108)

    for tid, (sessions, method, why) in PROMOTE.items():
        if tid not in staged:
            continue
        _f, d = staged[tid]
        records.append(_stash_record(d, "PROMOTE", why, ", ".join(sessions)))
        proposal = copy.deepcopy(d["type_proposal"])
        proposal.setdefault("verify", {})["method"] = method
        proposal["verify"]["code"] = (
            f"dispatched to verifier.{method}; see its docstring. The staged "
            f"pseudo-code is preserved in registry_stash.json.")
        proposal.update(copy.deepcopy(PATCH.get(tid, {})))
        for key in sessions:
            if tid in regs[key]["types"]:
                print(f"{tid:38} {'skip':9} {key:30} already present")
                continue
            registry_io.merge_types_into_registry(
                regs[key], [proposal], d["source_problem"], approved_by="human")
            entry = regs[key]["types"][tid]
            entry["promoted_from_staging"] = {
                "date": date.today().isoformat(),
                "by": "pipeline/drain_verify_method_staging.py",
                "staged_date": d.get("staged_date"),
                "why": why,
            }
            if "absorbed" in proposal:
                entry["absorbed"] = copy.deepcopy(proposal["absorbed"])
        print(f"{tid:38} {'PROMOTE':9} {', '.join(sessions):30} {method}")

    for tid, (survivor, session, why) in ABSORBED.items():
        if tid not in staged:
            continue
        _f, d = staged[tid]
        records.append(_stash_record(d, "ABSORBED", why, survivor))
        entry = regs[session]["types"].get(survivor)
        if entry is not None:
            lst = entry.setdefault("absorbed", [])
            if not any(a.get("type_id") == tid for a in lst):
                lst.append({"type_id": tid, "why": why})
        print(f"{tid:38} {'ABSORBED':9} {session:30} -> {survivor}")

    for tid, (covering, why) in COVERED.items():
        if tid not in staged:
            continue
        _f, d = staged[tid]
        records.append(_stash_record(d, "ALREADY_COVERED", why, covering))
        print(f"{tid:38} {'COVERED':9} {'(all)':30} -> {covering}")

    print()
    for k in regs:
        after = len(regs[k]["types"])
        if after != before[k]:
            print(f"  {k:16} types {before[k]} -> {after}")
    print(f"  stash: {len(records)} staged proposal(s) kept verbatim")

    if not apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    today = date.today().isoformat()
    # A registry is rewritten when this pass gained it a type OR recorded an
    # absorption on one of its existing types; an exam it did not touch is left
    # alone, generation included.
    touched = {s for _t, (ss, _m, _w) in PROMOTE.items() for s in ss}
    touched |= {sess for _t, (_surv, sess, _w) in ABSORBED.items()}
    for key in sorted(touched):
        reg, path = regs[key], config.SESSION_REGISTRY_PATHS[key]
        shutil.copy2(path, Path(str(path) + f".bak.{int(time.time())}"))
        reg["registry_generation"] = reg.get("registry_generation", 0) + 1
        reg["last_updated"] = today
        registry_io.save_registry(reg, path)
        print(f"wrote {path.name} (generation {reg['registry_generation']}, "
              f"types {before[key]} -> {len(reg['types'])})")

    stash = config.load_json(config.REGISTRY_STASH_PATH)
    stash["stashed"].append({
        "date": today,
        "audit": "pipeline/drain_verify_method_staging.py",
        "registry": "registries/*.json (per-exam)",
        "session": "all",
        "note": ("staging/needs_new_verify_method/ drained: 8 proposals promoted into "
                 "their own exam's registry once the five new strategies existed, 2 "
                 "absorbed into a sibling, 3 found already covered. Definitions here "
                 "are the staged proposals verbatim, including the pseudo-code the "
                 "registry entries replace with a dispatch note."),
        "entries": records,
    })
    config.save_json_atomic(config.REGISTRY_STASH_PATH, stash)
    print(f"stash: {config.REGISTRY_STASH_PATH.name} (+{len(records)} entries)")

    for tid, (f, _d) in staged.items():
        f.unlink()
    print(f"cleared {len(staged)} file(s) from {staging.relative_to(config.BASE_DIR)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write (default: dry run)")
    args = ap.parse_args()
    return build(args.apply)


if __name__ == "__main__":
    raise SystemExit(main())
