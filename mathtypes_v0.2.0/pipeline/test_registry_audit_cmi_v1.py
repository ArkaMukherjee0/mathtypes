"""Regression tests for the 2026-09-17 CMI registry audit.

Hard constraint 3 of prompts/registry_audit.md: "Any verification body you
author is unverified until tested. Write a test that runs it through
`verifier.verify_theorem_lookup` against a true instance (must verify) *and* a
false one (must fail)."

Every body `audit_registry_cmi_v1` authors is exercised here both ways. Three of
the cases are the FALSE claims the pre-audit registry accepted, recorded so they
can never be accepted again:

  * `abs_cos_le_one` at u = I -- Abs(cos(I)) = cosh(1) > 1
  * "f is bounded on R" from "f is bounded on every (-M, M)"
  * D4's class equation (order 8, sizes 1,1,2,2,2) claimed impossible

The tests run against the SIMULATED post-audit registry (apply_plan on a deep
copy), so they are meaningful before the audit is applied and keep passing
after -- and they do not depend on registries/cmi.json having been written.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import registry_io, verifier  # noqa: E402
from pipeline import audit_registry_cmi_v1 as audit  # noqa: E402


@pytest.fixture(scope="module")
def reg() -> dict:
    """The registry as this audit would leave it. Nothing is written."""
    return audit.apply_plan(copy.deepcopy(registry_io.load_registry(audit.REGISTRY_PATH)), [])


def check(reg, theorem, conditions, claim):
    ok, detail = verifier.verify_theorem_lookup(
        {"theorem": theorem, "conditions": conditions, "conclusion_claimed": claim},
        claim, reg)
    return ok, detail


# ── the three false claims the pre-audit registry accepted ────────────────
def test_reality_of_the_argument_is_now_checked(reg):
    """abs_cos_le_one / abs_sin_le_abs_arg named `u` real and never checked it."""
    t = "real_trigonometric_elementary_bounds"
    assert check(reg, t, {"u": "I"}, "Abs(cos(I)) <= 1")[0] is False
    assert check(reg, t, {"u": "I"}, "Abs(sin(I)) <= Abs(I)")[0] is False
    assert check(reg, t, {"u": "x + I"}, "Abs(cos(x + I)) <= 1")[0] is False


def test_locality_is_now_checked(reg):
    """The predecessor verified 'bounded on R' from 'bounded on every (-M, M)'."""
    t = "local_property_extends_over_open_cover"
    cover = {"interval": "(-M, M)", "arbitrary": "M > 0 arbitrary"}
    assert check(reg, t, dict(cover, on_interval="f is bounded on (-M, M)"),
                 "f is bounded everywhere on R")[0] is False
    assert check(reg, t, dict(cover, on_interval="f is uniformly continuous on (-M, M)"),
                 "f is uniformly continuous everywhere on R")[0] is False


def test_d4_class_equation_is_not_impossible(reg):
    """'no such group exists' slipped past the old four-word negation guard."""
    t = "class_equation_necessary_conditions"
    d4 = {"group_order": "8", "class_sizes": "1,1,2,2,2"}
    assert check(reg, t, d4, "no such group exists")[0] is False
    assert check(reg, t, d4, "such a group cannot exist")[0] is False
    assert check(reg, t, d4, "no group has these class sizes")[0] is False
    assert check(reg, t, d4, "the necessary conditions are satisfied")[0] is True


def test_general_annihilator_is_now_accepted(reg):
    """The predecessor hardcoded X**n - 1 and FAILED on an ordinary annihilator."""
    t = "minimal_polynomial_divides_every_annihilator"
    assert check(reg, t, {"p": "X**2 - 5*X + 6"}, "m divides X**2 - 5*X + 6")[0] is True


# ── every authored body, true instance and false instance ────────────────
TRUE_CASES = [
    ("real_trigonometric_elementary_bounds", {"u": "n*x"}, "Abs(sin(n*x)) <= 1"),
    ("real_trigonometric_elementary_bounds", {"u": "n*x"}, "Abs(cos(n*x)) <= 1"),
    ("real_trigonometric_elementary_bounds", {"u": "x"}, "Abs(sin(x)) <= Abs(x)"),
    ("real_trigonometric_elementary_bounds", {"u": "x/n"}, "Abs(sin(x/n)) <= Abs(x/n)"),

    ("local_property_extends_over_open_cover",
     {"interval": "(-M, M)", "arbitrary": "M > 0 arbitrary",
      "on_interval": "f is continuous on (-M, M)"}, "f is continuous everywhere on R"),
    ("local_property_extends_over_open_cover",
     {"interval": "(-M, M)", "arbitrary": "M > 0 arbitrary",
      "on_interval": "f is differentiable on (-M, M)"},
     "f is differentiable everywhere on R"),

    ("zero_product_property_in_integral_domain",
     {"domain": "QQ", "numerator": "x-1", "denominator": "x+2",
      "denominator_nonzero": "x != -2"}, "(x-1)/(x+2) = 0 iff x-1 = 0"),
    ("zero_product_property_in_integral_domain",
     {"domain": "QQ", "factors": "x-1, x-2"},
     "(x-1)*(x-2) = 0 iff x-1 = 0 or x-2 = 0"),

    ("minimal_polynomial_divides_every_annihilator",
     {"p": "X**3 - 1", "order": "3"}, "m divides X**3 - 1"),
    ("minimal_polynomial_divides_every_annihilator",
     {"p": "X**2 - 1", "excluded": "X - 1"}, "X + 1, X**2 - 1"),

    ("simple_extension_by_irreducible_annihilator",
     {"domain": "QQ", "m": "x**2 - 2", "alpha": "sqrt(2)"}, "[Q(alpha):Q] = 2"),
    ("simple_extension_by_irreducible_annihilator",
     {"domain": "QQ", "m": "x**2 - 2", "alpha": "sqrt(2)"}, "basis = 1, sqrt(2)"),
    # the saved-step shape: key `poly`, a '^' power, and two claims in one line
    ("simple_extension_by_irreducible_annihilator",
     {"alpha": "sqrt(2)+sqrt(3)", "poly": "x^4-10*x^2+1", "var": "x"},
     "min_poly(sqrt(2)+sqrt(3)) = x^4-10*x^2+1 and [Q(sqrt(2)+sqrt(3)):Q] = 4"),

    ("field_homomorphism_images_of_adjoined_root",
     {"alpha": "sqrt(2)", "m": "x**2 - 2"}, "2"),
    ("field_homomorphism_images_of_adjoined_root",
     {"f": "x**3 - 2"}, "a subfield of R isomorphic to Q[x]/(f) exists"),

    ("diagonalizable_iff_min_poly_squarefree_split",
     {"domain": "QQ", "min_poly": "X**2 - 1"}, "g is diagonalizable"),
    ("diagonalizable_iff_min_poly_squarefree_split",
     {"domain": "QQ", "min_poly": "(X - 1)**2"}, "g is not diagonalizable"),
    ("diagonalizable_iff_min_poly_squarefree_split",
     {"domain": "CC", "annihilator": "X**2 + 1"}, "A is diagonalizable"),

    ("continuous_image_preserves_compact_connected",
     {"map": "x**2", "set": "[0, 1]", "continuous": "true", "compact": "true"},
     "the image is compact"),
    ("continuous_image_preserves_compact_connected",
     {"map": "g", "set": "K", "continuous": "true", "path_connected": "true"},
     "g(K) is path-connected"),

    ("star_shaped_set_is_path_connected",
     {"constraints": "x*y >= 0"}, "X is path-connected"),
    ("star_shaped_set_is_path_connected",
     {"constraints": ["z >= 0", "z**2 - x**2 - y**2 >= 0"]}, "X is path-connected"),
    ("star_shaped_set_is_path_connected",
     {"constraints": "x**2 + y**2 <= 1", "point": "(0, 0)"},
     "X is convex, hence path-connected"),

    ("class_equation_necessary_conditions",
     {"group_order": "6", "class_sizes": "(1, 5)"},
     "(1, 5) is impossible: 5 does not divide 6"),
    ("class_equation_necessary_conditions",
     {"group_order": "6", "class_sizes": "(3, 3)"},
     "(3, 3) is impossible: there is no class of size 1"),
]

FALSE_CASES = [
    ("real_trigonometric_elementary_bounds", {"u": "x"}, "Abs(cos(x)) <= Abs(x)"),

    ("local_property_extends_over_open_cover",
     {"interval": "(0, M)", "arbitrary": "M > 0 arbitrary",
      "on_interval": "f is continuous on (0, M)"}, "f is continuous everywhere on R"),
    ("local_property_extends_over_open_cover",
     {"interval": "(-5, 5)", "arbitrary": "fixed",
      "on_interval": "f is continuous on (-5, 5)"}, "f is continuous everywhere on R"),

    ("zero_product_property_in_integral_domain",
     {"domain": "QQ", "numerator": "x-1", "denominator": "x+2",
      "denominator_nonzero": "x != -2"}, "(x-1)/(x+2) = 0 iff x+2 = 0"),
    ("zero_product_property_in_integral_domain",
     {"domain": "QQ", "factors": "x-1, x-2"},
     "(x-1)*(x-2) = 0 iff x-1 = 0 or x-3 = 0"),
    # zero divisors: 2*3 = 0 in Z/6, so the equivalence fails there
    ("zero_product_property_in_integral_domain",
     {"domain": "Z/6", "factors": "x-1, x-2"},
     "(x-1)*(x-2) = 0 iff x-1 = 0 or x-2 = 0"),

    ("minimal_polynomial_divides_every_annihilator",
     {"p": "X**2 - 5*X + 6", "order": "3"}, "m divides X**2 - 5*X + 6"),
    ("minimal_polynomial_divides_every_annihilator",
     {"p": "X**2 - 5*X + 6"}, "m divides X**2 - 1"),
    ("minimal_polynomial_divides_every_annihilator",
     {"p": "X**2 - 1", "excluded": "X - 1"}, "X - 1, X + 1"),

    ("simple_extension_by_irreducible_annihilator",
     {"domain": "QQ", "m": "x**2 - 2", "alpha": "sqrt(2)"}, "[Q(alpha):Q] = 3"),
    ("simple_extension_by_irreducible_annihilator",
     {"domain": "QQ", "m": "x**2 - 1", "alpha": "1"}, "[Q(alpha):Q] = 2"),
    ("simple_extension_by_irreducible_annihilator",
     {"domain": "QQ", "m": "2*x**2 - 4", "alpha": "sqrt(2)"}, "[Q(alpha):Q] = 2"),
    ("simple_extension_by_irreducible_annihilator",
     {"domain": "QQ", "m": "x**3 - 2", "alpha": "2**Rational(1,3)"},
     "basis = 1, 2**Rational(1,3)"),

    ("field_homomorphism_images_of_adjoined_root",
     {"alpha": "sqrt(2)", "m": "x**2 - 2"}, "3"),
    ("field_homomorphism_images_of_adjoined_root",
     {"alpha": "1", "m": "x**2 - 1"}, "2"),
    ("field_homomorphism_images_of_adjoined_root",
     {"f": "x**3 - 2"}, "no subfield of R is isomorphic to Q[x]/(f)"),
    ("field_homomorphism_images_of_adjoined_root",
     {"f": "x**2 + 1"}, "a subfield of R isomorphic to Q[x]/(f) exists"),

    ("diagonalizable_iff_min_poly_squarefree_split",
     {"domain": "QQ", "min_poly": "(X - 1)**2"}, "g is diagonalizable"),
    ("diagonalizable_iff_min_poly_squarefree_split",
     {"domain": "RR", "min_poly": "X**2 + 1"}, "g is diagonalizable"),
    ("diagonalizable_iff_min_poly_squarefree_split",
     {"domain": "RR", "annihilator": "X**2 + 1"}, "A is diagonalizable"),
    # an annihilator gives only the sufficient direction
    ("diagonalizable_iff_min_poly_squarefree_split",
     {"domain": "QQ", "annihilator": "(X - 1)**2"}, "A is not diagonalizable"),

    ("continuous_image_preserves_compact_connected",
     {"map": "x**2", "set": "(0, 1)", "continuous": "true", "compact": "true"},
     "the image is compact"),
    ("continuous_image_preserves_compact_connected",
     {"map": "1/x", "set": "[0, 1]", "continuous": "true", "compact": "true"},
     "the image is compact"),
    ("continuous_image_preserves_compact_connected",
     {"map": "x**2", "set": "[0, 1]", "compact": "true"}, "the image is compact"),
    ("continuous_image_preserves_compact_connected",
     {"map": "x**2", "set": "[0, 1]", "continuous": "true", "compact": "true"},
     "the image is not compact"),

    ("star_shaped_set_is_path_connected",
     {"constraints": "x - 1 >= 0"}, "X is path-connected"),
    ("star_shaped_set_is_path_connected",
     {"constraints": "x > 0"}, "X is path-connected"),
    ("star_shaped_set_is_path_connected",
     {"constraints": "1 < x**2 + y**2", "point": "(2, 0)"}, "X is path-connected"),
    ("star_shaped_set_is_path_connected",
     {"constraints": "x**2 + y**2 <= 1", "point": "(5, 5)"}, "X is path-connected"),

    ("class_equation_necessary_conditions",
     {"group_order": "6", "class_sizes": "(1, 5)", "verdict": "possible"},
     "(1, 5) is impossible"),
    ("class_equation_necessary_conditions",
     {"group_order": "8", "class_sizes": "1,1,2,2,2", "verdict": "impossible"},
     "the conditions hold"),
]


@pytest.mark.parametrize("theorem,conditions,claim", TRUE_CASES,
                         ids=[f"{t}-{i}" for i, (t, _c, _q) in enumerate(TRUE_CASES)])
def test_true_instance_verifies(reg, theorem, conditions, claim):
    ok, detail = check(reg, theorem, conditions, claim)
    assert ok is True, f"true instance did not verify: {detail}"


@pytest.mark.parametrize("theorem,conditions,claim", FALSE_CASES,
                         ids=[f"{t}-{i}" for i, (t, _c, _q) in enumerate(FALSE_CASES)])
def test_false_instance_fails(reg, theorem, conditions, claim):
    ok, detail = check(reg, theorem, conditions, claim)
    assert ok is False, (
        f"false instance was not rejected (got {ok!r}): {detail}. A body that cannot "
        f"fail is not a verification.")


# ── the two demoted types' verifier methods ──────────────────────────────
def test_extremum_type_true_and_false(reg):
    f = verifier.verify_extremum_from_bound
    # the shape the demoted theorem's saved step uses
    assert f({"upper_bound": "rank(A) <= 2", "attained": "rank(M) = 2"},
             "maximum possible rank = 2", reg)[0] is True
    assert f({"upper_bound": "rank(A) <= 2", "attained": "rank(M) = 2"},
             "maximum possible rank = 3", reg)[0] is False
    # B is only a supremum unless it is attained
    assert f({"upper_bound": "rank(A) <= 3", "attained": "rank(M) = 2"},
             "maximum possible rank = 3", reg)[0] is False
    # a strict bound is never attained
    assert f({"upper_bound": "f < 5", "attained": "f(w) = 5"}, "5", reg)[0] is False
    # an upper bound establishes no minimum
    assert f({"upper_bound": "f <= 5", "attained": "f(w) = 5", "kind": "minimum"},
             "5", reg)[0] is False
    assert f({"lower_bound": "f >= 1", "attained": "f(w) = 1"}, "min f = 1", reg)[0] is True


def test_counterexample_type_true_and_false(reg):
    f = verifier.verify_counterexample
    saved = {"hypothesis_expr": "a*b", "conclusion_expr": "a**2 - b**2", "witness": "a=1,b=1"}
    assert f(saved, "option A is incorrect: 'ab != 0 implies f onto' is false", reg)[0] is True
    # the witness satisfies the conclusion too, so it refutes nothing
    assert f(dict(saved, witness="a=1,b=2"), "refuted", reg)[0] is False
    # the witness does not satisfy the hypothesis
    assert f(dict(saved, witness="a=0,b=1"), "refuted", reg)[0] is False
    # relational form
    assert f({"hypothesis": "x > 0", "conclusion": "x > 5", "witness": "x=1"},
             "the claim is refuted", reg)[0] is True
    assert f({"hypothesis": "x > 0", "conclusion": "x > 5", "witness": "x=1"},
             "the implication always holds", reg)[0] is False


# ── the aliasing that makes this pass non-destructive ────────────────────
def test_absorbed_theorem_ids_still_resolve(reg):
    """Every id this pass retires must still reach its survivor."""
    retired = [tid for _s, absorbed in audit.MERGE.items() for tid, _w in absorbed]
    retired += list(audit.GENERALISE)
    for tid in retired:
        survivor, note = verifier.resolve_theorem_alias(tid, reg["known_theorems"])
        assert survivor is not None, f"{tid} no longer resolves to anything"
        assert survivor in reg["known_theorems"]
        assert "absorbed into" in note


def test_demoted_theorem_ids_reach_their_type(reg):
    for tid, spec in audit.DEMOTE.items():
        rec = reg["theorem_demotions"][tid]
        assert rec["type_id"] == spec["type_id"]
        assert rec["type_id"] in reg["types"]
        method = reg["types"][rec["type_id"]]["verify"]["method"]
        assert method in verifier.STRATEGY_TABLE, (
            f"{tid} was demoted into a hole: no verifier implements {method!r}")


def test_absorbed_type_ids_still_dispatch(reg):
    """A merged TYPE id must keep verifying; before resolve_type_alias it ERRORed."""
    dispatch = verifier.build_verifier_dispatch(reg)
    for survivor, absorbed in audit.TYPE_MERGE.items():
        for tid, _why in absorbed:
            assert tid not in reg["types"], f"{tid} was supposed to be merged away"
            assert tid in dispatch, f"{tid} no longer dispatches to anything"
            assert dispatch[tid] is dispatch[survivor]
    step = {"type_id": "solve_linear",
            "inputs": {"equation": "2*x - 8 = 0", "solve_for": "x"},
            "claimed_result": "4"}
    status, detail = verifier.verify_step(step, reg, dispatch)
    assert status == "PASS", detail
    assert "absorbed into" in (detail or "")


def test_type_alias_follows_a_chain_and_refuses_the_unknown():
    """A survivor later absorbed into another survivor still resolves, and an id
    nobody absorbed resolves to nothing rather than to an arbitrary entry."""
    # `c` absorbed `b`; `b` (already gone from `types`) had absorbed `a`
    types = {
        "c": {"absorbed": [{"type_id": "b"}]},
        "keeper": {"absorbed": [{"type_id": "a"}]},
    }
    types["c"]["absorbed"].append({"type_id": "a"})
    assert verifier.resolve_type_alias("b", types)[0] == "c"
    assert verifier.resolve_type_alias("never_existed", types)[0] is None


# ── stash and bookkeeping invariants ─────────────────────────────────────
def test_every_touched_entry_is_stashed_verbatim():
    before = registry_io.load_registry(audit.REGISTRY_PATH)
    records: list = []
    audit.apply_plan(copy.deepcopy(before), records)
    assert records, "the audit touched nothing"
    for r in records:
        src = before[r["namespace"]]
        assert r["id"] in src, f"{r['id']} was stashed but was never in the registry"
        assert r["definition"] == src[r["id"]], (
            f"{r['id']} was not stashed VERBATIM -- the stash would not restore it")
        assert r["reason"], f"{r['id']} was stashed with no reason recorded"


def test_nothing_is_removed_without_a_survivor():
    """Every retired id must land somewhere: a survivor theorem, or a type."""
    before = registry_io.load_registry(audit.REGISTRY_PATH)
    after = audit.apply_plan(copy.deepcopy(before), [])
    gone = set(before["known_theorems"]) - set(after["known_theorems"])
    for tid in gone:
        survivor, _ = verifier.resolve_theorem_alias(tid, after["known_theorems"])
        demoted = after.get("theorem_demotions", {}).get(tid)
        assert survivor or demoted, (
            f"{tid} was removed with no survivor and no covering type -- that is a "
            f"STASH, which this pass does not take")


def test_generation_is_bumped_and_registry_stays_loadable():
    before = registry_io.load_registry(audit.REGISTRY_PATH)
    after = audit.apply_plan(copy.deepcopy(before), [])
    assert after["registry_generation"] == before["registry_generation"] + 1
    # the whole thing must still build a dispatch and a prompt block
    verifier.build_verifier_dispatch(after)
    # Not "shrinks": once the audit has been applied, re-running it is a no-op
    # on the merges, so the two blocks are the same size. What must never
    # happen is the audit making the annotator's prompt bigger.
    assert len(registry_io.format_theorems_for_prompt(after, include_verification=False)) \
        <= len(registry_io.format_theorems_for_prompt(before, include_verification=False))


def test_no_body_carries_the_unverified_sentinel():
    after = audit.apply_plan(
        copy.deepcopy(registry_io.load_registry(audit.REGISTRY_PATH)), [])
    for tid, t in after["known_theorems"].items():
        body = str(t.get("verification", "")).strip()
        assert body and body != "NEEDS_NEW_VERIFICATION", (
            f"{tid} has no executable body; every step citing it lands as ERROR")
        assert "conclusion_claimed" in body or "claimed_result" in body, (
            f"{tid} never reads the claim, so a false claim passes as a true one does")
