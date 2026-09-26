"""Tests for the five strategies written to drain
staging/needs_new_verify_method/, and for the drain itself.

Same rule as for authored theorem bodies: a verification is unverified until it
has been run against a TRUE instance (must pass) and a FALSE one (must fail). A
strategy that cannot fail is not a verification, and these five are what stand
behind nine registry entries across all five exams.

Also pins the two behaviours that let three staged proposals be closed without
a new method at all — `sympy_equivalence` accepting a constant rescale, and
`sympy_solve_inequality` accepting a system — and the session routing in
`promote_verify_method`, whose absence would have merged nine non-JEE types
into JEE Advanced.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config, registry_io, validate, verifier  # noqa: E402
from pipeline import drain_verify_method_staging as drain  # noqa: E402
from pipeline import promote_verify_method as promote_mod  # noqa: E402

REG: dict = {}


# ── verify_relational_rewrite ────────────────────────────────────────────
REWRITE_TRUE = [
    ({"inequality": "2*x > 8"}, "x > 4"),
    ({"inequality": "x + 3 <= 7"}, "x <= 4"),
    ({"inequality": "-2*x > 8", "factor": "-1/2", "factor_negative": "true"}, "x < -4"),
    ({"inequality": "2 < 2*x"}, "1 < x"),
    ({"inequality": "1 < x"}, "1 < x"),
]
REWRITE_FALSE = [
    # the direction is the mathematics: a positive factor must not flip it
    ({"inequality": "2*x > 8"}, "x < 4"),
    # ... and a negative one must
    ({"inequality": "-2*x > 8", "factor": "-1/2", "factor_negative": "true"}, "x > -4"),
    ({"inequality": "x + 3 <= 7"}, "x <= 5"),
    ({"inequality": "2*x > 8", "factor": "3", "factor_negative": "false"}, "x > 4"),
    ({"inequality": "0 < x"}, "0 < x**2"),
]


@pytest.mark.parametrize("inp,claim", REWRITE_TRUE)
def test_relational_rewrite_true(inp, claim):
    assert verifier.verify_relational_rewrite(inp, claim, REG)[0] is True


@pytest.mark.parametrize("inp,claim", REWRITE_FALSE)
def test_relational_rewrite_false(inp, claim):
    ok, detail = verifier.verify_relational_rewrite(inp, claim, REG)
    assert ok is False, f"false instance not rejected (got {ok!r}): {detail}"


def test_relational_rewrite_handles_a_chain():
    f = verifier.verify_relational_rewrite
    assert f({"inequality": "2 < 2*x", "factor": "1/2"}, "1 < x", REG)[0] is True
    # dropping a link of a chain is not a rewrite
    assert f({"inequality": "1 < x < 5"}, "1 < x", REG)[0] is False


# ── verify_relational_substitution ───────────────────────────────────────
SUBS_BASE = {"inequality": "y + 1 > 3", "old_expr": "y", "new_expr": "x**2"}


def test_relational_substitution_true():
    f = verifier.verify_relational_substitution
    assert f(dict(SUBS_BASE, equality="y = x**2"), "x**2 + 1 > 3", REG)[0] is True
    # the solution set carried through the same replacement
    assert f({"inequality": "y > 3", "old_expr": "y", "new_expr": "x", "equality": "y = x",
              "solution_set": "y > 3", "transformed_solution_set": "x > 3"},
             "x > 3", REG)[0] is True


@pytest.mark.parametrize("inp,claim,why", [
    (dict(SUBS_BASE, equality="y = x**3"), "x**2 + 1 > 3",
     "the supplied equality does not assert old = new"),
    (dict(SUBS_BASE, equality="y = x**2"), "x**2 + 1 < 3",
     "substituting equals for equals must not change the relation"),
    (dict(SUBS_BASE, equality="y = x**2"), "x**3 + 1 > 3", "wrong substituted result"),
    ({"inequality": "y + 1 > 3", "old_expr": "w", "new_expr": "x"}, "y + 1 > 3",
     "old_expr does not occur"),
    ({"inequality": "y > 3", "old_expr": "y", "new_expr": "x", "equality": "y = x",
      "solution_set": "y > 3", "transformed_solution_set": "x > 5"}, "x > 3",
     "the solution set did not undergo the same replacement"),
])
def test_relational_substitution_false(inp, claim, why):
    ok, detail = verifier.verify_relational_substitution(inp, claim, REG)
    assert ok is False, f"{why}: not rejected (got {ok!r}): {detail}"


# ── verify_apply_to_both_sides ───────────────────────────────────────────
def test_apply_to_both_sides_true():
    f = verifier.verify_apply_to_both_sides
    assert f({"equation": "x = 3", "function_expr": "t**2", "var": "t"}, "x**2 = 9", REG)[0] is True
    assert f({"equation": "x = 3", "function_expr": "exp(t)", "var": "t"},
             "exp(x) = exp(3)", REG)[0] is True
    # square_equation's shape: no function given means squaring
    assert f({"equation": "sqrt(x) = 2"}, "x = 4", REG)[0] is True


def test_apply_to_both_sides_false():
    f = verifier.verify_apply_to_both_sides
    assert f({"equation": "x = 3", "function_expr": "t**2", "var": "t"}, "x**2 = 6", REG)[0] is False
    assert f({"equation": "x = 3", "function_expr": "exp(t)", "var": "t"},
             "exp(x) = 3", REG)[0] is False


def test_equivalence_needs_its_certificate():
    """The one thing square_equation contributed: squaring is an equivalence
    only when both sides are nonnegative. Claiming it otherwise must FAIL —
    a later step will use it backwards."""
    f = verifier.verify_apply_to_both_sides
    assert f({"equation": "sqrt(x) = 2", "equivalence": "true"}, "x = 4", REG)[0] is True
    assert f({"equation": "Abs(x) = 3", "equivalence": "true"}, "x**2 = 9", REG)[0] is True
    # x - 5 can be negative, so squaring is only a forward implication here
    assert f({"equation": "x - 5 = -2", "equivalence": "true"},
             "(x-5)**2 = 4", REG)[0] is False
    # ... and the same step without the equivalence claim is fine
    assert f({"equation": "x - 5 = -2"}, "(x-5)**2 = 4", REG)[0] is True


# ── verify_series_coefficient ────────────────────────────────────────────
@pytest.mark.parametrize("inp,claim", [
    ({"expr": "1/(1-x)", "var": "x", "degree": "3"}, "1"),
    ({"expr": "(1+x)**5", "var": "x", "degree": "2"}, "10"),
    ({"expr": "exp(x)", "var": "x", "degree": "3"}, "1/6"),
    # the case sympy_poly_coeffs cannot do: a negative power in an unexpanded product
    ({"expr": "(1+x)**2/x", "var": "x", "degree": "0"}, "2"),
])
def test_series_coefficient_true(inp, claim):
    ok, detail = verifier.verify_series_coefficient(inp, claim, REG)
    assert ok is True, detail


@pytest.mark.parametrize("inp,claim", [
    ({"expr": "1/(1-x)", "var": "x", "degree": "3"}, "2"),
    ({"expr": "(1+x)**5", "var": "x", "degree": "2"}, "5"),
    ({"expr": "exp(x)", "var": "x", "degree": "3"}, "1/2"),
])
def test_series_coefficient_false(inp, claim):
    ok, detail = verifier.verify_series_coefficient(inp, claim, REG)
    assert ok is False, f"false instance not rejected (got {ok!r}): {detail}"


def test_series_coefficient_comparison_mode():
    f = verifier.verify_series_coefficient
    same = {"expr1": "(1+x)**4", "var1": "x", "degree1": "2",
            "expr2": "(1+t)**4", "var2": "t", "degree2": "2"}
    assert f(same, "the coefficients agree", REG)[0] is True
    # a true comparison claimed as a difference is still wrong
    assert f(same, "the coefficients differ", REG)[0] is False
    assert f(dict(same, degree2="3"), "the coefficients agree", REG)[0] is False


# ── verify_contour_integral ──────────────────────────────────────────────
@pytest.mark.parametrize("inp,claim", [
    ({"expr": "1/z", "contour": "|z| = 1"}, "2*pi*I"),
    ({"expr": "1/z", "contour": "|z| = 5"}, "2*pi*I"),
    ({"expr": "z", "contour": "|z| = 2"}, "0"),
    ({"expr": "1/z**2", "contour": "|z| = 1"}, "0"),
    ({"expr": "1/z", "contour": "z = exp(I*t)"}, "contour_integral = 2*pi*I"),
])
def test_contour_integral_true(inp, claim):
    ok, detail = verifier.verify_contour_integral(inp, claim, REG)
    assert ok is True, detail


@pytest.mark.parametrize("inp,claim", [
    ({"expr": "1/z", "contour": "|z| = 1"}, "0"),
    ({"expr": "z", "contour": "|z| = 2"}, "2*pi*I"),
    ({"expr": "1/z**2", "contour": "|z| = 1"}, "2*pi*I"),
])
def test_contour_integral_false(inp, claim):
    ok, detail = verifier.verify_contour_integral(inp, claim, REG)
    assert ok is False, f"false instance not rejected (got {ok!r}): {detail}"


# ── the two widenings that closed three staged proposals ─────────────────
def test_rearrange_equation_accepts_a_constant_rescale():
    """Why `rewrite_equation` needed no type: scaling both sides by a nonzero
    constant preserves the solution set, so it IS a rearrangement."""
    f = verifier.verify_sympy_equivalence
    assert f({"equation": "12*((x-8)**2/3 + (y-6)**2/4) = 12"},
             "(x-8)**2/3 + (y-6)**2/4 = 1", REG)[0] is True
    assert f({"equation": "2*x + 4 = 10"}, "x + 2 = 5", REG)[0] is True
    # still rejects what is not a rearrangement
    assert f({"equation": "2*x + 4 = 10"}, "x + 2 = 6", REG)[0] is False
    assert f({"equation": "x = 3"}, "x**2 = 9", REG)[0] is False


def test_solve_inequality_accepts_a_system():
    """Why `solve_inequality_system` needed no new method: a system is the
    conjunction of its constraints, which this already intersected for the
    links of a chain."""
    f = verifier.verify_solve_inequality
    assert f({"inequalities": ["x > 1", "x < 5"], "solve_for": "x"}, "1 < x < 5", REG)[0] is True
    assert f({"inequalities": "['x > 1', 'x < 5']", "solve_for": "x"}, "1 < x < 5", REG)[0] is True
    assert f({"inequalities": ["x > 1", "x < 5"], "solve_for": "x"}, "1 < x < 4", REG)[0] is False
    # the single-inequality contract is unchanged
    assert f({"inequality": "2*x > 8", "solve_for": "x"}, "x > 4", REG)[0] is True


# ── routing, registration, and the drain's own invariants ────────────────
@pytest.mark.parametrize("problem_id,expected", [
    ("train_tmua_2017_p1_0019", "oxford_tmua"),
    ("train_csir_net_26nov2020_0098", "csir_net"),
    ("train_cmi_2019_0010", "cmi"),
    ("train_jee_adv_2014_p2_0008", "jee_advanced"),
    ("train_ita_2019_2f_0005", "brazil_ita_ime"),
])
def test_promote_routes_to_the_right_exam(problem_id, expected):
    """Before this existed, promote_verify_method wrote registry.json for
    everything, so nine of thirteen staged types would have landed in JEE."""
    assert promote_mod.session_for(problem_id) == expected


def test_every_method_the_drain_names_exists():
    for tid, (_sessions, method, _why) in drain.PROMOTE.items():
        assert method in verifier.STRATEGY_TABLE, f"{tid} names a missing strategy {method}"
        assert method in validate._KNOWN_VERIFY_METHODS, (
            f"{method} is dispatchable but structural validation would reject a future "
            f"proposal naming it")


def test_strategy_table_and_validate_agree():
    """These drifted once already, which is what VERIFY_METHOD_DESCRIPTIONS was
    added to stop. Keep them in lockstep."""
    missing = set(verifier.STRATEGY_TABLE) - validate._KNOWN_VERIFY_METHODS
    assert not missing, f"implemented but not accepted by validate: {sorted(missing)}"


def test_no_registry_type_has_a_dead_dispatch():
    """The whole reason staging exists: a type whose method is not implemented
    fails on every use. After the drain, none should remain anywhere."""
    for key, path in config.SESSION_REGISTRY_PATHS.items():
        reg = registry_io.load_registry(path)
        for tid, t in reg.get("types", {}).items():
            method = (t.get("verify") or {}).get("method", "none")
            assert method in verifier.STRATEGY_TABLE, (
                f"{key}: type '{tid}' dispatches to '{method}', which is not implemented")


def test_drain_decisions_cover_whatever_is_still_staged():
    staged = {p.stem for p in config.NEEDS_NEW_METHOD_STAGING_DIR.glob("*.json")} \
        if config.NEEDS_NEW_METHOD_STAGING_DIR.exists() else set()
    undecided = staged - set(drain.PROMOTE) - set(drain.COVERED) - set(drain.ABSORBED)
    assert not undecided, (
        f"staged proposals with no decision recorded: {sorted(undecided)}. Add them to "
        f"PROMOTE, COVERED or ABSORBED rather than leaving them to rot.")
