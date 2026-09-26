"""Tests for the third registry audit (pipeline/audit_registry_v3.py).

Every verification body this audit authors is driven through the REAL
`verifier.verify_theorem_lookup`, against three kinds of instance:

    a true one      -- must verify
    a false one     -- must fail (not error)
    the negation    -- must fail, where the claim is a verdict rather than an
                       equation

That is not ceremony. `registry_audit.md` puts it plainly: the model in this
seat is the worst in the fleet at writing falsifiable verification, so an
authored body is unverified until something has watched it reject a lie. Two of
the entries here (`disjoint_ranges_imply_no_solution`,
`squarefree_has_no_nontrivial_square_divisor`) shipped for a day carrying the
literal string NEEDS_NEW_VERIFICATION, which execs to a NameError and lands
every citing step as ERROR -- they had never rejected anything at all.

The LEGACY cases are the regression that matters most for the merges: they are
the condition dicts and claims copied VERBATIM out of the saved annotations
that cite the absorbed entries. A merge that cannot verify the work it
inherited is not a merge, it is a deletion.

    python -m pytest pipeline/test_registry_audit_v3.py -q
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import audit_registry_v3 as audit  # noqa: E402
from pipeline import registry_io, verifier  # noqa: E402


@pytest.fixture(scope="module")
def reg():
    """The registry as this audit leaves it, whether or not --apply has run."""
    r = registry_io.load_registry()
    if "symmetric_interval_integral_by_parity" not in r.get("known_theorems", {}):
        r = audit.apply_plan(copy.deepcopy(r), [])
    return r


def check(reg, theorem, conditions, claim):
    return verifier.verify_theorem_lookup(
        {"theorem": theorem, "conditions": conditions, "conclusion_claimed": claim},
        claim, reg)


def assert_verifies(reg, theorem, conditions, claim):
    ok, detail = check(reg, theorem, conditions, claim)
    assert ok is True, f"{theorem} should verify {claim!r}: {detail}"


def assert_fails(reg, theorem, conditions, claim):
    ok, detail = check(reg, theorem, conditions, claim)
    assert ok is False, (
        f"{theorem} should FAIL {claim!r} (got {ok!r}); a body that errors instead of "
        f"failing has not rejected the claim, it has crashed: {detail}")


# ══════════════════════════════════════════════════════════════════════════
# Step 0 -- alias resolution. Without this every merge below is a deletion.
# ══════════════════════════════════════════════════════════════════════════
def test_absorbed_id_resolves_to_survivor(reg):
    survivor, note = verifier.resolve_theorem_alias("odd_function_symmetric_integral_zero",
                                                    reg["known_theorems"])
    assert survivor == "symmetric_interval_integral_by_parity"
    assert "absorbed into" in note


def test_unknown_id_still_errors(reg):
    ok, detail = check(reg, "no_such_theorem_at_all", {}, "x = 1")
    assert ok is None and "not in known_theorems" in detail


def test_alias_redirect_is_reported_not_silent(reg):
    ok, detail = check(reg, "even_function_symmetric_integral_double",
                       {"function_expr": "x**2", "half_interval": "1"},
                       "Integral(x**2, (x, -1, 1)) = 2*Integral(x**2, (x, 0, 1))")
    assert ok is True
    assert detail and "absorbed into" in detail, \
        "a step that verified against a DIFFERENT entry than it names must say so"


def test_every_absorbed_id_resolves(reg):
    """No `absorbed` entry may point at an id that is not itself present."""
    kt = reg["known_theorems"]
    for tid, entry in kt.items():
        for rec in entry.get("absorbed", []) or []:
            old = rec.get("theorem_id")
            if not old:
                continue
            survivor, _ = verifier.resolve_theorem_alias(old, kt)
            assert survivor in kt, f"{old} -> {survivor!r} does not resolve"


def test_alias_chain_terminates_on_a_cycle():
    """Hand-edited metadata must not hang the verifier."""
    kt = {"a": {"absorbed": [{"theorem_id": "b"}]},
          "b": {"absorbed": [{"theorem_id": "a"}]}}
    survivor, note = verifier.resolve_theorem_alias("a", kt)
    # 'a' resolves to 'b', which exists, so it stops there rather than looping.
    assert survivor == "b" and "absorbed into" in note


# ══════════════════════════════════════════════════════════════════════════
# M1  symmetric_interval_integral_by_parity
# ══════════════════════════════════════════════════════════════════════════
PARITY = "symmetric_interval_integral_by_parity"


def test_parity_even_true(reg):
    assert_verifies(reg, PARITY, {"function_expr": "x**2", "half_interval": "1"},
                    "Integral(x**2, (x, -1, 1)) = 2*Integral(x**2, (x, 0, 1))")


def test_parity_odd_true(reg):
    assert_verifies(reg, PARITY, {"function_expr": "x**3", "half_interval": "1"},
                    "Integral(x**3, (x, -1, 1)) = 0")


def test_parity_general_fold_is_the_new_mathematics(reg):
    """Neither absorbed entry could state this; it is why the survivor is the
    general fold rather than one of the two special cases."""
    assert_verifies(reg, PARITY, {"function_expr": "x**2/(1 + exp(x))", "half_interval": "1"},
                    "Integral(x**2/(1 + exp(x)), (x, -1, 1)) = "
                    "Integral(x**2/(1 + exp(x)) + x**2/(1 + exp(-x)), (x, 0, 1))")


def test_parity_even_claimed_zero_fails(reg):
    assert_fails(reg, PARITY, {"function_expr": "x**2", "half_interval": "1"},
                 "Integral(x**2, (x, -1, 1)) = 0")


def test_parity_odd_claimed_doubled_fails(reg):
    assert_fails(reg, PARITY, {"function_expr": "x", "half_interval": "1"},
                 "Integral(x, (x, -1, 1)) = 2*Integral(x, (x, 0, 1))")


def test_parity_nonintegrable_odd_rejected(reg):
    """1/x is odd and its integral over [-1, 1] diverges; only the principal
    value is 0. Integrability is a hypothesis, not a formality."""
    assert_fails(reg, PARITY, {"function_expr": "1/x", "half_interval": "1"},
                 "Integral(1/x, (x, -1, 1)) = 0")


def test_parity_neither_parity_claimed_zero_fails(reg):
    assert_fails(reg, PARITY, {"function_expr": "x**2 + x", "half_interval": "1"},
                 "Integral(x**2 + x, (x, -1, 1)) = 0")


@pytest.mark.parametrize("old_id,conds,claim", [
    ("odd_function_symmetric_integral_zero",
     {"function_expr": "log((pi + x)/(pi - x))*cos(x)", "variable": "x", "half_interval": "pi/2"},
     "Integral(log((pi + x)/(pi - x))*cos(x), (x, -pi/2, pi/2)) = 0"),
    ("even_function_symmetric_integral_double",
     {"function_expr": "x**2*cos(x)", "variable": "x", "half_interval": "pi/2"},
     "Integral(x**2*cos(x), (x, -pi/2, pi/2)) = 2*Integral(x**2*cos(x), (x, 0, pi/2))"),
])
def test_parity_LEGACY_saved_steps_still_verify(reg, old_id, conds, claim):
    assert_verifies(reg, old_id, conds, claim)


# ══════════════════════════════════════════════════════════════════════════
# M2  algebra_of_limits
# ══════════════════════════════════════════════════════════════════════════
LIM = "algebra_of_limits"


def test_limits_LEGACY_quotient(reg):
    assert_verifies(reg, "limit_quotient_rule",
                    {"numerator_expr": "-a + sin(h)/h", "numerator_limit": "1-a",
                     "denominator_expr": "1 + sin(h)/h", "denominator_limit": "2",
                     "point": "0", "variable": "h"},
                    "Limit((-a + sin(h)/h)/(1 + sin(h)/h), h, 0) = (1-a)/2")


def test_limits_LEGACY_power(reg):
    """Verbatim from the saved step, power_limit = 1/4 included.

    ((1-a)/2)**2 = 1/4 is NOT an identity -- it is the derived constraint that
    pins down a, and the problem exists to solve it. An earlier draft of this
    body asserted that the supplied power_limit equalled the computed one,
    which turned this legitimate step into a failure. Keep the real value here
    so that trap stays caught.
    """
    assert_verifies(reg, "limit_power_rule",
                    {"function_expr": "(-a*h + sin(h))/(h + sin(h))",
                     "exponent_expr": "1 + sqrt(1+h)", "variable": "h", "point": "0",
                     "limit_f": "(1-a)/2", "limit_g": "2", "power_limit": "1/4",
                     "real_valued_power": "True"},
                    "((1-a)/2)**2 = 1/4")


def test_limits_supplied_value_must_relate_to_the_real_limit(reg):
    """The supplied combined limit is not asserted equal to the computed one,
    but the claim must still relate exactly those two quantities."""
    assert_fails(reg, LIM,
                 {"function_expr": "(-a*h + sin(h))/(h + sin(h))",
                  "exponent_expr": "1 + sqrt(1+h)", "variable": "h", "point": "0",
                  "limit_f": "(1-a)/2", "limit_g": "2", "power_limit": "1/4"},
                 "((1-a)/2)**2 = 1/9")


@pytest.mark.parametrize("op,claim", [
    ("sum", "Limit((x + 1) + (x + 2), x, 0) = 3"),
    ("product", "Limit((x + 1)*(x + 2), x, 0) = 2"),
    ("difference", "Limit((x + 1) - (x + 2), x, 0) = -1"),
])
def test_limits_newly_covered_operations(reg, op, claim):
    """Sum, difference and product were unregistered before the merge, which is
    what would have invited a limit_sum_rule to be proposed later."""
    assert_verifies(reg, LIM, {"operation": op, "expr1": "x + 1", "expr2": "x + 2",
                               "limit1": "1", "limit2": "2", "point": "0", "variable": "x"}, claim)


def test_limits_zero_denominator_rejected(reg):
    assert_fails(reg, LIM, {"numerator_expr": "x", "numerator_limit": "0",
                            "denominator_expr": "x", "denominator_limit": "0",
                            "point": "0", "variable": "x"}, "Limit(x/x, x, 0) = 0")


def test_limits_stated_operand_limit_is_checked_not_trusted(reg):
    assert_fails(reg, LIM, {"numerator_expr": "x + 1", "numerator_limit": "5",
                            "denominator_expr": "2", "denominator_limit": "2",
                            "point": "0", "variable": "x"}, "Limit((x+1)/2, x, 0) = 5/2")


def test_limits_wrong_value_fails(reg):
    assert_fails(reg, LIM, {"operation": "sum", "expr1": "x + 1", "expr2": "x + 2",
                            "limit1": "1", "limit2": "2", "point": "0", "variable": "x"},
                 "Limit((x + 1) + (x + 2), x, 0) = 4")


def test_limits_negative_base_non_integer_exponent_rejected(reg):
    assert_fails(reg, LIM,
                 {"operation": "power", "base_expr": "-1 + x", "exponent_expr": "Rational(1,2)",
                  "base_limit": "-1", "exponent_limit": "Rational(1,2)",
                  "point": "0", "variable": "x"},
                 "Limit((-1 + x)**Rational(1,2), x, 0) = (-1)**Rational(1,2)")


# ══════════════════════════════════════════════════════════════════════════
# M3  separable_ode_solution
# ══════════════════════════════════════════════════════════════════════════
ODE = "separable_ode_solution"
SEP = {"equation": "Eq(cos(t)*Derivative(t(x), x), 1/x)"}
INT = {"equation": "Eq(Integral(cos(t), t), Integral(1/x, x))"}


def test_ode_LEGACY_separated_to_integral(reg):
    assert_verifies(reg, "separated_equation_to_integral_form", SEP,
                    "Eq(Integral(cos(t), t), Integral(1/x, x))")


def test_ode_LEGACY_integral_to_antiderivative(reg):
    assert_verifies(reg, "antiderivative_evaluation_with_constant", INT,
                    "Eq(sin(t), log(x) + c)")


def test_ode_both_steps_in_one(reg):
    """The point of the merge: the two steps of the one problem that spawned
    both entries are now one theorem."""
    assert_verifies(reg, ODE, SEP, "Eq(sin(t), log(x) + c)")


def test_ode_wrong_antiderivative_fails(reg):
    assert_fails(reg, ODE, INT, "Eq(cos(t), log(x) + c)")


def test_ode_missing_constant_of_integration_fails(reg):
    """The classic error this entry exists to catch."""
    assert_fails(reg, ODE, INT, "Eq(sin(t), log(x))")


def test_ode_wrong_side_antiderivative_fails(reg):
    assert_fails(reg, ODE, INT, "Eq(sin(t), x + c)")


# ══════════════════════════════════════════════════════════════════════════
# M4  two_line_system_solution_count
# ══════════════════════════════════════════════════════════════════════════
LINES = "two_line_system_solution_count"


@pytest.mark.parametrize("conds,claim", [
    ({"line1_coeffs": "[h, k, -(h**2 + k**2)]", "line2_coeffs": "[t, (4*t - 20)/5, -9]",
      "identical": "True"}, "h/t = 5*k/(4*t - 20) = (h**2 + k**2)/9"),
    ({"line1_coeffs": "(x1/9, -y1/4, -1)", "line2_coeffs": "(2, -1, 4*sqrt(2))",
      "identical": "True"}, "(x1/9)/2 = (y1/4)/1 = -1/(4*sqrt(2))"),
    ({"line1_coeffs": "(x1/9, -y1/4, -1)", "line2_coeffs": "(2, -1, -4*sqrt(2))",
      "identical": "True"}, "(x1/9)/2 = (y1/4)/1 = -1/(-4*sqrt(2))"),
])
def test_lines_LEGACY_proportion_chains(reg, conds, claim):
    assert_verifies(reg, "identical_lines_proportional_coefficients", conds, claim)


def test_lines_LEGACY_parallel_slope_equation(reg):
    """The two slope EXPRESSIONS differ; equating them is the derived
    constraint the step exists to produce, so the body must not demand that
    they already simplify to each other."""
    assert_verifies(reg, "parallel_lines_equal_slopes",
                    {"parallel": "True", "non_vertical1": "True", "non_vertical2": "True",
                     "slope1": "(2*a*t)/(a*t**2 - 2*a)",
                     "slope2": "(2*a*tp - 2*a*r)/(a*tp**2 - a*r**2)"},
                    "Eq((2*a*t)/(a*t**2 - 2*a), (2*a*tp - 2*a*r)/(a*tp**2 - a*r**2))")


@pytest.mark.parametrize("conds,claim", [
    ({"slope1": "2", "slope2": "3"}, "the system has exactly one solution"),
    ({"slope1": "2", "slope2": "2", "y_int1": "1", "y_int2": "5"},
     "no solution; the lines are parallel"),
    ({"slope1": "2", "slope2": "2", "y_int1": "1", "y_int2": "1"}, "infinitely many solutions"),
])
def test_lines_all_three_branches(reg, conds, claim):
    assert_verifies(reg, LINES, conds, claim)


def test_lines_distinct_slopes_claimed_parallel_fails(reg):
    assert_fails(reg, LINES, {"slope1": "2", "slope2": "3", "y_int1": "1", "y_int2": "5"},
                 "no solution; the lines are parallel")


def test_lines_coincident_claimed_unique_fails(reg):
    assert_fails(reg, LINES, {"slope1": "2", "slope2": "2", "y_int1": "1", "y_int2": "1"},
                 "exactly one solution")


def test_lines_wrong_proportion_chain_fails(reg):
    assert_fails(reg, LINES, {"line1_coeffs": "[1, 2, 3]", "line2_coeffs": "[2, 4, 6]",
                              "identical": "True"}, "1/2 = 2/4 = 3/7")


def test_lines_slope_equation_without_parallelism_fails(reg):
    assert_fails(reg, LINES, {"slope1": "m", "slope2": "n"}, "Eq(m, n)")


def test_lines_slope_equation_between_wrong_expressions_fails(reg):
    assert_fails(reg, LINES, {"parallel": "True", "slope1": "m", "slope2": "n"}, "Eq(m, p)")


# ══════════════════════════════════════════════════════════════════════════
# M5  probability_additivity
# ══════════════════════════════════════════════════════════════════════════
PROB = "probability_additivity"


def test_prob_LEGACY_disjoint_symbolic(reg):
    assert_verifies(reg, "finite_additivity_disjoint_events",
                    {"mutually_exclusive": "True", "event1_prob": "PXY", "event2_prob": "PXcY"},
                    "PY = PXY + PXcY")


def test_prob_LEGACY_disjoint_four_events(reg):
    assert_verifies(reg, "finite_additivity_disjoint_events",
                    {"mutually_exclusive": "True", "event1_prob": "2/3*3/5*4/7",
                     "event2_prob": "2/3*2/5*3/7", "event3_prob": "1/3*3/5*3/7",
                     "event4_prob": "1/3*2/5*4/7"},
                    "P_odd = 2/3*3/5*4/7 + 2/3*2/5*3/7 + 1/3*3/5*3/7 + 1/3*2/5*4/7")


def test_prob_LEGACY_inclusion_exclusion(reg):
    assert_verifies(reg, "inclusion_exclusion_two_events",
                    {"prob_x": "1/2", "prob_y": "1/3", "prob_xy": "1/6"}, "PXUY = 2/3")


def test_prob_complement_case(reg):
    assert_verifies(reg, PROB, {"event_prob": "p", "complement_prob": "q"}, "p = 1 - q")


def test_prob_inclusion_exclusion_wrong_value_fails(reg):
    assert_fails(reg, PROB, {"prob_x": "1/2", "prob_y": "1/3", "prob_xy": "1/6"}, "PXUY = 5/6")


def test_prob_overlapping_events_summed_fails(reg):
    """Additivity is false for overlapping events; that is what the correction
    term measures."""
    assert_fails(reg, PROB, {"prob_x": "1/2", "prob_y": "1/3", "prob_xy": "1/6"},
                 "PXUY = 1/2 + 1/3")


def test_prob_disjointness_must_be_asserted(reg):
    assert_fails(reg, PROB, {"event1_prob": "1/2", "event2_prob": "1/3"}, "PU = 1/2 + 1/3")


def test_prob_complement_negation_fails(reg):
    assert_fails(reg, PROB, {"event_prob": "p", "complement_prob": "q"}, "p = 1 + q")


# ══════════════════════════════════════════════════════════════════════════
# M6  inequality_combination
# ══════════════════════════════════════════════════════════════════════════
INEQ = "inequality_combination"


@pytest.mark.parametrize("conds,claim", [
    ({"ineq1": "u > v", "ineq2": "w > z"}, "u + w > v + z"),
    ({"ineq1": "u > v", "ineq2": "w >= z"}, "u + w > v + z"),
    ({"ineq1": "x > y", "ineq2": "y > z"}, "x > z"),
    ({"ineq1": "x >= y", "ineq2": "y >= z"}, "x >= z"),
    ({"ineq1": "v < u", "ineq2": "z < w"}, "u + w > v + z"),
])
def test_inequality_true_cases(reg, conds, claim):
    assert_verifies(reg, INEQ, conds, claim)


def test_inequality_strictness_is_not_a_wording_preference(reg):
    """Two non-strict premises cannot give a strict conclusion."""
    assert_fails(reg, INEQ, {"ineq1": "x >= y", "ineq2": "y >= z"}, "x > z")


def test_inequality_chaining_without_a_shared_middle_term_fails(reg):
    assert_fails(reg, INEQ, {"ineq1": "x > y", "ineq2": "p > z"}, "x > z")


def test_inequality_wrong_sum_fails(reg):
    assert_fails(reg, INEQ, {"ineq1": "u > v", "ineq2": "w > z"}, "u + w > v - z")


def test_inequality_reversed_conclusion_fails(reg):
    assert_fails(reg, INEQ, {"ineq1": "x > y", "ineq2": "y > z"}, "z > x")


# ══════════════════════════════════════════════════════════════════════════
# M7  conic_tangents_intersection_parametric
# ══════════════════════════════════════════════════════════════════════════
TAN = "conic_tangents_intersection_parametric"


def test_tangents_LEGACY_parabola(reg):
    assert_verifies(reg, "parabola_tangents_intersection_parametric",
                    {"parabola": "y**2 - 4*a*x", "t1": "t", "t2": "-1/t"},
                    "(-a, a*(t - 1/t))")


def test_tangents_LEGACY_ellipse(reg):
    assert_verifies(reg, "ellipse_tangents_intersection_parametric",
                    {"a": "2", "b": "sqrt(3)", "t1": "theta", "t2": "-theta"},
                    "(2/cos(theta), 0)")


def test_tangents_parabola_general_formula(reg):
    assert_verifies(reg, TAN, {"parabola": "y**2 - 4*a*x", "t1": "p", "t2": "q"},
                    "(a*p*q, a*(p + q))")


def test_tangents_wrong_point_fails(reg):
    assert_fails(reg, TAN, {"parabola": "y**2 - 4*a*x", "t1": "p", "t2": "q"},
                 "(a*p*q, a*(p - q))")


def test_tangents_equal_parameters_rejected(reg):
    """Equal parameters give the same tangent, so there is no intersection."""
    assert_fails(reg, TAN, {"parabola": "y**2 - 4*a*x", "t1": "p", "t2": "p"},
                 "(a*p**2, 2*a*p)")


def test_tangents_ellipse_swapped_coordinates_fails(reg):
    assert_fails(reg, TAN, {"a": "2", "b": "sqrt(3)", "t1": "theta", "t2": "-theta"},
                 "(0, 2/cos(theta))")


# ══════════════════════════════════════════════════════════════════════════
# M8  strictly_convex_function_below_chord
# ══════════════════════════════════════════════════════════════════════════
CONVEX = "strictly_convex_function_below_chord"
D2 = {"function_expr": "x**2", "second_derivative": "2", "interval_lower": "0",
      "interval_upper": "1", "value_at_lower": "0", "value_at_upper": "1"}


def test_convex_LEGACY_bound_certifies_convexity(reg):
    assert_verifies(reg, "second_derivative_positive_implies_strictly_convex",
                    {"function_expr": "exp(-x)*f(x)",
                     "second_derivative_bound": "Derivative(exp(-x)*f(x), x, 2) >= 1",
                     "interval_lower": "0", "interval_upper": "1"},
                    "exp(-x)*f(x) is concave up (strictly convex) on (0, 1)")


def test_convex_below_chord_still_works(reg):
    assert_verifies(reg, CONVEX, D2, "the curve lies strictly below the chord on (0, 1)")


def test_convex_trapezium_corollary_still_works(reg):
    assert_verifies(reg, CONVEX, D2, "the trapezium rule gives an overestimate")


def test_convex_nonstrict_bound_rejected(reg):
    """f'' >= 0 does NOT give strict convexity, and conflating that with
    f'' > 0 is a defect, not a wording preference."""
    assert_fails(reg, CONVEX,
                 {"function_expr": "g(x)", "second_derivative_bound": "Derivative(g(x), x, 2) >= 0",
                  "interval_lower": "0", "interval_upper": "1"},
                 "g(x) is strictly convex on (0, 1)")


def test_convex_claimed_concave_fails(reg):
    assert_fails(reg, CONVEX,
                 {"function_expr": "x**2", "second_derivative": "2",
                  "interval_lower": "0", "interval_upper": "1"},
                 "the function is concave down on the interval")


def test_concave_claimed_convex_fails(reg):
    assert_fails(reg, CONVEX,
                 {"function_expr": "-x**2", "second_derivative": "-2",
                  "interval_lower": "0", "interval_upper": "1"},
                 "the function is strictly convex on the interval")


def test_convex_below_chord_reversed_fails(reg):
    assert_fails(reg, CONVEX, D2, "the curve lies above the chord")


# ══════════════════════════════════════════════════════════════════════════
# G1  definite_integral_linearity
# ══════════════════════════════════════════════════════════════════════════
LIN = "definite_integral_linearity"
LIMS = {"variable": "x", "lower": "0", "upper": "1"}


def test_linearity_additivity_unchanged(reg):
    assert_verifies(reg, LIN, LIMS,
                    "Integral(f(x) + g(x), (x, 0, 1)) = "
                    "Integral(f(x), (x, 0, 1)) + Integral(g(x), (x, 0, 1))")


def test_linearity_homogeneity_REGRESSION(reg):
    """The defect this generalisation fixes. The entry recorded absorbing
    integral_constant_multiple -- 'additivity and homogeneity are the two
    halves of linearity' -- while its body rejected exactly this claim."""
    assert_verifies(reg, LIN, LIMS,
                    "Integral(3*f(x), (x, 0, 1)) = 3*Integral(f(x), (x, 0, 1))")


def test_linearity_full_linear_combination(reg):
    assert_verifies(reg, LIN, LIMS,
                    "Integral(2*f(x) - 5*g(x), (x, 0, 1)) = "
                    "2*Integral(f(x), (x, 0, 1)) - 5*Integral(g(x), (x, 0, 1))")


def test_linearity_bound_variable_may_not_escape(reg):
    """Integral(x*g) = x*Integral(g) is false; without this guard it would
    flatten to an identity and pass."""
    assert_fails(reg, LIN, LIMS, "Integral(x*g(x), (x, 0, 1)) = x*Integral(g(x), (x, 0, 1))")


def test_linearity_wrong_coefficient_fails(reg):
    assert_fails(reg, LIN, LIMS, "Integral(3*f(x), (x, 0, 1)) = 4*Integral(f(x), (x, 0, 1))")


def test_linearity_mismatched_limits_fail(reg):
    assert_fails(reg, LIN, LIMS, "Integral(f(x), (x, 0, 1)) = Integral(f(x), (x, 0, 2))")


def test_linearity_LEGACY_saved_step(reg):
    assert_verifies(reg, "definite_integral_linearity_split",
                    {"integrand1": "x**2*cos(x)", "integrand2": "log((pi + x)/(pi - x))*cos(x)",
                     "variable": "x", "lower": "-pi/2", "upper": "pi/2"},
                    "Integral((x**2 + log((pi + x)/(pi - x)))*cos(x), (x, -pi/2, pi/2)) = "
                    "Integral(x**2*cos(x), (x, -pi/2, pi/2)) + "
                    "Integral(log((pi + x)/(pi - x))*cos(x), (x, -pi/2, pi/2))")


# ══════════════════════════════════════════════════════════════════════════
# G2  conic_chord_with_given_midpoint
# ══════════════════════════════════════════════════════════════════════════
CHORD = "conic_chord_with_given_midpoint"


def test_chord_LEGACY_circle(reg):
    assert_verifies(reg, "chord_with_given_midpoint_T_S1",
                    {"circle": "x**2 + y**2 = 9", "r2": "9", "midpoint": "(h, k)"},
                    "h*x + k*y = h**2 + k**2")


@pytest.mark.parametrize("conic,mid,claim", [
    ("x**2 + y**2 = 25", "(3, 1)", "3*x + y = 10"),
    ("x**2/9 + y**2/4 - 1", "(1, 1)", "x/9 + y/4 = 1/9 + 1/4"),
    ("x**2/9 - y**2/4 - 1", "(5, 2)", "5*x/9 - y/2 = 25/9 - 1"),
])
def test_chord_generalises_beyond_the_circle(reg, conic, mid, claim):
    """The instance the source problem needed was the origin-centred circle;
    the general statement covers every conic."""
    assert_verifies(reg, CHORD, {"conic": conic, "midpoint": mid}, claim)


def test_chord_wrong_line_fails(reg):
    assert_fails(reg, CHORD, {"conic": "x**2 + y**2 = 25", "midpoint": "(3, 1)"}, "3*x + y = 11")


def test_chord_at_the_centre_is_rejected(reg):
    """Every chord through the centre is bisected there, so no single chord has
    that midpoint."""
    assert_fails(reg, CHORD, {"conic": "x**2 + y**2 = 25", "midpoint": "(0, 0)"}, "x = 0")


def test_chord_swapped_coefficients_fail(reg):
    assert_fails(reg, CHORD, {"conic": "x**2 + y**2 = 25", "midpoint": "(3, 1)"}, "x + 3*y = 10")


# ══════════════════════════════════════════════════════════════════════════
# G3  intermediate_value_theorem
# ══════════════════════════════════════════════════════════════════════════
IVT = "intermediate_value_theorem"


def test_ivt_LEGACY_bolzano_prose(reg):
    assert_verifies(reg, IVT,
                    {"function_expr": "2*((1 - x)**2*sin(x)**2 + x**2) + 1 - 2*x*(1 + x)",
                     "interval_lower": "0", "interval_upper": "1", "value_at_lower": "1",
                     "value_at_upper": "-1", "continuous": "True"},
                    "H(x) = 0 has a solution in (0, 1), hence there exists x in IR with "
                    "2f(x) + 1 = 2x(1 + x)")


def test_ivt_general_target_value(reg):
    """The generalisation: the entry was named IVT but stated only the root
    case."""
    assert_verifies(reg, IVT, {"function_expr": "x**2", "interval_lower": "0",
                               "interval_upper": "2", "target_value": "2"},
                    "there exists c in (0, 2) with f(c) = 2")


def test_ivt_root_case_still_works(reg):
    assert_verifies(reg, IVT,
                    {"function_expr": "x**2 - 2", "interval_lower": "0", "interval_upper": "2"},
                    "f has a root in (0, 2)")


def test_ivt_target_outside_endpoint_range_fails(reg):
    assert_fails(reg, IVT, {"function_expr": "x**2", "interval_lower": "0",
                            "interval_upper": "2", "target_value": "9"},
                 "there exists c with f(c) = 9")


def test_ivt_uniqueness_claim_rejected(reg):
    """Existence only -- not uniqueness."""
    assert_fails(reg, IVT,
                 {"function_expr": "x**2 - 2", "interval_lower": "0", "interval_upper": "2"},
                 "there is exactly one root in (0, 2)")


def test_ivt_negation_rejected(reg):
    assert_fails(reg, IVT,
                 {"function_expr": "x**2 - 2", "interval_lower": "0", "interval_upper": "2"},
                 "f has no root in (0, 2)")


def test_ivt_discontinuous_rejected(reg):
    """Continuity is checked, not taken on a flag's word."""
    assert_fails(reg, IVT, {"function_expr": "1/(x - 1)", "interval_lower": "0",
                            "interval_upper": "2", "target_value": "0"},
                 "there exists c with f(c) = 0")


# ══════════════════════════════════════════════════════════════════════════
# R1 / R2 -- the two entries that had never checked anything
# ══════════════════════════════════════════════════════════════════════════
DISJ = "disjoint_ranges_imply_no_solution"


@pytest.mark.parametrize("e1,e2,claim", [
    ("sin(x)", "2", "the equation has no solution"),
    ("exp(x)", "-1", "no real solution exists"),
    ("x**2", "-1", "no solution"),
])
def test_disjoint_true_cases(reg, e1, e2, claim):
    assert_verifies(reg, DISJ, {"expression1": e1, "expression2": e2}, claim)


def test_disjoint_overlapping_ranges_fail(reg):
    """The ranges are computed, never taken on the annotator's word."""
    assert_fails(reg, DISJ, {"expression1": "sin(x)", "expression2": "Rational(1,2)"},
                 "the equation has no solution")


def test_disjoint_claiming_a_solution_fails(reg):
    assert_fails(reg, DISJ, {"expression1": "sin(x)", "expression2": "2"},
                 "there is exactly one solution")


SQF = "squarefree_has_no_nontrivial_square_divisor"


@pytest.mark.parametrize("conds,claim", [
    ({"n": "30", "d": "1"}, "d**2 = 1"),
    ({"n": "30", "d_squared": "1"}, "d**2 = 1"),
    ({"n": "30", "d": "-1"}, "d = -1"),
])
def test_squarefree_true_cases(reg, conds, claim):
    assert_verifies(reg, SQF, conds, claim)


def test_squarefree_non_squarefree_n_rejected(reg):
    """12 = 2**2 * 3 has the square divisor 4; squarefreeness is the whole
    content and it can fail."""
    assert_fails(reg, SQF, {"n": "12", "d": "2"}, "d**2 = 1")


def test_squarefree_non_divisor_rejected(reg):
    assert_fails(reg, SQF, {"n": "30", "d": "7"}, "d**2 = 1")


def test_squarefree_wrong_conclusion_fails(reg):
    assert_fails(reg, SQF, {"n": "30", "d": "1"}, "d**2 = 4")


def test_squarefree_nontrivial_divisor_claimed_trivial_fails(reg):
    assert_fails(reg, SQF, {"n": "6", "d": "2"}, "d**2 = 1")


# ══════════════════════════════════════════════════════════════════════════
# Registry-level invariants
# ══════════════════════════════════════════════════════════════════════════
def test_no_body_is_the_sentinel(reg):
    """The whole point of R1/R2. A sentinel body execs to a NameError, which
    the verifier reports as ERROR, so the entry never rejects anything."""
    stuck = [tid for tid, e in reg["known_theorems"].items()
             if str(e.get("verification", "")).strip() == "NEEDS_NEW_VERIFICATION"]
    assert stuck == [], f"entries with no executable check remain: {stuck}"


def test_absorbed_entries_are_gone(reg):
    gone = set()
    for _survivor, absorbed in audit.MERGE.items():
        gone |= {t for t, _ in absorbed}
    gone |= set(audit.GENERALISE)
    still = sorted(gone & set(reg["known_theorems"]))
    assert still == [], f"entries that should have been absorbed remain: {still}"


def test_survivors_exist(reg):
    for tid in list(audit.NEW_SURVIVORS) + [s["new_id"] for s in audit.GENERALISE.values()]:
        assert tid in reg["known_theorems"], f"missing survivor: {tid}"


def test_every_authored_body_is_present_and_executable(reg):
    """Each body this audit writes must actually be installed, and must at
    least compile."""
    for tid, code in audit.VERIFICATION.items():
        assert tid in reg["known_theorems"], f"{tid} has a body but is not in the registry"
        assert reg["known_theorems"][tid]["verification"] == code, \
            f"{tid}'s installed body is not the audited one"
        compile(code, f"<{tid}>", "exec")


def test_counts(reg):
    assert len(reg["known_theorems"]) == 75
    # 22 after this audit; 24 since 2026-09-17, when
    # drain_verify_method_staging promoted extract_series_coefficient and
    # compare_series_coefficients out of staging/needs_new_verify_method/ into
    # JEE Advanced. This pass did not touch the type namespace, so the floor is
    # what it asserts -- a DROP would mean something removed a type silently.
    assert len(reg["types"]) >= 22


def test_parity_log_integrand_REGRESSION(reg):
    """A genuinely odd integrand that bare `simplify` does not recognise.

    Both absorbed entries tested parity with a bare simplify, and SymPy will
    not cancel log((pi+x)/(pi-x)) against log((pi-x)/(pi+x)) without knowing
    the arguments are positive. So this saved step -- the one real use of
    odd_function_symmetric_integral_zero in the corpus -- had been FAILING
    against its own entry since the day it landed. The survivor's `_vanishes`
    ladder fixes it.
    """
    assert_verifies(reg, PARITY,
                    {"function_expr": "log((pi + x)/(pi - x))*cos(x)", "variable": "x",
                     "half_interval": "pi/2"},
                    "Integral(log((pi + x)/(pi - x))*cos(x), (x, -pi/2, pi/2)) = 0")


def test_parity_ladder_does_not_manufacture_oddness(reg):
    """The force=True normalisations must not turn a non-odd integrand into an
    odd one -- that would be a false positive bought with the repair."""
    assert_fails(reg, PARITY,
                 {"function_expr": "log((pi + x)/(pi - x))*cos(x) + x**2", "half_interval": "pi/2"},
                 "Integral(log((pi + x)/(pi - x))*cos(x) + x**2, (x, -pi/2, pi/2)) = 0")
