"""Tests for every verification body the second registry audit authors.

The audit prompt's third hard constraint: *any verification body you author is
unverified until tested*, and authoring falsifiable verification is the one
thing to trust least about the model in this seat. So each body is driven
through the real `verifier.verify_theorem_lookup` against three instances:

  1. a TRUE instance, which must verify        -> (True, None)
  2. a FALSE instance, which must FAIL         -> (False, ...)
  3. the claim's own NEGATION, which must FAIL -> (False, ...)

(2) and (3) insist on `False`, never `None`. `None` is ERROR, and four bodies
in the pre-audit registry "never failed" only because they always raised --
which is indistinguishable from working until you look.

Several cases below are regression tests naming a specific claim the registry
used to accept: `factor_theorem` accepting "(x-1) is a factor of x**2+1",
`parabola_focal_distance_parametric` accepting "42", and so on.

Runs against the audited registry whether or not --apply has been run: if the
audit is not yet applied, the plan is applied to an in-memory copy.

    python -m pytest pipeline/test_registry_audit_v2.py -v
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import audit_registry_v2 as audit  # noqa: E402
from pipeline import registry_io, verifier  # noqa: E402


@pytest.fixture(scope="module")
def reg():
    # The union of all five per-exam registries, not just the default one.
    # These tests assert properties of individual entries — this verification
    # body accepts a true claim and rejects a false one — which hold wherever
    # the entry lives. After the per-exam split the nine TMUA-sourced theorems
    # audited here (remainder_theorem, log_quotient_rule,
    # regular_polygon_inscribed_in_circle, ...) live in
    # registries/oxford_tmua.json, and loading only registry.json made 15 of
    # these fail with "not in known_theorems registry".
    #
    # test_removed_entries_are_gone gets strictly stronger this way: a removed
    # entry must now be absent from EVERY registry, not just the default.
    r = registry_io.load_all_registries()
    if "conic_polar_line_T_form" not in r.get("known_theorems", {}):
        r = audit.apply_plan(copy.deepcopy(r), [])
    return r


def check(reg, theorem, conditions, claim):
    return verifier.verify_theorem_lookup(
        {"theorem": theorem, "conditions": conditions, "conclusion_claimed": claim},
        claim, reg)


def assert_verifies(reg, theorem, conditions, claim):
    status, detail = check(reg, theorem, conditions, claim)
    assert status is True, f"{theorem}: true instance did not verify -> {status}: {detail}"


def assert_fails(reg, theorem, conditions, claim):
    """FAIL, not ERROR. A body that raises has not rejected the claim, it has
    declined to look at it."""
    status, detail = check(reg, theorem, conditions, claim)
    assert status is False, (
        f"{theorem}: false instance should FAIL, got {status}: {detail}")


# ── remainder_theorem (absorbed factor_theorem) ───────────────────────────
P3 = {"polynomial": "x**3 - 2*x + 1", "variable": "x", "divisor": "x - 2",
      "a": "2", "remainder_given": "5"}


def test_remainder_true(reg):
    assert_verifies(reg, "remainder_theorem", P3, "f(2) = 5")


def test_remainder_false(reg):
    assert_fails(reg, "remainder_theorem", {**P3, "remainder_given": "99"}, "f(2) = 99")


def test_factor_case_true(reg):
    assert_verifies(reg, "remainder_theorem",
                    {"polynomial": "x**2 - 1", "variable": "x", "root": "1"},
                    "(x - 1) is a factor of x**2 - 1")


def test_factor_case_false_REGRESSION(reg):
    """The headline defect: factor_theorem accepted this exact claim, because
    its body asserted a tautology and never checked P(r) = 0."""
    assert_fails(reg, "remainder_theorem",
                 {"polynomial": "x**2 + 1", "variable": "x", "root": "1"},
                 "(x - 1) is a factor of x**2 + 1")


def test_remainder_with_unknown_is_the_equation_to_solve(reg):
    """Saved step train_tmua_2017_p1_0004: '(3x^2+8x-3)(px-1) leaves remainder
    24'. P(-1) = 8p + 8, so P(a) = R is the equation that SOLVES for p, not an
    identity that already holds. Requiring it to hold broke this step."""
    assert_verifies(reg, "remainder_theorem",
                    {"polynomial": "(3*x**2 + 8*x - 3)*(p*x - 1)", "divisor": "x + 1",
                     "variable": "x", "a": "-1", "remainder_given": "24"},
                    "f(-1) = 24")


def test_factor_case_negation(reg):
    assert_verifies(reg, "remainder_theorem",
                    {"polynomial": "x**2 + 1", "variable": "x", "root": "1"},
                    "(x - 1) is not a factor of x**2 + 1")
    assert_fails(reg, "remainder_theorem",
                 {"polynomial": "x**2 - 1", "variable": "x", "root": "1"},
                 "(x - 1) is not a factor of x**2 - 1")


# ── exponential_log_inverse (absorbed logarithmic_to_exponential_form) ────
def test_exp_log_true(reg):
    assert_verifies(reg, "exponential_log_inverse",
                    {"base": "2", "variable": "v", "equation": "2**v = 8"},
                    "v = log(8, 2)")


def test_exp_log_negative_argument_REGRESSION(reg):
    """Accepted 2**v = -8 before: b**v is never <= 0 for real b > 0."""
    assert_fails(reg, "exponential_log_inverse",
                 {"base": "2", "variable": "v", "equation": "2**v = -8"},
                 "v = log(-8, 2)")


def test_exp_log_false_claim(reg):
    assert_fails(reg, "exponential_log_inverse",
                 {"base": "2", "variable": "v", "equation": "2**v = 8"}, "v = 999")


def test_log_direction_true(reg):
    assert_verifies(reg, "exponential_log_inverse",
                    {"base": "10", "variable": "v", "equation": "log(v,10) = 3"},
                    "v = 10**3")


def test_log_direction_false(reg):
    assert_fails(reg, "exponential_log_inverse",
                 {"base": "10", "variable": "v", "equation": "log(v,10) = 3"}, "v = 5")


# ── discriminant_sign_rule (absorbed repeated_root_zero_discriminant) ─────
@pytest.mark.parametrize("a,b,c,claim", [
    ("1", "0", "-4", "two distinct real solutions"),
    ("1", "-2", "1", "exactly one real solution"),
    ("1", "0", "4", "zero real solutions"),
])
def test_discriminant_true(reg, a, b, c, claim):
    assert_verifies(reg, "discriminant_sign_rule", {"a": a, "b": b, "c": c}, claim)


def test_discriminant_false_claim(reg):
    assert_fails(reg, "discriminant_sign_rule",
                 {"a": "1", "b": "0", "c": "-4"}, "no real solutions")


def test_discriminant_leading_coefficient_REGRESSION(reg):
    """Accepted a = 0 before, calling x + 1 = 0 a quadratic with two roots."""
    assert_fails(reg, "discriminant_sign_rule",
                 {"a": "0", "b": "1", "c": "1"}, "two distinct real solutions")


# ── pythagorean_theorem (absorbed pythagorean_converse) ───────────────────
def test_pythagoras_true(reg):
    assert_verifies(reg, "pythagorean_theorem",
                    {"leg1": "3", "leg2": "4", "hypotenuse": "5"},
                    "the triangle is right-angled")


def test_pythagoras_negation_REGRESSION(reg):
    """pythagorean_converse accepted 'not a right triangle' for (3,4,5)."""
    assert_fails(reg, "pythagorean_theorem",
                 {"leg1": "3", "leg2": "4", "hypotenuse": "5"},
                 "the triangle is not a right triangle")


def test_pythagoras_forward_use_with_unknown_side(reg):
    """Saved step train_tmua_2017_p1_0009: right angle given, two sides known,
    solve for the third. The claim IS the relation, so c^2 - (a^2 + b^2) is the
    expression being set to zero and must not be required to vanish already."""
    assert_verifies(reg, "pythagorean_theorem",
                    {"leg1": "h", "leg2": "r/2", "hypotenuse": "r"},
                    "h**2 = r**2 - (r/2)**2")


def test_pythagoras_forward_use_rejects_wrong_relation(reg):
    assert_fails(reg, "pythagorean_theorem",
                 {"leg1": "h", "leg2": "r/2", "hypotenuse": "r"},
                 "h**2 = r**2 + (r/2)**2")


def test_pythagoras_converse_direction(reg):
    assert_verifies(reg, "pythagorean_theorem",
                    {"leg1": "3", "leg2": "4", "hypotenuse": "6"},
                    "the triangle is not a right triangle")
    assert_fails(reg, "pythagorean_theorem",
                 {"leg1": "3", "leg2": "4", "hypotenuse": "6"},
                 "the triangle is right-angled")


# ── finite_additivity_disjoint_events (absorbed complement rule) ──────────
def test_disjoint_sum_true(reg):
    assert_verifies(reg, "finite_additivity_disjoint_events",
                    {"mutually_exclusive": "True", "event1_prob": "1/6", "event2_prob": "1/6"},
                    "P_union = 1/6 + 1/6")


def test_disjoint_sum_false(reg):
    assert_fails(reg, "finite_additivity_disjoint_events",
                 {"mutually_exclusive": "True", "event1_prob": "1/6", "event2_prob": "1/6"},
                 "P_union = 9")


def test_complement_case_true(reg):
    assert_verifies(reg, "finite_additivity_disjoint_events",
                    {"event_prob": "p", "complement_prob": "q"}, "p = 1 - q")


def test_complement_case_false(reg):
    assert_fails(reg, "finite_additivity_disjoint_events",
                 {"event_prob": "p", "complement_prob": "q"}, "p = 1 + q")


# ── strictly_convex_function_below_chord (absorbed trapezium rule) ────────
CONVEX = {"function_expr": "x**2", "convex": "True", "interval_lower": "0",
          "interval_upper": "1", "value_at_lower": "0", "value_at_upper": "1"}


def test_below_chord_true(reg):
    assert_verifies(reg, "strictly_convex_function_below_chord", CONVEX,
                    "f(x) < the chord on (0,1)")


def test_below_chord_negation(reg):
    assert_fails(reg, "strictly_convex_function_below_chord", CONVEX,
                 "f(x) lies above the chord")


@pytest.mark.parametrize("d2,claim", [
    ("-4", "the trapezium rule gives an underestimate"),
    ("4", "the trapezium rule gives an overestimate"),
])
def test_trapezium_corollary_true(reg, d2, claim):
    assert_verifies(reg, "strictly_convex_function_below_chord",
                    {"function_expr": "f(x)", "second_derivative": d2,
                     "interval_lower": "0", "interval_upper": "1"}, claim)


def test_trapezium_corollary_false(reg):
    assert_fails(reg, "strictly_convex_function_below_chord",
                 {"function_expr": "f(x)", "second_derivative": "-4",
                  "interval_lower": "0", "interval_upper": "1"},
                 "the trapezium rule gives an overestimate")


def test_trapezium_sign_change_rejected(reg):
    """The absorbed body sampled three points; a sign change inside the
    interval must be caught, not averaged over."""
    assert_fails(reg, "strictly_convex_function_below_chord",
                 {"function_expr": "x**3", "second_derivative": "6*x",
                  "interval_lower": "-1", "interval_upper": "1"},
                 "the trapezium rule gives an overestimate")


# ── conic_polar_line_T_form (absorbed four conic entries) ─────────────────
@pytest.mark.parametrize("conic,point,claim", [
    ("x**2 + y**2 - 25", "(7, 1)", "7*x + 1*y = 25"),            # circle, chord of contact
    ("y**2 - 4*x", "(1, 2)", "y*2 = 2*(x + 1)"),                  # parabola, tangent at a point
    ("y**2 - 4*x", "(4, 4)", "2*y = x + 4"),                      # parabola, parametric t = 2
    ("x**2/16 - y**2/9 - 1", "(5, 9/4)", "5*x/16 - 9*y/(4*9) = 1"),  # hyperbola
    ("x**2/9 + y**2/4 - 1", "(3, 0)", "x = 3"),                   # ellipse
])
def test_polar_true(reg, conic, point, claim):
    assert_verifies(reg, "conic_polar_line_T_form", {"conic": conic, "point": point}, claim)


def test_polar_false_line(reg):
    assert_fails(reg, "conic_polar_line_T_form",
                 {"conic": "x**2 + y**2 - 25", "point": "(7, 1)"}, "x + y = 1")


def test_polar_tangent_vs_chord_wording(reg):
    # on the curve: tangent, not chord of contact
    assert_fails(reg, "conic_polar_line_T_form",
                 {"conic": "y**2 - 4*x", "point": "(1, 2)"},
                 "the chord of contact is 2*y = 2*(x + 1)")
    # off the curve: chord of contact, not the tangent at the point
    assert_fails(reg, "conic_polar_line_T_form",
                 {"conic": "x**2 + y**2 - 25", "point": "(7, 1)"},
                 "the tangent at the point is 7*x + y = 25")
    assert_verifies(reg, "conic_polar_line_T_form",
                    {"conic": "x**2 + y**2 - 25", "point": "(7, 1)"},
                    "the chord of contact is 7*x + y = 25")


# ── translation_invariance_of_statistics ─────────────────────────────────
def test_location_shifts(reg):
    assert_verifies(reg, "translation_invariance_of_statistics",
                    {"statistic": "median", "shift": "5", "original_value": "10"},
                    "new median = 15")
    assert_fails(reg, "translation_invariance_of_statistics",
                 {"statistic": "median", "shift": "5", "original_value": "10"},
                 "new median = 10")


def test_dispersion_invariant(reg):
    assert_verifies(reg, "translation_invariance_of_statistics",
                    {"statistic": "range", "shift": "5", "original_value": "8"},
                    "new range = 8")
    assert_fails(reg, "translation_invariance_of_statistics",
                 {"statistic": "range", "shift": "5", "original_value": "8"},
                 "new range = 13")


def test_dispersion_prose_negation(reg):
    assert_verifies(reg, "translation_invariance_of_statistics",
                    {"statistic": "range", "shift": "k"}, "the range is unchanged")
    assert_fails(reg, "translation_invariance_of_statistics",
                 {"statistic": "range", "shift": "k"}, "the range increases by k")


def test_unknown_statistic_rejected(reg):
    assert_fails(reg, "translation_invariance_of_statistics",
                 {"statistic": "sum of the values", "shift": "k"}, "unchanged")


# ── two_line_system_solution_count ───────────────────────────────────────
@pytest.mark.parametrize("conds,true_claim,false_claim", [
    ({"slope1": "1", "slope2": "2"}, "exactly one solution", "no solution"),
    ({"slope1": "1", "slope2": "1", "y_int1": "0", "y_int2": "5"},
     "no solution, the lines are parallel", "exactly one solution"),
    ({"slope1": "1", "slope2": "1", "y_int1": "3", "y_int2": "3"},
     "infinitely many solutions", "no solution"),
])
def test_two_line_cases(reg, conds, true_claim, false_claim):
    assert_verifies(reg, "two_line_system_solution_count", conds, true_claim)
    assert_fails(reg, "two_line_system_solution_count", conds, false_claim)


# ── finite_sum_linearity ─────────────────────────────────────────────────
SUMC = {"variable": "r", "lower": "1", "upper": "n"}


def test_sum_homogeneity(reg):
    assert_verifies(reg, "finite_sum_linearity", SUMC,
                    "Sum(3*r**2, (r, 1, n)) = 3*Sum(r**2, (r, 1, n))")


def test_sum_additivity(reg):
    assert_verifies(reg, "finite_sum_linearity", SUMC,
                    "Sum(r + r**2, (r, 1, n)) = Sum(r, (r, 1, n)) + Sum(r**2, (r, 1, n))")


def test_sum_false(reg):
    assert_fails(reg, "finite_sum_linearity", SUMC,
                 "Sum(3*r**2, (r, 1, n)) = 5*Sum(r**2, (r, 1, n))")


def test_sum_index_dependent_factor_rejected(reg):
    """Sum(v*g) = v*Sum(g) is false; only an index-free factor may cross."""
    assert_fails(reg, "finite_sum_linearity", SUMC,
                 "Sum(r*r**2, (r, 1, n)) = r*Sum(r**2, (r, 1, n))")


# ── common_tangent_count_by_centre_distance ──────────────────────────────
@pytest.mark.parametrize("r1,r2,d,n", [
    ("1", "1", "3", "4"),   # separate
    ("1", "1", "2", "3"),   # externally tangent
    ("1", "1", "1", "2"),   # intersecting
    ("3", "1", "2", "1"),   # internally tangent
    ("5", "1", "1", "0"),   # one inside the other
])
def test_tangent_counts(reg, r1, r2, d, n):
    assert_verifies(reg, "common_tangent_count_by_centre_distance",
                    {"r1": r1, "r2": r2, "d": d}, f"{n} common tangents")


def test_tangent_count_false_REGRESSION(reg):
    """two_common_tangents_condition accepted 'four' for r1=r2=d=1."""
    assert_fails(reg, "common_tangent_count_by_centre_distance",
                 {"r1": "1", "r2": "1", "d": "1"}, "exactly four common tangents")


def test_identical_circles_excluded(reg):
    assert_fails(reg, "common_tangent_count_by_centre_distance",
                 {"r1": "1", "r2": "1", "d": "0"}, "2 common tangents")


# ── product_sign_determines_cofactor ─────────────────────────────────────
def test_cofactor_inequality_true(reg):
    assert_verifies(reg, "product_sign_determines_cofactor",
                    {"product_eq": "(n - 49)*3 = k", "factor": "3",
                     "factor_sign": "+", "rhs_sign": "+"}, "n - 49 > 0")


def test_cofactor_inequality_false(reg):
    assert_fails(reg, "product_sign_determines_cofactor",
                 {"product_eq": "(n - 49)*3 = k", "factor": "3",
                  "factor_sign": "+", "rhs_sign": "+"}, "n - 49 < 0")


def test_cofactor_negative_sign(reg):
    assert_verifies(reg, "product_sign_determines_cofactor",
                    {"product_eq": "(n - 49)*(-3) = k", "factor": "-3", "rhs_sign": "+"},
                    "n - 49 < 0")


def test_cofactor_prose(reg):
    conds = {"product_eq": "A*B = C", "factor": "A", "factor_sign": "+", "rhs_sign": "+"}
    assert_verifies(reg, "product_sign_determines_cofactor", conds, "B is positive")
    assert_fails(reg, "product_sign_determines_cofactor", conds, "B is negative")


# ── parity_of_sum_of_integers ────────────────────────────────────────────
def test_parity_true(reg):
    assert_verifies(reg, "parity_of_sum_of_integers", {"terms": "[1, 3, 5]"}, "the sum is odd")
    assert_verifies(reg, "parity_of_sum_of_integers", {"terms": "[1, 3, 4]"}, "the sum is even")


def test_parity_negation(reg):
    assert_fails(reg, "parity_of_sum_of_integers", {"terms": "[1, 3, 5]"}, "the sum is even")


def test_parity_letters(reg):
    assert_verifies(reg, "parity_of_sum_of_integers", {"parities": "O,O,E"}, "the sum is even")


def test_parity_non_integer_rejected(reg):
    assert_fails(reg, "parity_of_sum_of_integers", {"terms": "[1/2, 3]"}, "the sum is odd")


# ── regular_polygon_inscribed_in_circle ──────────────────────────────────
def test_polygon_hexagon_true(reg):
    assert_verifies(reg, "regular_polygon_inscribed_in_circle",
                    {"n": "6", "radius": "R"},
                    "6 equilateral triangles, each with side R")


def test_polygon_wrong_side_REGRESSION(reg):
    """The prose gate grepped for 'equilateral' and accepted a side of 2R."""
    assert_fails(reg, "regular_polygon_inscribed_in_circle",
                 {"n": "6", "radius": "R"},
                 "6 equilateral triangles, each with side 2*R")


def test_polygon_equilateral_only_at_six(reg):
    assert_fails(reg, "regular_polygon_inscribed_in_circle",
                 {"n": "5", "radius": "R"}, "5 equilateral triangles")
    assert_verifies(reg, "regular_polygon_inscribed_in_circle",
                    {"n": "5", "radius": "R"}, "5 isosceles triangles")


def test_polygon_wrong_count(reg):
    assert_fails(reg, "regular_polygon_inscribed_in_circle",
                 {"n": "8", "radius": "R"}, "6 isosceles triangles")


# ── parabola chord / focal distance ──────────────────────────────────────
def test_chord_length_true(reg):
    assert_verifies(reg, "parabola_chord_length_parametric",
                    {"a": "1", "t1": "1", "t2": "3"},
                    "L = Abs(1)*Abs(1-3)*sqrt((1+3)**2+4)")


def test_chord_length_focal_case(reg):
    assert_verifies(reg, "parabola_chord_length_parametric",
                    {"a": "2", "t1": "2", "t2": "-1/2"}, "L = 2*(2 + 1/2)**2")


def test_chord_length_false(reg):
    assert_fails(reg, "parabola_chord_length_parametric",
                 {"a": "1", "t1": "1", "t2": "3"}, "L = 99")


def test_focal_distance_true(reg):
    assert_verifies(reg, "parabola_focal_distance_parametric",
                    {"a": "1", "t": "2"}, "focal distance = 1*(1 + 2**2)")


def test_focal_distance_false_REGRESSION(reg):
    """The body recomputed with its own fresh symbols and never read the
    claim, so it accepted '42'."""
    assert_fails(reg, "parabola_focal_distance_parametric", {"a": "1", "t": "2"}, "42")


# ── line_circle_tangency_distance_criterion (both directions) ────────────
def test_tangency_true(reg):
    assert_verifies(reg, "line_circle_tangency_distance_criterion",
                    {"distance": "5", "radius": "5"}, "the line is tangent to the circle")


def test_tangency_negation(reg):
    assert_fails(reg, "line_circle_tangency_distance_criterion",
                 {"distance": "5", "radius": "5"}, "the line is not tangent")


def test_tangency_converse_direction(reg):
    assert_verifies(reg, "line_circle_tangency_distance_criterion",
                    {"distance": "3", "radius": "5"}, "the line is a secant, not tangent")
    assert_fails(reg, "line_circle_tangency_distance_criterion",
                 {"distance": "3", "radius": "5"}, "the line is tangent to the circle")


# ── leibniz_integral_rule (general form) ─────────────────────────────────
def test_leibniz_x_free(reg):
    assert_verifies(reg, "leibniz_integral_rule",
                    {"integrand": "sin(t)", "upper_limit": "x**2", "lower_limit": "0",
                     "variable": "x"}, "F'(x) = sin(x**2)*2*x")


def test_leibniz_parameter_dependent(reg):
    assert_verifies(reg, "leibniz_integral_rule",
                    {"integrand": "x*t", "upper_limit": "x", "lower_limit": "0",
                     "variable": "x"}, "F'(x) = x*x + Integral(t, (t, 0, x))")


def test_leibniz_false(reg):
    assert_fails(reg, "leibniz_integral_rule",
                 {"integrand": "sin(t)", "upper_limit": "x**2", "lower_limit": "0",
                  "variable": "x"}, "F'(x) = sin(x**2)")


# ── arithmetic_series_sum (restores what the first pass lost) ────────────
def test_series_sum_triangular(reg):
    assert_verifies(reg, "arithmetic_series_sum",
                    {"first_term": "1", "common_difference": "1", "n": "n"},
                    "S = n*(n + 1)/2")


def test_series_sum_false(reg):
    assert_fails(reg, "arithmetic_series_sum",
                 {"first_term": "1", "common_difference": "1", "n": "n"}, "S = n**2")


def test_series_sum_general(reg):
    assert_verifies(reg, "arithmetic_series_sum",
                    {"first_term": "a", "common_difference": "d", "n": "n"},
                    "S_n = n*(2*a + (n-1)*d)/2")


# ── second_derivative_test ───────────────────────────────────────────────
@pytest.mark.parametrize("conds,claim", [
    ({"second_derivative_value": "-39", "critical_point": "x = 3"},
     "x = 3 gives a local maximum (maxima) of the volume V"),
    ({"second_derivative_value": "65/6", "critical_point": "x = 5/6"},
     "x = 5/6 gives a local minimum (minima) of the volume V"),
])
def test_second_derivative_saved_usages_still_pass(reg, conds, claim):
    """The contract gained an optional key; the two saved steps that predate
    it must not become ERRORs."""
    assert_verifies(reg, "second_derivative_test", conds, claim)


def test_second_derivative_inconclusive_is_a_verdict(reg):
    assert_verifies(reg, "second_derivative_test",
                    {"second_derivative_value": "0"}, "the test is inconclusive")
    assert_fails(reg, "second_derivative_test",
                 {"second_derivative_value": "0"}, "a local maximum")


def test_second_derivative_wrong_extremum(reg):
    assert_fails(reg, "second_derivative_test",
                 {"second_derivative_value": "-5"}, "a local minimum")


def test_second_derivative_critical_point_checked(reg):
    conds = {"second_derivative_value": "-39",
             "first_derivative_expr": "-3*x**2 + 18*x - 27", "point": "3"}
    assert_verifies(reg, "second_derivative_test", conds, "a local maximum")
    assert_fails(reg, "second_derivative_test", {**conds, "point": "0"}, "a local maximum")


# ── second_derivative_positive_implies_strictly_convex ───────────────────
SAVED_CONVEX = {"function_expr": "exp(-x)*f(x)",
                "second_derivative_bound": "Derivative(exp(-x)*f(x), x, 2) >= 1",
                "interval_lower": "0", "interval_upper": "1"}


def test_convex_saved_usage_still_passes(reg):
    assert_verifies(reg, "second_derivative_positive_implies_strictly_convex",
                    SAVED_CONVEX, "exp(-x)*f(x) is concave up (strictly convex) on (0, 1)")


def test_convex_accepts_plain_positive_bound_REGRESSION(reg):
    """The strictness test was inverted at the boundary: f'' > 0, the most
    natural statement of the hypothesis, was REJECTED."""
    assert_verifies(reg, "second_derivative_positive_implies_strictly_convex",
                    {"function_expr": "x**4", "second_derivative_bound": "12*x**2 > 0",
                     "interval_lower": "1", "interval_upper": "2"},
                    "x**4 is strictly convex on (1,2)")


def test_convex_rejects_non_strict_bound(reg):
    assert_fails(reg, "second_derivative_positive_implies_strictly_convex",
                 {"function_expr": "x**4", "second_derivative_bound": "12*x**2 >= 0",
                  "interval_lower": "1", "interval_upper": "2"},
                 "x**4 is strictly convex on (1,2)")


def test_convex_negation(reg):
    assert_fails(reg, "second_derivative_positive_implies_strictly_convex",
                 SAVED_CONVEX, "exp(-x)*f(x) is NOT convex on (0, 1)")


# ── log_quotient_rule ────────────────────────────────────────────────────
def test_log_quotient_true(reg):
    assert_verifies(reg, "log_quotient_rule",
                    {"base": "10", "numerator": "6", "denominator": "2"},
                    "log(6/2,10) = log(6,10) - log(2,10)")


def test_log_quotient_negative_arguments_rejected(reg):
    assert_fails(reg, "log_quotient_rule",
                 {"base": "10", "numerator": "-1", "denominator": "-1"},
                 "log(1,10) = log(-1,10) - log(-1,10)")


def test_log_quotient_symbolic_arguments_allowed(reg):
    """Saved step train_tmua_2017_p1_0018. For a bare symbol SymPy cannot
    certify positivity, and demanding a certificate rejected every symbolic
    use. Definitively non-positive is rejected; undetermined is allowed."""
    assert_verifies(reg, "log_quotient_rule",
                    {"base": "10", "numerator": "x", "denominator": "k"},
                    "log(x/k, 10) = log(x, 10) - log(k, 10)")


def test_exp_log_symbolic_argument_allowed(reg):
    # `N` sympifies to SymPy's numeric-evaluation function, not a symbol, so
    # the symbolic case is exercised with an ordinary name.
    assert_verifies(reg, "exponential_log_inverse",
                    {"base": "2", "variable": "v", "equation": "2**v = M"},
                    "v = log(M, 2)")


# ── continuity_at_point_equates_value_and_limits ─────────────────────────
CONT = {"value": "5", "left_limit": "5", "right_limit": "5", "continuous": "True"}


def test_continuity_numeric_claim_REGRESSION(reg):
    """SymPy collapses Eq(5, 5) to BooleanTrue, so this true claim used to be
    rejected as 'not an equation'. The evaluate=False patch is what fixes it."""
    assert_verifies(reg, "continuity_at_point_equates_value_and_limits", CONT, "5 = 5")


def test_continuity_false_claim(reg):
    assert_fails(reg, "continuity_at_point_equates_value_and_limits", CONT, "5 = 6")


def test_continuity_checks_its_own_hypothesis(reg):
    """The flag said continuous; the supplied values disagreed. That is now
    caught rather than trusted."""
    assert_fails(reg, "continuity_at_point_equates_value_and_limits",
                 {"value": "5", "left_limit": "5", "right_limit": "9", "continuous": "True"},
                 "5 = 5")


# ── the new types ────────────────────────────────────────────────────────
def test_solve_inequality_type(reg):
    assert verifier.verify_solve_inequality(
        {"inequality": "2*x + 1 > 9", "variable": "x"}, "x > 4", reg)[0] is True
    assert verifier.verify_solve_inequality(
        {"inequality": "2*x + 1 > 9", "variable": "x"}, "4 < x", reg)[0] is True
    assert verifier.verify_solve_inequality(
        {"inequality": "2*x + 1 > 9", "variable": "x"}, "x > 5", reg)[0] is False
    assert verifier.verify_solve_inequality(
        {"inequality": "2*x + 1 > 9", "variable": "x"}, "x < 4", reg)[0] is False


def test_solve_inequality_saved_usages(reg):
    """The steps that used to cite linear_inequality_solution_rule."""
    for ineq, var, claim in [("3 + 2*u >= 0", "u", "u >= -3/2"),
                             ("2*x + 1 > 9", "x", "2*x > 8"),
                             ("2*x > 8", "x", "x > 4")]:
        assert verifier.verify_solve_inequality(
            {"inequality": ineq, "variable": var}, claim, reg)[0] is True, claim


def test_filter_set_type(reg):
    assert verifier.verify_filter_set(
        {"values": "[-1, 2, 3]", "predicate": "> 0"}, "[2, 3]", reg)[0] is True
    assert verifier.verify_filter_set(
        {"values": "[-1, 2, 3]", "predicate": "> 0"}, "[-1, 2, 3]", reg)[0] is False


def test_integers_in_interval_type(reg):
    assert verifier.verify_integers_in_interval(
        {"lower": "1.2", "upper": "4"}, "[2, 3, 4]", reg)[0] is True
    assert verifier.verify_integers_in_interval(
        {"lower": "1.2", "upper": "4"}, "[2, 3]", reg)[0] is False
    assert verifier.verify_integers_in_interval(
        {"lower": "2.3", "upper": "3.9"}, "[3]", reg)[0] is True


def test_curve_features_type(reg):
    """The saved steps that used to cite circle_standard_form_radius,
    point_slope_form and x/y_intercept_definition."""
    assert verifier.verify_curve_features(
        {"equation": "(x - 9)**2 + (y - 11)**2 = 24", "feature": "radius"},
        "r = sqrt(24)", reg)[0] is True
    assert verifier.verify_curve_features(
        {"equation": "x**2 + y**2 = 4", "feature": "radius"}, "radius = 5", reg)[0] is False
    assert verifier.verify_curve_features(
        {"equation": "(x - 3)**2 + y**2 = 1", "feature": "centre"}, "(3, 0)", reg)[0] is True
    assert verifier.verify_curve_features(
        {"equation": "y = 2*x + 5"}, {"slope": "2", "intercept": "5"}, reg)[0] is True
    assert verifier.verify_curve_features(
        {"equation": "y = 2*x - 8", "feature": "x_intercept"}, "4", reg)[0] is True
    assert verifier.verify_curve_features(
        {"equation": "y = 2*x - 8", "feature": "y_intercept"}, "-8", reg)[0] is True


# ── structural invariants over the whole audited registry ────────────────
# Two retained bodies carry the claim in a CONDITION key rather than in
# `conclusion_claimed`, and genuinely check it: constant_sign_on_interval
# solves the sign on the interval and compares it against `claimed_sign`, and
# definite_integral_substitution checks the transformed integrand and both new
# limits against `new_integrand`/`new_lower`/`new_upper`. Neither is
# claim-blind in substance; both are named here rather than the check being
# loosened, so the exception stays visible to the next auditor.
CLAIM_IN_CONDITIONS = {
    "constant_sign_on_interval": ("claimed_sign",),
    "definite_integral_substitution": ("new_integrand", "new_lower", "new_upper"),
}


def test_no_claim_blind_bodies(reg):
    """The single most common defect, and a substring check rather than a
    judgement call: a body that never mentions the claim cannot reject one."""
    blind = []
    for tid, entry in reg["known_theorems"].items():
        body = entry.get("verification", "")
        if body.strip() == "NEEDS_NEW_VERIFICATION":
            continue
        if any(tok in body for tok in ("conclusion_claimed", "claimed_result", "conclusion")):
            continue
        keys = CLAIM_IN_CONDITIONS.get(tid)
        if keys and all(k in body for k in keys):
            continue
        blind.append(tid)
    assert blind == [], f"claim-blind bodies remain: {blind}"


@pytest.mark.parametrize("tid,conds,true_claim,false_claim", [
    ("constant_sign_on_interval",
     {"expression": "x**2 + 1", "interval_lower": "0", "interval_upper": "1"},
     "+", "-"),
    ("definite_integral_substitution",
     {"integrand": "sin(t)", "substitution": "2*p", "old_lower": "0", "old_upper": "2",
      "new_lower": "0", "new_upper": "1", "new_integrand": "2*sin(2*p)"},
     None, None),
])
def test_claim_in_conditions_entries_still_falsifiable(reg, tid, conds, true_claim, false_claim):
    """The allowlist above is only defensible if those bodies can still fail."""
    if tid == "constant_sign_on_interval":
        assert check(reg, tid, {**conds, "claimed_sign": true_claim}, "positive")[0] is True
        assert check(reg, tid, {**conds, "claimed_sign": false_claim}, "negative")[0] is False
    else:
        assert check(reg, tid, conds, "substituted")[0] is True
        bad = {**conds, "new_integrand": "99"}
        assert check(reg, tid, bad, "substituted")[0] is False


def test_no_body_reads_zero_conditions(reg):
    """A body that reads none of its own hypotheses is not checking them."""
    from pipeline.registry_io import theorem_input_names
    empty = []
    for tid, entry in reg["known_theorems"].items():
        body = entry.get("verification", "")
        if body.strip() == "NEEDS_NEW_VERIFICATION":
            continue
        if not theorem_input_names(body) and "conditions" not in body:
            empty.append(tid)
    assert empty == [], f"bodies reading no conditions remain: {empty}"


def test_every_eq_has_evaluate_false(reg):
    for tid, entry in reg["known_theorems"].items():
        body = entry.get("verification", "")
        _, n = audit.patch_eq_evaluate_false(body)
        assert n == 0, f"{tid}: {n} sympy.Eq call site(s) still lack evaluate=False"


# Entries this audit removed that have since come BACK, deliberately or by the
# pipeline's own hand. Each needs a reason, because an unexplained resurrection
# is how a registry quietly undoes its own audits.
RESURRECTED = {
    "transitivity_of_equality":
        "Demoted to the replace_subexpression_in_equation type by this audit, then "
        "re-proposed and re-merged by the pipeline: 31 saved steps still cited it, "
        "nothing resolved the demoted id, and every one of them was landing as ERROR, "
        "so the annotators kept proposing it back. It is also in "
        "split_registries.TMUA_USED_THEOREM_IDS. The 2026-09-16 audit "
        "(audit_registry_v3) fixed the cause -- verifier.resolve_theorem_alias now "
        "follows `absorbed` lists -- and ruled KEEP on the entry itself: demoting it "
        "again would cost 31 steps for no mathematical gain.",
}


def test_removed_entries_are_gone(reg):
    gone = (set(audit.GENERALISE) | set(audit.DEMOTE_OPERATION)
            | set(audit.DEMOTE_DEFINITION) | set(audit.STASH))
    for survivor, absorbed in audit.MERGE.items():
        gone |= {t for t, _ in absorbed}
    still = sorted((gone - set(RESURRECTED)) & set(reg["known_theorems"]))
    assert still == [], f"entries that should have been removed remain: {still}"


def test_resurrected_entries_are_still_actually_present(reg):
    """The exemption list above must not outlive what it exempts: an id listed
    there and absent from the registry is a stale excuse, not a record."""
    ghosts = sorted(set(RESURRECTED) - set(reg["known_theorems"]))
    assert ghosts == [], f"RESURRECTED lists entries that are not in the registry: {ghosts}"


def test_survivors_and_new_types_exist(reg):
    for tid in list(audit.NEW_SURVIVORS) + [s["new_id"] for s in audit.GENERALISE.values()] \
            + list(audit.NEW_THEOREMS):
        assert tid in reg["known_theorems"], f"missing survivor/successor: {tid}"
    for type_id in audit.NEW_TYPES:
        assert type_id in reg["types"], f"missing new type: {type_id}"
        method = reg["types"][type_id]["verify"]["method"]
        assert method in verifier.STRATEGY_TABLE, f"{type_id}: unregistered method {method}"


def test_no_dangling_type_dependencies(reg):
    known = set(reg["types"])
    for type_id, spec in reg["types"].items():
        deps = spec.get("depends_on", [])
        if deps == ["*"]:
            continue
        bad = [d for d in deps if d not in known]
        assert bad == [], f"{type_id} depends on missing type(s) {bad}"
