"""Tests for the TMUA registry audit.

Hard constraint 3 of `prompts/registry_audit.md`: *any verification body you
author is unverified until tested*, against a true instance AND a false one,
through the REAL `verifier.verify_theorem_lookup` rather than a stand-in.

Every body this audit authors is exercised here. For the five REVERIFY
entries the false instance is the exact string that PASSES the pre-audit gate,
so each of those tests fails against the old registry and passes against the
new one -- which is the only way to show the repair is real:

    'there is no root in the interval'      intermediate_value_theorem
    'f(x)=0 holds more than once'           strictly_monotone_..._at_most_one_root
    'positive between the roots'            quadratic_negative_between_roots
    'f is not integer-valued'               integer_valued_from_consecutive_...
    'the conditional is not false'          counterexample_refutes_conditional

Also covered: the alias round-trip for all 11 absorbed ids, the demotion
bridge for both demoted ids, and -- the one that can silently cost verdicts --
the CONDITION-KEY round-trip for order_relation_combination, using the saved
steps themselves as fixtures. Aliasing resolves the NAME; the saved step still
passes the old KEYS.

    python -m pytest pipeline/test_registry_audit_tmua_v1.py -q
    python -m pipeline.test_registry_audit_tmua_v1        # no pytest needed
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import audit_registry_tmua_v1 as audit  # noqa: E402
from pipeline import registry_io, verifier  # noqa: E402

_CACHE: dict = {}

# Once `--apply` has run, the live registry IS the audited one, so applying the
# plan to it again is a no-op and the count assertions below would compare 48
# with 48. The backup the apply writes is the pre-audit state; prefer it when
# it exists, so these tests mean the same thing before and after the write.
PRE_AUDIT_BACKUP = Path(str(audit.REGISTRY_PATH) + ".bak.pre-audit-tmua-v1")


def pre_audit_registry() -> dict:
    if "pre" not in _CACHE:
        path = PRE_AUDIT_BACKUP if PRE_AUDIT_BACKUP.exists() else audit.REGISTRY_PATH
        _CACHE["pre"] = registry_io.load_registry(path)
    return copy.deepcopy(_CACHE["pre"])


def post_audit_registry() -> dict:
    """The registry as this audit writes it -- built in memory, never saved."""
    if "reg" not in _CACHE:
        _CACHE["reg"] = audit.apply_plan(pre_audit_registry(), [])
    return copy.deepcopy(_CACHE["reg"])


def run(theorem: str, conditions: dict, claim: str, reg: dict | None = None):
    """(status, detail) for one apply_theorem step. PASS / FAIL / ERROR."""
    reg = reg if reg is not None else post_audit_registry()
    result, detail = verifier.verify_theorem_lookup(
        {"theorem": theorem, "conditions": conditions, "conclusion_claimed": claim},
        claim, reg)
    status = {True: "PASS", False: "FAIL"}.get(result, "ERROR")
    return status, (detail or "")


def ok(theorem, conditions, claim, reg=None):
    s, d = run(theorem, conditions, claim, reg)
    assert s == "PASS", f"expected PASS for {theorem}: got {s} -- {d}"


def bad(theorem, conditions, claim, reg=None):
    """A false claim must FAIL. An ERROR is not good enough: it means the body
    blew up rather than deciding, and a body that cannot decide cannot gate."""
    s, d = run(theorem, conditions, claim, reg)
    assert s == "FAIL", f"expected FAIL for {theorem}: got {s} -- {d}"


# ══════════════════════════════════════════════════════════════════════════
# MERGE survivors
# ══════════════════════════════════════════════════════════════════════════
def test_perpendicular_lines_criterion_vectors():
    ok("perpendicular_lines_criterion",
       {"direction1": "[0, -4]", "direction2": "[4, 0]", "perpendicular_claimed": "True"},
       "the diagonals AC and BD are perpendicular")
    bad("perpendicular_lines_criterion",
        {"direction1": "[1, 2]", "direction2": "[1, 1]", "perpendicular_claimed": "True"},
        "the two lines are perpendicular")
    # the denial branch verifies exactly when the dot product is nonzero
    ok("perpendicular_lines_criterion",
       {"direction1": "[1, 2]", "direction2": "[1, 1]", "perpendicular_claimed": "False"},
       "the lines are not perpendicular")


def test_perpendicular_lines_criterion_slopes():
    ok("perpendicular_lines_criterion",
       {"m1": "-2", "perpendicular": "True", "neither_vertical": "True"}, "m_perp = 1/2")
    bad("perpendicular_lines_criterion",
        {"m1": "-2", "perpendicular": "True", "neither_vertical": "True"}, "m_perp = -2")
    # the slope reading that the absorbed vector entry could not state, and the
    # vector reading that the absorbed slope entry could not: one entry, both.
    ok("perpendicular_lines_criterion", {"m1": "2", "m2": "-1/2"}, "the lines are perpendicular")
    bad("perpendicular_lines_criterion", {"m1": "2", "m2": "3"}, "the lines are perpendicular")
    # m1 = 0: the perpendicular is vertical and has no slope
    bad("perpendicular_lines_criterion",
        {"m1": "0", "perpendicular": "True"}, "m_perp = 0")


def test_strictly_monotone_order_equivalence_forward():
    # Both of these FAIL on the pre-audit registry, on correct mathematics:
    # the old body diffed x**2 with respect to a DIFFERENT 'x'.
    ok("strictly_monotone_order_equivalence",
       {"function_expr": "x**2", "variable": "x", "interval_lower": "0",
        "interval_upper": "oo", "inequality": "B > b", "decreasing": "False",
        "sides_in_interval": "True"}, "B**2 > b**2")
    ok("strictly_monotone_order_equivalence",
       {"function_expr": "c - x", "variable": "x", "interval_lower": "-oo",
        "interval_upper": "oo", "inequality": "B**2 > b**2", "decreasing": "True",
        "sides_in_interval": "True"}, "c - B**2 < c - b**2")
    # direction reversed on an INCREASING f
    bad("strictly_monotone_order_equivalence",
        {"function_expr": "x**2", "variable": "x", "interval_lower": "0",
         "interval_upper": "oo", "inequality": "B > b", "decreasing": "False",
         "sides_in_interval": "True"}, "B**2 < b**2")
    # the 'decreasing' flag is now CHECKED against the derivative, not believed
    bad("strictly_monotone_order_equivalence",
        {"function_expr": "x**2", "variable": "x", "interval_lower": "0",
         "interval_upper": "oo", "inequality": "B > b", "decreasing": "True",
         "sides_in_interval": "True"}, "B**2 < b**2")


def test_strictly_monotone_order_equivalence_exponential():
    ok("strictly_monotone_order_equivalence",
       {"base": "a", "base_gt_one": "True", "relational_A": "a**k > a",
        "relational_B": "k > 1", "variable": "k"}, "k > 1")
    ok("strictly_monotone_order_equivalence",
       {"base": "a", "base_gt_one": "True", "relational_A": "log(b, a) > 1",
        "relational_B": "b > a", "variable": "b"}, "log(b, a) > 1")
    bad("strictly_monotone_order_equivalence",
        {"base": "a", "base_gt_one": "True", "relational_A": "a**k > a",
         "relational_B": "k > 1", "variable": "k"}, "k < 1")


def test_strictly_monotone_order_equivalence_inverts_a_bound():
    # cos on (0, pi): the absorbed entry hard-asserted this interval; here it
    # is certified from the derivative, and any other monotone f works too.
    ok("strictly_monotone_order_equivalence",
       {"variable": "theta", "cos_inequality": "cos(theta) < -1/2",
        "interval_lower": "0", "interval_upper": "pi"}, "theta > 2*pi/3")
    ok("strictly_monotone_order_equivalence",
       {"variable": "theta", "cos_inequality": "cos(theta) > -1",
        "interval_lower": "0", "interval_upper": "pi"}, "theta < pi")
    bad("strictly_monotone_order_equivalence",
        {"variable": "theta", "cos_inequality": "cos(theta) < -1/2",
         "interval_lower": "0", "interval_upper": "pi"}, "theta < 2*pi/3")
    # cos is NOT monotone on (0, 2*pi), so a bound on cos gives no one-sided
    # bound on theta -- the hypothesis this entry exists to carry, and it fails.
    s, _d = run("strictly_monotone_order_equivalence",
                {"variable": "theta", "cos_inequality": "cos(theta) < -1/2",
                 "interval_lower": "0", "interval_upper": "2*pi"}, "theta > 2*pi/3")
    assert s == "FAIL", f"non-monotone interval must be rejected, got {s}"


def test_order_relation_combination_all_four_readings():
    ok("order_relation_combination", {"eq1": "A = B", "eq2": "B = C"}, "A = C")
    ok("order_relation_combination", {"eq": "A = B", "ineq": "B > C"}, "A > C")
    ok("order_relation_combination", {"ineq1": "x > y", "ineq2": "y > z"}, "x > z")
    ok("order_relation_combination", {"ineq1": "u > v", "ineq2": "w > z"}, "u + w > v + z")
    bad("order_relation_combination", {"eq1": "A = B", "eq2": "B = C"}, "A = D")
    bad("order_relation_combination", {"ineq1": "x > y", "ineq2": "y > z"}, "z > x")


def test_order_relation_combination_strictness():
    # two non-strict premises cannot give a strict conclusion
    ok("order_relation_combination", {"ineq1": "x >= y", "ineq2": "y >= z"}, "x >= z")
    bad("order_relation_combination", {"ineq1": "x >= y", "ineq2": "y >= z"}, "x > z")
    # one strict premise does
    ok("order_relation_combination", {"ineq1": "x > y", "ineq2": "y >= z"}, "x > z")


def test_order_relation_combination_accepts_every_absorbed_key_shape():
    """The merge's real risk. Aliasing resolves the NAME; the saved step still
    passes the old KEYS, and these are the shapes actually on disk."""
    ok("order_relation_combination",
       {"eq1": "Integral(f(x), (x, 2, 4)) = Integral(f(x + 2), (x, 0, 2))",
        "eq2": "Integral(f(x), (x, 2, 4)) = A"},
       "Integral(f(x + 2), (x, 0, 2)) = A")
    ok("order_relation_combination", {"eq1": "y = f(x) + 2", "eq2": "y = f(x/k)"},
       "f(x) + 2 = f(x/k)")
    ok("order_relation_combination",
       {"eq1": "u1 = Integral(4*x, (x, 0, 1))", "eq2": "Integral(4*x, (x, 0, 1)) = 2"},
       "u1 = 2")
    ok("order_relation_combination",
       {"ineq1": "2 + 4*q**3 - 1 < -1", "ineq2": "-1 < 0"}, "2 + 4*q**3 - 1 < 0")


def test_real_product_sign_rule():
    ok("real_product_sign_rule",
       {"a": "1 - 2*sin(x)", "b": "cos(x)", "variable": "x"},
       "(1 - 2*sin(x))*cos(x) >= 0 <=> Or(And(1 - 2*sin(x) >= 0, cos(x) >= 0), "
       "And(1 - 2*sin(x) <= 0, cos(x) <= 0))")
    bad("real_product_sign_rule",
        {"a": "1 - 2*sin(x)", "b": "cos(x)", "variable": "x"},
        "(1 - 2*sin(x))*cos(x) >= 0 <=> Or(And(1 - 2*sin(x) >= 0, cos(x) <= 0), "
        "And(1 - 2*sin(x) <= 0, cos(x) >= 0))")
    # the square, which is the b = a case
    ok("real_product_sign_rule", {"expr": "2*a", "real": "True"}, "(2*a)**2 >= 0")
    ok("real_product_sign_rule", {"expr": "(a - b)/2", "real": "True"}, "((a - b)/2)**2 >= 0")
    bad("real_product_sign_rule", {"expr": "2*a", "real": "True"}, "(2*a)**2 <= 0")
    # R3: the absorbed body hand-special-cased b*a beside a*b and compared
    # structurally, so an equivalent rearrangement was rejected. It is not now.
    ok("real_product_sign_rule", {"a": "p", "b": "q"}, "2*p*q/2 >= 0 <=> "
       "Or(And(p >= 0, q >= 0), And(p <= 0, q <= 0))")


# ══════════════════════════════════════════════════════════════════════════
# GENERALISE
# ══════════════════════════════════════════════════════════════════════════
def test_sqrt_of_square_is_absolute_value():
    ok("sqrt_of_square_is_absolute_value", {"variable": "c", "negative": "True"},
       "sqrt(c**2) = -c")
    ok("sqrt_of_square_is_absolute_value", {"variable": "c", "positive": "True"},
       "sqrt(c**2) = c")
    ok("sqrt_of_square_is_absolute_value", {"variable": "c"}, "sqrt(c**2) = Abs(c)")
    # the branch the predecessor could not reach, claimed with the wrong sign
    bad("sqrt_of_square_is_absolute_value", {"variable": "c", "negative": "True"},
        "sqrt(c**2) = c")
    bad("sqrt_of_square_is_absolute_value", {"variable": "c", "positive": "True"},
        "sqrt(c**2) = -c")
    # no sign hypothesis at all: neither branch may be claimed
    bad("sqrt_of_square_is_absolute_value", {"variable": "c"}, "sqrt(c**2) = -c")


def test_quadratic_sign_by_roots():
    ok("quadratic_sign_by_roots",
       {"quadratic": "x**2 - 3*x + 2", "variable": "x", "root1": "1", "root2": "2"},
       "And(1 < x, x < 2)")
    bad("quadratic_sign_by_roots",
        {"quadratic": "x**2 - 3*x + 2", "variable": "x", "root1": "1", "root2": "2"},
        "And(0 < x, x < 2)")
    # a < 0 -- the case the predecessor excluded outright
    ok("quadratic_sign_by_roots",
       {"quadratic": "-x**2 + 3*x - 2", "variable": "x", "root1": "1", "root2": "2"},
       "Or(x < 1, x > 2)")
    # a claimed endpoint that is not a root
    bad("quadratic_sign_by_roots",
        {"quadratic": "x**2 - 3*x + 2", "variable": "x", "root1": "1", "root2": "2",
         "claimed_lower": "0", "claimed_upper": "2"}, "the quadratic is negative between them")


def test_quadratic_sign_by_roots_rejects_its_own_negation():
    """V3. `'between' in claim or '<' in claim` accepted the claim's negation."""
    cond = {"leading_coeff": "1", "root1": "c*p", "root2": "c*q", "distinct": "True",
            "claimed_lower": "c*p", "claimed_upper": "c*q", "variable": "x"}
    ok("quadratic_sign_by_roots", cond,
       "x**2 + b*c*x + c**3 < 0 holds exactly for x strictly between c*p and c*q")
    bad("quadratic_sign_by_roots", cond,
        "x**2 + b*c*x + c**3 is positive between the roots c*p and c*q")


def test_quadratic_vertex_extremum():
    ok("quadratic_vertex_extremum",
       {"quadratic_expr": "(B**2 - 12*B)/16 + 4", "variable": "B", "a": "1/16",
        "h": "6", "k": "7/4"}, "B = 6")
    bad("quadratic_vertex_extremum",
        {"quadratic_expr": "(B**2 - 12*B)/16 + 4", "variable": "B", "a": "1/16",
         "h": "6", "k": "7/4"}, "B = 5")
    # a < 0: the maximum case, which the predecessor asserted away
    ok("quadratic_vertex_extremum",
       {"quadratic_expr": "-2*(x - 3)**2 + 5", "variable": "x", "a": "-2", "h": "3", "k": "5"},
       "the maximum value is 5")
    bad("quadratic_vertex_extremum",
        {"quadratic_expr": "-2*(x - 3)**2 + 5", "variable": "x", "a": "-2", "h": "3", "k": "5"},
        "the minimum value is 5")


def test_logarithm_laws():
    ok("logarithm_laws", {"base": "10", "numerator": "x", "denominator": "k"},
       "log(x/k, 10) = log(x, 10) - log(k, 10)")
    # the product and power rules, which the predecessor could not state at all
    ok("logarithm_laws", {"base": "10"}, "log(x*y, 10) = log(x, 10) + log(y, 10)")
    ok("logarithm_laws", {"base": "10"}, "log(x**5, 10) = 5*log(x, 10)")
    bad("logarithm_laws", {"base": "10", "numerator": "x", "denominator": "k"},
        "log(x/k, 10) = log(x, 10) + log(k, 10)")
    bad("logarithm_laws", {"base": "10"}, "log(x + y, 10) = log(x, 10) + log(y, 10)")


def test_parabola_focal_distance():
    ok("parabola_focal_distance", {"a": "2", "t": "3"}, "focal_distance = Abs(2)*(1 + 3**2)")
    ok("parabola_focal_distance", {"a": "a", "t": "t"}, "d = Abs(a)*(1 + t**2)")
    bad("parabola_focal_distance", {"a": "a", "t": "t"}, "d = Abs(a)*(1 - t**2)")
    # a point checked to lie on the parabola rather than believed
    ok("parabola_focal_distance", {"a": "1", "point": "(4, 4)"}, "d = 5")
    bad("parabola_focal_distance", {"a": "1", "point": "(4, 4)"}, "d = 4")


# ══════════════════════════════════════════════════════════════════════════
# RESTATE + REVERIFY
# ══════════════════════════════════════════════════════════════════════════
def test_intermediate_value_theorem_existence():
    cond = {"function_expr": "2**x + x", "variable": "x", "interval_lower": "-1",
            "interval_upper": "0", "value_at_lower": "-1/2", "value_at_upper": "1"}
    # FAILS on the pre-audit registry: f.subs() did nothing, so f(-1) != -1/2.
    ok("intermediate_value_theorem", cond,
       "there exists r in (-1, 0) with 2**r + r = 0, hence the equation has a "
       "negative real solution")
    # the full IVT: any value strictly between the endpoint values
    ok("intermediate_value_theorem",
       {"function_expr": "x**2", "variable": "x", "interval_lower": "0",
        "interval_upper": "3", "target_value": "2"},
       "there exists c in (0, 3) with a solution of x**2 = 2")
    # same-sign endpoints give no root guarantee
    bad("intermediate_value_theorem",
        {"function_expr": "x**2 + 1", "variable": "x", "interval_lower": "1",
         "interval_upper": "2"}, "there exists a root in (1, 2)")


def test_intermediate_value_theorem_rejects_its_own_negation():
    """V2. The gate was `any(k in low for k in ('root', ...))`, and
    'there is no root in the interval' contains 'root'."""
    cond = {"function_expr": "2**x + x", "variable": "x", "interval_lower": "-1",
            "interval_upper": "0"}
    bad("intermediate_value_theorem", cond, "there is no root in the interval")
    # nor uniqueness: the IVT gives existence only
    bad("intermediate_value_theorem", cond, "there is exactly one root in the interval")


def test_intermediate_value_theorem_absorbs_sign_constancy():
    ok("intermediate_value_theorem",
       {"function_expr": "1 - 2*sin(x)", "variable": "x", "interval_lower": "0",
        "interval_upper": "pi/6", "test_point": "0"}, "1 - 2*sin(x) >= 0")
    ok("intermediate_value_theorem",
       {"function_expr": "1 - 2*sin(x)", "variable": "x", "interval_lower": "pi/6",
        "interval_upper": "5*pi/6", "test_point": "pi/2"}, "1 - 2*sin(x) <= 0")
    bad("intermediate_value_theorem",
        {"function_expr": "1 - 2*sin(x)", "variable": "x", "interval_lower": "0",
         "interval_upper": "pi/6", "test_point": "0"}, "1 - 2*sin(x) <= 0")
    # f vanishes inside the open interval, so it may change sign there
    bad("intermediate_value_theorem",
        {"function_expr": "1 - 2*sin(x)", "variable": "x", "interval_lower": "0",
         "interval_upper": "pi/2", "test_point": "0"}, "1 - 2*sin(x) >= 0")


def test_cubic_root_count_by_stationary_values_absorbs_predecessor():
    cond = {"function_expr": "x**3 - 3*x**2 + a", "variable": "x",
            "local_max_value": "a", "local_min_value": "a - 4"}
    ok("cubic_root_count_by_stationary_values", cond, "Or(a < 0, a - 4 > 0)")
    ok("cubic_root_count_by_stationary_values", cond, "Or(a < 0, a > 4)")
    ok("cubic_root_count_by_stationary_values", cond, "And(a > 0, a - 4 < 0)")
    bad("cubic_root_count_by_stationary_values", cond, "Or(a > 0, a - 4 < 0)")


def test_strictly_monotone_at_most_one_root_rejects_its_own_negation():
    """V1. `'once' in low`, and 'more than once' contains 'once'."""
    cond = {"function_expr": "2**x + x - 2", "variable": "x",
            "derivative_expr": "2**x*log(2) + 1",
            "interval_lower": "-oo", "interval_upper": "oo"}
    # both saved claims; both FAIL on the pre-audit registry because the body
    # diffed with respect to a different symbol and rejected a correct derivative
    ok("strictly_monotone_function_at_most_one_root", cond,
       "the equation 2**x + x - 2 = 0 has at most one real solution, i.e. the line "
       "y = -x + 2 intercepts the curve y = 2**x only once")
    ok("strictly_monotone_function_at_most_one_root", cond,
       "the equation has at most one real solution, so it cannot have two distinct "
       "positive real solutions")
    bad("strictly_monotone_function_at_most_one_root", cond,
        "2**x + x - 2 = 0 holds more than once")
    # a wrong derivative is still rejected -- the repair did not weaken that
    bad("strictly_monotone_function_at_most_one_root",
        dict(cond, derivative_expr="2**x*log(2) + 2"),
        "the equation has at most one real solution")
    # and a non-monotone f is still rejected
    bad("strictly_monotone_function_at_most_one_root",
        {"function_expr": "x**2 - 1", "variable": "x", "interval_lower": "-oo",
         "interval_upper": "oo"}, "the equation has at most one real solution")


def test_integer_valued_rejects_its_own_negation():
    """V4. `'integer' in low` accepts 'f is not integer-valued'."""
    cond = {"variable": "x", "function_expr": "(x**4 + x**3 + x**2 + x)/2",
            "factors": ["x*(x + 1)"], "cofactor": "x**2 + 1"}
    ok("integer_valued_from_consecutive_product_factors", cond,
       "f_C(x) = (x^4 + x^3 + x^2 + x)/2 is an integer for every integer x")
    bad("integer_valued_from_consecutive_product_factors", cond,
        "f_C(x) is not an integer for every integer x")
    # non-consecutive offsets: k! need not divide the product
    bad("integer_valued_from_consecutive_product_factors",
        {"variable": "x", "function_expr": "(x**2 + 2*x)/2",
         "factors": ["x*(x + 2)"], "cofactor": "1"},
        "f(x) is an integer for every integer x")


def test_counterexample_rejects_its_own_negation():
    """V5. `'false' in low` accepts 'the conditional is not false'.
    The most-cited entry this pass touches: 20 saved steps across 7 files."""
    cond = {"witness_assignments": "{p: 3}", "antecedent_holds": "True",
            "consequent_holds": "False"}
    ok("counterexample_refutes_conditional", cond,
       "the conditional is refuted and hence false at the witness p = 3")
    ok("counterexample_refutes_conditional", cond,
       "Option A is refuted: f(2) = 0 is NOT a sufficient condition for the integral to vanish")
    ok("counterexample_refutes_conditional", cond,
       "the implication fails: the consequent does not follow from the antecedent")
    bad("counterexample_refutes_conditional", cond, "the conditional is not false")
    bad("counterexample_refutes_conditional", cond, "the conditional is true")
    # a witness where the consequent HOLDS refutes nothing
    bad("counterexample_refutes_conditional",
        {"witness_assignments": "{p: 3}", "antecedent_holds": "True",
         "consequent_holds": "True"}, "the conditional is false")


# ══════════════════════════════════════════════════════════════════════════
# Continuity of the saved corpus: aliases, demotions, repairs
# ══════════════════════════════════════════════════════════════════════════
def test_every_absorbed_id_still_resolves():
    reg = post_audit_registry()
    th = reg["known_theorems"]
    absorbed = {rec["theorem_id"]: s
                for s, e in th.items()
                for rec in (e.get("absorbed") or [])}
    expected = {t for _s, rows in audit.MERGE.items() for t, _w in rows} | set(audit.GENERALISE)
    missing = expected - set(absorbed)
    assert not missing, f"ids that would stop resolving: {sorted(missing)}"
    for old, survivor in absorbed.items():
        assert old not in th, f"{old} was merged away but is still a live entry"
        resolved, note = verifier.resolve_theorem_alias(old, th)
        assert resolved == survivor, f"{old} resolves to {resolved}, not {survivor}"
        assert note, f"{old} resolved silently; a redirect should be reported"


def test_demoted_ids_bridge_to_their_covering_type():
    reg = post_audit_registry()
    for tid, spec in audit.DEMOTE.items():
        assert tid not in reg["known_theorems"], f"{tid} should have been demoted out"
        assert tid in reg["theorem_demotions"], f"{tid} has no theorem_demotions bridge"
        type_id = reg["theorem_demotions"][tid]["type_id"]
        assert type_id == spec["type_id"]
        assert type_id in reg["types"], f"{tid} was demoted into a HOLE: {type_id} does not exist"
        method = reg["types"][type_id]["verify"]["method"]
        assert method in verifier.STRATEGY_TABLE, f"{type_id}'s method {method} is not implemented"


def test_demoted_reflection_step_keeps_its_verdict():
    """The 3 saved steps citing reflection_in_horizontal_line route through the
    new type with their own condition keys, which is what makes this a
    demotion rather than a removal."""
    ok("reflection_in_horizontal_line",
       {"graph_expr": "-2*(x + 1)**2 + 10", "line_y": "6"},
       "y = 12 - (-2*(x + 1)**2 + 10)")
    bad("reflection_in_horizontal_line",
        {"graph_expr": "-2*(x + 1)**2 + 10", "line_y": "6"},
        "y = 10 - (-2*(x + 1)**2 + 10)")


def test_integrability_guard_rejects_a_singular_integrand():
    """R4. The flag is no longer enough where the integrand is concrete."""
    reg = post_audit_registry()
    for tid in audit.INTEGRABILITY_PATCH:
        assert "_integrable_on" in reg["known_theorems"][tid]["verification"], \
            f"{tid} did not receive the integrability guard"
    # 1/x on [-1, 1]: the flag says integrable, the mathematics says otherwise
    s, _d = run("fundamental_theorem_of_calculus",
                {"function_expr": "1/x", "variable": "x", "lower": "-1", "upper": "1",
                 "antiderivative": "log(x)", "continuous": "True"},
                "Integral(1/x, (x, -1, 1)) = log(1) - log(-1)")
    assert s == "FAIL", f"a singular integrand must be rejected, got {s}"


def test_repaired_entries_still_accept_their_saved_steps():
    """The REPAIR pass edits prose and adds a guard; it must not cost a verdict."""
    ok("definite_integral_linearity",
       {"integrand1": "f(x)", "integrand2": "g(x)", "coeff1": "1", "coeff2": "1",
        "variable": "x", "lower": "0", "upper": "2", "integrable": "True"},
       "Integral(f(x) + g(x), (x, 0, 2)) = Integral(f(x), (x, 0, 2)) + Integral(g(x), (x, 0, 2))")
    ok("fundamental_theorem_of_calculus",
       {"function_expr": "4*x", "variable": "x", "lower": "0", "upper": "1",
        "antiderivative": "2*x**2", "continuous": "True"},
       "Integral(4*x, (x, 0, 1)) = 2")


def test_counts_and_stash_are_what_the_plan_promised():
    base = pre_audit_registry()
    records: list = []
    after = audit.apply_plan(copy.deepcopy(base), records)
    assert len(base["known_theorems"]) == 59, len(base["known_theorems"])
    assert len(after["known_theorems"]) == 48, len(after["known_theorems"])
    assert len(after["types"]) == len(base["types"]) + 2
    # Nothing is lost: every id that leaves is in the stash, verbatim.
    left = set(base["known_theorems"]) - set(after["known_theorems"])
    stashed = {r["id"] for r in records if r["namespace"] == "known_theorems"}
    assert left <= stashed, f"left the registry without being stashed: {sorted(left - stashed)}"
    for r in records:
        assert r["definition"], f"{r['id']} was stashed without its definition"
        assert r["reason"], f"{r['id']} was stashed without a reason"
    # entries that SURVIVE in modified form are stashed too
    assert "intermediate_value_theorem" in stashed
    assert "counterexample_refutes_conditional" in stashed


def test_no_body_regressed_into_a_mechanical_defect():
    reg = post_audit_registry()
    for tid, e in reg["known_theorems"].items():
        b = e.get("verification", "")
        assert b.strip(), f"{tid} has an empty verification body"
        assert "NEEDS_NEW_VERIFICATION" not in b, f"{tid} carries the sentinel body"
        assert "conclusion_claimed" in b or "claimed_result" in b, \
            f"{tid} is claim-blind: a false claim passes exactly as a true one"


def test_the_pass_does_not_bloat_the_annotation_prompt():
    """Every entry is pasted into every future annotation prompt, so body size
    is a running cost, not a one-off. Two ways this pass could have blown it:
    shipping the whole shared prelude with each of 13 authored bodies, and
    writing a body that reads as a dynamic conditions scan -- which makes
    format_theorems_for_prompt paste the WHOLE body in place of its key list.
    """
    pre, post = pre_audit_registry(), post_audit_registry()
    a = len(registry_io.format_theorems_for_prompt(pre, include_verification=False))
    b = len(registry_io.format_theorems_for_prompt(post, include_verification=False))
    assert b - a < 1500, f"annotation theorem block grew by {b - a} chars"

    # No entry this pass authored may fall into the paste-the-whole-body branch.
    dyn = {k for k, v in post["known_theorems"].items()
           if registry_io._scans_conditions_dynamically(v.get("verification", ""))}
    was = {k for k, v in pre["known_theorems"].items()
           if registry_io._scans_conditions_dynamically(v.get("verification", ""))}
    assert not (dyn - was), f"newly scanning conditions dynamically: {sorted(dyn - was)}"

    # And each authored body carries only the helpers it uses.
    for tid, e in post["known_theorems"].items():
        body = e.get("verification", "")
        if "def _S(" not in body:
            continue
        for h in ("_monotone_sense", "_solset", "_relraw", "_norm", "_zs"):
            if f"def {h}(" in body:
                uses = len(re.findall(r"\b%s\b" % h, body))
                assert uses > 1, f"{tid} ships helper {h} without calling it"


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = []
    for n, f in fns:
        try:
            f()
            print(f"  PASS  {n}")
        except AssertionError as e:
            failed.append((n, str(e)))
            print(f"  FAIL  {n}\n          {e}")
        except Exception as e:                       # pragma: no cover
            failed.append((n, f"{type(e).__name__}: {e}"))
            print(f"  ERROR {n}\n          {type(e).__name__}: {e}")
    print(f"\n{len(fns) - len(failed)}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
