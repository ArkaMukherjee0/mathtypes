"""Tests for the CSIR-NET registry audit.

Hard constraint 3 of `prompts/registry_audit.md`: *any verification body you
author is unverified until tested*, against a true instance AND a false one,
through the REAL `verifier.verify_theorem_lookup` rather than a stand-in.

Every body this audit authors is exercised here. For the eight negation-gate
repairs the false instance is the exact string that PASSES the pre-audit gate,
so each of those tests fails against the old registry and passes against the
new one -- which is the only way to show the repair is real:

    'the series does not converge'          p_series_dichotomy
    'the combined series does not converge' convergent_series_linearity
    'the series fails to converge'          leibniz_alternating_series_test
    'the series does not converge'          limit_comparison_test
    'does not converge uniformly on R'      weierstrass_m_test
    'the point does not lie on the circle'  point_circle_position_rule
    'the singularity ... is not essential'  essential_singularity_from_pole_...
    'beta_1 - beta_2 is inestimable'        additive_two_way_anova_estimability

and for the soundness hole the false instance is the one that certified a false
residue:

    side_relations='5=99'  ->  'x**2+1 = 99 (mod 5)'   congruence_polynomial_evaluation

Also covered: the four saved steps that lose their verdicts today (they must
PASS after the pass), the alias round-trip for all six absorbed ids, the
demotion bridge for `transitivity_of_equality`, the CONDITION-KEY round-trip
using the saved steps themselves as fixtures -- aliasing resolves the NAME, the
saved step still passes the old KEYS -- and the whole-corpus replay.

    python -m pytest pipeline/test_registry_audit_csir_v1.py -q
    python -m pipeline.test_registry_audit_csir_v1        # no pytest needed
"""
from __future__ import annotations

import copy
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import audit_registry_csir_v1 as audit  # noqa: E402
from pipeline import config, registry_io, verifier  # noqa: E402

_CACHE: dict = {}

# Once `--apply` has run, the live registry IS the audited one, so applying the
# plan to it again is a no-op and the count assertions below would compare 47
# with 47. The backup the apply writes is the pre-audit state; prefer it when it
# exists, so these tests mean the same thing before and after the write.
PRE_AUDIT_BACKUP = Path(str(audit.REGISTRY_PATH) + ".bak.pre-audit-csir-v1")

# Measured on the pre-audit registry, 2026-09-17.
PRE_AUDIT_BASELINE = {"PASS": 69, "FAIL": 1, "ERROR": 3}
POST_AUDIT_TARGET = {"PASS": 73, "FAIL": 0, "ERROR": 0}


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


def run(theorem: str, conditions, claim: str, reg: dict | None = None):
    """(status, detail) for one apply_theorem step. PASS / FAIL / ERROR."""
    reg = reg if reg is not None else post_audit_registry()
    result, detail = verifier.verify_theorem_lookup(
        {"theorem": theorem, "conditions": conditions, "conclusion_claimed": claim},
        claim, reg)
    return {True: "PASS", False: "FAIL"}.get(result, "ERROR"), (detail or "")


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
def test_absolute_value_rule_union_of_sign_vocabularies():
    # Neither pre-audit entry accepted BOTH of these: absolute_value_rule
    # rejected 'non-negative', absolute_value_sign_rule rejected 'zero'.
    ok("absolute_value_rule", {"expr": "x**2 + 1", "sign": "non-negative"},
       "Abs(x**2 + 1) = x**2 + 1")
    ok("absolute_value_rule", {"expr": "0", "sign": "zero"}, "Abs(0) = 0")
    ok("absolute_value_rule", {"expr": "x - 3", "sign": "negative"}, "Abs(x - 3) = 3 - x")
    ok("absolute_value_rule", {"expr": "x - 3", "sign": "< 0"}, "Abs(x - 3) = 3 - x")
    bad("absolute_value_rule", {"expr": "x - 3", "sign": "negative"}, "Abs(x - 3) = x - 3")
    bad("absolute_value_rule", {"expr": "x**2 + 1", "sign": "non-negative"},
        "Abs(x**2 + 1) = -x**2 - 1")


def test_absolute_value_rule_refutes_a_declared_sign_sympy_can_decide():
    # New: the sign was taken on trust by both pre-audit entries. Where SymPy
    # can decide it, trust is not needed.
    bad("absolute_value_rule", {"expr": "2", "sign": "negative"}, "Abs(2) = -2")
    bad("absolute_value_rule", {"expr": "x**2 + 1", "sign": "negative"},
        "Abs(x**2 + 1) = -x**2 - 1")


def test_absolute_value_rule_witness_shape_reconnects_the_dangling_id():
    # The shape absolute_value_of_negative_real used -- an id cited by a saved
    # step and defined in no registry and no stash.
    ok("absolute_value_of_negative_real",
       {"expr": "-R**n + 1", "witness": "R**n - 1",
        "w_positive": "R > 1 given and n a positive integer"},
       "Abs(-R**n + 1) = R**n - 1")
    bad("absolute_value_of_negative_real",
        {"expr": "-R**n + 1", "witness": "R**n - 1"}, "Abs(-R**n + 1) = 1 - R**n")


def test_characteristic_polynomial_invariants_all_three_shapes():
    # The 2x2 reading (the absorbed characteristic_polynomial_2x2's own step)
    ok("characteristic_polynomial_invariants", {"trace": "3", "det": "1"},
       "x**2 - 3*x + 1 = 0")
    bad("characteristic_polynomial_invariants", {"trace": "3", "det": "1"},
        "x**2 + 3*x + 1 = 0")
    # The trace reading, on the claim shape that ERRORed before: sympify builds
    # SymPy's Trace, which raises on a non-matrix.
    ok("characteristic_polynomial_invariants",
       {"eigenvalues": "[(7 + 3*sqrt(5))/2, (7 - 3*sqrt(5))/2]"},
       "trace(A^2) = (7 + 3*sqrt(5))/2 + (7 - 3*sqrt(5))/2")
    bad("characteristic_polynomial_invariants", {"eigenvalues": "[2, 3]"}, "trace(A) = 6")
    # The determinant reading, which neither absorbed entry could state.
    ok("characteristic_polynomial_invariants", {"eigenvalues": "[2, 3]"}, "det(A) = 6")
    # The full polynomial from a matrix, which neither could state either.
    ok("characteristic_polynomial_invariants",
       {"matrix": "[[3, -2], [2, -1]]"}, "x**2 - 2*x + 1 = 0")
    ok("characteristic_polynomial_invariants",
       {"matrix": "[[1, 0, 0], [0, 2, 0], [0, 0, 3]]"},
       "x**3 - 6*x**2 + 11*x - 6 = 0")


def test_characteristic_polynomial_invariants_closes_the_one_side_hole():
    # 'x = 5' PASSED the absorbed trace_equals_sum_of_eigenvalues for [2, 3]:
    # nothing checked that the other side was a trace at all.
    bad("trace_equals_sum_of_eigenvalues", {"eigenvalues": "[2, 3]"}, "x = 5")
    ok("trace_equals_sum_of_eigenvalues", {"eigenvalues": "[2, 3]"}, "trace(A) = 5")


def test_characteristic_polynomial_invariants_order_hypothesis_can_now_fail():
    # The hypothesis characteristic_polynomial_2x2 DOCUMENTED and never checked:
    # trace and det alone do not determine a cubic characteristic polynomial.
    s, d = run("characteristic_polynomial_invariants", {"trace": "6", "det": "6"},
               "x**3 - 6*x**2 + 11*x - 6 = 0")
    assert s == "FAIL" and "order 2" in d, d
    # ... and an incomplete spectrum is refused rather than silently believed.
    s, d = run("characteristic_polynomial_invariants",
               {"matrix": "[[1, 0, 0], [0, 2, 0], [0, 0, 3]]", "eigenvalues": "[1, 2]"},
               "trace(A) = 3")
    assert s == "FAIL" and "COMPLETE" in d, d


# ══════════════════════════════════════════════════════════════════════════
# GENERALISE
# ══════════════════════════════════════════════════════════════════════════
def test_p_series_dichotomy_covers_the_branch_the_old_entry_refused():
    ok("p_series_dichotomy", {"p": "2", "term": "1/n**2"}, "the series converges")
    ok("p_series_dichotomy", {"p": "3/2", "term": "1/n**(3/2)"},
       "The series Sum(n**(-3/2), (n, 1, oo)) is convergent")
    # FAILED on the pre-audit entry, on correct mathematics.
    ok("p_series_dichotomy", {"p": "1/2", "term": "1/n**(1/2)"}, "the series diverges")
    ok("p_series_dichotomy", {"p": "1", "term": "1/n"},
       "the harmonic series diverges")
    bad("p_series_dichotomy", {"p": "1/2", "term": "1/n**(1/2)"}, "the series converges")
    bad("p_series_dichotomy", {"p": "2", "term": "1/n**2"}, "the series diverges")


def test_p_series_dichotomy_rejects_the_claims_own_negation():
    # PASSES on the pre-audit registry: 'converg' is a substring of its negation.
    bad("p_series_dichotomy", {"p": "2", "term": "1/n**2"},
        "the series does not converge")
    bad("p_series_dichotomy", {"p": "2", "term": "1/n**2"},
        "the series fails to converge")
    bad("p_series_dichotomy", {"p": "2", "term": "1/n**2"},
        "the series is non-convergent")


def test_p_series_dichotomy_refuses_an_undecidable_exponent():
    s, d = run("p_series_dichotomy", {"p": "a"}, "the series converges")
    assert s == "FAIL" and "undecidable" in d, d


def test_convergent_series_linearity_covers_the_scalar_multiple():
    # Has no home on the pre-audit entry: it asserts sum_term == term1 + term2.
    ok("convergent_series_linearity",
       {"term1": "1/n**2", "a": "3", "sum_term": "3/n**2"}, "the series converges")
    ok("convergent_series_linearity",
       {"term1": "1/n**2", "term2": "1/n**3", "a": "2", "b": "-5",
        "sum_term": "2/n**2 - 5/n**3"}, "the series converges")
    # The saved step's shape, a = b = 1.
    ok("convergent_series_linearity",
       {"term1": "(-1)**n/n", "term2": "1/n**(3/2)",
        "sum_term": "((-1)**n*sqrt(n) + 1)/n**(3/2)"},
       "The series Sum(((-1)**n*sqrt(n) + 1)/n**(3/2), (n, 1, oo)) is convergent")
    bad("convergent_series_linearity",
        {"term1": "1/n**2", "a": "3", "sum_term": "4/n**2"}, "the series converges")
    bad("convergent_series_linearity",
        {"term1": "1/n", "term2": "-1/n", "sum_term": "0"}, "the series converges")
    bad("convergent_series_linearity",
        {"term1": "1/n**2", "a": "3", "sum_term": "3/n**2"},
        "the combined series does not converge")


def test_delta_method_covers_a_nonlinear_transform():
    # The affine case the absorbed entry held, in its saved step's shape.
    ok("delta_method",
       {"estimator": "T2", "asymptotic_mean": "theta + 1/sqrt(2)",
        "asymptotic_variance": "3/(8*n)", "a": "1", "b": "-1/sqrt(2)",
        "transformed_estimator": "T2 - 1/sqrt(2)"},
       "Eq(center(T2 - 1/sqrt(2)), theta)")
    ok("delta_method",
       {"estimator": "T", "asymptotic_mean": "mu", "asymptotic_variance": "v",
        "a": "3", "b": "1", "transformed_estimator": "3*T + 1"},
       "Eq(asymptotic_variance(3*T + 1), 9*v)")
    # The generalisation: g(t) = t**2 has g'(mu) = 2*mu, so the asymptotic
    # variance is 4*mu**2*v. No pre-audit entry could state this.
    ok("delta_method",
       {"estimator": "T", "asymptotic_mean": "mu", "asymptotic_variance": "v",
        "transform": "t**2", "transformed_estimator": "T**2"},
       "Eq(asymptotic_variance(T**2), 4*mu**2*v)")
    ok("delta_method",
       {"estimator": "T", "asymptotic_mean": "mu", "asymptotic_variance": "v",
        "transform": "t**2", "transformed_estimator": "T**2"},
       "Eq(center(T**2), mu**2)")
    bad("delta_method",
        {"estimator": "T", "asymptotic_mean": "mu", "asymptotic_variance": "v",
         "transform": "t**2", "transformed_estimator": "T**2"},
        "Eq(asymptotic_variance(T**2), 2*mu*v)")


def test_delta_method_derivative_hypothesis_can_fail():
    # g'(mu) = 0 is the generalisation of the absorbed entry's a != 0.
    s, d = run("delta_method",
               {"estimator": "T", "asymptotic_mean": "0", "asymptotic_variance": "v",
                "transform": "t**2", "transformed_estimator": "T**2"},
               "Eq(asymptotic_variance(T**2), 0)")
    assert s == "FAIL" and "g'(mu) = 0" in d, d
    bad("delta_method",
        {"estimator": "T", "asymptotic_mean": "mu", "asymptotic_variance": "v",
         "a": "0", "b": "1", "transformed_estimator": "1"},
        "Eq(center(1), 1)")


def test_quantile_of_continuous_distribution_covers_every_order():
    # The saved median step.
    ok("quantile_of_continuous_distribution",
       {"density": "(n+1)*p**n", "support": "(0, 1)"}, "median = 2**(-1/(n+1))")
    ok("quantile_of_continuous_distribution",
       {"density": "1", "support": "(0, 1)", "variable": "x"}, "m = 1/2")
    # FAILS on the pre-audit entry, on correct mathematics: it can only say 1/2.
    ok("quantile_of_continuous_distribution",
       {"density": "1", "support": "(0, 1)", "variable": "x", "quantile_order": "1/4"},
       "q = 1/4")
    ok("quantile_of_continuous_distribution",
       {"density": "2*x", "support": "(0, 1)", "variable": "x", "quantile_order": "1/4"},
       "q = 1/2")
    bad("quantile_of_continuous_distribution",
        {"density": "1", "support": "(0, 1)", "variable": "x", "quantile_order": "1/4"},
        "q = 1/2")
    bad("quantile_of_continuous_distribution",
        {"density": "(n+1)*p**n", "support": "(0, 1)"}, "median = 1/2")


def test_quantile_rejects_a_non_density_and_a_bad_order():
    s, d = run("quantile_of_continuous_distribution",
               {"density": "2", "support": "(0, 1)", "variable": "x"}, "m = 1/4")
    assert s == "FAIL" and "integrate to 1" in d, d
    s, d = run("quantile_of_continuous_distribution",
               {"density": "1", "support": "(0, 1)", "variable": "x",
                "quantile_order": "2"}, "q = 1/2")
    assert s == "FAIL" and "strictly between 0 and 1" in d, d


# ══════════════════════════════════════════════════════════════════════════
# DEMOTE: transitivity_of_equality -> the chain_equations type
# ══════════════════════════════════════════════════════════════════════════
def test_chain_equations_type_exists_and_is_dispatchable():
    reg = post_audit_registry()
    assert "chain_equations" in reg["types"], "the covering type must be WRITTEN, not assumed"
    method = reg["types"]["chain_equations"]["verify"]["method"]
    assert method in verifier.STRATEGY_TABLE, \
        f"'{method}' is not in verifier.STRATEGY_TABLE -- that is demoting into a hole"
    assert "transitivity_of_equality" in reg["theorem_demotions"]
    assert "transitivity_of_equality" not in reg["known_theorems"]


def test_demotion_bridge_keeps_the_saved_steps_verdicts():
    # All four saved CSIR shapes, through the theorem id they still cite.
    ok("transitivity_of_equality",
       {"eq1": "Linf = Utail", "eq2": "Utail = Scof"}, "Linf = Scof")
    ok("transitivity_of_equality",
       {"eq1": "Eq((G + I)**5, G**5 + I)", "eq2": "Eq(G**5 + I, G + I)"},
       "Eq((G + I)**5, G + I)")
    ok("transitivity_of_equality",
       {"eq1": "Eq((x/4 - y)**2, s**2)", "eq2": "Eq(z, s**2)"},
       "Eq(z, (x/4 - y)**2)")
    ok("transitivity_of_equality",
       {"eq1": "trA2 = (7 + 3*sqrt(5))/2 + (7 - 3*sqrt(5))/2",
        "eq2": "(7 + 3*sqrt(5))/2 + (7 - 3*sqrt(5))/2 = 7"}, "trA2 = 7")


def test_chain_equations_can_fail():
    # A broken chain, and a claim about the wrong endpoints.
    bad("transitivity_of_equality", {"eq1": "a = b", "eq2": "c = d"}, "a = d")
    bad("transitivity_of_equality", {"eq1": "a = b", "eq2": "b = c"}, "a = d")
    bad("transitivity_of_equality", {"eq1": "a = b", "eq2": "b = c"}, "a = b + 1")


# ══════════════════════════════════════════════════════════════════════════
# REPAIR
# ══════════════════════════════════════════════════════════════════════════
def test_cayley_hamilton_stops_reading_I_as_the_imaginary_unit():
    # The saved step. FAILS on the pre-audit registry, on correct mathematics.
    ok("cayley_hamilton_theorem",
       {"matrix": "Matrix([[3, -2], [2, -1]])", "char_poly": "(x - 1)**2", "variable": "x"},
       "(A - I)**2 = 0")
    bad("cayley_hamilton_theorem",
        {"matrix": "Matrix([[3, -2], [2, -1]])", "char_poly": "(x - 1)**2", "variable": "x"},
        "(A - 2*I)**2 = 0")
    # A char_poly that is not the characteristic polynomial.
    s, d = run("cayley_hamilton_theorem",
               {"matrix": "Matrix([[3, -2], [2, -1]])", "char_poly": "(x - 2)**2"},
               "(A - 2*I)**2 = 0")
    assert s == "FAIL" and "det(x*I - A)" in d, d


def test_zero_derivative_accepts_the_key_its_own_step_passes():
    # ERRORs (KeyError) on the pre-audit registry.
    ok("zero_derivative_implies_constant",
       {"function": "exp(x)*Derivative(y(x), x)/sqrt(1 + Derivative(y(x), x)**2)",
        "interval": "Interval(0, 1)",
        "derivative_expr": "Derivative(exp(x)*Derivative(y(x), x)/sqrt(1 + Derivative(y(x), x)**2), x)"},
       "exp(x)*Derivative(y(x), x)/sqrt(1 + Derivative(y(x), x)**2) = C")
    # The documented spelling still works.
    ok("zero_derivative_implies_constant",
       {"function": "g(x)", "interval": "Interval(0, 1)",
        "derivative_equation": "Eq(Derivative(g(x), x), 0)"}, "g(x) = C")
    bad("zero_derivative_implies_constant",
        {"function": "g(x)", "interval": "Interval(0, 1)",
         "derivative_equation": "Eq(Derivative(g(x), x), 0)"}, "g(x) = x")


def test_zero_derivative_still_needs_a_connected_domain():
    s, d = run("zero_derivative_implies_constant",
               {"function": "g(x)", "interval": "Union(Interval(0, 1), Interval(2, 3))",
                "derivative_equation": "Eq(Derivative(g(x), x), 0)"}, "g(x) = C")
    assert s == "FAIL" and "INTERVAL" in d, d


def test_complex_exp_accepts_a_shifted_parametrisation_of_the_same_kernel():
    # REJECTED on the pre-audit registry, on correct mathematics.
    ok("complex_exp_one_solutions", {"w": "z", "equation": "Eq(exp(z), 1)"},
       "Eq(z, 2*pi*I*n + 2*pi*I)")
    ok("complex_exp_one_solutions", {"w": "z", "equation": "Eq(exp(z), 1)"},
       "Eq(z, 2*pi*I*n - 4*pi*I)")
    ok("complex_exp_one_solutions", {"w": "z", "equation": "Eq(exp(z), 1)"},
       "Eq(z, 2*pi*I*n)")
    # The saved step.
    ok("complex_exp_one_solutions",
       {"w": "1/(z + I)", "equation": "Eq(exp(1/(z + I)), 1)"},
       "Eq(1/(z + I), 2*n*pi*I)")
    # Still false: a half-kernel, and an intercept outside the kernel.
    bad("complex_exp_one_solutions", {"w": "z", "equation": "Eq(exp(z), 1)"},
        "Eq(z, pi*I*n)")
    bad("complex_exp_one_solutions", {"w": "z", "equation": "Eq(exp(z), 1)"},
        "Eq(z, 2*pi*I*n + pi*I)")


def test_polynomial_division_accepts_a_concrete_remainder():
    # REJECTED on the pre-audit registry: solve(eqs, [], dict=True) returns [].
    ok("polynomial_division_algorithm",
       {"dividend": "x**3 + 1", "divisor": "x - 1", "remainder_form": "2", "var": "x"},
       "x**3 + 1 = (x - 1)*q(x) + 2")
    bad("polynomial_division_algorithm",
        {"dividend": "x**3 + 1", "divisor": "x - 1", "remainder_form": "3", "var": "x"},
        "x**3 + 1 = (x - 1)*q(x) + 3")
    # The saved step's parametrised form still works.
    ok("polynomial_division_algorithm",
       {"dividend": "x**20", "divisor": "(x - 1)**2", "remainder_form": "a*x + b",
        "var": "x"}, "x**20 = (x - 1)**2*q(x) + a*x + b")


def test_cf_of_sum_covers_the_general_independent_case():
    # REFUSED on the pre-audit registry, which asserts 'cf_each' in conditions
    # while its conditions advertise the general product.
    ok("cf_of_sum_of_independent_rvs",
       {"cfs": "[exp(-t**2/2), exp(-t**2)]", "n": "2"},
       "phi_Z = exp(-t**2/2)*exp(-t**2)")
    # The i.i.d. shortcut, in the saved step's shape.
    ok("cf_of_sum_of_independent_rvs",
       {"cf_each": "(p/(1-(1-p)*exp(I*t)))**r", "n": "n"},
       "phi_Z = ((p/(1-(1-p)*exp(I*t)))**r)**n")
    bad("cf_of_sum_of_independent_rvs", {"cf_each": "exp(-t**2/2)", "n": "3"},
        "phi_Z = exp(-t**2/2)**2")
    # The one-side rule: the non-value side must be an opaque LABEL.
    s, d = run("cf_of_sum_of_independent_rvs",
               {"cf_each": "exp(-t**2/2)", "n": "2"}, "t + 1 = exp(-t**2/2)**2")
    assert s == "FAIL" and "opaque label" in d, d


# ══════════════════════════════════════════════════════════════════════════
# REVERIFY -- every false instance below PASSES the pre-audit registry
# ══════════════════════════════════════════════════════════════════════════
def test_congruence_side_relations_cannot_manufacture_a_residue():
    # THE soundness hole. PASSES today.
    bad("congruence_polynomial_evaluation",
        {"modulus": "5", "polynomial": "x**2 + 1", "congruences": "x=2",
         "side_relations": "5=99", "claimed_residue": "99"},
        "x**2+1 = 99 (mod 5)")
    # A relation about symbols the polynomial does not contain is refused too.
    bad("congruence_polynomial_evaluation",
        {"modulus": "5", "polynomial": "x**2 + 1", "congruences": "x=2",
         "side_relations": "w=99", "claimed_residue": "99"},
        "x**2+1 = 99 (mod 5)")
    # The honest instance still verifies.
    ok("congruence_polynomial_evaluation",
       {"modulus": "5", "polynomial": "x**2 + 1", "congruences": "x=2",
        "claimed_residue": "5"}, "x**2+1 = 5 (mod 5)")
    # And so does the legitimate use in the saved corpus: a determinant
    # relation discharged by a prior step, used to REDUCE rather than rewrite.
    ok("congruence_polynomial_evaluation",
       {"modulus": "p", "polynomial": "(a1*a2 + b1*c2)*d1 - (a1*b2 + b1*d2)*c1",
        "congruences": "a2=1,b2=0,c2=0,d2=1", "side_relations": "a1*d1 - b1*c1=1",
        "claimed_residue": "1"},
       "(a1*a2 + b1*c2)*d1 - (a1*b2 + b1*d2)*c1 = 1 (mod p)")
    bad("congruence_polynomial_evaluation",
        {"modulus": "p", "polynomial": "(a1*a2 + b1*c2)*d1 - (a1*b2 + b1*d2)*c1",
         "congruences": "a2=1,b2=0,c2=0,d2=1", "side_relations": "a1*d1 - b1*c1=1",
         "claimed_residue": "2"},
        "(a1*a2 + b1*c2)*d1 - (a1*b2 + b1*d2)*c1 = 2 (mod p)")


def test_leibniz_rejects_its_own_negation():
    ok("leibniz_alternating_series_test", {"b_n": "1/sqrt(n)", "term": "(-1)**n/sqrt(n)"},
       "The series Sum((-1)**n/sqrt(n), (n, 1, oo)) is convergent")
    bad("leibniz_alternating_series_test", {"b_n": "1/n", "term": "(-1)**n/n"},
        "the series fails to converge")
    bad("leibniz_alternating_series_test", {"b_n": "1/n", "term": "(-1)**n/n"},
        "the series does not converge")


def test_limit_comparison_rejects_its_own_negation_in_both_branches():
    ok("limit_comparison_test",
       {"term": "1/n**log(n)", "majorant": "1/n**2", "var": "n",
        "majorant_convergent": "True"}, "Sum(1/n**log(n), (n, 1, oo)) converges")
    bad("limit_comparison_test",
        {"term": "1/n**log(n)", "majorant": "1/n**2", "var": "n",
         "majorant_convergent": "True"}, "the series does not converge")
    # The divergence branch: with a divergent minorant, a convergence claim fails.
    ok("limit_comparison_test",
       {"term": "1/(n + 1)", "majorant": "1/n", "var": "n",
        "majorant_convergent": "False"}, "the series diverges")
    bad("limit_comparison_test",
        {"term": "1/(n + 1)", "majorant": "1/n", "var": "n",
         "majorant_convergent": "False"}, "the series converges")


def test_weierstrass_rejects_its_own_negation():
    ok("weierstrass_m_test",
       {"term": "(-1)**n*sin(n*x)/n**log(n)", "majorant": "1/n**log(n)",
        "domain_variables": "x", "majorant_convergent": "True"},
       "Sum((-1)**n*sin(n*x)/n**log(n), (n, 1, oo)) converges uniformly for all x in R")
    bad("weierstrass_m_test",
        {"term": "(-1)**n*sin(n*x)/n**log(n)", "majorant": "1/n**log(n)",
         "domain_variables": "x", "majorant_convergent": "True"},
        "the series does not converge uniformly on R")


def test_point_circle_rejects_its_own_negation():
    # PASSES today, at d = r, which is exactly when the claim is false.
    bad("point_circle_position_rule", {"distance": "5", "radius": "5"},
        "the point does not lie on the circle")
    ok("point_circle_position_rule", {"distance": "5", "radius": "5"},
       "the point lies on the circle")
    # Every saved shape, including the bare one-word claims.
    ok("point_circle_position_rule", {"distance": "0", "radius": "1"},
       "the point z = 1 is inside the circle |z - 1| = 1")
    ok("point_circle_position_rule", {"distance": "sqrt(3)", "radius": "1"},
       "the point z = -1/2 + sqrt(3)*I/2 is outside the circle |z - 1| = 1")
    ok("point_circle_position_rule", {"distance": "0", "radius": "1/2"}, "inside")
    ok("point_circle_position_rule", {"distance": "2", "radius": "1/2"}, "outside")
    bad("point_circle_position_rule", {"distance": "2", "radius": "1/2"}, "inside")
    # An undecidable comparison is refused, not skipped.
    s, d = run("point_circle_position_rule", {"distance": "a", "radius": "b"}, "inside")
    assert s == "FAIL" and "undecidable" in d, d


def test_essential_singularity_rejects_its_own_negation():
    ok("essential_singularity_from_pole_in_exponent",
       {"f": "exp(1/(z + I)) - 1", "g": "1/(z + I)", "z0": "-I"},
       "f has an essential singularity at z = -I")
    bad("essential_singularity_from_pole_in_exponent",
        {"f": "exp(1/z)", "g": "1/z", "z0": "0"},
        "the singularity at 0 is not essential")
    bad("essential_singularity_from_pole_in_exponent",
        {"f": "exp(1/z)", "g": "1/z", "z0": "0"},
        "the singularity at 0 is inessential")
    bad("essential_singularity_from_pole_in_exponent",
        {"f": "exp(1/z)", "g": "1/z", "z0": "0"},
        "the singularity at 0 is removable")


def test_anova_estimability_rejects_inestimable():
    # 'estimable' is a plain substring of 'inestimable'; this PASSES today.
    bad("additive_two_way_anova_estimability",
        {"alpha_coeff": "0", "beta_coeffs": "1,-1", "gamma_coeffs": "0"},
        "beta_1 - beta_2 is inestimable")
    # Every saved shape.
    ok("additive_two_way_anova_estimability",
       {"alpha_coeff": "0", "beta_coeffs": "1,-1", "gamma_coeffs": "0"},
       "beta_1 - beta_2 is estimable")
    ok("additive_two_way_anova_estimability",
       {"alpha_coeff": "0", "beta_coeffs": "1", "gamma_coeffs": "0"},
       "beta_1 is not estimable")
    ok("additive_two_way_anova_estimability",
       {"alpha_coeff": "0", "beta_coeffs": "1", "gamma_coeffs": "1"},
       "beta_1 + gamma_2 is not estimable")
    bad("additive_two_way_anova_estimability",
        {"alpha_coeff": "0", "beta_coeffs": "1", "gamma_coeffs": "0"},
        "beta_1 is estimable")


# ══════════════════════════════════════════════════════════════════════════
# Aliasing, contracts and the corpus
# ══════════════════════════════════════════════════════════════════════════
def test_every_absorbed_id_still_resolves():
    reg = post_audit_registry()
    retired = {t for _s, pairs in audit.MERGE.items() for t, _w in pairs}
    retired |= set(audit.GENERALISE)
    for tid in sorted(retired):
        assert tid not in reg["known_theorems"], f"{tid} should have been retired"
        survivor, note = verifier.resolve_theorem_alias(tid, reg["known_theorems"])
        assert survivor, f"{tid} does not resolve to a survivor ({note})"


def test_no_body_is_claim_blind_or_dead():
    reg = post_audit_registry()
    for tid, entry in reg["known_theorems"].items():
        body = entry.get("verification", "")
        assert body and body != "NEEDS_NEW_VERIFICATION", f"{tid} has no executable body"
        assert "conclusion_claimed" in body or "claimed_result" in body, \
            f"{tid} never references the claim -- a false claim passes as a true one does"
        assert "assert True" not in body, f"{tid} has a tautological assertion"


def test_repaired_bodies_advertise_no_phantom_condition_keys():
    """A prose gate is self-propagating: registry_io.theorem_input_names
    advertises every identifier-shaped string literal in a body that touches
    `conditions` as a candidate key, so `p_series_convergence`'s gate put
    'converg' and 'diverg' into the contract the annotator is shown -- and the
    annotator supplied them, in two different saved steps."""
    before = registry_io.theorem_input_names(
        pre_audit_registry()["known_theorems"]["p_series_convergence"]["verification"])
    assert "converg" in before and "diverg" in before, \
        "the pre-audit contract should show the phantom keys this test is about"
    after = registry_io.theorem_input_names(
        post_audit_registry()["known_theorems"]["p_series_dichotomy"]["verification"])
    assert "converg" not in after and "diverg" not in after, \
        f"the repaired body still advertises a phantom key: {after}"


def test_every_registry_can_render_its_prompt_blocks():
    """Found while measuring this audit's prompt cost, and not part of its plan.

    `drain_verify_method_staging` promoted `rewrite_inequality` into
    registries/csir_net.json carrying its STAGED signature -- the string
    '(inequality: Relational, target_form: String) -> Relational' -- rather than
    the {inputs, output} dict every other type uses. `format_registry_for_prompt`
    does `sig.get("inputs")`, so it raised AttributeError, and orchestrator.py
    builds EVERY annotation prompt with that call: the csir_net session could not
    render a type block at all, and it was the only registry the type landed in.
    A prompt block that cannot be built is worth a test of its own.
    """
    import glob as _glob
    paths = [p for p in _glob.glob(str(config.BASE_DIR / "registries" / "*.json"))
             if ".bak" not in p and ".stash" not in p]
    paths.append(str(config.BASE_DIR / "registry.json"))
    for path in paths:
        reg = registry_io.load_registry(Path(path))
        bad = [k for k, v in reg.get("types", {}).items()
               if not isinstance(v.get("signature"), dict)]
        assert not bad, f"{os.path.basename(path)}: non-dict signature on {bad}"
        assert registry_io.format_registry_for_prompt(reg)
        assert registry_io.format_theorems_for_prompt(reg, include_verification=False)


def _replay(registry):
    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    rows = []
    root = config.BASE_DIR / "type_annotations" / audit.ANNOTATION_SCOPE
    for path in sorted(glob.glob(str(root / "*.json"))):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for i, step in enumerate(data.get("solution_steps") or []):
            if step.get("type_id") != "apply_theorem":
                continue
            res, detail = verifier.verify_theorem_lookup(
                step.get("inputs") or {}, step.get("claimed_result"), registry)
            st = {True: "PASS", False: "FAIL", None: "ERROR"}[res]
            counts[st] += 1
            if st != "PASS":
                rows.append((st, (step.get("inputs") or {}).get("theorem"),
                             os.path.basename(path), i, (detail or "")[:160]))
    return counts, rows


def test_pre_audit_baseline_is_what_the_plan_claims():
    counts, _ = _replay(pre_audit_registry())
    assert counts == PRE_AUDIT_BASELINE, counts


def test_saved_corpus_after_the_audit():
    """The condition-key round trip, on the real fixtures. Aliasing resolves the
    NAME; the saved step still passes the OLD KEYS, and a survivor that does not
    accept them turns a PASS into an ERROR silently."""
    counts, rows = _replay(post_audit_registry())
    detail = "\n".join(f"  {s} {t} {f}#{i}: {d}" for s, t, f, i, d in rows)
    assert counts == POST_AUDIT_TARGET, f"{counts}\n{detail}"


def main() -> int:
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    bad_ = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  ok   {name}")
        except AssertionError as e:
            bad_ += 1
            print(f"  FAIL {name}\n       {e}")
        except Exception as e:                                   # noqa: BLE001
            bad_ += 1
            print(f"  ERR  {name}\n       {type(e).__name__}: {e}")
    print(f"\n{len(fns) - bad_}/{len(fns)} passed")
    return 1 if bad_ else 0


if __name__ == "__main__":
    raise SystemExit(main())
