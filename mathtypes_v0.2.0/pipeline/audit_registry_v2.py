"""Second registry-level audit: merge, demote, generalise, repair, reverify.

The first pass (`consolidate_theorem_strata.py`, 2026-09-14) restratified the
theorem namespace and removed 17 entries. This pass is the follow-up called for
by `prompts/registry_audit.md`, and it works under the precedence rule that
prompt now carries:

    MERGE first, DEMOTE second, remove only as a last resort.

Salvage beats deletion, so an entry that can be folded into a general statement
is folded, an entry that is really an operation is moved to `types` (and the
covering type is WRITTEN, not assumed), and exactly one entry in this pass is
removed outright, on a concrete defect.

What the mechanical sweep turned up, and what is fixed here:

  * 15 of 90 verification bodies never referenced the claim at all, so a false
    conclusion passed exactly as a true one did. Four more always raised, and
    so had never verified anything since the day they landed.

  * 49 `sympy.Eq(...)` call sites across 44 entries omitted `evaluate=False`.
    SymPy collapses `Eq(5, 5)` to `BooleanTrue` and `Eq(5, 6)` to
    `BooleanFalse` before the body's own `isinstance(C, sympy.Equality)` guard
    runs, so a claim between two literal numbers was rejected as "not an
    equation" no matter whether it was right. That silently broke every
    numeric-only conclusion in the registry -- `continuity_at_point_...` could
    not verify `5 = 5`. This is patched registry-wide, mechanically, including
    on entries left otherwise untouched.

  * `factor_theorem` accepted "(x-1) is a factor of x**2+1". Its body asserted
    `P.subs(v, r) == remainder(P, v - r)`, which is a tautology for every
    polynomial, and its own comment conceded it declined to check `P(r) = 0`.

Nothing is deleted. Every entry this pass touches -- including ones that
survive in repaired form -- is written VERBATIM to `registry_stash.json`
first, in the same append-only shape `quarantine_eval_sourced.py` uses, so any
decision here is reversible without archaeology.

    python -m pipeline.audit_registry_v2              # dry run, writes nothing
    python -m pipeline.audit_registry_v2 --apply      # backs up, then writes
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import socket
import sqlite3
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config, registry_io  # noqa: E402

CONSOLE_PORT = 8420

# ── shared parsing preamble ───────────────────────────────────────────────
# Every body below that has to read an expression out of a claim uses these.
# `sympify` runs the string through Python's parser, so a prose fragment like
# 'the tangent at P is 2*y' comes back as a bool from the `is` operator rather
# than raising; and a claim often arrives wrapped in prose. Peeling words off
# the outside until what remains is a genuine expression means WORDING never
# decides whether the mathematics gets checked -- which is the failure mode
# that let the prose-gated bodies through in the first place.
PRELUDE = r"""
def _as_expr(t):
    v = sympy.sympify(t)
    # NB Symbol subclasses Boolean in SymPy, so name the concrete results.
    if isinstance(v, (bool, sympy.logic.boolalg.BooleanTrue, sympy.logic.boolalg.BooleanFalse)):
        raise ValueError('parsed to a boolean, not an expression')
    if isinstance(v, sympy.core.relational.Relational):
        raise ValueError('parsed to a relation, not an expression')
    if not isinstance(v, sympy.Expr):
        # S, E, I, N, O and Q resolve to SymPy singletons; when a claim uses
        # one as a variable name, take it as a symbol.
        if isinstance(t, str) and t.strip().isidentifier():
            return sympy.Symbol(t.strip())
        raise ValueError('parsed to %s, not an expression' % type(v).__name__)
    return v
def _side_expr(text):
    t = str(text).strip().rstrip('.,;')
    for _ in range(12):
        if not t:
            break
        try:
            return _as_expr(t)
        except Exception:
            pass
        parts = t.split(None, 1)
        if len(parts) < 2:
            break
        t = parts[1]
    t = str(text).strip().rstrip('.,;')
    for _ in range(12):
        if not t:
            break
        try:
            return _as_expr(t)
        except Exception:
            pass
        parts = t.rsplit(None, 1)
        if len(parts) < 2:
            break
        t = parts[0]
    raise ValueError('could not parse an expression out of %r' % (text,))
def _realify(e):
    # Abs(a)**2 only collapses to a**2 once a is known real, and every
    # quantity these theorems talk about is real.
    return e.subs({s: sympy.Symbol(s.name, real=True) for s in e.free_symbols})
def _sides(s):
    s = str(s).replace('^', '**').strip()
    if s.startswith('Eq('):
        e = sympy.sympify(s)
        return e.lhs, e.rhs
    assert '=' in s, 'expected an equation, got %r' % (s,)
    l, _sep, r = s.rpartition('=')
    def _try(txt):
        try:
            return _side_expr(txt)
        except Exception:
            return None
    return _try(l), _try(r)
"""


def _body(src: str) -> str:
    return ("import sympy" + PRELUDE + src).strip()


# ══════════════════════════════════════════════════════════════════════════
# 1. MERGE -- highest precedence. Survivor keeps the general statement.
# ══════════════════════════════════════════════════════════════════════════
MERGE = {
    "remainder_theorem": [
        ("factor_theorem",
         "The factor theorem is the R = 0 case of the remainder theorem, and "
         "factor_theorem's own body already verified the REMAINDER identity "
         "while its comment conceded it declined to assert P(r) = 0 -- which "
         "is why it accepted '(x-1) is a factor of x**2+1'. The survivor "
         "states both, and the factor case is checked as the biconditional it "
         "is."),
    ],
    "exponential_log_inverse": [
        ("logarithmic_to_exponential_form",
         "b**v = N and log_b(v) = c are the two readings of one biconditional: "
         "for b > 0, b != 1 the maps x |-> b**x and log_b are mutually "
         "inverse. Two entries stated one equivalence in opposite directions."),
    ],
    "discriminant_sign_rule": [
        ("repeated_root_zero_discriminant",
         "'exactly one root implies D = 0' is the D = 0 branch of the "
         "discriminant sign rule, restated as its own theorem."),
    ],
    "pythagorean_theorem": [
        ("pythagorean_converse",
         "As registry statements these are one biconditional: the triangle is "
         "right-angled, with the right angle opposite the longest side, "
         "exactly when c^2 = a^2 + b^2. That the converse needs its own PROOF "
         "is a fact about proofs, not about the statement. The converse's body "
         "was also claim-blind -- it accepted 'not a right triangle' for "
         "(3, 4, 5)."),
    ],
    "finite_additivity_disjoint_events": [
        ("probability_complement_rule",
         "P(A) = 1 - P(A^c) is finite additivity on the disjoint pair "
         "{A, A^c} together with P(omega) = 1 -- a one-line corollary of the "
         "entry it now lives in."),
    ],
    "strictly_convex_function_below_chord": [
        ("trapezium_rule_concavity_criterion",
         "The trapezium rule overestimates on a convex arc precisely BECAUSE "
         "the chord lies above the curve; the criterion is this entry "
         "integrated. Its body also established the sign of f'' by sampling "
         "three points, which cannot establish a sign on an interval; the "
         "survivor solves for it."),
    ],
    "conic_polar_line_T_form": [
        ("chord_of_contact_T_zero",
         "The chord of contact from an external point is the polar T = 0 of "
         "that point."),
        ("parabola_tangent_at_point",
         "yy1 = 2a(x + x1) is the polar T = 0 at a point of the parabola."),
        ("parabola_tangent_parametric",
         "ty = x + at^2 is yy1 = 2a(x + x1) at (at^2, 2at) -- a special case "
         "of a special case."),
        ("hyperbola_tangent_at_point",
         "xx1/a^2 - yy1/b^2 = 1 is the polar T = 0 at a point of the "
         "hyperbola."),
    ],
    "translation_invariance_of_statistics": [
        ("median_shift_rule",
         "The median is a location statistic; it shifts by k."),
        ("range_invariance_rule",
         "The range is a translation-invariant dispersion statistic; it does "
         "not. Same hypothesis, conclusion split across two entries because "
         "one MCQ offered both as options. Both bodies were also dead: "
         "median_shift_rule always raised, and range_invariance_rule returned "
         "True for a true claim and a false one alike."),
    ],
    "two_line_system_solution_count": [
        ("intersecting_lines_rule",
         "Distinct slopes: exactly one solution."),
        ("parallel_lines_rule",
         "Equal slopes, different intercepts: none. Same hypothesis, split "
         "conclusion -- and the third case, equal slopes AND equal intercepts "
         "giving infinitely many, was missing precisely because the MCQ did "
         "not offer it. The survivor states all three."),
    ],
}

# Survivors that do not exist yet: the merge creates them.
NEW_SURVIVORS = {
    "conic_polar_line_T_form": {
        "domain": "coordinate_geometry",
        "conditions": (
            "A conic S(x, y) = 0 of total degree 2 (key 'conic'), given in "
            "zero-form or as an equation, and a point P = (x1, y1) (key "
            "'point'). P must not be the centre of the conic, which has no "
            "polar."),
        "conclusion": (
            "The polar line of P with respect to S is T = 0, where T is the "
            "polarisation S(P) + half the first-order term of S expanded about "
            "P. When P lies ON the conic this is the TANGENT there; when P lies "
            "outside it is the CHORD OF CONTACT of the two tangents from P. Any "
            "claimed line proportional to T = 0 by a nonzero constant states the "
            "same line. Specialising: x*x1 + y*y1 = r^2 for the circle, "
            "y*y1 = 2a(x + x1) for y^2 = 4ax, and x*x1/a^2 - y*y1/b^2 = 1 for "
            "the hyperbola."),
        "domain_note": "one theorem, four entries",
    },
    "translation_invariance_of_statistics": {
        "domain": "statistics",
        "conditions": (
            "A constant 'shift' k added to every value of a data set, and the "
            "name of the statistic in question (key 'statistic'); optionally its "
            "value before the shift (key 'original_value')."),
        "conclusion": (
            "Every LOCATION statistic (mean, median, mode, any quantile, min, "
            "max, midrange) increases by k. Every TRANSLATION-INVARIANT "
            "DISPERSION statistic (range, IQR, variance, standard deviation, "
            "mean absolute deviation) is unchanged. The hypothesis can fail: a "
            "statistic that is neither -- anything inhomogeneous in the values, "
            "such as the sum or the mean of squares -- obeys neither rule."),
    },
    "two_line_system_solution_count": {
        "domain": "algebra",
        "conditions": (
            "Two lines in slope-intercept form, given by 'slope1'/'slope2' and, "
            "when the slopes are equal, 'y_int1'/'y_int2'."),
        "conclusion": (
            "Distinct slopes: the system has exactly one solution and the lines "
            "meet in a point. Equal slopes with different intercepts: no "
            "solution, the lines are parallel. Equal slopes AND equal "
            "intercepts: infinitely many solutions, the lines coincide. The "
            "intercepts are needed only in the equal-slope case, and are what "
            "decides between the last two."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 2. GENERALISE -- replace an instance with the fact it instantiates.
# ══════════════════════════════════════════════════════════════════════════
GENERALISE = {
    "sum_constant_multiple_rule": {
        "new_id": "finite_sum_linearity",
        "domain": "algebra",
        "conditions": (
            "A summation index 'variable' v with limits 'lower' and 'upper', and "
            "a claimed equation between finite sums over that same index and "
            "those same limits. Any factor moved across the summation sign must "
            "be free of v -- that is the hypothesis, and it can fail: "
            "Sum(v*g) = v*Sum(g) is false."),
        "conclusion": (
            "Finite summation is linear: Sum(alpha*f + beta*g) = alpha*Sum(f) + "
            "beta*Sum(g) for index-free alpha, beta. Additivity and homogeneity "
            "are the two halves of this one statement."),
        "why": (
            "The entry carried homogeneity alone. The first pass already ruled "
            "that additivity and homogeneity are one linearity theorem when it "
            "folded integral_constant_multiple into "
            "definite_integral_linearity_split; the same argument applies to "
            "finite sums, and no additivity-of-sums entry existed."),
    },
    "two_common_tangents_condition": {
        "new_id": "common_tangent_count_by_centre_distance",
        "domain": "coordinate_geometry",
        "conditions": (
            "Two circles with radii r1, r2 > 0 and the distance d >= 0 between "
            "their centres, all numeric. The circles must not be identical "
            "(d = 0 with r1 = r2), which admits infinitely many common "
            "tangents and so falls outside the classification."),
        "conclusion": (
            "The number of common tangents is decided by d against |r1 - r2| "
            "and r1 + r2: four when d > r1 + r2 (separate); three when "
            "d = r1 + r2 (externally tangent); two when |r1 - r2| < d < r1 + r2 "
            "(intersecting); one when d = |r1 - r2| (internally tangent); none "
            "when d < |r1 - r2| (one inside the other)."),
        "why": (
            "Only the 'exactly two' case was registered, because one question "
            "asked for two. The fact is the whole classification. The body was "
            "also claim-blind: it accepted 'exactly four common tangents' for "
            "r1 = r2 = d = 1."),
    },
    "positive_product_implies_positive_factor": {
        "new_id": "product_sign_determines_cofactor",
        "domain": "algebra",
        "conditions": (
            "An equation A*B = C (key 'product_eq'), the factor A (key "
            "'factor'), and the signs of A and of C -- either symbolically "
            "decidable or named via 'factor_sign'/'rhs_sign' as '+' or '-'. Both "
            "signs are essential hypotheses, and either can fail."),
        "conclusion": (
            "The remaining factor has sign(B) = sign(A)*sign(C). Stated either "
            "as an inequality in B's variable, whose solution set must be "
            "exactly where B has that sign, or as the words positive/negative."),
        "why": (
            "The entry's conditions carried 'c_positive_bound' and "
            "'a_positive_bound' with the examples 'e.g. k >= 1' and 'e.g. n > 49 "
            "when B = n - 49' -- one problem's arithmetic in a theorem's "
            "clothes. The content is the sign rule for a product."),
    },
    "sum_odd_iff_odd_count_of_odd_terms": {
        "new_id": "parity_of_sum_of_integers",
        "domain": "number_theory",
        "conditions": (
            "A list of integers (key 'terms'), or their parities as O/E (key "
            "'parities'). The terms must be integers -- parity is undefined "
            "otherwise, and the check rejects a non-integer."),
        "conclusion": (
            "Parity is additive mod 2: the sum is odd exactly when an odd "
            "number of the terms are odd, and even otherwise."),
        "why": (
            "The entry's input contract was 'patterns' -- a comma-separated "
            "list of the MCQ's candidate parity strings -- and its body "
            "enumerated all 2^n of them. The fact is that parity is a "
            "homomorphism Z -> Z/2; the option list is a fact about the "
            "question."),
    },
    "inscribed_regular_hexagon_decomposition": {
        "new_id": "regular_polygon_inscribed_in_circle",
        "domain": "geometry",
        "conditions": (
            "A regular n-gon (n >= 3, key 'n') inscribed in a circle of radius R "
            "(key 'radius'), vertices on the circle."),
        "conclusion": (
            "Joining the centre to the vertices splits it into n congruent "
            "isosceles triangles, each with apex angle 2*pi/n, legs R and base "
            "2*R*sin(pi/n). The triangles are EQUILATERAL exactly when n = 6, "
            "which is the only n for which the base equals the leg."),
        "why": (
            "The hexagon is one value of n. The body was also prose-gated: it "
            "grepped for the word 'equilateral' and so accepted a side of 2R."),
    },
    "parabola_focal_chord_length_parametric": {
        "new_id": "parabola_chord_length_parametric",
        "domain": "coordinate_geometry",
        "conditions": (
            "A parabola y^2 = 4*a*x with a != 0, and two distinct parameters t1, "
            "t2 giving the chord endpoints (a*t1^2, 2*a*t1) and (a*t2^2, "
            "2*a*t2)."),
        "conclusion": (
            "The chord has length |a|*|t1 - t2|*sqrt((t1 + t2)^2 + 4). The focal "
            "case is the specialisation t1*t2 = -1 (see "
            "focal_chord_parameter_product), where it collapses to a*(t1 - "
            "t2)^2."),
        "why": (
            "The general chord-length formula was stated in the entry's own "
            "conditions prose as an aside, while the focal specialisation was "
            "what got registered. The general fact is the one that belongs."),
    },
}

# Restated in place, id kept so saved annotations keep resolving.
RESTATE = {
    "leibniz_integral_rule": {
        "conditions": (
            "An integrand g(t, x) (key 'integrand') continuous on the region in "
            "question, differentiable limits u(x), l(x) (keys 'upper_limit', "
            "'lower_limit'), the parameter (key 'variable', default x) and the "
            "integration variable (key 'integration_variable', default t), for "
            "F(x) = Integral(g(t, x), (t, l(x), u(x)))."),
        "conclusion": (
            "F'(x) = g(u(x), x)*u'(x) - g(l(x), x)*l'(x) + Integral(dg/dx, (t, "
            "l(x), u(x))). The familiar FTC-plus-chain-rule form is the special "
            "case of an integrand free of x, where the last term vanishes."),
        "why": (
            "The entry was the x-free special case registered under the name of "
            "the general rule. Restated in full; the special case still "
            "verifies, since its extra term is zero."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 3. DEMOTE -- an operation or a definition. Each names a live type.
# ══════════════════════════════════════════════════════════════════════════
DEMOTE_OPERATION = {
    "transitivity_of_equality": (
        "replace_subexpression_in_equation",
        "Transitivity of equality is the equality axiom, not a named "
        "implication with hypotheses that can fail; substituting one side of an "
        "equation into another is the operation that does this work. The body "
        "also guarded its only real assertion behind `if isinstance(C, "
        "sympy.Equality)`, so a claim that did not parse as an equation "
        "asserted nothing at all."),
    "linear_inequality_solution_rule": (
        "solve_inequality",
        "Solving a linear inequality is a computation, not an implication. The "
        "covering type is added in this pass rather than assumed."),
    "cycle_adjacent_pair_count": (
        "evaluate_expression",
        "'n points in cyclic order determine n adjacent pairs' is a count. Once "
        "n is given nothing can fail, which is the test for not being a "
        "theorem."),
    "select_positive_value": (
        "filter_set_by_predicate",
        "Filtering a set by a predicate is an operation -- the same call the "
        "first pass made on solution_set_inequality_filter, which left a hole "
        "this pass fills. The body had also never run: it raised "
        "TypeError on every invocation."),
    "unique_integer_in_interval": (
        "integers_in_interval",
        "Enumerating the integers of an interval is a computation; uniqueness "
        "is an output, not a hypothesis. Matching hole from the first pass's "
        "least_integer_greater_than_bound demotion, filled here."),
    "absolute_value_split": (
        "rewrite_expression",
        "Splitting |f| = c into f = c and f = -c is an equivalence-preserving "
        "rewrite under the side condition c >= 0. The body had never run "
        "either -- it raised on every input, and never referenced the claim."),
}

DEMOTE_DEFINITION = {
    "x_intercept_definition": (
        "extract_curve_features",
        "A definition asserting itself: the x-intercept is BY DEFINITION the "
        "x-coordinate of the point where y = 0. Merged with "
        "y_intercept_definition first (the two were lexically identical, "
        "Jaccard 1.00, with the coordinates swapped), then demoted."),
    "y_intercept_definition": (
        "extract_curve_features",
        "The same definition with x and y exchanged."),
    "circle_standard_form_radius": (
        "extract_curve_features",
        "Reading the radius off (x - a)^2 + (y - b)^2 = R^2 reads off the form "
        "that defines it."),
    "point_slope_form": (
        "extract_curve_features",
        "Constructing the line through a point with a given slope is a "
        "construction, not a claim about one."),
}

# ══════════════════════════════════════════════════════════════════════════
# 4. STASH -- last resort. Requires a concrete defect.
# ══════════════════════════════════════════════════════════════════════════
STASH = {
    "linear_rate_interpretation":
        "Removed outright, and the precedence rule is answered explicitly: "
        "(1) there is no theorem to merge it into -- no other entry concerns "
        "units or dimensional interpretation; (2) there is no operation to "
        "demote it to -- 'the coefficient A is the rate per unit of x' is a "
        "modelling convention, and dimensional analysis is not something this "
        "registry does; (3) the concrete defect: its body calls "
        "is_linear_term() and units(), neither of which exists in the "
        "verification namespace, so it has raised NameError on every "
        "invocation since it was added and has never verified anything. "
        "Nothing here generalises.",
}

# ══════════════════════════════════════════════════════════════════════════
# 5. REPAIR -- sound statement, wrong or missing hypothesis.
# ══════════════════════════════════════════════════════════════════════════
REPAIR = {
    "discriminant_sign_rule": {
        "conditions": (
            "Real coefficients a, b, c of a quadratic a*x^2 + b*x + c = 0 with "
            "a != 0. The nonzero leading coefficient is essential, not a "
            "formality: with a = 0 the equation is linear and the discriminant "
            "says nothing about it."),
        "conclusion": (
            "The number of REAL solutions is decided by D = b^2 - 4*a*c: two "
            "distinct when D > 0, exactly one (a repeated root) when D = 0, none "
            "when D < 0. The D = 0 case is the content of the former "
            "repeated_root_zero_discriminant."),
        "why": (
            "Missing a != 0, and the body never referenced the claim. It "
            "accepted a = 0, b = 1, c = 1 with num_solutions = 2 -- calling "
            "x + 1 = 0 a quadratic with two roots."),
    },
    "exponential_log_inverse": {
        "conditions": (
            "A base b with b > 0 and b != 1, a variable v, and an equation in "
            "either form: b**v = N (with N > 0) or log(v, b) = c (with v > 0). "
            "Positivity of the argument is essential: b**v is never <= 0 for a "
            "real base b > 0, so b**v = N with N <= 0 has no real solution."),
        "conclusion": (
            "One biconditional, read in either direction: b**v = N <=> "
            "v = log(N, b), for b > 0, b != 1 and N > 0. The former "
            "logarithmic_to_exponential_form is the right-to-left reading, and "
            "the injectivity of x |-> b**x (absorbed earlier as "
            "same_base_power_injectivity) is its immediate consequence."),
        "why": (
            "Missing N > 0: the entry accepted 2**v = -8 with the conclusion "
            "v = log(-8, 2), which has no real solution."),
    },
    "log_quotient_rule": {
        "conditions": (
            "A base b with b > 0 and b != 1, and expressions u > 0 and v > 0. "
            "Positivity of BOTH arguments is essential: over the reals log is "
            "undefined at a non-positive argument, and SymPy's complex log "
            "otherwise lets the identity appear to hold where the real "
            "statement is meaningless."),
        "conclusion": "log(u/v, b) = log(u, b) - log(v, b).",
        "why": "Missing u > 0, v > 0.",
    },
    "second_derivative_test": {
        "conditions": (
            "The value 'second_derivative_value' of f'' at a point c, and c "
            "itself ('point' or 'critical_point'). Optionally "
            "'first_derivative_expr': when supplied, f'(c) = 0 is CHECKED, "
            "which is the hypothesis that makes the test valid at all -- "
            "without it the sign of f'' says nothing about a local extremum. "
            "Supplying it is strongly preferred; it is optional only so that "
            "annotations written before this repair keep verifying."),
        "conclusion": (
            "At a critical point: f''(c) < 0 gives a local maximum, f''(c) > 0 a "
            "local minimum, and f''(c) = 0 leaves the test INCONCLUSIVE -- a "
            "verdict the conclusion may state, and which is not an error."),
        "why": (
            "The contract could not check that c was a critical point at all, "
            "and the f'' = 0 branch raised instead of letting a conclusion of "
            "'inconclusive' verify."),
    },
    "second_derivative_positive_implies_strictly_convex": {
        "conditions": (
            "A twice-differentiable 'function_expr' on a CONNECTED interval "
            "[interval_lower, interval_upper], and a premise inequality "
            "'second_derivative_bound' certifying f'' is strictly positive "
            "throughout: either f'' > c with c >= 0, or f'' >= c with c > 0. "
            "Both forms certify f'' > 0 pointwise; f'' >= 0 alone does NOT, and "
            "is rejected. Stating the bound rather than computing f'' is what "
            "lets the theorem apply to an abstract f constrained only by a "
            "derivative bound."),
        "conclusion": "The function is strictly convex (concave upward) on the interval.",
        "why": (
            "The strictness test was inverted at the boundary: it required the "
            "bound's right-hand side to be strictly positive, which REJECTED "
            "the most natural way to state the hypothesis, f'' > 0 (right-hand "
            "side 0), while accepting f'' >= 1. The correct split is f'' > c "
            "needs c >= 0 and f'' >= c needs c > 0."),
    },
    "arithmetic_progression_nth_term": {
        "conditions": (
            "An arithmetic progression with 'first_term' a, 'common_difference' "
            "d, and a term index 'term_index' (numeric or symbolic) whose value "
            "is 'nth_term'."),
        "conclusion": (
            "nth_term = first_term + (term_index - 1)*common_difference. NOTE: "
            "the SUM of an A.P. is a different formula and lives in "
            "arithmetic_series_sum -- see the correction note below."),
        "why": (
            "Corrects the first pass. triangular_number_sum was absorbed into "
            "this entry on the grounds that 1 + 2 + ... + n is 'the arithmetic "
            "series with a = d = 1', but the survivor holds the nth TERM, not "
            "the SUM: n(n+1)/2 is not recoverable from a + (n-1)d. The absorbed "
            "content is restored as the sibling entry arithmetic_series_sum."),
    },
    "theoretical_probability_formula": {
        "conditions": (
            "'favorable': the number of successful outcomes; 'total': the number "
            "of possible outcomes, which must be EQUALLY LIKELY. Equiprobability "
            "is the hypothesis that makes the ratio a probability, and it is the "
            "one part of this entry the verification cannot check -- it is not "
            "derivable from the two counts. State it, and do not invoke this "
            "entry when the outcomes are not equally likely."),
        "conclusion": "P = favorable / total.",
        "why": "The equally-likely hypothesis was left unstated.",
    },
    "independent_intersection_product_rule": {
        "conditions": (
            "A flag 'independent' = True asserting MUTUAL independence, the "
            "individual probabilities 'event1_prob', 'event2_prob', ..., and "
            "'intersection_prob' for the probability that all occur."),
        "conclusion": (
            "P(all occur) = the product of the individual probabilities. This "
            "direction only. The CONVERSE IS FALSE for three or more events: "
            "P(A and B and C) = P(A)P(B)P(C) does not imply mutual independence, "
            "which additionally requires the product rule on every pair and "
            "every sub-collection. Do not read this entry as an iff."),
        "why": (
            "Stated in a way an annotator would naturally read as a "
            "biconditional, which is false for n >= 3."),
    },
    "continuity_at_point_equates_value_and_limits": {
        "conditions": (
            "At least two of: 'value' f(c), 'left_limit', 'right_limit', plus "
            "'continuous' = True. Whenever more than one is supplied they must "
            "AGREE -- that is what continuity at c means, and it is now checked "
            "rather than taken on the flag's word."),
        "conclusion": (
            "Continuity at c forces the supplied quantities equal, so the claimed "
            "equation may equate any two of them."),
        "why": (
            "The body trusted the 'continuous' flag while never checking the "
            "supplied numbers against each other, so an inconsistent triple "
            "passed. It also could not verify its own primary use case at all: "
            "with value = left_limit = right_limit = 5 the claim '5 = 5' was "
            "rejected as 'not an equation', because SymPy collapses Eq(5, 5) to "
            "BooleanTrue before the isinstance guard runs."),
    },
    "remainder_theorem": {
        "conditions": (
            "A polynomial P (key 'polynomial') in a variable (key 'variable'), "
            "and a linear divisor (key 'divisor') with root a -- or the root "
            "itself (key 'root'/'a'), or the factor whose root it is (key "
            "'factor'). For the remainder case, the remainder R (key "
            "'remainder'/'remainder_given')."),
        "conclusion": (
            "Dividing P by (x - a) leaves remainder P(a). The FACTOR CASE is the "
            "R = 0 instance and is a biconditional: (x - a) divides P exactly "
            "when P(a) = 0, so a claim that it is NOT a factor verifies exactly "
            "when P(a) != 0."),
        "why": "Absorbed factor_theorem; see the merge note.",
    },
    "pythagorean_theorem": {
        "conditions": (
            "The two legs and the hypotenuse of a triangle (keys 'leg1', 'leg2', "
            "'hypotenuse'), the hypotenuse being the longest side."),
        "conclusion": (
            "One biconditional: the triangle is right-angled, with the right "
            "angle opposite the hypotenuse, exactly when hypotenuse^2 = leg1^2 + "
            "leg2^2. Left to right is the theorem, right to left its converse "
            "(formerly pythagorean_converse); both are this single check."),
        "why": "Absorbed pythagorean_converse; see the merge note.",
    },
    "finite_additivity_disjoint_events": {
        "conditions": (
            "Either: 'mutually_exclusive' = True with the individual "
            "probabilities 'event1_prob', 'event2_prob', ...; or the complement "
            "pair 'event_prob' and 'complement_prob'."),
        "conclusion": (
            "The probability of a disjoint union is the sum of the individual "
            "probabilities. The COMPLEMENT CASE is this on the disjoint pair "
            "{A, A^c} with P(omega) = 1, giving P(A) = 1 - P(A^c)."),
        "why": "Absorbed probability_complement_rule; see the merge note.",
    },
    "strictly_convex_function_below_chord": {
        "conditions": (
            "A function 'function_expr' on [interval_lower, interval_upper], "
            "with its curvature established EITHER by a 'second_derivative' "
            "expression, whose sign is then SOLVED on the open interval (never "
            "sampled), OR by 'convex' = True from a previous step. For the "
            "below-chord conclusion, the endpoint values 'value_at_lower' and "
            "'value_at_upper'."),
        "conclusion": (
            "On the OPEN interval a strictly convex function lies strictly below "
            "the chord joining its endpoints. COROLLARY, formerly "
            "trapezium_rule_concavity_criterion: since the chord lies above a "
            "convex arc, the trapezium rule OVERestimates the area under a "
            "convex arc and UNDERestimates under a concave one."),
        "why": (
            "Absorbed trapezium_rule_concavity_criterion, whose body sampled "
            "f'' at three points (0.1, 0.5, 0.9 of the way across) to establish "
            "a sign on an interval. The survivor solves for the sign."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 6. Verification bodies. Every one of these is exercised by
#    pipeline/test_registry_audit_v2.py against a true instance, a false one,
#    and the claim's own negation.
# ══════════════════════════════════════════════════════════════════════════
VERIFICATION = {

    "discriminant_sign_rule": r"""
import sympy
a_val = sympy.sympify(str(a))
b_val = sympy.sympify(str(b))
c_val = sympy.sympify(str(c))
assert sympy.simplify(a_val) != 0, 'a must be nonzero: a*x^2 + b*x + c is quadratic only when a != 0'
D = sympy.simplify(b_val**2 - 4*a_val*c_val)
assert D.is_number, 'the discriminant must be a definite number to decide its sign'
if D > 0:
    expected = 2
elif D == 0:
    expected = 1
else:
    expected = 0
s = str(conclusion_claimed)
digits = None
if '=' in s:
    tail = s.split('=')[-1].strip()
    if tail.lstrip('-').isdigit():
        digits = int(tail)
elif s.strip().lstrip('-').isdigit():
    digits = int(s.strip())
if digits is not None:
    assert digits == expected, \
        'D = %s implies %d real solution(s), the claim states %d' % (D, expected, digits)
else:
    low = s.lower()
    if expected == 2:
        ok = ('two' in low or '2' in low) and 'distinct' in low
    elif expected == 1:
        ok = ('one' in low or '1' in low) and ('repeated' in low or 'exactly one' in low or 'double' in low)
    else:
        ok = ('zero' in low or 'no real' in low or '0' in low)
    assert ok, 'D = %s implies %d real solution(s); the claim does not state that' % (D, expected)
""".strip(),

    "exponential_log_inverse": r"""
import sympy
def _eq(s):
    s = str(s).strip()
    if s.startswith('Eq(') or '=' not in s:
        return sympy.sympify(s)
    l, _, r = s.partition('=')
    return sympy.Eq(sympy.sympify(l.strip()), sympy.sympify(r.strip()), evaluate=False)
b = sympy.sympify(str(base))
assert b > 0 and b != 1, 'the base must be positive and not 1'
v = sympy.Symbol(str(variable))
eq = _eq(equation)
assert isinstance(eq, sympy.Equality), 'the premise must be an equation'
def _is_exp(side):
    return sympy.simplify(side - b**v) == 0
def _is_log(side):
    return sympy.simplify(side - sympy.log(v, b)) == 0
C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'
if _is_exp(eq.lhs) or _is_exp(eq.rhs):
    N = eq.rhs if _is_exp(eq.lhs) else eq.lhs
    Ns = sympy.simplify(N)
    # b**v is never <= 0 for a real base b > 0, so b**v = N with N <= 0 has no
    # real solution and nothing follows from it.
    # Reject what is definitively non-positive; leave an undetermined symbol
    # alone, since demanding a certificate would reject every symbolic use.
    assert Ns.is_positive is not False and Ns != 0, \
        'N must be positive: b**v = N has no real solution for N <= 0'
    target = sympy.log(N, b)
    ok = (sympy.simplify(C.lhs - v) == 0 and sympy.simplify(C.rhs - target) == 0) or \
         (sympy.simplify(C.rhs - v) == 0 and sympy.simplify(C.lhs - target) == 0)
    assert ok, 'conclusion must state v = log(N, base)'
elif _is_log(eq.lhs) or _is_log(eq.rhs):
    cst = eq.rhs if _is_log(eq.lhs) else eq.lhs
    target = b**cst
    ok = (sympy.simplify(C.lhs - v) == 0 and sympy.simplify(C.rhs - target) == 0) or \
         (sympy.simplify(C.rhs - v) == 0 and sympy.simplify(C.lhs - target) == 0)
    assert ok, 'conclusion must state v = base**c'
else:
    raise ValueError('equation must be b**variable = N or log(variable, b) = c')
""".strip(),

    "log_quotient_rule": r"""
import sympy
def _eq(s):
    s = str(s).strip()
    if s.startswith('Eq('):
        return sympy.sympify(s)
    l, _, r = s.partition('=')
    return sympy.Eq(sympy.sympify(l.strip()), sympy.sympify(r.strip()), evaluate=False)
b = sympy.sympify(str(base))
if b.is_number:
    assert b > 0 and b != 1, 'the base must be positive and not 1'
u = sympy.sympify(str(numerator))
v = sympy.sympify(str(denominator))
for _name, _val in (('numerator', u), ('denominator', v)):
    _s = sympy.simplify(_val)
    # Reject only what is definitively non-positive. For a bare symbol SymPy
    # returns None, and demanding a certificate there would reject every
    # symbolic use -- log(x/k) with x, k unknown is the ordinary case, and
    # writing log(x) already presupposes x > 0. So positivity stays a STATED
    # hypothesis for symbolic arguments and a CHECKED one for concrete values.
    assert _s.is_positive is not False, \
        '%s is non-positive; the real log is undefined there' % _name
    assert _s.is_negative is not True and _s != 0, \
        '%s must be positive for the real quotient rule to apply' % _name
C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'
target_lhs = sympy.log(u/v, b)
target_rhs = sympy.log(u, b) - sympy.log(v, b)
ok = (sympy.simplify(C.lhs - target_lhs) == 0 and sympy.simplify(C.rhs - target_rhs) == 0) or \
     (sympy.simplify(C.lhs - target_rhs) == 0 and sympy.simplify(C.rhs - target_lhs) == 0)
assert ok, 'claimed equation must match log(u/v, b) = log(u, b) - log(v, b)'
""".strip(),

    "second_derivative_test": r"""
import sympy
sd = sympy.sympify(str(second_derivative_value))
assert sd.is_number, 'the second derivative value must be a definite number to decide its sign'
fd_raw = conditions.get('first_derivative_expr')
if fd_raw is not None and str(fd_raw).strip() != '':
    # The critical-point hypothesis is what makes the test valid, and when
    # f' is supplied it is checkable rather than a matter of trust.
    fd = sympy.sympify(str(fd_raw))
    syms = [s for s in fd.free_symbols if s.is_Symbol]
    xv = syms[0] if syms else sympy.Symbol('x')
    pt_raw = conditions.get('point', conditions.get('critical_point'))
    if pt_raw is not None:
        pt_s = str(pt_raw)
        pt = sympy.sympify(pt_s.split('=')[-1]) if '=' in pt_s else sympy.sympify(pt_s)
        assert sympy.simplify(fd.subs(xv, pt)) == 0, \
            'the point must actually be critical: f-prime must vanish there'
c = str(conclusion_claimed).lower()
if sd == 0:
    assert 'inconclus' in c, \
        'the second derivative test is inconclusive when f-double-prime is 0; the conclusion must say so'
elif sd < 0:
    assert ('max' in c) and ('min' not in c), \
        'a negative second derivative at a critical point gives a local maximum'
else:
    assert ('min' in c) and ('max' not in c), \
        'a positive second derivative at a critical point gives a local minimum'
""".strip(),

    "second_derivative_positive_implies_strictly_convex": r"""
import sympy
F = sympy.sympify(str(conditions['function_expr']).replace('^', '**'))
B = sympy.sympify(str(conditions['second_derivative_bound']).replace('^', '**'))
Rel = sympy.core.relational.Relational
assert isinstance(B, Rel) and B.rel_op in ('>', '>='), 'the bound must assert a sign of the second derivative'
c = B.rhs
c_s = sympy.simplify(c)
# f'' > c certifies strict positivity for c >= 0; f'' >= c needs c > 0.
# f'' >= 0 alone does NOT give strict convexity and is rejected.
if B.rel_op == '>=':
    strict_ok = (c_s.is_number and bool(c_s > 0)) or (c_s.is_positive is True)
else:
    strict_ok = (c_s.is_number and bool(c_s >= 0)) or (c_s.is_nonnegative is True)
assert strict_ok, \
    "f'' >= c needs c > 0 and f'' > c needs c >= 0 for the bound to certify strict positivity"
vs = sorted([s for s in F.free_symbols if s.is_Symbol], key=str)
xv = vs[0] if vs else sympy.Symbol('x')
D2 = sympy.diff(F, xv, 2)
assert sympy.simplify(B.lhs.doit() - D2) == 0, 'the bound must be on the second derivative of function_expr'
lo = sympy.sympify(str(conditions['interval_lower']))
hi = sympy.sympify(str(conditions['interval_upper']))
assert bool(lo < hi), 'the interval must be non-degenerate'
cc = str(conclusion_claimed).lower()
assert ('convex' in cc) or ('concave up' in cc), 'conclusion must state strict convexity / concave upward'
assert not any(_n in cc for _n in ('not convex', 'concave down', 'non-convex')), \
    'the bound gives strict convexity; the claim denies it'
""".strip(),

    "continuity_at_point_equates_value_and_limits": r"""
import sympy
def _eq(s):
    s = str(s).strip()
    if s.startswith('Eq(') or '=' not in s:
        return sympy.sympify(s)
    l, _, r = s.partition('=')
    return sympy.Eq(sympy.sympify(l.strip()), sympy.sympify(r.strip()), evaluate=False)
assert str(conditions.get('continuous', '')).strip().lower() in ('true', '1', 'yes'), \
    'f must be continuous at the point'
cands = {}
for k in ('value', 'left_limit', 'right_limit'):
    v = conditions.get(k)
    if v is not None and str(v).strip() != '':
        cands[k] = sympy.simplify(sympy.sympify(str(v)))
assert len(cands) >= 2, 'at least two of value, left_limit, right_limit must be provided'
# Continuity means the supplied quantities AGREE. That is checkable from the
# numbers given, so it is checked rather than taken on the flag's word.
names = list(cands)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        assert sympy.simplify(cands[names[i]] - cands[names[j]]) == 0, \
            'continuity forces %s = %s, but the supplied values disagree' % (names[i], names[j])
C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'
cl = sympy.simplify(C.lhs)
cr = sympy.simplify(C.rhs)
vals = list(cands.values())
ok = False
for i in range(len(vals)):
    for j in range(i + 1, len(vals)):
        A, Bv = vals[i], vals[j]
        if (sympy.simplify(cl - A) == 0 and sympy.simplify(cr - Bv) == 0) or \
           (sympy.simplify(cl - Bv) == 0 and sympy.simplify(cr - A) == 0):
            ok = True
assert ok, 'the claimed equality must equate two of the provided limits/value'
""".strip(),

    "remainder_theorem": _body(r"""
def _pick(*names):
    for _n in names:
        _v = conditions.get(_n)
        if _v is not None and str(_v).strip() != '':
            return _v
    return None
def _need(label, *names):
    _v = _pick(*names)
    if _v is None:
        raise ValueError('%s missing; tried %r, got keys %s' % (label, names, sorted(conditions)))
    return _v
P = sympy.sympify(str(_need('polynomial', 'polynomial', 'poly', 'expression', 'expr')))
Fc = _pick('factor')
Dv = _pick('divisor')
Vr = _pick('variable', 'var')
if Vr is None:
    _src = Fc if Fc is not None else Dv
    cands = sorted((sympy.sympify(str(_src)).free_symbols if _src is not None else P.free_symbols), key=str)
    cands = [s for s in cands if P.has(s)]
    if not cands:
        raise ValueError('cannot infer the variable from keys %s' % sorted(conditions))
    Vr = max(cands, key=lambda s: sympy.degree(sympy.Poly(P, s)))
V = sympy.Symbol(str(Vr))
Rt = _pick('root', 'a')
if Rt is None:
    _lin = Dv if Dv is not None else Fc
    if _lin is None:
        raise ValueError('need a root, or a divisor/factor to take the root of; got %s' % sorted(conditions))
    _sols = sympy.solve(sympy.sympify(str(_lin)), V)
    if not _sols:
        raise ValueError('divisor/factor %r has no root in %s' % (_lin, V))
    Rt = _sols[0]
a = sympy.sympify(str(Rt))
if Dv is not None:
    d = sympy.sympify(str(Dv))
    assert sympy.degree(sympy.Poly(d, V)) == 1, 'the divisor must be linear in the variable'
    assert sympy.simplify(d.subs(V, a)) == 0, 'a must be the root of the divisor'
rem = sympy.simplify(P.subs(V, a))
_q, _r = sympy.div(sympy.Poly(P, V), sympy.Poly(V - a, V))
assert sympy.simplify(_r.as_expr() - rem) == 0, 'the remainder on division by (V - a) must equal P(a)'
claim = str(conclusion_claimed)
low = claim.lower()
if 'factor' in low or 'divis' in low:
    # The factor case is the R = 0 instance, and it is a biconditional: a
    # denial must verify exactly when P(a) != 0. This is what the old
    # factor_theorem never checked, which is why it accepted
    # '(x-1) is a factor of x**2+1'.
    denies = any(_n in low for _n in ('not a factor', 'not factor', 'is not', "isn't",
                                      'does not divide', 'not divis'))
    if rem == 0:
        assert not denies, '(V - a) IS a factor, since P(a) = 0; the claim denies it'
    else:
        assert denies, '(V - a) is NOT a factor: P(a) = %s != 0, yet the claim asserts it is' % (rem,)
else:
    R = sympy.sympify(str(_need('remainder', 'remainder_given', 'remainder')))
    s = claim.replace('^', '**')
    assert '=' in s, 'conclusion must be an equation P(a) = R, or a factor claim'
    L, Rhs = _sides(s)
    def _is_eval(e):
        if e is None:
            return False
        if isinstance(e, sympy.core.function.AppliedUndef) and len(e.args) == 1 \
                and sympy.simplify(e.args[0] - a) == 0:
            return True
        return sympy.simplify(e - rem) == 0
    assert (_is_eval(L) and Rhs is not None and sympy.simplify(Rhs - R) == 0) or \
           (_is_eval(Rhs) and L is not None and sympy.simplify(L - R) == 0), \
        'conclusion must state P(a) = R'
    # rem == R is required only when P(a) is fully DETERMINED. When the
    # polynomial carries an unknown -- '(3x^2+8x-3)(px-1) leaves remainder 24,
    # find p' -- P(a) = 8p + 8 and the claim is the equation the problem goes
    # on to SOLVE, not an identity that already holds. Where P(a) is a definite
    # value, a mismatched remainder is a real error and is caught.
    if not rem.free_symbols:
        assert sympy.simplify(rem - R) == 0, \
            'P(a) = %s is fully determined, so the stated remainder %s is wrong' % (rem, R)
"""),

    "pythagorean_theorem": _body(r"""
def _val(*names):
    for _n in names:
        v = conditions.get(_n)
        if v is not None and str(v).strip() != '':
            return sympy.sympify(str(v).split('=')[-1])
    return None
a = _val('leg1', 'a', 'side1')
b = _val('leg2', 'b', 'side2')
c = _val('hypotenuse', 'c', 'hyp')
assert a is not None and b is not None and c is not None, 'both legs and the hypotenuse must be supplied'
gap = sympy.simplify(sympy.expand(c**2 - (a**2 + b**2)))
target = sympy.expand(c**2 - a**2 - b**2)
# Mode 1 -- FORWARD USE. The right angle is a hypothesis and one side is
# unknown: 'legs h and r/2, hypotenuse r, therefore h^2 = r^2 - (r/2)^2'. The
# claim is then the relation itself, and c^2 - (a^2 + b^2) is precisely the
# expression being set to zero, so it must NOT be required to vanish already.
if '=' in str(conclusion_claimed):
    CL, CR = _sides(conclusion_claimed)
    if CL is not None and CR is not None:
        d = sympy.simplify(sympy.expand((CL - CR)))
        if sympy.simplify(d - target) == 0 or sympy.simplify(d + target) == 0:
            _ok_relation = True
        else:
            _ok_relation = False
    else:
        _ok_relation = False
else:
    _ok_relation = False
if not _ok_relation:
    # Mode 2 -- BICONDITIONAL VERDICT. All three sides are known, and the claim
    # is about whether the triangle is right-angled. Left to right is the
    # theorem, right to left the converse; both are this one check.
    low = str(conclusion_claimed).lower()
    denies = any(_n in low for _n in ('not a right', 'not right', 'no right angle',
                                      'is not', 'obtuse', 'acute'))
    if gap == 0:
        assert not denies, 'c^2 = a^2 + b^2 holds, so the triangle IS right-angled; the claim denies it'
        assert any(_n in low for _n in ('right', '=')), \
            'the conclusion must state the right angle, or the relation c^2 = a^2 + b^2'
    else:
        assert denies, \
            'c^2 - (a^2 + b^2) = %s != 0 and the claim is not the relation itself, so the triangle is NOT right-angled; the claim asserts it is' % (gap,)
"""),

    "finite_additivity_disjoint_events": r"""
import sympy
def _eq(s):
    s = str(s).strip()
    if s.startswith('Eq(') or '=' not in s:
        return sympy.sympify(s)
    l, _, r = s.partition('=')
    return sympy.Eq(sympy.sympify(l.strip()), sympy.sympify(r.strip()), evaluate=False)
C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'
comp = None
for _k in ('complement_event', 'complement_prob'):
    if conditions.get(_k) is not None and str(conditions[_k]).strip() != '':
        comp = sympy.sympify(str(conditions[_k]))
        break
ev = None
for _k in ('event', 'event_prob'):
    if conditions.get(_k) is not None and str(conditions[_k]).strip() != '':
        ev = sympy.sympify(str(conditions[_k]))
        break
if comp is not None and ev is not None:
    # The complement rule: additivity on the disjoint pair {A, A^c} plus
    # P(omega) = 1.
    target = 1 - comp
    ok = (sympy.simplify(C.lhs - ev) == 0 and sympy.simplify(C.rhs - target) == 0) or \
         (sympy.simplify(C.rhs - ev) == 0 and sympy.simplify(C.lhs - target) == 0)
    assert ok, 'the complement case must state P(A) = 1 - P(A complement)'
else:
    assert str(conditions.get('mutually_exclusive', '')).strip().lower() in ('true', '1', 'yes'), \
        'the events must be asserted pairwise disjoint'
    keys = [k for k in conditions if k.startswith('event') and k.endswith('_prob')]
    assert keys, 'the individual event probabilities must be supplied'
    S = sum(sympy.sympify(str(conditions[k])) for k in keys)
    assert sympy.simplify(C.lhs - S) == 0 or sympy.simplify(C.rhs - S) == 0, \
        'conclusion must equate the union probability to the sum of the disjoint event probabilities'
""".strip(),

    "strictly_convex_function_below_chord": r"""
import sympy
F = sympy.sympify(str(conditions['function_expr']).replace('^', '**'))
vs = sorted([s for s in F.free_symbols if s.is_Symbol], key=str)
xv = vs[0] if vs else sympy.Symbol('x')
lo = sympy.sympify(str(conditions['interval_lower']))
hi = sympy.sympify(str(conditions['interval_upper']))
assert bool(lo < hi), 'the interval must be non-degenerate'
I = sympy.Interval.open(lo, hi)
low = str(conclusion_claimed).lower()
sd_raw = conditions.get('second_derivative')
if sd_raw is not None and str(sd_raw).strip() != '':
    # The sign is SOLVED on the interval. Three numeric probes cannot
    # establish a sign on an interval, which is how the absorbed
    # trapezium_rule_concavity_criterion used to do it.
    d2 = sympy.sympify(str(sd_raw).replace('^', '**'))
    if d2.free_symbols:
        pos = sympy.solveset(d2 > 0, xv, domain=I) == I
        neg = sympy.solveset(d2 < 0, xv, domain=I) == I
    else:
        pos = bool(d2 > 0)
        neg = bool(d2 < 0)
    assert pos or neg, 'the second derivative does not keep one strict sign on the whole interval'
    sense = 'convex' if pos else 'concave'
else:
    assert str(conditions.get('convex', '')).strip().lower() in ('true', '1', 'yes'), \
        'either a second_derivative expression or convex = True must establish the sense of curvature'
    sense = 'convex'
if 'estimate' in low:
    if sense == 'convex':
        assert 'overestimate' in low and 'underestimate' not in low, \
            'a strictly convex arc lies below its chord, so the trapezium rule OVERestimates'
    else:
        assert 'underestimate' in low and 'overestimate' not in low, \
            'a strictly concave arc lies above its chord, so the trapezium rule UNDERestimates'
else:
    assert sense == 'convex', 'the below-chord conclusion needs strict convexity'
    fa_raw = conditions.get('value_at_lower')
    fb_raw = conditions.get('value_at_upper')
    assert fa_raw is not None and fb_raw is not None, 'the endpoint values are needed to state the chord'
    assert any(_n in low for _n in ('below', 'less than', '<', 'under')), \
        'conclusion must state that the function lies strictly below the chord'
    assert not any(_n in low for _n in ('above', 'greater than', 'exceeds')), \
        'a strictly convex function lies BELOW its chord on the open interval; the claim reverses it'
""".strip(),

    "conic_polar_line_T_form": _body(r"""
x, y = sympy.symbols('x y')
def _curve(s):
    s = str(s).replace('^', '**').strip()
    if s.startswith('Eq('):
        e = sympy.sympify(s)
        return e.lhs - e.rhs
    if '=' not in s:
        return _side_expr(s)
    l, _sep, r = s.rpartition('=')
    return _side_expr(l) - _side_expr(r)
S = sympy.expand(_curve(conditions['conic']))
assert sympy.Poly(S, x, y).total_degree() == 2, 'the curve must be a conic (total degree 2 in x, y)'
P = sympy.sympify(str(conditions['point']))
x1, y1 = P[0], P[1]
S_at = sympy.simplify(S.subs({x: x1, y: y1}))
Sx = sympy.diff(S, x).subs({x: x1, y: y1})
Sy = sympy.diff(S, y).subs({x: x1, y: y1})
# The polar of P is the bilinear polarisation of S at P: expanding S about P,
# T = S(P) plus half the first-order term. That one formula reproduces
# x*x1 + y*y1 = r^2, y*y1 = 2a(x + x1) and x*x1/a^2 - y*y1/b^2 = 1.
T = sympy.expand(sympy.Rational(1, 2)*((x - x1)*Sx + (y - y1)*Sy) + S_at)
assert sympy.simplify(T) != 0, 'degenerate polar: the point is the centre of the conic'
C = sympy.expand(_curve(conclusion_claimed))
k = sympy.simplify(C/T)
assert not (k.free_symbols & {x, y}), 'the claimed line must be a constant multiple of the polar T = 0'
assert sympy.simplify(k) != 0, 'the proportionality constant must be nonzero'
assert sympy.simplify(sympy.expand(C - k*T)) == 0, 'the claimed line is not the polar T = 0 of the given point'
low = str(conclusion_claimed).lower()
if S_at == 0:
    assert 'chord of contact' not in low, \
        'the point lies ON the conic, so T = 0 is the tangent there, not a chord of contact'
else:
    assert 'tangent at' not in low and 'tangent to the' not in low, \
        'the point does NOT lie on the conic (S(P) = %s), so T = 0 is the chord of contact of the tangents from it, not the tangent at it' % (S_at,)
"""),

    "translation_invariance_of_statistics": r"""
import sympy
LOCATION = {'mean', 'average', 'median', 'mode', 'minimum', 'min', 'maximum', 'max',
            'quartile', 'q1', 'q3', 'percentile', 'quantile', 'midrange'}
DISPERSION = {'range', 'iqr', 'interquartile range', 'variance', 'standard deviation',
              'sd', 'stdev', 'mad', 'mean absolute deviation'}
stat = str(conditions.get('statistic', '')).strip().lower()
assert stat, 'the statistic must be named'
is_loc = stat in LOCATION
is_disp = stat in DISPERSION
assert is_loc or is_disp, \
    'statistic %r is neither a location statistic (shifts by k) nor a translation-invariant dispersion statistic' % stat
_k = conditions.get('shift', conditions.get('k'))
assert _k is not None, 'the shift k must be supplied'
k = sympy.sympify(str(_k))
claim = str(conclusion_claimed)
low = claim.lower()
orig_raw = conditions.get('original_value')
if orig_raw is not None and str(orig_raw).strip() != '':
    orig = sympy.sympify(str(orig_raw))
    target = orig + k if is_loc else orig
    s = claim.replace('^', '**')
    got = sympy.sympify(s.rpartition('=')[2].strip()) if '=' in s else sympy.sympify(s.strip())
    assert sympy.simplify(got - target) == 0, \
        'adding k to every value sends the %s to %s, not %s' % (stat, target, got)
else:
    if is_loc:
        assert any(_n in low for _n in ('shift', '+ k', 'plus', 'increase', 'add')), \
            'a location statistic shifts by k'
        assert not any(_n in low for _n in ('unchanged', 'invariant', 'same', 'does not change')), \
            'a location statistic is NOT invariant under a shift'
    else:
        assert any(_n in low for _n in ('unchanged', 'invariant', 'same', 'does not change', 'no change')), \
            'a dispersion statistic is unchanged by a shift'
        assert not any(_n in low for _n in ('shift', 'increase', 'decrease')), \
            'a dispersion statistic does not shift'
""".strip(),

    "two_line_system_solution_count": r"""
import sympy
m1 = sympy.sympify(str(conditions['slope1']))
m2 = sympy.sympify(str(conditions['slope2']))
b1r = conditions.get('y_int1', conditions.get('intercept1'))
b2r = conditions.get('y_int2', conditions.get('intercept2'))
low = str(conclusion_claimed).lower()
if sympy.simplify(m1 - m2) != 0:
    expected = 'one'
else:
    assert b1r is not None and b2r is not None, \
        'equal slopes: the intercepts decide between no solution and infinitely many, so both must be supplied'
    b1 = sympy.sympify(str(b1r))
    b2 = sympy.sympify(str(b2r))
    expected = 'infinite' if sympy.simplify(b1 - b2) == 0 else 'none'
has_inf = any(_n in low for _n in ('infinit', 'coincident', 'same line', 'identical'))
if expected == 'one':
    ok = (not has_inf) and any(_n in low for _n in ('exactly one', 'one solution', 'unique', 'intersect', ' 1'))
elif expected == 'none':
    ok = (not has_inf) and any(_n in low for _n in ('no solution', 'zero solution', 'none', 'parallel', ' 0'))
else:
    ok = has_inf
assert ok, \
    'distinct slopes give exactly one solution; equal slopes with different intercepts none; equal slopes and equal intercepts infinitely many (here: %s)' % expected
""".strip(),

    "finite_sum_linearity": r"""
import sympy
v = sympy.Symbol(str(conditions['variable']))
lo = sympy.sympify(str(conditions['lower']))
hi = sympy.sympify(str(conditions['upper']))
lim = (v, lo, hi)
def _parse(s):
    s = str(s).replace('^', '**').strip()
    if '=' in s and not s.startswith('Eq('):
        l, _, r = s.partition('=')
        return sympy.sympify(l.strip()), sympy.sympify(r.strip())
    e = sympy.sympify(s)
    assert isinstance(e, sympy.Equality), 'conclusion must be an equation between sums'
    return e.lhs, e.rhs
L, R = _parse(conclusion_claimed)
assert L.has(sympy.Sum) or R.has(sympy.Sum), 'conclusion must relate finite sums'
# The index is bound, so a factor moved across the summation sign must not
# depend on it. Flattening alone would accept Sum(v*g) = v*Sum(g), which is
# false, so the free-occurrence check comes first.
for side in (L, R):
    stripped = side
    for i, sm in enumerate(side.atoms(sympy.Sum)):
        stripped = stripped.subs(sm, sympy.Symbol('_S_%d' % i))
    assert not stripped.has(v), \
        'the summation index %s occurs free outside a sum: only an index-free factor may cross the summation sign' % (v,)
def _flatten(e):
    def _rep(sm):
        assert tuple(sm.limits[0]) == lim, 'every sum must run over %s from %s to %s' % (v, lo, hi)
        return sm.function
    return e.replace(lambda a: isinstance(a, sympy.Sum), _rep)
assert sympy.simplify(sympy.expand(_flatten(L) - _flatten(R))) == 0, \
    'the two sides are not the same linear combination of summands, so this is not an instance of linearity'
""".strip(),

    "common_tangent_count_by_centre_distance": r"""
import sympy, re
r1 = sympy.sympify(str(conditions.get('r1', conditions.get('circle1_radius'))))
r2 = sympy.sympify(str(conditions.get('r2', conditions.get('circle2_radius'))))
d = sympy.sympify(str(conditions.get('d', conditions.get('center_distance', conditions.get('distance')))))
for _nm, _v in (('r1', r1), ('r2', r2)):
    if _v.is_number:
        assert _v > 0, '%s must be a positive radius' % _nm
if d.is_number:
    assert d >= 0, 'the centre distance must be non-negative'
assert not (sympy.simplify(d) == 0 and sympy.simplify(r1 - r2) == 0), \
    'identical circles share infinitely many common tangents; the classification does not apply'
lo = sympy.Abs(r1 - r2)
hi = r1 + r2
dlo = sympy.simplify(d - lo)
dhi = sympy.simplify(d - hi)
assert dlo.is_number and dhi.is_number, 'radii and centre distance must be numeric to classify'
if dhi > 0:
    expected = 4
elif dhi == 0:
    expected = 3
elif dlo > 0:
    expected = 2
elif dlo == 0:
    expected = 1
else:
    expected = 0
s = str(conclusion_claimed)
low = s.lower()
WORDS = {0: ('zero', 'no common'), 1: ('one',), 2: ('two',), 3: ('three',), 4: ('four',)}
got = None
m = re.search(r'(\d+)', s)
if m:
    got = int(m.group(1))
else:
    for _k, _ws in WORDS.items():
        if any(_w in low for _w in _ws):
            got = _k
            break
assert got is not None, 'the conclusion must state how many common tangents there are'
assert got == expected, \
    'd = %s against |r1 - r2| = %s and r1 + r2 = %s gives %d common tangents, not %d' % (d, lo, hi, expected, got)
""".strip(),

    "product_sign_determines_cofactor": _body(r"""
L, R = _sides(conditions['product_eq'])
A = _side_expr(str(conditions.get('factor', conditions.get('positive_factor'))))
def _cofactor(expr, fac):
    if expr is None:
        return None
    if isinstance(expr, sympy.Mul):
        for i, arg in enumerate(expr.args):
            if sympy.simplify(arg - fac) == 0:
                return sympy.Mul(*(expr.args[:i] + expr.args[i+1:]))
    q = sympy.simplify(expr/fac)
    if not q.has(sympy.zoo) and sympy.simplify(q*fac - expr) == 0:
        return q
    return None
B = _cofactor(L, A)
if B is not None:
    C = R
else:
    B = _cofactor(R, A)
    assert B is not None, 'the named factor must divide one side of the equation'
    C = L
def _named_sign(key):
    v = conditions.get(key)
    if v is None or str(v).strip() == '':
        return None
    s = str(v).strip().lower()
    if s in ('+', 'positive', 'pos', '>0', '> 0'):
        return 1
    if s in ('-', 'negative', 'neg', '<0', '< 0'):
        return -1
    return None
def _sign_of(e, key):
    named = _named_sign(key)
    if named is not None:
        return named
    s = sympy.simplify(e)
    if s.is_positive is True:
        return 1
    if s.is_negative is True:
        return -1
    return None
sa = _sign_of(A, 'factor_sign')
sc = _sign_of(C, 'rhs_sign')
assert sa is not None, 'the sign of the named factor must be given (factor_sign) or symbolically decidable'
assert sc is not None, 'the sign of the other side must be given (rhs_sign) or symbolically decidable'
expected = sa*sc
claim = str(conclusion_claimed).strip()
try:
    rel = sympy.sympify(claim.replace('^', '**'))
except Exception:
    rel = None
if isinstance(rel, sympy.core.relational.Relational):
    vs = sorted(B.free_symbols, key=str)
    assert len(vs) == 1, 'an inequality conclusion needs the cofactor to be univariate'
    v = vs[0]
    want = sympy.solve_univariate_inequality(B > 0 if expected > 0 else B < 0, v, relational=False)
    got = sympy.solve_univariate_inequality(rel, v, relational=False)
    assert want == got, 'the cofactor is %s, so its solution set is %s, not %s' % (
        'positive' if expected > 0 else 'negative', want, got)
else:
    low = claim.lower()
    if expected > 0:
        assert ('positive' in low or '> 0' in low or '>0' in low) and 'negative' not in low, \
            'sign(A)*sign(C) = + so the remaining factor is positive'
    else:
        assert ('negative' in low or '< 0' in low or '<0' in low) and 'positive' not in low, \
            'sign(A)*sign(C) = - so the remaining factor is negative'
"""),

    "parity_of_sum_of_integers": r"""
import sympy, ast
raw = conditions.get('terms', conditions.get('values', conditions.get('parities')))
assert raw is not None, 'the integers, or their parities, must be supplied'
s = str(raw).strip()
try:
    lst = ast.literal_eval(s)
    items = list(lst) if isinstance(lst, (list, tuple)) else [lst]
except Exception:
    items = [t.strip() for t in s.replace('(', '').replace(')', '').replace('[', '').replace(']', '').split(',') if t.strip()]
par = []
for it in items:
    t = str(it).strip().upper()
    if t in ('O', 'ODD'):
        par.append(1)
    elif t in ('E', 'EVEN'):
        par.append(0)
    else:
        v = sympy.sympify(str(it))
        assert v.is_integer is True, 'parity is defined only for integers; got %s' % (it,)
        par.append(int(v % 2))
assert par, 'no terms provided'
n_odd = sum(par)
expected = 'odd' if n_odd % 2 == 1 else 'even'
low = str(conclusion_claimed).lower()
assert ('odd' in low) != ('even' in low), 'the conclusion must state exactly one parity for the sum'
assert expected in low, \
    'parity is additive mod 2: %d of the %d terms are odd, so the sum is %s' % (n_odd, len(par), expected)
""".strip(),

    "regular_polygon_inscribed_in_circle": r"""
import sympy, re
n = sympy.sympify(str(conditions['n']))
assert n.is_integer and n >= 3, 'a polygon needs at least 3 sides'
R = sympy.sympify(str(conditions.get('radius', conditions.get('R', 'R'))))
side = sympy.simplify(2*R*sympy.sin(sympy.pi/n))
raw = str(conclusion_claimed)
low = raw.lower()
# n congruent isosceles triangles: apex 2*pi/n, legs R, base 2R sin(pi/n).
# Equilateral exactly when the base equals the leg, i.e. n = 6.
if 'equilateral' in low:
    assert sympy.simplify(side - R) == 0, \
        'the n triangles are equilateral only for n = 6; n = %s gives base %s, not R' % (n, side)
# Case matters: R and r are different symbols, so match the original text.
m = re.search(r'[Ss]ide(?:\s+length)?(?:\s+(?:is|equal to|of))?\s*[:=]?\s*([0-9A-Za-z_*/+\-\.\(\)\s]+?)\s*(?:[,.;]|$)', raw)
if m:
    try:
        claimed_side = sympy.sympify(m.group(1).strip().replace('^', '**'))
    except Exception:
        claimed_side = None
    if claimed_side is not None and claimed_side.free_symbols:
        assert sympy.simplify(claimed_side - side) == 0, \
            'the triangle side is 2*R*sin(pi/n) = %s, not %s' % (side, claimed_side)
m2 = re.search(r'(\d+)\s+(?:congruent\s+|isosceles\s+|equilateral\s+)*triangle', low)
if m2:
    assert sympy.simplify(sympy.Integer(int(m2.group(1))) - n) == 0, \
        'a regular n-gon splits into n triangles; the claim says %s with n = %s' % (m2.group(1), n)
""".strip(),

    "parabola_chord_length_parametric": _body(r"""
a = sympy.sympify(str(conditions['a']))
assert sympy.simplify(a) != 0, 'y^2 = 4ax is a parabola only for a != 0'
t1 = sympy.sympify(str(conditions['t1']))
t2 = sympy.sympify(str(conditions['t2']))
assert sympy.simplify(t1 - t2) != 0, 'a chord needs two distinct parameters'
target_sq = sympy.expand(_realify(a**2*(t1 - t2)**2*((t1 + t2)**2 + 4)))
dist2 = sympy.expand(_realify((a*t1**2 - a*t2**2)**2 + (2*a*t1 - 2*a*t2)**2))
assert sympy.simplify(dist2 - target_sq) == 0, 'internal check: the chord length formula'
s = str(conclusion_claimed).replace('^', '**')
claimed = _side_expr(s.rpartition('=')[2]) if '=' in s else _side_expr(s)
assert sympy.simplify(sympy.expand(_realify(claimed**2) - target_sq)) == 0, \
    'the chord joining t1 and t2 has length |a|*|t1-t2|*sqrt((t1+t2)^2+4), of square %s; the claim squares to %s' % (
        target_sq, sympy.expand(_realify(claimed**2)))
"""),

    "parabola_focal_distance_parametric": _body(r"""
a = sympy.sympify(str(conditions['a']))
assert sympy.simplify(a) != 0, 'y^2 = 4ax is a parabola only for a != 0'
t = sympy.sympify(str(conditions['t']))
# focus (a, 0); the focal distance of (a t^2, 2 a t) is |a|(1 + t^2)
target_sq = sympy.expand(_realify(a**2*(1 + t**2)**2))
px, py = a*t**2, 2*a*t
dist2 = sympy.expand(_realify((px - a)**2 + py**2))
assert sympy.simplify(dist2 - target_sq) == 0, 'internal check: the focal distance formula'
s = str(conclusion_claimed).replace('^', '**')
claimed = _side_expr(s.rpartition('=')[2]) if '=' in s else _side_expr(s)
assert sympy.simplify(sympy.expand(_realify(claimed**2) - target_sq)) == 0, \
    'the focal distance is |a|*(1 + t^2), of square %s; the claim squares to %s' % (
        target_sq, sympy.expand(_realify(claimed**2)))
"""),

    "line_circle_tangency_distance_criterion": r"""
import sympy
d = sympy.sympify(str(distance))
r = sympy.sympify(str(radius))
gap = sympy.simplify(d - r)
assert gap.is_number, 'the distance and the radius must be numeric to decide tangency'
low = str(conclusion_claimed).lower()
denies = any(_n in low for _n in ('not tangent', 'no tangent', 'does not touch', 'secant',
                                  'two points', 'misses', 'no intersection'))
# The criterion is an iff, so BOTH directions are checked: d = r must force a
# tangency claim, and d != r must force its denial.
if gap == 0:
    assert not denies, 'the distance equals the radius, so the line IS tangent; the claim denies it'
    assert 'tangent' in low, 'the conclusion must state that the line is tangent'
else:
    assert denies, \
        'the distance %s differs from the radius %s, so the line is NOT tangent (a secant when d < r, missing the circle when d > r); the claim asserts tangency' % (d, r)
""".strip(),

    "leibniz_integral_rule": _body(r"""
x = sympy.Symbol(str(conditions.get('variable', 'x')))
t = sympy.Symbol(str(conditions.get('integration_variable', 't')))
g = sympy.sympify(str(conditions['integrand']))
u = sympy.sympify(str(conditions.get('upper_limit', conditions.get('upper'))))
l = sympy.sympify(str(conditions.get('lower_limit', conditions.get('lower'))))
# The general rule: the two boundary terms PLUS the integral of the partial
# derivative with respect to the parameter. The familiar FTC-plus-chain-rule
# form is the special case of an integrand free of x, where the last term is 0.
target = (g.subs(t, u)*sympy.diff(u, x)
          - g.subs(t, l)*sympy.diff(l, x)
          + sympy.Integral(sympy.diff(g, x), (t, l, u)))
s = str(conclusion_claimed).replace('^', '**')
claimed = _side_expr(s.rpartition('=')[2]) if '=' in s else _side_expr(s)
assert sympy.simplify(sympy.expand(claimed.doit() - target.doit())) == 0, \
    "F'(x) = g(u,x)u' - g(l,x)l' + Integral(dg/dx) = %s, not %s" % (target, claimed)
"""),

    "arithmetic_series_sum": _body(r"""
a = sympy.sympify(str(conditions['first_term']))
d = sympy.sympify(str(conditions['common_difference']))
n = sympy.sympify(str(conditions.get('num_terms', conditions.get('n'))))
target = sympy.simplify(n*(2*a + (n - 1)*d)/2)
L, R = _sides(conclusion_claimed)
assert L is not None or R is not None, 'the conclusion must be an equation with at least one parsable side'
ok = any(side is not None and sympy.simplify(sympy.expand(side - target)) == 0 for side in (L, R))
assert ok, \
    'the sum of the first n terms is n/2*(2a + (n-1)d) = %s; neither side of the claim states that' % (target,)
"""),
}

# ══════════════════════════════════════════════════════════════════════════
# 7. Standalone new entries.
# ══════════════════════════════════════════════════════════════════════════
NEW_THEOREMS = {
    "arithmetic_series_sum": {
        "domain": "algebra",
        "conditions": (
            "An arithmetic progression with 'first_term' a, 'common_difference' "
            "d, and a number of terms 'num_terms' n."),
        "conclusion": (
            "The sum of the first n terms is S_n = n/2*(2a + (n - 1)d), "
            "equivalently n/2*(first + last). The triangular numbers "
            "1 + 2 + ... + n = n(n+1)/2 are the case a = d = 1."),
        "note": (
            "Restores content the first pass lost: triangular_number_sum was "
            "absorbed into arithmetic_progression_nth_term, but that entry holds "
            "the nth TERM, from which the SUM does not follow."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 8. New types the demotions need, written rather than assumed.
# ══════════════════════════════════════════════════════════════════════════
NEW_TYPES = {
    "solve_inequality": {
        "name": "SolveInequality",
        "category": "algebra",
        "description": (
            "Solve a single inequality (a Relational of any polynomial degree, "
            "strict or non-strict) in one variable and return its solution set. "
            "Verification compares SOLUTION SETS, not syntax, so 2*x > 8, x > 4 "
            "and 4 < x are one answer while a wrong boundary or a flipped "
            "direction is a different set. Replaces the "
            "linear_inequality_solution_rule theorem: solving an inequality is a "
            "computation, not an implication whose hypotheses can fail."),
        "signature": {"inputs": {"inequality": "Relational", "variable": "Symbol"},
                      "output": "Relational"},
        "preconditions": ["inequality is a relational in one variable",
                          "the solution set is expressible as an interval or union of intervals"],
        "verify": {"method": "sympy_solve_inequality",
                   "code": "solveset(inequality, variable, Reals) == solveset(claimed, variable, Reals)"},
        "depends_on": [],
        "tags": ["inequality", "algebra"],
    },
    "filter_set_by_predicate": {
        "name": "FilterSetByPredicate",
        "category": "algebra",
        "description": (
            "Select the members of a finite set satisfying a predicate (e.g. "
            "keep the positive roots, keep the candidates in range). Replaces "
            "the select_positive_value theorem and closes the hole left when "
            "solution_set_inequality_filter was demoted to a type that was never "
            "written."),
        "signature": {"inputs": {"values": "List[Value]", "predicate": "Relational"},
                      "output": "List[Value]"},
        "preconditions": ["values is a finite explicit list",
                          "the predicate is decidable at every member"],
        "verify": {"method": "verify_filter_set",
                   "code": "[v for v in values if predicate(v)] == claimed"},
        "depends_on": [],
        "tags": ["set", "filter"],
    },
    "integers_in_interval": {
        "name": "IntegersInInterval",
        "category": "algebra",
        "description": (
            "Enumerate the integers lying in an interval, with either endpoint "
            "open or closed. Replaces the unique_integer_in_interval theorem and "
            "closes the hole left when least_integer_greater_than_bound was "
            "demoted; uniqueness is an output here, not a hypothesis."),
        "signature": {"inputs": {"lower": "Value", "upper": "Value",
                                 "lower_open": "Boolean", "upper_open": "Boolean"},
                      "output": "List[Integer]"},
        "preconditions": ["the interval bounds are numeric"],
        "verify": {"method": "verify_integers_in_interval",
                   "code": "sorted(Z & Interval(lower, upper)) == sorted(claimed)"},
        "depends_on": [],
        "tags": ["integers", "interval"],
    },
    "extract_curve_features": {
        "name": "ExtractCurveFeatures",
        "category": "geometry",
        "description": (
            "Read named features off a curve given in standard form: slope, "
            "y-intercept and x-intercept of a line; centre, radius and radius "
            "squared of a circle. ABSORBS extract_line_features, whose slope and "
            "intercept are the line case of this operation. Replaces four "
            "theorems that were definitions asserting themselves "
            "(x_intercept_definition, y_intercept_definition, "
            "circle_standard_form_radius, point_slope_form)."),
        "signature": {"inputs": {"equation": "Equality", "feature": "String"},
                      "output": "Value"},
        "preconditions": ["equation is a line or a circle in a recognisable standard form",
                          "the requested feature is defined for that curve"],
        "verify": {"method": "verify_curve_features",
                   "code": "feature read off the standard form == claimed"},
        "depends_on": [],
        "tags": ["geometry", "line", "circle"],
        "absorbed": [{"type_id": "extract_line_features",
                      "why": "A line's slope and y-intercept are the line case of reading "
                             "features off a standard form; one operation, not two."}],
    },
}

ABSORBED_TYPES = {
    "extract_line_features": (
        "extract_curve_features",
        "The slope and intercept of a line are the line case of reading "
        "features off a standard form. Merged, per the precedence rule, which "
        "applies to the types namespace too."),
}


# ══════════════════════════════════════════════════════════════════════════
# Mechanical, registry-wide: sympy.Eq(...) without evaluate=False
# ══════════════════════════════════════════════════════════════════════════
def patch_eq_evaluate_false(code: str) -> tuple[str, int]:
    """Insert `evaluate=False` into every bare `sympy.Eq(...)` call.

    SymPy collapses `Eq(5, 5)` to `BooleanTrue` and `Eq(5, 6)` to
    `BooleanFalse` at construction, so a claim between two literal numbers
    never reaches the body's own `isinstance(C, sympy.Equality)` guard as an
    Equality -- it is rejected as "conclusion must be an equation" whether it
    is right or wrong. Forty-four entries build an Eq this way from a split
    string, and for numeric-only conclusions that made verification useless:
    `continuity_at_point_equates_value_and_limits` could not verify `5 = 5`.

    The substitution changes no mathematics -- it only stops the wrapper being
    thrown away before it is examined -- so it is applied registry-wide,
    including to entries this pass otherwise leaves alone.
    """
    out: list[str] = []
    i = n = 0
    marker = "sympy.Eq("
    while True:
        j = code.find(marker, i)
        if j == -1:
            out.append(code[i:])
            break
        out.append(code[i:j])
        depth = 0
        k = j + len(marker) - 1
        start_args = k + 1
        while k < len(code):
            if code[k] == '(':
                depth += 1
            elif code[k] == ')':
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if 'evaluate=' in code[start_args:k]:
            out.append(code[j:k + 1])
        else:
            out.append(code[j:k] + ", evaluate=False)")
            n += 1
        i = k + 1
    return "".join(out), n


# ══════════════════════════════════════════════════════════════════════════
# Safety
# ══════════════════════════════════════════════════════════════════════════
def pipeline_is_live(db_path: Path, quiet_minutes: float = 3.0) -> tuple[bool, str]:
    """merge_proposals rewrites the whole registry file, so a concurrent commit
    would clobber this surgery or be clobbered by it.

    The first pass checked only the state DB. That is not enough: an idle
    console is still a console, and a run can start between the check and the
    write, so the listening socket is checked too.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            if s.connect_ex(("127.0.0.1", CONSOLE_PORT)) == 0:
                return True, (f"something is listening on the console port {CONSOLE_PORT} "
                              f"(stop `python -m pipeline.server` first)")
    except Exception:
        pass
    if not db_path.exists():
        return False, "no state DB, nothing listening"
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    cur.execute("SELECT COUNT(*) n FROM problems WHERE status IN "
                "('ANNOTATING','CORRECTING','MERGING')")
    busy = cur.fetchone()["n"]
    cur.execute("SELECT MAX(ts) t FROM llm_calls")
    last = cur.fetchone()["t"] or 0
    con.close()
    age_min = (time.time() - last) / 60 if last else 1e9
    if busy:
        return True, f"{busy} problem(s) mid-flight (ANNOTATING/CORRECTING/MERGING)"
    if age_min < quiet_minutes:
        return True, f"last LLM call {age_min:.1f} min ago (quiet period is {quiet_minutes})"
    return False, f"idle for {age_min:.1f} min, nothing on port {CONSOLE_PORT}"


def usage_counts() -> dict[str, int]:
    """How many saved annotation steps cite each theorem id."""
    counts: dict[str, int] = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("theorem", "theorem_id") and isinstance(v, str):
                    counts[v] = counts.get(v, 0) + 1
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for root in (config.BASE_DIR / "type_annotations", config.ANNOTATIONS_TRAINING_ROOT):
        if not root.exists():
            continue
        for f in root.rglob("*.json"):
            try:
                walk(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                continue
    return counts


# ══════════════════════════════════════════════════════════════════════════
# Plan / apply
# ══════════════════════════════════════════════════════════════════════════
def plan(registry: dict) -> list[tuple[str, str, str]]:
    th = registry.get("known_theorems", {})
    ty = registry.get("types", {})
    actions: list[tuple[str, str, str]] = []
    for survivor, absorbed in MERGE.items():
        for tid, why in absorbed:
            if tid in th:
                actions.append(("MERGE", tid, f"-> `{survivor}` — {why}"))
    for tid, spec in GENERALISE.items():
        if tid in th:
            actions.append(("GENERALISE", tid, f"-> `{spec['new_id']}` — {spec['why']}"))
    for tid, spec in RESTATE.items():
        if tid in th:
            actions.append(("GENERALISE", tid, f"restated in place — {spec['why']}"))
    for tid, (target, why) in DEMOTE_OPERATION.items():
        if tid in th:
            actions.append(("DEMOTE_OPERATION", tid, f"-> type `{target}` — {why}"))
    for tid, (target, why) in DEMOTE_DEFINITION.items():
        if tid in th:
            actions.append(("DEMOTE_DEFINITION", tid, f"-> type `{target}` — {why}"))
    for tid, why in STASH.items():
        if tid in th:
            actions.append(("STASH", tid, why))
    for tid, spec in REPAIR.items():
        if tid in th:
            actions.append(("REPAIR", tid, spec["why"]))
    for tid in VERIFICATION:
        if tid in th or tid in NEW_SURVIVORS or tid in NEW_THEOREMS or \
                any(s["new_id"] == tid for s in GENERALISE.values()):
            actions.append(("REVERIFY", tid, "falsifiable replacement body (tested true/false/negated)"))
    for type_id in NEW_TYPES:
        if type_id not in ty:
            actions.append(("NEW_TYPE", type_id, NEW_TYPES[type_id]["description"][:120]))
    for type_id, (survivor, why) in ABSORBED_TYPES.items():
        if type_id in ty:
            actions.append(("MERGE_TYPE", type_id, f"-> `{survivor}` — {why}"))
    return actions


def apply_plan(registry: dict, stash_records: list) -> dict:
    th = registry["known_theorems"]
    ty = registry["types"]
    today = date.today().isoformat()

    # Snapshot BEFORE anything is touched. A merge survivor is mutated (its
    # `absorbed` list grows) before the repair step stows it, so stowing from
    # the live dict would capture this audit's own annotations instead of the
    # pre-audit entry. "Verbatim" has to mean verbatim, or the stash is not a
    # reliable way back.
    pristine = {
        "known_theorems": copy.deepcopy(registry["known_theorems"]),
        "types": copy.deepcopy(registry["types"]),
    }

    def stow(namespace: str, entry_id: str, action: str, reason: str, replaced_by=None):
        src = pristine[namespace]
        if entry_id not in src:
            return
        stash_records.append({
            "id": entry_id,
            "namespace": namespace,
            "action": action,
            "reason": reason,
            "replaced_by": replaced_by,
            "source_problem": src[entry_id].get("source_problem"),
            "approved_by": src[entry_id].get("approved_by"),
            "definition": copy.deepcopy(src[entry_id]),
        })

    removed_for: dict[str, str] = {}

    # --- 1. MERGE ---------------------------------------------------------
    for survivor, absorbed in MERGE.items():
        if survivor in NEW_SURVIVORS and survivor not in th:
            spec = dict(NEW_SURVIVORS[survivor])
            spec.pop("domain_note", None)
            th[survivor] = {
                "domain": spec["domain"],
                "conditions": spec["conditions"],
                "conclusion": spec["conclusion"],
                "verification": VERIFICATION.get(survivor, "NEEDS_NEW_VERIFICATION"),
                "added_in": registry.get("mathtypes_version", "0.2.0-alpha"),
                "source_problem": next((th[t].get("source_problem") for t, _ in absorbed if t in th), None),
                "approved_by": "human",
                "absorbed": [],
                "consolidation_note": "created by the 2026-09-15 registry audit to hold what its absorbed entries each stated in part",
            }
        for tid, why in absorbed:
            if tid not in th:
                continue
            stow("known_theorems", tid, "MERGE", why, survivor)
            removed_for[tid] = f"merged into {survivor}: {why}"
            del th[tid]
            if survivor in th:
                th[survivor].setdefault("absorbed", []).append({"theorem_id": tid, "why": why})

    # --- 2. GENERALISE ----------------------------------------------------
    for tid, spec in GENERALISE.items():
        if tid not in th:
            continue
        stow("known_theorems", tid, "GENERALISE", spec["why"], spec["new_id"])
        old = th.pop(tid)
        removed_for[tid] = f"generalised to {spec['new_id']}: {spec['why']}"
        th[spec["new_id"]] = {
            "domain": spec["domain"],
            "conditions": spec["conditions"],
            "conclusion": spec["conclusion"],
            "verification": VERIFICATION.get(spec["new_id"], "NEEDS_NEW_VERIFICATION"),
            "added_in": registry.get("mathtypes_version", "0.2.0-alpha"),
            "source_problem": old.get("source_problem"),
            "approved_by": old.get("approved_by", "human"),
            "generalised_from": tid,
            "consolidation_note": spec["why"],
        }
    for tid, spec in RESTATE.items():
        if tid not in th:
            continue
        stow("known_theorems", tid, "GENERALISE", spec["why"], tid)
        th[tid]["conditions"] = spec["conditions"]
        th[tid]["conclusion"] = spec["conclusion"]
        th[tid]["consolidation_note"] = spec["why"]

    # --- 3. DEMOTE --------------------------------------------------------
    for tid, (target, why) in {**DEMOTE_OPERATION, **DEMOTE_DEFINITION}.items():
        if tid not in th:
            continue
        kind = "DEMOTE_OPERATION" if tid in DEMOTE_OPERATION else "DEMOTE_DEFINITION"
        stow("known_theorems", tid, kind, why, f"type:{target}")
        removed_for[tid] = f"demoted to the {target} type: {why}"
        del th[tid]

    # --- 4. STASH ---------------------------------------------------------
    for tid, why in STASH.items():
        if tid not in th:
            continue
        stow("known_theorems", tid, "STASH", why, None)
        removed_for[tid] = f"removed: {why}"
        del th[tid]

    # --- 5. REPAIR (stash the pre-edit entry, then edit in place) ---------
    for tid, spec in REPAIR.items():
        if tid not in th:
            continue
        stow("known_theorems", tid, "REPAIR", spec["why"], tid)
        th[tid]["conditions"] = spec["conditions"]
        th[tid]["conclusion"] = spec["conclusion"]
        th[tid]["consolidation_note"] = spec["why"]

    # --- 6. New standalone theorems --------------------------------------
    for tid, spec in NEW_THEOREMS.items():
        if tid in th:
            continue
        th[tid] = {
            "domain": spec["domain"],
            "conditions": spec["conditions"],
            "conclusion": spec["conclusion"],
            "verification": VERIFICATION.get(tid, "NEEDS_NEW_VERIFICATION"),
            "added_in": registry.get("mathtypes_version", "0.2.0-alpha"),
            "source_problem": "registry-audit-2026-09-15",
            "approved_by": "human",
            "consolidation_note": spec["note"],
        }

    # --- 7. REVERIFY ------------------------------------------------------
    for tid, code in VERIFICATION.items():
        if tid in th and th[tid].get("verification") != code:
            # already stashed above if it was merged/repaired; stash otherwise
            if not any(r["id"] == tid for r in stash_records):
                stow("known_theorems", tid, "REVERIFY",
                     "verification body replaced with one that can fail", tid)
            th[tid]["verification"] = code

    # --- 8. New types, and the type-level merge ---------------------------
    for type_id, spec in NEW_TYPES.items():
        if type_id in ty:
            continue
        ty[type_id] = {
            **spec,
            "added_in": registry.get("mathtypes_version", "0.2.0-alpha"),
            "source_problem": "registry-audit-2026-09-15",
            "approved_by": "human",
        }
    for type_id, (survivor, why) in ABSORBED_TYPES.items():
        if type_id in ty:
            stow("types", type_id, "MERGE_TYPE", why, survivor)
            removed_for[type_id] = f"type merged into {survivor}: {why}"
            del ty[type_id]
            # Re-point any retained type that depended on the absorbed one, or
            # the registry is left internally inconsistent -- the failure mode
            # quarantine_eval_sourced.py refuses to write rather than repair.
            for other_id, other in ty.items():
                deps = other.get("depends_on", [])
                if isinstance(deps, list) and type_id in deps:
                    other["depends_on"] = [survivor if d == type_id else d for d in deps]
                    seen: set = set()
                    other["depends_on"] = [d for d in other["depends_on"]
                                           if not (d in seen or seen.add(d))]

    # --- 9. Mechanical registry-wide Eq patch ----------------------------
    patched_entries = 0
    patched_sites = 0
    for tid, entry in th.items():
        body = entry.get("verification", "")
        new_body, n = patch_eq_evaluate_false(body)
        if n:
            if not any(r["id"] == tid for r in stash_records):
                stow("known_theorems", tid, "PATCH_EQ_EVALUATE_FALSE",
                     "sympy.Eq(...) built from a split string without evaluate=False: "
                     "SymPy collapses a numeric equality to BooleanTrue/BooleanFalse "
                     "before the body's isinstance guard sees it", tid)
            entry["verification"] = new_body
            patched_entries += 1
            patched_sites += n

    registry.setdefault("theorem_consolidation", {})
    prior = registry["theorem_consolidation"]
    history = prior.get("history", [])
    if prior.get("date") and prior.get("date") != today:
        history.append({k: v for k, v in prior.items() if k != "history"})
    registry["theorem_consolidation"] = {
        "date": today,
        "removed": removed_for,
        "rationale": (
            "Second registry audit, run under the precedence rule now in "
            "prompts/registry_audit.md: merge before demote, demote before "
            "removal, and removal only on a concrete defect. Also patched "
            f"{patched_sites} sympy.Eq call sites across {patched_entries} entries "
            "that omitted evaluate=False, which made every numeric-only "
            "conclusion unverifiable. Every touched entry, including repaired "
            "ones, is stowed verbatim in registry_stash.json. "
            "See pipeline/audit_registry_v2.py."),
        "history": history,
        "stash": config.REGISTRY_STASH_PATH.name,
    }
    registry["last_updated"] = today
    registry["registry_generation"] = registry.get("registry_generation", 0) + 1
    return registry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the registry (default: dry run)")
    ap.add_argument("--force", action="store_true", help="skip the live-pipeline check")
    args = ap.parse_args()

    live, detail = pipeline_is_live(config.DB_PATH)
    if live and not args.force:
        print(f"REFUSING: pipeline looks live — {detail}.")
        print("The registry is rewritten wholesale on every merge, so stop the run first.")
        return 2
    print(f"pipeline check: {detail}")

    registry = registry_io.load_registry()
    before_th = len(registry.get("known_theorems", {}))
    before_ty = len(registry.get("types", {}))
    uses = usage_counts()

    actions = plan(registry)
    by_kind: dict[str, list] = {}
    for kind, tid, why in actions:
        by_kind.setdefault(kind, []).append((tid, why))

    order = ["MERGE", "GENERALISE", "DEMOTE_OPERATION", "DEMOTE_DEFINITION",
             "REPAIR", "REVERIFY", "STASH", "NEW_TYPE", "MERGE_TYPE"]
    for kind in order:
        rows = by_kind.get(kind, [])
        if not rows:
            continue
        print(f"\n{kind}  ({len(rows)})")
        for tid, why in rows:
            u = uses.get(tid, 0)
            tag = f"  [{u} saved step{'s' if u != 1 else ''}]" if u else ""
            print(f"  - {tid}{tag}\n      {why}")

    # blast radius
    leaving = set()
    for survivor, absorbed in MERGE.items():
        leaving |= {t for t, _ in absorbed}
    leaving |= set(GENERALISE) | set(DEMOTE_OPERATION) | set(DEMOTE_DEFINITION) | set(STASH)
    leaving &= set(registry.get("known_theorems", {}))
    dangling = sorted(((t, uses.get(t, 0)) for t in leaving), key=lambda kv: -kv[1])
    total_dangling = sum(n for _, n in dangling)
    print(f"\nBLAST RADIUS: {total_dangling} saved step(s) cite an id that will no longer resolve")
    for t, n in dangling:
        if n:
            print(f"  {n:3d}  {t}")
    print("  (saved annotations are historical records and are not rewritten; the "
          "stash makes every one of these recoverable)")

    sim = copy.deepcopy(registry)
    sim_records: list = []
    sim = apply_plan(sim, sim_records)
    print(f"\ntheorems: {before_th} -> {len(sim['known_theorems'])}")
    print(f"types:    {before_ty} -> {len(sim['types'])}")
    print(f"stash:    {len(sim_records)} entr{'y' if len(sim_records) == 1 else 'ies'} stowed verbatim")

    if not args.apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    backup = Path(str(config.REGISTRY_PATH) + f".bak.{int(time.time())}")
    shutil.copy2(config.REGISTRY_PATH, backup)

    records: list = []
    registry = apply_plan(registry, records)

    stash = (config.load_json(config.REGISTRY_STASH_PATH)
             if config.REGISTRY_STASH_PATH.exists() else
             {"reason": "entries merged, demoted, generalised, repaired or removed by a "
                        "registry audit; kept so no decision here is irreversible",
              "restore_by": "merge an entry's `definition` back under registry.json's "
                            "`types` / `known_theorems` — the definitions here are verbatim "
                            "and complete, including entries that survive in modified form",
              "stashed": []})
    stash["stashed"].append({
        "date": date.today().isoformat(),
        "audit": "pipeline/audit_registry_v2.py",
        "registry_generation_before": registry.get("registry_generation", 1) - 1,
        "entries": records,
    })
    config.save_json_atomic(config.REGISTRY_STASH_PATH, stash)
    registry_io.save_registry(registry)

    print(f"\nwritten. registry backup: {backup.name}")
    print(f"stash: {config.REGISTRY_STASH_PATH.name} (+{len(records)} entries)")
    print(f"registry now: {len(registry['types'])} types, "
          f"{len(registry['known_theorems'])} theorems "
          f"(generation {registry['registry_generation']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
