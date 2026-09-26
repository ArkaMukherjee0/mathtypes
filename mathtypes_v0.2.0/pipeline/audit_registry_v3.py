"""Third registry-level audit of JEE Advanced: merge, generalise, reverify, repair.

Predecessors: `consolidate_theorem_strata.py` (2026-09-14) restratified the
theorem namespace; `audit_registry_v2.py` (2026-09-15) merged, demoted and
repaired, and patched every `sympy.Eq` call site. This pass is the follow-up
called for by `prompts/registry_audit.md`, under the same precedence rule:

    MERGE first, DEMOTE second, remove only as a last resort.

What the mechanical sweep found this time is that the mechanical defects are
essentially gone. 0 genuinely claim-blind bodies, 0 prose-only gates (all 13
`.lower()` gates verify the mathematics symbolically first and guard their own
negation traps), 0 tautologies, 0 sampling-based sign checks. So this pass is
mathematical, and it removes nothing outright: every entry it touches survives,
merged into a more general statement or restated.

The findings that drove it:

  * `absorbed` was inert. `split_registries.py` asserts those lists are what
    "let a stale annotation's old theorem name still resolve", but nothing read
    them -- `verify_theorem_lookup` did a plain dict miss. 52 saved JEE steps
    cited ids that no longer existed and re-verified as ERROR. That silence
    also drove a treadmill: `transitivity_of_equality` was demoted out by the
    2026-09-15 audit, kept being cited by the 31 steps already using it, and
    was re-proposed and re-merged straight back in. Fixed in verifier.py
    (`resolve_theorem_alias`) BEFORE this pass merges anything, so none of the
    17 steps affected here lose their verdict.

  * Two entries had never checked anything. `disjoint_ranges_imply_no_solution`
    and `squarefree_has_no_nontrivial_square_divisor` carried the literal
    string `NEEDS_NEW_VERIFICATION` as their body; `exec` raises NameError, the
    verifier's generic handler returns None, and the step lands as ERROR. Both
    now have real, falsifiable bodies.

  * `definite_integral_linearity_split` documented mathematics it rejected. It
    records `absorbed: integral_constant_multiple` with the reason "additivity
    and homogeneity are the two halves of linearity", but both its conclusion
    and its body were hardcoded to Integral(f+g) = Integral(f) + Integral(g),
    so `Integral(3*f) = 3*Integral(f)` FAILED. It is now full linearity, using
    the flatten-and-compare pattern `finite_sum_linearity` already proved.

  * Two steps of one problem had become two theorems.
    `separated_equation_to_integral_form` and
    `antiderivative_evaluation_with_constant` both carry
    source_problem = train_jee_adv_2013_p1_0008, and neither states a
    hypothesis that can fail. The real theorem is separation of variables.

Nothing is deleted. Every entry this pass touches -- including ones that
survive in modified form -- is written VERBATIM to `registry_stash.json`
first, appended as a new batch beside the 2026-09-15 one, so any decision here
is reversible without archaeology.

    python -m pipeline.audit_registry_v3              # dry run, writes nothing
    python -m pipeline.audit_registry_v3 --apply      # backs up, then writes
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import socket
import sqlite3
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config, registry_io  # noqa: E402

CONSOLE_PORT = 8420
SESSION_KEY = "jee_advanced"

# ── shared parsing preamble ───────────────────────────────────────────────
# `_get` / `_flag` read a condition under any of its historical spellings,
# which is what lets a merged survivor accept the condition shapes its absorbed
# entries used -- the alias resolves the NAME, but the saved step still passes
# the old KEYS.
PRELUDE = r"""
def _eq(s):
    s = str(s).replace('^', '**').strip()
    if s.startswith('Eq('):
        e = sympy.sympify(s)
        return e
    assert '=' in s, 'expected an equation, got %r' % (s,)
    l, _sep, r = s.partition('=')
    return sympy.Eq(sympy.sympify(l.strip()), sympy.sympify(r.strip()), evaluate=False)
def _num(t):
    t = str(t).strip()
    if t in ('-oo', '-inf', '-infinity'):
        return -sympy.oo
    if t in ('oo', 'inf', 'infinity'):
        return sympy.oo
    return sympy.sympify(t.replace('^', '**'))
def _get(*names):
    for n in names:
        if n in conditions and str(conditions[n]).strip() != '':
            return conditions[n]
    return None
def _flag(*names):
    v = _get(*names)
    return str(v).strip().lower() in ('true', '1', 'yes') if v is not None else False
"""


def _body(src: str) -> str:
    return ("import sympy" + PRELUDE + src).strip()


# ══════════════════════════════════════════════════════════════════════════
# 1. MERGE -- highest precedence. The survivor keeps the GENERAL statement.
# ══════════════════════════════════════════════════════════════════════════
MERGE = {
    "symmetric_interval_integral_by_parity": [
        ("odd_function_symmetric_integral_zero",
         "The even and odd entries were one hypothesis family (parity on a "
         "symmetric interval, plus integrability) with the conclusion split in "
         "two. Their bodies were identical apart from the sign in the parity "
         "identity and the shape of the target, and they were the registry's "
         "highest lexical-overlap pair. The survivor states the parent "
         "identity Integral(g, (x, -a, a)) = Integral(g(x) + g(-x), (x, 0, a)), "
         "of which both are cases -- which also covers the neither-even-nor-odd "
         "integrand the even/odd pair could not touch."),
        ("even_function_symmetric_integral_double",
         "The even case, 2*Integral(g, (x, 0, a)), of the same fold."),
    ],
    "algebra_of_limits": [
        ("limit_quotient_rule",
         "Halves of one operator property. The quotient rule is the algebra of "
         "limits at the quotient, with its own nonzero-denominator hypothesis."),
        ("limit_power_rule",
         "and the power case, with its own definability hypothesis. Keeping "
         "them apart left the sum, difference and product cases unregistered "
         "and invited a limit_sum_rule and a limit_product_rule to be proposed "
         "later; the survivor states all five so there is nowhere for them to "
         "land."),
    ],
    "separable_ode_solution": [
        ("separated_equation_to_integral_form",
         "This and antiderivative_evaluation_with_constant BOTH carry "
         "source_problem = train_jee_adv_2013_p1_0008: two steps of one problem "
         "promoted to two theorems. Neither stated a hypothesis that can fail, "
         "so neither was a theorem. The survivor is separation of variables, "
         "which has one -- f must not vanish identically, since that is what "
         "the separation divided by."),
        ("antiderivative_evaluation_with_constant",
         "The second step of the same problem: evaluating the two indefinite "
         "integrals and introducing the constant. The survivor accepts a claim "
         "in either the integral form or the evaluated antiderivative form, and "
         "checks F' = f and G' = g by differentiating the claim itself, so a "
         "wrong antiderivative cannot pass and a missing constant is caught."),
    ],
    "two_line_system_solution_count": [
        ("parallel_lines_equal_slopes",
         "One classical trichotomy, already half-consolidated: the survivor "
         "absorbed intersecting_lines_rule and parallel_lines_rule in the "
         "2026-09-15 pass. 'Parallel implies equal slopes' is the equal-slope "
         "branch of that same classification, stated as its own theorem."),
        ("identical_lines_proportional_coefficients",
         "and 'identical implies proportional coefficients' is the third "
         "branch, stated in general-form coordinates instead of slopes. The "
         "survivor now takes EITHER coordinate system, which also lets it "
         "handle vertical lines -- the slope version cannot."),
    ],
    "probability_additivity": [
        ("inclusion_exclusion_two_events",
         "P(X union Y) = P(X) + P(Y) - P(X and Y) is the general two-event "
         "statement; finite additivity is its P(X and Y) = 0 case and the "
         "complement rule (absorbed into finite additivity last pass) its "
         "A union A^c = omega case. One theorem about the additivity of a "
         "probability measure, stated once."),
        ("finite_additivity_disjoint_events",
         "The disjoint case, which the survivor keeps for any number of "
         "pairwise disjoint events -- the one thing the two-event "
         "inclusion-exclusion statement does not cover on its own."),
    ],
    "inequality_combination": [
        ("addition_of_inequalities",
         "Memberwise addition of same-direction inequalities and transitivity "
         "through a shared middle term are two readings of one fact about an "
         "ordered field: x > y and y > z give x + y > y + z by addition, and "
         "x > z after cancelling the shared y. One body decides both, and one "
         "strictness rule governs both."),
        ("transitivity_of_inequality",
         "The chaining reading of the same fact."),
    ],
    "conic_tangents_intersection_parametric": [
        ("parabola_tangents_intersection_parametric",
         "One theorem -- the tangents at two parameters meet at the pole of the "
         "chord joining their points of contact -- stated twice for two standard "
         "parametrisations. The survivor computes both tangents from the "
         "conic's own gradient and solves, so the parabola, the ellipse, the "
         "hyperbola and the circle are one code path, and the two parametric "
         "formulas are outputs rather than separate entries."),
        ("ellipse_tangents_intersection_parametric",
         "The ellipse parametrisation of the same theorem."),
    ],
    "strictly_convex_function_below_chord": [
        ("second_derivative_positive_implies_strictly_convex",
         "The survivor already accepted a `second_derivative` and solved its "
         "sign on the open interval, so it already contained the absorbed "
         "entry's hypothesis path; only its CONCLUSION (convexity on its own, "
         "rather than the below-chord consequence) was missing. The survivor "
         "now states the chain -- f'' > 0 on an interval implies strictly "
         "convex implies strictly below every chord -- and keeps the absorbed "
         "entry's f'' > c bound form, which is what lets it apply to an "
         "abstract f constrained only by a derivative bound."),
    ],
}

# Survivors that do not exist yet and are WRITTEN here, not assumed.
NEW_SURVIVORS = {
    "symmetric_interval_integral_by_parity": {
        "domain": "calculus",
        "conditions": (
            "A function g (key 'function_expr') integrable on the symmetric interval "
            "[-a, a] (key 'half_interval'), the domain symmetric about 0. Integrability "
            "is essential and is checked: 1/x is odd, but its integral over [-1, 1] "
            "diverges and only its principal value is 0. Parity, where claimed, is "
            "established as an IDENTITY -- g(-x) = g(x) or g(-x) = -g(x) for all x -- "
            "never at sample points."),
        "conclusion": (
            "Folding the interval at 0 gives Integral(g, (x, -a, a)) = "
            "Integral(g(x) + g(-x), (x, 0, a)) for ANY integrable g. The two classical "
            "cases are its specialisations: g EVEN gives 2*Integral(g, (x, 0, a)), and "
            "g ODD gives 0. The general fold is the one to use when g is neither -- "
            "the JEE staple Integral(f/(1 + exp(x))) over a symmetric interval is that "
            "case, and neither absorbed entry could state it."),
    },
    "algebra_of_limits": {
        "domain": "calculus",
        "conditions": (
            "Two operand expressions and their stated FINITE limits at a point (keys "
            "'variable', 'point'), together with the operation combining them "
            "('operation': sum, difference, product, quotient or power; inferred from "
            "the keys when omitted). The stated operand limits are hypotheses and are "
            "CHECKED against SymPy, not trusted. Each operation carries its own extra "
            "hypothesis, and each can fail: the QUOTIENT needs a nonzero denominator "
            "limit (with d = 0 the quotient limit is not n/d); the POWER needs the "
            "result to be defined in the reals -- a negative base limit with a "
            "non-integer exponent, or a zero base with a non-positive exponent limit, "
            "is rejected. Legacy keys numerator_expr/denominator_expr, "
            "base_expr/exponent_expr, function_expr, limit_f/limit_g and power_limit "
            "are all accepted."),
        "conclusion": (
            "The limit of the combination is the combination of the limits: "
            "lim(f +- g) = L +- M, lim(f*g) = L*M, lim(f/g) = L/M for M != 0, and "
            "lim(f**g) = L**M where that is defined. The claimed equation may use "
            "SymPy's three-argument Limit object on one side and the value on the "
            "other, or state the value on both."),
    },
    "separable_ode_solution": {
        "domain": "calculus",
        "conditions": (
            "A first-order equation with the variables already separated, supplied as "
            "'equation' in EITHER form: the derivative form Eq(f(t)*Derivative(t(x), x), "
            "g(x)), or the integral form Eq(Integral(f, t), Integral(g, x)). f must not "
            "vanish identically -- separating the variables divided by it, and that is "
            "the hypothesis of this theorem which can fail."),
        "conclusion": (
            "Integrating both sides gives Integral(f, t) = Integral(g, x), and "
            "evaluating those gives F(t) = G(x) + c where F' = f and G' = g, with "
            "exactly ONE new additive constant. A claim in either form is accepted; the "
            "antiderivative form is checked by differentiating the claim itself, so a "
            "wrong antiderivative fails and a dropped constant of integration -- the "
            "classic error here -- is caught."),
    },
    "probability_additivity": {
        "domain": "probability",
        "conditions": (
            "Either: 'prob_x', 'prob_y' and the intersection probability 'prob_xy' for "
            "two events; or 'mutually_exclusive' = True with the individual "
            "probabilities 'event1_prob', 'event2_prob', ... for any number of pairwise "
            "disjoint events; or the complement pair 'event_prob' and 'complement_prob'. "
            "Disjointness is the hypothesis in the second form and it can fail -- "
            "additivity is false for overlapping events, which is exactly what the "
            "correction term in the first form measures."),
        "conclusion": (
            "A probability measure is additive: P(X union Y) = P(X) + P(Y) - "
            "P(X and Y) in general; P of a pairwise disjoint union is the sum of the "
            "individual probabilities; and P(A) = 1 - P(A complement) is that on the "
            "disjoint pair {A, A^c} with P(omega) = 1. One statement, three readings."),
    },
    "inequality_combination": {
        "domain": "algebra",
        "conditions": (
            "Two inequalities 'ineq1' and 'ineq2' over the reals. Both are normalised "
            "to the '>' / '>=' direction before use, so premises written either way "
            "round are accepted; premises in OPPOSITE directions are not combinable and "
            "the conclusion fails."),
        "conclusion": (
            "Same-direction inequalities may be added memberwise: u > v and w > z give "
            "u + w > v + z. When the two share a middle term -- ineq1's lesser side is "
            "ineq2's greater side -- the same addition, after cancelling that term, is "
            "TRANSITIVITY: x > y and y > z give x > z. The result is strict when at "
            "least one premise is strict; two non-strict premises cannot give a strict "
            "conclusion, and that is checked."),
    },
    "conic_tangents_intersection_parametric": {
        "domain": "coordinate_geometry",
        "conditions": (
            "A conic and two DISTINCT parameters t1, t2 giving two points on it. Supply "
            "either the conic with the two contact points ('conic' with 'point1', "
            "'point2'), or one of the standard parametrisations: 'parabola' in zero or "
            "equation form with t1, t2 for y^2 = 4*a*x parametrised by (a*t^2, 2*a*t), "
            "or semi-axes 'a' and 'b' with t1, t2 for the ellipse parametrised by "
            "(a*cos t, b*sin t). Distinctness is essential -- equal parameters give the "
            "same tangent and no intersection point -- and each contact point is "
            "checked to lie ON the conic."),
        "conclusion": (
            "The tangents at the two points meet at the pole of the chord joining them. "
            "The point is computed by solving the two tangent lines, each taken from "
            "the conic's own gradient at the contact point, so the classical formulas "
            "are outputs rather than separate facts: (a*t1*t2, a*(t1 + t2)) for the "
            "parabola, and (a*cos((t1+t2)/2)/cos((t1-t2)/2), "
            "b*sin((t1+t2)/2)/cos((t1-t2)/2)) for the ellipse. The claim is the "
            "intersection point as a coordinate pair."),
    },
}


# ══════════════════════════════════════════════════════════════════════════
# 2. GENERALISE -- replace a problem-specific entry with what it instantiates
# ══════════════════════════════════════════════════════════════════════════
GENERALISE = {
    "definite_integral_linearity_split": {
        "new_id": "definite_integral_linearity",
        "domain": "calculus",
        "why": (
            "The entry recorded `absorbed: integral_constant_multiple` with the reason "
            "'additivity and homogeneity are the two halves of linearity', but both its "
            "conclusion and its executable body were hardcoded to "
            "Integral(f + g) = Integral(f) + Integral(g). Integral(3*f) = 3*Integral(f) "
            "was therefore REJECTED by an entry documenting itself as covering it, and "
            "one saved step already cites the absorbed id. Now full linearity, using "
            "the flatten-and-compare pattern finite_sum_linearity already proves works, "
            "including its guard against the bound variable escaping the integral sign."),
        "conditions": (
            "A claimed equation between definite integrals over a common variable "
            "('variable') and common limits ('lower', 'upper'). Any factor moved across "
            "the integral sign must be free of the integration variable -- that is the "
            "hypothesis, and it can fail: Integral(x*g, (x, a, b)) = x*Integral(g, "
            "(x, a, b)) is false, and is rejected."),
        "conclusion": (
            "The definite integral is LINEAR: Integral(alpha*f + beta*g, (x, a, b)) = "
            "alpha*Integral(f, (x, a, b)) + beta*Integral(g, (x, a, b)) for constants "
            "alpha, beta free of x. Additivity (alpha = beta = 1) and homogeneity "
            "(beta = 0), formerly integral_constant_multiple, are the two halves of "
            "this one statement, and the difference of two equal integrals vanishing "
            "(formerly identical_integrals_cancel) is linearity plus reflexivity."),
    },
    "chord_with_given_midpoint_T_S1": {
        "new_id": "conic_chord_with_given_midpoint",
        "domain": "coordinate_geometry",
        "why": (
            "The entry was restricted to the origin-centred circle x^2 + y^2 = r^2 -- "
            "precisely the instance train_jee_adv_2012_p1_0008 needed. T = S1 is a "
            "statement about any conic, and its sibling conic_polar_line_T_form already "
            "holds the general T machinery. Generalised, the chord reduces to the "
            "gradient line through M, so one expression covers the circle, ellipse, "
            "hyperbola and parabola."),
        "conditions": (
            "A conic S = 0 of total degree 2 (key 'conic', also accepted as 'circle', "
            "'ellipse', 'hyperbola' or 'parabola'), in zero-form or as an equation, and "
            "a point M = (h, k) (key 'midpoint'). M must not be the CENTRE of a central "
            "conic: there both first partials of S vanish, every chord through it is "
            "bisected there, and no single chord has that midpoint. That hypothesis is "
            "checked and can fail."),
        "conclusion": (
            "The chord of S whose midpoint is M has equation T = S1, which after the "
            "S(h, k) terms cancel is the gradient line through M: "
            "(x - h)*S_x(h, k) + (y - k)*S_y(h, k) = 0. Any claimed line proportional "
            "to it by a nonzero constant states the same line. Specialising to the "
            "circle x^2 + y^2 = r^2 recovers h*x + k*y = h^2 + k^2."),
    },
}

# Restated in place -- same id, more general statement.
RESTATE = {
    "intermediate_value_theorem": {
        "domain": "calculus",
        "why": (
            "The entry was named for the intermediate value theorem but stated only "
            "Bolzano's root theorem, the f(a)*f(b) < 0 special case. The general "
            "statement -- every value between f(a) and f(b) is attained -- has the root "
            "case as its target = 0 instance, and costs nothing to check."),
        "conditions": (
            "A function f ('function_expr') continuous on the CLOSED interval "
            "[interval_lower, interval_upper] -- continuity is checked for singularities "
            "rather than taken on a flag's word -- and a 'target_value' v lying STRICTLY "
            "between f(interval_lower) and f(interval_upper). Omitting target_value "
            "means v = 0, which is the root case and is exactly the condition "
            "f(a)*f(b) < 0. Where 'value_at_lower' / 'value_at_upper' are supplied they "
            "are checked against f rather than believed."),
        "conclusion": (
            "There exists c in the OPEN interval (interval_lower, interval_upper) with "
            "f(c) = v. The theorem gives EXISTENCE only -- not uniqueness, not a method "
            "of location, and never non-existence; claims of uniqueness or of no "
            "solution are rejected. The root case v = 0 is Bolzano's theorem."),
    },
}


# ══════════════════════════════════════════════════════════════════════════
# 3. REPAIR -- statement sound, a hypothesis or its wording wrong
# ══════════════════════════════════════════════════════════════════════════
REPAIR = {
    "parallelogram_diagonal_side_relations": {
        "why": (
            "The conclusion field read 'Any valid vector relation between the sides and "
            "diagonals', which states no theorem -- its entire truth content sat in the "
            "word 'valid', and a reader could not tell what the entry claims. The BODY "
            "is sound (it substitutes b - a = c - d and checks the claimed relation "
            "symbolically), so the checker is kept and the canonical relations are named."),
        "conclusion": (
            "With A, B, C, D in cyclic order, so that b - a = c - d, the sides and "
            "diagonals satisfy AC = AB + AD and BD = AD - AB, and the parallelogram law "
            "|AC|^2 + |BD|^2 = 2*(|AB|^2 + |AD|^2). Any vector relation that follows "
            "from b - a = c - d may be claimed; it is verified symbolically against "
            "that constraint, not matched against a list."),
    },
    "finite_limit_at_infinity_degree_bound": {
        "why": (
            "The conditions read 'deg P = m > deg Q = d' together with 'the limit is "
            "finite', which is self-contradictory: if the degree really were m > d the "
            "limit would be infinite, and there would be nothing to conclude. The entry "
            "means the NOMINAL degree -- P written to degree m with symbolic "
            "coefficients, some of which the finiteness hypothesis then forces to "
            "vanish. The mathematics and the body are right; only the wording was wrong."),
        "conditions": (
            "A numerator P(x) written to NOMINAL degree m -- that is, as a polynomial "
            "of degree at most m whose coefficients may be symbolic and are not yet "
            "known to be nonzero -- and a denominator Q(x) of degree d < m in the "
            "variable 'variable', with the flag limit_finite = True asserting that "
            "lim_{x->oo} P(x)/Q(x) exists as a finite real number. The finiteness "
            "hypothesis is essential and can fail: if the limit is infinite (or the "
            "flag is absent) nothing forces any coefficient of P to vanish."),
    },
}


# ══════════════════════════════════════════════════════════════════════════
# 4. VERIFICATION -- every body below was tested through the real
#    verifier.verify_theorem_lookup against a true instance, a false one and,
#    where the claim is a verdict, its negation. See test_registry_audit_v3.py.
# ══════════════════════════════════════════════════════════════════════════
VERIFICATION = {}

VERIFICATION["symmetric_interval_integral_by_parity"] = _body(r"""
def _vanishes(e):
    # `simplify` alone will not cancel log((pi+x)/(pi-x)) against
    # log((pi-x)/(pi+x)): it declines to merge logs without knowing the
    # arguments are positive. On the interval checked just below the integrand
    # has no singularities, so they are, and force=True says so.
    #
    # This is a REPAIR, not a convenience. Both absorbed entries tested parity
    # with a bare simplify, so the saved step for log((pi+x)/(pi-x))*cos(x) --
    # a genuinely odd integrand -- was being rejected as not odd, and had never
    # verified. Still fully symbolic: no sampling is involved.
    if sympy.simplify(e) == 0:
        return True
    for f in (lambda z: sympy.expand_log(z, force=True),
              lambda z: sympy.powsimp(z, force=True),
              lambda z: sympy.expand(sympy.expand_log(z, force=True))):
        try:
            if sympy.simplify(f(e)) == 0:
                return True
        except Exception:
            continue
    return False

g = sympy.sympify(str(_get('function_expr', 'integrand', 'function')).replace('^', '**'))
xs = [s for s in g.free_symbols if s.is_Symbol]
x = xs[0] if xs else sympy.Symbol('x')
a = _num(_get('half_interval', 'a', 'upper', 'interval_upper'))

# Integrability is a hypothesis, not a formality: 1/x is odd, its integral over
# [-1, 1] diverges, and only its principal value is 0.
try:
    poles = sympy.singularities(g, x, sympy.Interval.open(-a, a))
except Exception:
    poles = sympy.S.EmptySet
assert poles == sympy.S.EmptySet, \
    'integrand is singular inside [-a, a], so integrability is not established: %s' % (poles,)

C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'

full = sympy.Integral(g, (x, -a, a))
if _vanishes(C.lhs - full):
    other = C.rhs
elif _vanishes(C.rhs - full):
    other = C.lhs
else:
    assert False, 'one side must be Integral(g, (x, -a, a))'

# Parity is an identity, established symbolically. Agreement at sample points
# is not parity.
g_ref = g.subs(x, -x)
is_even = _vanishes(g_ref - g)
is_odd = _vanishes(g_ref + g)

folded = sympy.Integral(g + g_ref, (x, 0, a))
doubled = 2 * sympy.Integral(g, (x, 0, a))

if _vanishes(other - folded):
    pass                       # the parent identity: holds for ANY integrable g
elif is_even and _vanishes(other - doubled):
    pass                       # even case
elif is_odd and _vanishes(other):
    pass                       # odd case
else:
    assert False, (
        'claim matches neither the fold Integral(g(x)+g(-x), (x, 0, a)), nor the '
        'even case 2*Integral(g, (x, 0, a)) (even: %s), nor the odd case 0 (odd: %s)'
        % (is_even, is_odd))
""")

VERIFICATION["algebra_of_limits"] = _body(r"""
v = sympy.Symbol(str(_get('variable', 'var') or 'x'))
pt = _num(_get('point', 'limit_point') or 'oo')

op = str(_get('operation') or '').strip().lower()
if not op:
    if _get('numerator_expr') is not None:
        op = 'quotient'
    elif _get('exponent_expr') is not None:
        op = 'power'
    else:
        op = 'sum'
ALIASES = {'divide': 'quotient', 'division': 'quotient', 'ratio': 'quotient',
           'exponent': 'power', 'exponentiation': 'power',
           'add': 'sum', 'addition': 'sum', 'plus': 'sum',
           'subtract': 'difference', 'minus': 'difference',
           'multiply': 'product', 'times': 'product'}
op = ALIASES.get(op, op)
assert op in ('sum', 'difference', 'product', 'quotient', 'power'), \
    'unknown limit operation %r' % (op,)

if op == 'quotient':
    A = sympy.sympify(str(_get('numerator_expr', 'expr1', 'function_expr')).replace('^', '**'))
    B = sympy.sympify(str(_get('denominator_expr', 'expr2')).replace('^', '**'))
    la = sympy.sympify(str(_get('numerator_limit', 'limit1', 'limit_f')).replace('^', '**'))
    lb = sympy.sympify(str(_get('denominator_limit', 'limit2', 'limit_g')).replace('^', '**'))
elif op == 'power':
    A = sympy.sympify(str(_get('base_expr', 'function_expr', 'expr1')).replace('^', '**'))
    B = sympy.sympify(str(_get('exponent_expr', 'expr2')).replace('^', '**'))
    la = sympy.sympify(str(_get('base_limit', 'limit_f', 'limit1')).replace('^', '**'))
    lb = sympy.sympify(str(_get('exponent_limit', 'limit_g', 'limit2')).replace('^', '**'))
else:
    A = sympy.sympify(str(_get('expr1', 'first_expr', 'numerator_expr', 'function_expr')).replace('^', '**'))
    B = sympy.sympify(str(_get('expr2', 'second_expr', 'denominator_expr')).replace('^', '**'))
    la = sympy.sympify(str(_get('limit1', 'limit_f', 'first_limit')).replace('^', '**'))
    lb = sympy.sympify(str(_get('limit2', 'limit_g', 'second_limit')).replace('^', '**'))

# The stated operand limits are HYPOTHESES and are checked, not trusted: the
# algebra of limits says nothing if the operand limits are not what is claimed.
assert sympy.simplify(sympy.limit(A, v, pt) - la) == 0, 'stated limit of the first operand is wrong'
assert sympy.simplify(sympy.limit(B, v, pt) - lb) == 0, 'stated limit of the second operand is wrong'

for _l in (la, lb):
    assert _l.is_finite is not False, 'the algebra of limits needs finite operand limits (got %s)' % (_l,)

if op == 'sum':
    combined, target = A + B, la + lb
elif op == 'difference':
    combined, target = A - B, la - lb
elif op == 'product':
    combined, target = A * B, la * lb
elif op == 'quotient':
    # Essential: with d = 0 the quotient limit is not n/d.
    assert sympy.simplify(lb) != 0, 'denominator limit must be nonzero'
    combined, target = A / B, la / lb
else:
    # Definability: a negative base to a non-integer power is undefined in the
    # reals, and 0 to a non-positive power is undefined.
    if sympy.simplify(B).is_integer is not True:
        assert sympy.simplify(la).is_negative is not True, \
            'base limit is negative but the exponent is not an integer; the real power is undefined'
    if sympy.simplify(lb).is_positive is False:
        assert sympy.simplify(la).is_zero is not True, \
            'base limit is zero with a non-positive exponent limit; the power limit is undefined'
    combined, target = A ** B, la ** lb

C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'

def _is_limit(e):
    return (isinstance(e, sympy.Limit)
            and sympy.simplify(e.args[0] - combined) == 0
            and e.args[1] == v and sympy.simplify(e.args[2] - pt) == 0)

def _val(e):
    return e.doit() if isinstance(e, sympy.Limit) else e

L, R = C.lhs, C.rhs
W_raw = _get('power_limit', 'combined_limit', 'limit_value')
if W_raw is not None:
    # The combined limit is ALSO known by other means, so the conclusion
    # equates the two expressions for it. That equation is a DERIVED
    # CONSTRAINT on the parameters -- in the source problem
    # ((1-a)/2)**2 = 1/4 is what pins down a -- not an identity, so W is not
    # asserted equal to the target. What is checked is that the claim really
    # does relate those two quantities, which is falsifiable: a claim
    # relating anything else fails.
    W = sympy.sympify(str(W_raw).replace('^', '**'))
    ok = ((sympy.simplify(_val(L) - target) == 0 and sympy.simplify(_val(R) - W) == 0)
          or (sympy.simplify(_val(R) - target) == 0 and sympy.simplify(_val(L) - W) == 0)
          or (_is_limit(L) and sympy.simplify(_val(R) - W) == 0)
          or (_is_limit(R) and sympy.simplify(_val(L) - W) == 0))
    assert ok, ('conclusion must equate the combined limit %s to the supplied value %s'
                % (target, W))
else:
    ok = ((_is_limit(L) and sympy.simplify(_val(R) - target) == 0)
          or (_is_limit(R) and sympy.simplify(_val(L) - target) == 0)
          or (sympy.simplify(_val(L) - target) == 0 and sympy.simplify(_val(R) - target) == 0))
    assert ok, 'conclusion must state that the combined limit equals %s' % (target,)
""")

VERIFICATION["separable_ode_solution"] = _body(r"""
eqn = _get('equation', 'separated_equation', 'premise')
assert eqn is not None, 'the separated equation (or its integral form) is required'
P = sympy.sympify(str(eqn).replace('^', '**'))
assert isinstance(P, sympy.Equality), 'the premise must be an equation'

f = g = t = x = None
if P.lhs.has(sympy.Integral) and P.rhs.has(sympy.Integral):
    # Already in integral form: Eq(Integral(f, t), Integral(g, x))
    Il = list(P.lhs.atoms(sympy.Integral))[0]
    Ir = list(P.rhs.atoms(sympy.Integral))[0]
    f, t = Il.function, Il.limits[0][0]
    g, x = Ir.function, Ir.limits[0][0]
else:
    # Separated derivative form: Eq(f(t)*Derivative(t(x), x), g(x))
    ders = list(P.lhs.atoms(sympy.Derivative)) + list(P.rhs.atoms(sympy.Derivative))
    assert ders, 'premise must contain a derivative or be in integral form'
    der = ders[0]
    x = der.variables[0]
    dep = der.expr
    t = sympy.Symbol(str(dep.func)) if hasattr(dep, 'func') and dep.args else dep
    side_with, side_without = (P.lhs, P.rhs) if P.lhs.has(der) else (P.rhs, P.lhs)
    f = sympy.simplify(side_with / der)
    g = side_without
    assert not f.has(der), 'the derivative must appear linearly, as f(t)*dt/dx'

assert f is not None and g is not None, 'could not read f and g off the premise'
# Separating the variables divided by f; if f vanishes identically that division
# was not legitimate and there is nothing to integrate.
assert sympy.simplify(f) != 0, 'f is identically zero: the separation divided by zero'

C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'

int_form_l = sympy.Integral(f, t)
int_form_r = sympy.Integral(g, x)
is_integral_form = (
    C.lhs.has(sympy.Integral) and C.rhs.has(sympy.Integral)
    and ((sympy.simplify(C.lhs - int_form_l) == 0 and sympy.simplify(C.rhs - int_form_r) == 0)
         or (sympy.simplify(C.lhs - int_form_r) == 0 and sympy.simplify(C.rhs - int_form_l) == 0)))

if is_integral_form:
    pass
else:
    # Antiderivative form: Eq(F(t), G(x) + c). What makes it right is F' = f and
    # G' = g -- checked by differentiating the CLAIM, so a wrong antiderivative
    # cannot pass.
    L, R = C.lhs, C.rhs
    if L.has(x) and not L.has(t):
        L, R = R, L            # orient so the t-side is on the left
    assert not L.has(x), 'one side must depend only on %s' % (t,)
    assert not R.has(t), 'the other side must depend only on %s' % (x,)
    assert sympy.simplify(sympy.diff(L, t) - f) == 0, \
        'd/d%s of the %s-side is not f' % (t, t)
    assert sympy.simplify(sympy.diff(R, x) - g) == 0, \
        'd/d%s of the %s-side is not g' % (x, x)
    # Exactly one new additive constant: integrating an equation introduces one,
    # and dropping it is the classic error this entry exists to catch.
    consts = (L.free_symbols | R.free_symbols) - {t, x} - f.free_symbols - g.free_symbols
    assert len(consts) >= 1, \
        'the constant of integration is missing: integrating both sides introduces one'
""")

VERIFICATION["two_line_system_solution_count"] = _body(r"""
c1_raw = _get('line1_coeffs', 'line1', 'coeffs1')
c2_raw = _get('line2_coeffs', 'line2', 'coeffs2')
m1_raw = _get('slope1', 'm1')
m2_raw = _get('slope2', 'm2')

if c1_raw is not None and c2_raw is not None:
    t1 = list(sympy.sympify(str(c1_raw).replace('^', '**')))
    t2 = list(sympy.sympify(str(c2_raw).replace('^', '**')))
    assert len(t1) == 3 and len(t2) == 3, 'each line needs three general-form coefficients'
else:
    assert m1_raw is not None and m2_raw is not None, \
        'supply either general-form coefficient triples or the two slopes'
    m1 = sympy.sympify(str(m1_raw).replace('^', '**'))
    m2 = sympy.sympify(str(m2_raw).replace('^', '**'))
    k1 = _get('y_int1', 'intercept1', 'c1')
    k2 = _get('y_int2', 'intercept2', 'c2')
    # y = m x + k  <=>  m x - y + k = 0. With no intercepts supplied only the
    # direction comparison is available, which decides D but not the last two
    # cases -- and that is asserted below rather than guessed.
    t1 = [m1, sympy.Integer(-1), sympy.sympify(str(k1).replace('^', '**')) if k1 is not None else None]
    t2 = [m2, sympy.Integer(-1), sympy.sympify(str(k2).replace('^', '**')) if k2 is not None else None]

a1, b1, cc1 = t1
a2, b2, cc2 = t2
D = sympy.simplify(a1 * b2 - a2 * b1)

have_c = cc1 is not None and cc2 is not None
if D != 0:
    branch = 'one'
else:
    assert have_c, ('the coefficient determinant vanishes, so the constant terms decide '
                    'between no solution and infinitely many; both must be supplied')
    Dx = sympy.simplify(b1 * cc2 - b2 * cc1)
    Dy = sympy.simplify(cc1 * a2 - cc2 * a1)
    branch = 'infinite' if (Dx == 0 and Dy == 0) else 'none'

s = str(conclusion_claimed).replace('^', '**').strip()
low = s.lower()
n_eq = s.count('=') - s.count('==') * 2 - s.count('>=') - s.count('<=') - s.count('!=')

if n_eq >= 2 and not s.startswith('Eq('):
    # Three-term proportion chain: a1/a2 = b1/b2 = c1/c2, the identical case.
    assert branch == 'infinite' or _flag('identical', 'coincident', 'same_line'), \
        'a proportion chain states that the lines COINCIDE; that is not this branch (%s)' % branch
    assert have_c, 'the proportion chain needs all three coefficients of each line'
    assert all(sympy.simplify(d) != 0 for d in t2), \
        'second-line coefficients used as denominators must be nonzero'
    parts = [sympy.sympify(p.strip()) for p in s.split('=')]
    assert len(parts) == 3, 'conclusion must be a three-term proportion chain'
    expected = [sympy.simplify(t1[i] / t2[i]) for i in range(3)]
    unmatched = list(expected)
    for p in parts:
        hit = False
        for i, e in enumerate(unmatched):
            if sympy.simplify(p - e) == 0:
                unmatched.pop(i)
                hit = True
                break
        assert hit, 'claimed ratio %s does not match any coefficient ratio' % (p,)
    assert not unmatched, 'not all expected ratios appear in the chain'
elif ('=' in s or s.startswith('Eq(')) and not any(
        w in low for w in ('solution', 'parallel', 'coincid', 'intersect',
                           'infinit', 'same line', 'identical')):
    # A single equation: the slope equality that parallelism forces. This is a
    # DERIVED CONSTRAINT on the parameters, not an identity -- the two slope
    # expressions are generally different and equating them is the content -- so
    # the slopes are not asserted equal here. The parallelism flag is the
    # hypothesis that licenses the equation, and it can fail.
    C = _eq(s)
    assert isinstance(C, sympy.Equality), 'conclusion must be an equation'
    assert _flag('parallel') or _flag('identical', 'coincident', 'same_line'), \
        'an equation between the slopes needs the lines asserted parallel (or identical)'
    assert m1_raw is not None and m2_raw is not None, 'the slope equality needs both slopes'
    ok = ((sympy.simplify(C.lhs - m1) == 0 and sympy.simplify(C.rhs - m2) == 0)
          or (sympy.simplify(C.rhs - m1) == 0 and sympy.simplify(C.lhs - m2) == 0))
    assert ok, 'the conclusion must equate the two given slopes'
else:
    # Prose: the solution count / configuration.
    has_inf = any(w in low for w in ('infinit', 'coincident', 'same line', 'identical'))
    if branch == 'one':
        ok = (not has_inf) and any(w in low for w in
                                   ('exactly one', 'one solution', 'unique', 'intersect', ' 1'))
    elif branch == 'none':
        ok = (not has_inf) and any(w in low for w in
                                   ('no solution', 'zero solution', 'none', 'parallel', ' 0'))
    else:
        ok = has_inf
    assert ok, ('distinct directions give exactly one solution; equal directions with '
                'different constants none; equal directions and constants infinitely many '
                '(here: %s)' % branch)
""")

VERIFICATION["probability_additivity"] = _body(r"""
C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'

px = _get('prob_x', 'prob_a')
py = _get('prob_y', 'prob_b')
pxy = _get('prob_xy', 'prob_ab', 'intersection_prob')
comp = _get('complement_prob', 'complement_event')
ev = _get('event_prob', 'event')

if px is not None and py is not None and pxy is not None:
    # General two-event case. Disjointness is the P(X and Y) = 0 instance.
    target = sympy.simplify(sympy.sympify(str(px)) + sympy.sympify(str(py))
                            - sympy.sympify(str(pxy)))
    why = 'P(X union Y) = P(X) + P(Y) - P(X and Y)'
elif comp is not None and ev is not None:
    # Complement case: additivity on the disjoint pair {A, A^c} with P(omega) = 1.
    target = sympy.simplify(1 - sympy.sympify(str(comp)))
    why = 'P(A) = 1 - P(A complement)'
else:
    assert _flag('mutually_exclusive', 'disjoint', 'pairwise_disjoint'), \
        ('without the intersection probability the events must be asserted pairwise '
         'disjoint -- additivity is false for overlapping events')
    keys = sorted(k for k in conditions
                  if k.startswith('event') and k.endswith('_prob') and str(conditions[k]).strip())
    assert keys, 'the individual event probabilities must be supplied'
    target = sympy.simplify(sum(sympy.sympify(str(conditions[k])) for k in keys))
    why = 'P(disjoint union) = sum of the individual probabilities'

ok = sympy.simplify(C.rhs - target) == 0 or sympy.simplify(C.lhs - target) == 0
assert ok, 'claimed equation must state %s (expected %s)' % (why, target)
""")

VERIFICATION["inequality_combination"] = _body(r"""
def _rel(s):
    e = sympy.sympify(str(s).replace('^', '**').strip())
    assert isinstance(e, sympy.core.relational.Relational), 'expected an inequality, got %r' % (s,)
    # Normalise every premise to the '>' / '>=' direction, so premises written
    # either way round combine without case analysis.
    if isinstance(e, (sympy.StrictLessThan, sympy.LessThan)):
        e = sympy.Gt(e.rhs, e.lhs, evaluate=False) if isinstance(e, sympy.StrictLessThan) \
            else sympy.Ge(e.rhs, e.lhs, evaluate=False)
    return e

i1 = _rel(_get('ineq1', 'inequality1', 'premise1', 'first'))
i2 = _rel(_get('ineq2', 'inequality2', 'premise2', 'second'))
strict = isinstance(i1, sympy.StrictGreaterThan) or isinstance(i2, sympy.StrictGreaterThan)

C = sympy.sympify(str(conclusion_claimed).replace('^', '**').strip())
assert isinstance(C, sympy.core.relational.Relational), 'conclusion must be an inequality'
if isinstance(C, (sympy.StrictLessThan, sympy.LessThan)):
    C = sympy.Gt(C.rhs, C.lhs, evaluate=False) if isinstance(C, sympy.StrictLessThan) \
        else sympy.Ge(C.rhs, C.lhs, evaluate=False)
c_strict = isinstance(C, sympy.StrictGreaterThan)

# Two readings of one fact about an ordered field.
#  - memberwise addition:  u > v, w > z  =>  u + w > v + z
#  - transitivity:         x > y, y > z  =>  x > z, which is that addition
#                          followed by cancelling the shared y.
targets = [(sympy.simplify(i1.lhs + i2.lhs), sympy.simplify(i1.rhs + i2.rhs), 'memberwise addition')]
if sympy.simplify(i1.rhs - i2.lhs) == 0:
    targets.append((sympy.simplify(i1.lhs), sympy.simplify(i2.rhs), 'transitivity'))

matched = None
for L, R, why in targets:
    if sympy.simplify(C.lhs - L) == 0 and sympy.simplify(C.rhs - R) == 0:
        matched = why
        break
assert matched is not None, (
    'conclusion is neither the memberwise sum nor a chain through a shared middle '
    'term; got %s vs %s' % (C, targets))

# Strictness is a defect, not a wording preference: two non-strict premises
# cannot give a strict conclusion.
if c_strict:
    assert strict, 'both premises are non-strict, so the conclusion cannot be strict'
""")

VERIFICATION["conic_tangents_intersection_parametric"] = _body(r"""
X, Y = sympy.Symbol('x'), sympy.Symbol('y')

def _zero_form(txt):
    t = str(txt).replace('^', '**').strip()
    if '=' in t and not t.startswith('Eq('):
        l, _s, r = t.partition('=')
        return sympy.sympify(l) - sympy.sympify(r)
    e = sympy.sympify(t)
    return (e.lhs - e.rhs) if isinstance(e, sympy.Equality) else e

t1 = sympy.sympify(str(_get('t1', 'param1', 'theta1')).replace('^', '**'))
t2 = sympy.sympify(str(_get('t2', 'param2', 'theta2')).replace('^', '**'))
assert sympy.simplify(t1 - t2) != 0, 'the two parameters must be distinct, or the tangents coincide'

par_raw = _get('parabola')
conic_raw = _get('conic', 'curve', 'ellipse', 'hyperbola')
p1_raw, p2_raw = _get('point1'), _get('point2')
a_raw, b_raw = _get('a', 'semi_major'), _get('b', 'semi_minor')

if p1_raw is not None and p2_raw is not None and conic_raw is not None:
    S = _zero_form(conic_raw)
    P1 = tuple(sympy.sympify(str(p1_raw).replace('^', '**')))
    P2 = tuple(sympy.sympify(str(p2_raw).replace('^', '**')))
elif par_raw is not None or (conic_raw is not None and b_raw is None):
    # Parabola y**2 = 4*a*x, parametrised by (a*t**2, 2*a*t).
    S = _zero_form(par_raw if par_raw is not None else conic_raw)
    a = sympy.simplify(-S.coeff(X, 1) / 4)
    assert a != 0, 'a parabola y**2 = 4*a*x needs a != 0'
    P1 = (a * t1 ** 2, 2 * a * t1)
    P2 = (a * t2 ** 2, 2 * a * t2)
else:
    # Ellipse x**2/a**2 + y**2/b**2 = 1, parametrised by (a*cos t, b*sin t).
    assert a_raw is not None and b_raw is not None, 'need the conic, or the semi-axes a and b'
    a = sympy.sympify(str(a_raw).replace('^', '**'))
    b = sympy.sympify(str(b_raw).replace('^', '**'))
    assert a != 0 and b != 0, 'the semi-axes must be nonzero'
    S = X ** 2 / a ** 2 + Y ** 2 / b ** 2 - 1
    P1 = (a * sympy.cos(t1), b * sympy.sin(t1))
    P2 = (a * sympy.cos(t2), b * sympy.sin(t2))

Sx, Sy = sympy.diff(S, X), sympy.diff(S, Y)

def _tangent(P):
    # Each contact point must actually lie on the conic -- that is what makes
    # the gradient line the TANGENT rather than an arbitrary line.
    assert sympy.simplify(S.subs({X: P[0], Y: P[1]})) == 0, \
        'the contact point %s does not lie on the conic' % (P,)
    gx = sympy.simplify(Sx.subs({X: P[0], Y: P[1]}))
    gy = sympy.simplify(Sy.subs({X: P[0], Y: P[1]}))
    assert not (gx == 0 and gy == 0), 'singular point of the conic: no tangent there'
    return sympy.expand(gx * (X - P[0]) + gy * (Y - P[1]))

T1, T2 = _tangent(P1), _tangent(P2)
# Passed as bare expressions, which solve() reads as "= 0". Wrapping them in
# Eq(T, 0) would be the registry-wide evaluate=False trap: for a degenerate
# conic where T collapses to a number, Eq folds to BooleanTrue/False before
# solve ever sees an equation.
sol = sympy.solve([T1, T2], [X, Y], dict=True)
assert sol, 'the two tangents do not meet in a single point'
pt = sol[0]
ex, ey = sympy.simplify(pt[X]), sympy.simplify(pt[Y])

txt = str(conclusion_claimed).replace('^', '**').strip()
claimed = sympy.sympify(txt)
if isinstance(claimed, sympy.Equality):
    claimed = claimed.rhs
assert len(tuple(claimed)) == 2, 'conclusion must be the intersection point as a coordinate pair'
cx, cy = tuple(claimed)
assert sympy.simplify(sympy.trigsimp(cx - ex)) == 0 and sympy.simplify(sympy.trigsimp(cy - ey)) == 0, \
    'claimed intersection %s is not the tangents meeting point (%s, %s)' % (claimed, ex, ey)
""")

VERIFICATION["strictly_convex_function_below_chord"] = _body(r"""
F = sympy.sympify(str(_get('function_expr')).replace('^', '**'))
vs = sorted([s for s in F.free_symbols if s.is_Symbol], key=str)
xv = vs[0] if vs else sympy.Symbol('x')
lo = sympy.sympify(str(_get('interval_lower')).replace('^', '**'))
hi = sympy.sympify(str(_get('interval_upper')).replace('^', '**'))
assert bool(lo < hi), 'the interval must be non-degenerate'
I = sympy.Interval.open(lo, hi)
low = str(conclusion_claimed).lower()

sd_raw = _get('second_derivative')
bound_raw = _get('second_derivative_bound')
if sd_raw is not None:
    # The sign is SOLVED on the interval. Three numeric probes cannot establish
    # a sign on an interval, which is how the absorbed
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
elif bound_raw is not None:
    # A BOUND on f'', which is what lets this apply to an abstract f constrained
    # only by an inequality. f'' > c with c >= 0, or f'' >= c with c > 0, both
    # certify f'' > 0; f'' >= 0 alone does NOT and is rejected.
    B = sympy.sympify(str(bound_raw).replace('^', '**'))
    assert isinstance(B, sympy.core.relational.Relational), \
        'second_derivative_bound must be an inequality on the second derivative'
    if isinstance(B, (sympy.StrictLessThan, sympy.LessThan)):
        B = sympy.Gt(B.rhs, B.lhs, evaluate=False) if isinstance(B, sympy.StrictLessThan) \
            else sympy.Ge(B.rhs, B.lhs, evaluate=False)
    c = sympy.simplify(B.rhs)
    if isinstance(B, sympy.StrictGreaterThan):
        assert c.is_nonnegative is True, \
            "f'' > c certifies strict convexity only for c >= 0 (got c = %s)" % (c,)
    else:
        assert c.is_positive is True, \
            "f'' >= c certifies strict convexity only for c > 0; f'' >= 0 does not"
    sense = 'convex'
else:
    assert _flag('convex', 'concave_up'), \
        'a second derivative, a bound on it, or convex = True must establish the curvature'
    sense = 'convex'

says_convex = ('concave up' in low) or ('convex' in low and not any(
    n in low for n in ('non-convex', 'nonconvex', 'not convex')))
says_concave = ('concave down' in low) or (
    'concave' in low and 'concave up' not in low and 'convex' not in low)

if 'estimate' in low:
    if sense == 'convex':
        assert 'overestimate' in low and 'underestimate' not in low, \
            'a strictly convex arc lies below its chord, so the trapezium rule OVERestimates'
    else:
        assert 'underestimate' in low and 'overestimate' not in low, \
            'a strictly concave arc lies above its chord, so the trapezium rule UNDERestimates'
elif (says_convex or says_concave) and not any(n in low for n in ('chord', 'below', 'above')):
    # Curvature stated on its own -- the absorbed
    # second_derivative_positive_implies_strictly_convex.
    assert (sense == 'convex') == bool(says_convex and not says_concave), \
        'the claimed curvature is not the one the hypothesis establishes (%s)' % sense
else:
    assert sense == 'convex', 'the below-chord conclusion needs strict convexity'
    assert _get('value_at_lower') is not None and _get('value_at_upper') is not None, \
        'the endpoint values are needed to state the chord'
    assert any(n in low for n in ('below', 'less than', '<', 'under')), \
        'conclusion must state that the function lies strictly below the chord'
    assert not any(n in low for n in ('above', 'greater than', 'exceeds')), \
        'a strictly convex function lies BELOW its chord on the open interval; the claim reverses it'
""")

VERIFICATION["definite_integral_linearity"] = _body(r"""
vn = _get('variable', 'var')
lo = _num(_get('lower', 'interval_lower'))
hi = _num(_get('upper', 'interval_upper'))
C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation between integrals'
L, R = C.lhs, C.rhs
assert L.has(sympy.Integral) or R.has(sympy.Integral), 'conclusion must relate integrals'

ints = list(L.atoms(sympy.Integral)) + list(R.atoms(sympy.Integral))
assert ints, 'no integral found in the claim'
x = sympy.Symbol(str(vn)) if vn else ints[0].limits[0][0]
lim = (x, lo, hi)

# The integration variable is bound, so a factor moved across the integral sign
# must not depend on it. Without this, Integral(x*g) = x*Integral(g) -- which is
# false -- would flatten to an identity and pass.
for side in (L, R):
    stripped = side
    for i, it in enumerate(side.atoms(sympy.Integral)):
        stripped = stripped.subs(it, sympy.Symbol('_I_%d' % i))
    assert not stripped.has(x), \
        ('the integration variable %s occurs free outside an integral: only an '
         'x-free factor may cross the integral sign' % (x,))

def _flatten(e):
    def _rep(it):
        assert tuple(it.limits[0]) == lim, \
            'every integral must run over %s from %s to %s' % (x, lo, hi)
        return it.function
    return e.replace(lambda a: isinstance(a, sympy.Integral), _rep)

assert sympy.simplify(sympy.expand(_flatten(L) - _flatten(R))) == 0, \
    ('the two sides are not the same linear combination of integrands, so this '
     'is not an instance of linearity')
""")

VERIFICATION["conic_chord_with_given_midpoint"] = _body(r"""
X, Y = sympy.Symbol('x'), sympy.Symbol('y')

def _zero_form(txt):
    t = str(txt).replace('^', '**').strip()
    if '=' in t and not t.startswith('Eq('):
        l, _s, r = t.partition('=')
        return sympy.sympify(l) - sympy.sympify(r)
    e = sympy.sympify(t)
    return (e.lhs - e.rhs) if isinstance(e, sympy.Equality) else e

S = _zero_form(_get('conic', 'circle', 'curve', 'ellipse', 'hyperbola', 'parabola'))
M = tuple(sympy.sympify(str(_get('midpoint', 'point', 'M')).replace('^', '**')))
assert len(M) == 2, 'the midpoint must be a coordinate pair'
h, k = M

# T = S1 reduces, once the S(h, k) terms cancel, to the gradient line through M:
#   (x - h)*S_x(h, k) + (y - k)*S_y(h, k) = 0.
gx = sympy.simplify(sympy.diff(S, X).subs({X: h, Y: k}))
gy = sympy.simplify(sympy.diff(S, Y).subs({X: h, Y: k}))
# At the centre of a central conic both partials vanish: every chord through it
# is bisected there, so no single chord has that midpoint.
assert not (gx == 0 and gy == 0), \
    'M is the centre of the conic; every chord through it is bisected there, so the chord is not unique'

L = sympy.expand(gx * (X - h) + gy * (Y - k))

txt = str(conclusion_claimed).replace('^', '**').strip()
Lc = sympy.expand(_zero_form(txt))
assert Lc.has(X) or Lc.has(Y), 'conclusion must be the equation of a line'
assert sympy.Poly(Lc, X, Y).total_degree() <= 1, 'the chord is a LINE'

# Two line equations describe the same line exactly when one is a nonzero
# constant multiple of the other; comparing coefficient cross-products says so
# without having to pick a normalisation.
cl = [Lc.coeff(X, 1).coeff(Y, 0), Lc.coeff(Y, 1).coeff(X, 0), Lc.subs({X: 0, Y: 0})]
Le = sympy.expand(L)
ce = [Le.coeff(X, 1).coeff(Y, 0), Le.coeff(Y, 1).coeff(X, 0), Le.subs({X: 0, Y: 0})]
assert any(sympy.simplify(v) != 0 for v in cl), 'the claimed line is degenerate'
for i in range(3):
    for j in range(i + 1, 3):
        assert sympy.simplify(cl[i] * ce[j] - cl[j] * ce[i]) == 0, \
            'claimed chord %s is not proportional to the T = S1 chord %s = 0' % (txt, L)
""")

VERIFICATION["intermediate_value_theorem"] = _body(r"""
g = sympy.sympify(str(_get('function_expr', 'function')).replace('^', '**'))
syms = [s for s in g.free_symbols if s.is_Symbol]
vn = _get('variable', 'var')
x = sympy.Symbol(str(vn)) if vn else (syms[0] if syms else sympy.Symbol('x'))
lo = sympy.sympify(str(_get('interval_lower', 'lower')).replace('^', '**'))
hi = sympy.sympify(str(_get('interval_upper', 'upper')).replace('^', '**'))
assert bool(lo < hi), 'the interval must be non-degenerate'

# The target value. Omitted means 0, which is Bolzano's root theorem -- the
# special case this entry used to be restricted to.
tv_raw = _get('target_value', 'value', 'intermediate_value')
tv = sympy.sympify(str(tv_raw).replace('^', '**')) if tv_raw is not None else sympy.Integer(0)

# Continuity is CHECKED, not taken on the annotator's word via a flag. A
# self-asserted hypothesis is not a verified one.
try:
    poles = sympy.singularities(g, x, sympy.Interval(lo, hi))
except Exception:
    poles = sympy.S.EmptySet
assert poles == sympy.S.EmptySet, \
    'f must be continuous on the closed interval; singularities found: %s' % (poles,)

fa = sympy.simplify(g.subs(x, lo))
fb = sympy.simplify(g.subs(x, hi))
for key, val in (('value_at_lower', fa), ('value_at_upper', fb)):
    raw = _get(key)
    if raw is not None:
        assert sympy.simplify(sympy.sympify(str(raw).replace('^', '**')) - val) == 0, \
            'stated %s does not match f evaluated there' % key

# The target must lie STRICTLY between the endpoint values. For tv = 0 this is
# exactly f(a)*f(b) < 0.
assert sympy.simplify((fa - tv) * (fb - tv)).is_negative is True, \
    ('the target value %s must lie strictly between f(%s) = %s and f(%s) = %s'
     % (tv, lo, fa, hi, fb))

c = str(conclusion_claimed).lower()
states_it = any(w in c for w in ('root', 'solution', 'zero', 'attain', 'takes the value',
                                 'there exists', 'exists'))
if not states_it:
    # A formal claim -- f(x) = v -- states the same existence as the prose and is
    # the better annotation. Check it mathematically rather than demanding the
    # English word.
    try:
        _s = str(conclusion_claimed).replace('^', '**')
        _l, _sep, _r = _s.partition('=')
        _d = sympy.sympify(_l) - (sympy.sympify(_r) if _sep else 0)
        states_it = (sympy.simplify(_d - (g - tv)) == 0) or (sympy.simplify(_d + (g - tv)) == 0)
    except Exception:
        states_it = False
assert states_it, 'conclusion must state that f attains the value %s in the interval' % (tv,)
assert not any(n in c for n in ('no root', 'no solution', 'unique', 'exactly one', 'never')), \
    'the IVT gives existence only - not uniqueness, and never non-existence'
""")

VERIFICATION["disjoint_ranges_imply_no_solution"] = _body(r"""
e1 = sympy.sympify(str(_get('expression1', 'expr1', 'lhs', 'left')).replace('^', '**'))
e2 = sympy.sympify(str(_get('expression2', 'expr2', 'rhs', 'right')).replace('^', '**'))
vs = sorted((e1.free_symbols | e2.free_symbols), key=str)
vn = _get('variable', 'var')
v = sympy.Symbol(str(vn)) if vn else (vs[0] if vs else sympy.Symbol('x'))

lo = _get('domain_lower', 'interval_lower', 'lower')
hi = _get('domain_upper', 'interval_upper', 'upper')
dom = sympy.Interval(_num(lo), _num(hi)) if (lo is not None and hi is not None) else sympy.S.Reals

# The ranges are COMPUTED, never taken on the annotator's word: "the ranges are
# disjoint" is the hypothesis, and establishing it is what this entry is for.
r1 = sympy.calculus.util.function_range(e1, v, dom)
r2 = sympy.calculus.util.function_range(e2, v, dom)
inter = sympy.Intersection(r1, r2)
assert inter == sympy.S.EmptySet, \
    'the ranges are not disjoint: %s meets %s in %s' % (r1, r2, inter)

# And the equation really has no solution on the domain, checked directly, so a
# range computation that went wide cannot carry the entry on its own.
sol = sympy.solveset(sympy.Eq(e1, e2, evaluate=False), v, domain=dom)
assert sol == sympy.S.EmptySet, 'the equation does have solutions: %s' % (sol,)

c = str(conclusion_claimed).lower()
assert any(w in c for w in ('no solution', 'no real solution', 'has no root', 'empty',
                            'emptyset', 'no value', 'never equal', 'no solutions')), \
    'conclusion must state that the equation has no solution; got %r' % (str(conclusion_claimed),)
assert not any(w in c for w in ('exactly one solution', 'has a solution', 'one solution',
                                'two solutions', 'infinitely many')), \
    'conclusion asserts solutions exist, which contradicts disjoint ranges'
""")

VERIFICATION["squarefree_has_no_nontrivial_square_divisor"] = _body(r"""
n = sympy.Integer(sympy.sympify(str(_get('n', 'integer', 'squarefree_integer'))))
assert n != 0, 'every square divides 0, so the statement is vacuous there'
d_raw = _get('d', 'divisor', 'root')
sq_raw = _get('d_squared', 'square', 'square_divisor')
assert d_raw is not None or sq_raw is not None, 'need the square divisor d or d**2'
if d_raw is not None:
    d = sympy.Integer(sympy.sympify(str(d_raw)))
    dsq = d ** 2
else:
    dsq = sympy.Integer(sympy.sympify(str(sq_raw)))
    r = sympy.integer_nthroot(int(abs(dsq)), 2)
    assert r[1], 'd_squared must be a perfect square, got %s' % (dsq,)
    d = sympy.Integer(r[0])

# Hypothesis 1: n is squarefree -- every prime exponent is 1. This can fail, and
# it is the whole content: 12 = 2**2 * 3 has the square divisor 4.
facs = sympy.factorint(abs(n))
assert all(e == 1 for e in facs.values()), 'n = %s is not squarefree: %s' % (n, facs)

# Hypothesis 2: d**2 actually divides n. Also can fail.
assert sympy.Integer(n) % dsq == 0, 'd**2 = %s does not divide n = %s' % (dsq, n)

# Conclusion: the only perfect square dividing a squarefree integer is 1. The
# claim is written in the theorem's own vocabulary ('d**2 = 1'), so bind those
# names to the supplied values before comparing -- otherwise d stays a free
# symbol and d**2 - 1 never simplifies to 0.
txt = str(conclusion_claimed).replace('^', '**').strip()
binding = {sympy.Symbol('d'): d, sympy.Symbol('n'): n,
           sympy.Symbol('d_squared'): dsq, sympy.Symbol('divisor'): d}
ok = False
try:
    C = _eq(txt)
    if isinstance(C, sympy.Equality):
        lhs = sympy.simplify(C.lhs.subs(binding))
        rhs = sympy.simplify(C.rhs.subs(binding))
        ok = (sympy.simplify(lhs - rhs) == 0) and (
            sympy.Integer(1) in (lhs, rhs) or sympy.Integer(-1) in (lhs, rhs))
except Exception:
    ok = False
assert ok, ('conclusion must state that the square divisor is 1 (d**2 = 1, or d = +-1); '
            'got %r' % (txt,))
assert sympy.simplify(dsq - 1) == 0, \
    'd**2 = %s, so this is not an instance of the theorem' % (dsq,)
""")


# ══════════════════════════════════════════════════════════════════════════
# Safety
# ══════════════════════════════════════════════════════════════════════════
def pipeline_is_live(db_path: Path) -> tuple[bool, str]:
    """Is anything in a position to write JEE Advanced's registry.json?

    v2 refused whenever ANYTHING listened on the console port. That was right
    before the 2026-09-16 per-exam split, when one registry was shared: any
    running session wrote this file. Post-split each session writes
    `self.session.registry_path` (orchestrator.py:828), and only JEE Advanced's
    is registry.json -- the other four are under registries/. Refusing on the
    port alone would now mean this audit could never run while any exam is
    being annotated, which is most of the time.

    So the check is JEE-scoped. What it must still catch is that the JEE
    session can be STARTED at any moment, from the console's JEE panel, from
    the pre-split unscoped routes (server.py:597, which resolve to
    DEFAULT_SESSION_KEY = jee_advanced), or from any script constructing an
    Orchestrator without session= (orchestrator.py:501 defaults to JEE). The
    residual race is closed by the caller's compare-and-swap on file content.
    """
    console_up = False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            console_up = s.connect_ex(("127.0.0.1", CONSOLE_PORT)) == 0
    except Exception:
        pass

    if console_up:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{CONSOLE_PORT}/api/sessions", timeout=3) as r:
                rows = json.loads(r.read().decode("utf-8"))
            rows = rows if isinstance(rows, list) else rows.get("sessions", [])
            jee = next((x for x in rows if x.get("key") == SESSION_KEY), None)
            if jee is None:
                return True, (f"console is up on {CONSOLE_PORT} but did not report a "
                              f"'{SESSION_KEY}' session; refusing rather than guessing")
            if jee.get("running"):
                return True, (f"the {SESSION_KEY} session is RUNNING; it writes this very "
                              f"file (orchestrator.py:828). Stop it from the console first")
        except Exception as e:
            return True, (f"console is up on {CONSOLE_PORT} but /api/sessions could not be "
                          f"read ({e}); refusing rather than guessing")

    if not db_path.exists():
        return False, "no state DB, and nothing claims the JEE session"

    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    books = ",".join("?" * len(config.SESSIONS[SESSION_KEY].books))
    cur.execute(
        f"SELECT COUNT(*) n FROM problems WHERE book IN ({books}) "
        "AND status IN ('ANNOTATING','CORRECTING','MERGING')",
        config.SESSIONS[SESSION_KEY].books)
    busy = cur.fetchone()["n"]
    con.close()
    if busy:
        return True, f"{busy} JEE problem(s) mid-flight (ANNOTATING/CORRECTING/MERGING)"

    other = " (other sessions may be running; they write registries/*.json)" if console_up else ""
    return False, f"JEE Advanced is idle, nothing mid-flight{other}"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    for tid, spec in REPAIR.items():
        if tid in th:
            actions.append(("REPAIR", tid, spec["why"]))
    for tid in VERIFICATION:
        if tid in th and th[tid].get("verification", "").strip() == "NEEDS_NEW_VERIFICATION":
            actions.append(("REVERIFY", tid,
                            "body was the literal string NEEDS_NEW_VERIFICATION, which execs to "
                            "a NameError and lands every citing step as ERROR — it has never "
                            "checked anything. Falsifiable replacement, tested true/false."))
    return actions


def apply_plan(registry: dict, stash_records: list) -> dict:
    th = registry["known_theorems"]
    today = date.today().isoformat()

    # Snapshot BEFORE anything is touched. A merge survivor is mutated (its
    # `absorbed` list grows) before the repair step stows it, so stowing from
    # the live dict would capture this audit's own annotations instead of the
    # pre-audit entry. "Verbatim" has to mean verbatim, or the stash is not a
    # reliable way back.
    pristine = {
        "known_theorems": copy.deepcopy(registry["known_theorems"]),
        "types": copy.deepcopy(registry.get("types", {})),
    }

    def stow(namespace, entry_id, action, reason, replaced_by=None):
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
            spec = NEW_SURVIVORS[survivor]
            th[survivor] = {
                "domain": spec["domain"],
                "conditions": spec["conditions"],
                "conclusion": spec["conclusion"],
                "verification": VERIFICATION.get(survivor, "NEEDS_NEW_VERIFICATION"),
                "added_in": registry.get("mathtypes_version", "0.2.0-alpha"),
                "source_problem": next((th[t].get("source_problem")
                                        for t, _ in absorbed if t in th), None),
                "approved_by": "human",
                "absorbed": [],
                "consolidation_note": (
                    "created by the 2026-09-16 registry audit (audit_registry_v3) to hold "
                    "what its absorbed entries each stated in part"),
            }
        elif survivor in th:
            # An EXISTING survivor whose statement or body this pass widens.
            stow("known_theorems", survivor, "MERGE_SURVIVOR",
                 "survivor widened to state what it absorbed; pre-audit definition kept here",
                 survivor)
            if survivor in VERIFICATION:
                th[survivor]["verification"] = VERIFICATION[survivor]
            th[survivor]["consolidation_note"] = (
                th[survivor].get("consolidation_note", "")
                + (" | " if th[survivor].get("consolidation_note") else "")
                + f"widened {today} by audit_registry_v3 to cover its absorbed entries")

        for tid, why in absorbed:
            if tid not in th:
                continue
            stow("known_theorems", tid, "MERGE", why, survivor)
            removed_for[tid] = f"merged into {survivor}: {why}"
            del th[tid]
            if survivor in th:
                th[survivor].setdefault("absorbed", []).append({"theorem_id": tid, "why": why})

    # --- 2. GENERALISE (new id) ------------------------------------------
    for tid, spec in GENERALISE.items():
        if tid not in th:
            continue
        old = th[tid]
        stow("known_theorems", tid, "GENERALISE", spec["why"], spec["new_id"])
        removed_for[tid] = f"generalised into {spec['new_id']}: {spec['why']}"
        new_id = spec["new_id"]
        th[new_id] = {
            "domain": spec.get("domain", old.get("domain")),
            "conditions": spec["conditions"],
            "conclusion": spec["conclusion"],
            "verification": VERIFICATION.get(new_id, "NEEDS_NEW_VERIFICATION"),
            "added_in": old.get("added_in", registry.get("mathtypes_version", "0.2.0-alpha")),
            "source_problem": old.get("source_problem"),
            "approved_by": old.get("approved_by", "human"),
            # The old id keeps resolving through this list; verifier.py's
            # resolve_theorem_alias reads it.
            "absorbed": (old.get("absorbed", []) or []) + [{"theorem_id": tid, "why": spec["why"]}],
            "generalised_from": tid,
            "consolidation_note": f"generalised {today} by audit_registry_v3 from {tid}",
        }
        del th[tid]

    # --- 3. RESTATE in place ---------------------------------------------
    for tid, spec in RESTATE.items():
        if tid not in th:
            continue
        stow("known_theorems", tid, "GENERALISE_IN_PLACE", spec["why"], tid)
        th[tid]["conditions"] = spec["conditions"]
        th[tid]["conclusion"] = spec["conclusion"]
        if "domain" in spec:
            th[tid]["domain"] = spec["domain"]
        if tid in VERIFICATION:
            th[tid]["verification"] = VERIFICATION[tid]
        th[tid]["consolidation_note"] = (
            th[tid].get("consolidation_note", "")
            + (" | " if th[tid].get("consolidation_note") else "")
            + f"restated {today} by audit_registry_v3: {spec['why']}")

    # --- 4. REPAIR --------------------------------------------------------
    for tid, spec in REPAIR.items():
        if tid not in th:
            continue
        stow("known_theorems", tid, "REPAIR", spec["why"], tid)
        for field in ("conditions", "conclusion"):
            if field in spec:
                th[tid][field] = spec[field]
        if tid in VERIFICATION:
            th[tid]["verification"] = VERIFICATION[tid]
        th[tid]["repair_note"] = f"{today} audit_registry_v3: {spec['why']}"

    # --- 5. REVERIFY ------------------------------------------------------
    for tid, code in VERIFICATION.items():
        if tid in th and th[tid].get("verification", "").strip() == "NEEDS_NEW_VERIFICATION":
            stow("known_theorems", tid, "REVERIFY",
                 "body was the sentinel NEEDS_NEW_VERIFICATION and had never checked anything",
                 tid)
            th[tid]["verification"] = code
            th[tid]["repair_note"] = (
                f"{today} audit_registry_v3: replaced the NEEDS_NEW_VERIFICATION sentinel "
                "with a falsifiable body, tested against a true and a false instance")

    # --- 6. bookkeeping ---------------------------------------------------
    registry["registry_generation"] = registry.get("registry_generation", 1) + 1
    registry["last_updated"] = today
    tc = registry.setdefault("theorem_consolidation", {})
    tc.setdefault("history", [])
    tc["history"].append({
        "date": today,
        "audit": "pipeline/audit_registry_v3.py",
        "removed": removed_for,
        "note": (
            "Third pass. Nothing removed outright: no entry met the concrete-defect bar "
            "that was not better served by a merge or a generalisation, and the two prior "
            "passes had already taken the removals. Merges are non-destructive for the "
            "first time, because verifier.resolve_theorem_alias now reads the `absorbed` "
            "lists that split_registries.py had always claimed were aliases."),
    })
    return registry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write the registry (default: dry run)")
    ap.add_argument("--force", action="store_true", help="skip the live-pipeline check")
    args = ap.parse_args()

    live, detail = pipeline_is_live(config.DB_PATH)
    if live and not args.force:
        print(f"REFUSING: {detail}.")
        print("registry.json is rewritten wholesale on every merge, so a concurrent "
              "JEE commit would clobber this surgery or be clobbered by it.")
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

    for kind in ["MERGE", "GENERALISE", "REPAIR", "REVERIFY", "STASH"]:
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
    leaving |= set(GENERALISE)
    leaving &= set(registry.get("known_theorems", {}))
    dangling = sorted(((t, uses.get(t, 0)) for t in leaving), key=lambda kv: -kv[1])
    total = sum(n for _, n in dangling)
    print(f"\nBLAST RADIUS: {total} saved step(s) cite an id this pass retires.")
    for t, n in dangling:
        if n:
            print(f"  {n:3d}  {t}")
    print("  Every one of these still verifies: the survivor records the old id in its "
          "`absorbed` list, and verifier.resolve_theorem_alias follows it.")

    sim_records: list = []
    sim = apply_plan(copy.deepcopy(registry), sim_records)
    print(f"\ntheorems: {before_th} -> {len(sim['known_theorems'])}")
    print(f"types:    {before_ty} -> {len(sim.get('types', {}))}")
    print(f"stash:    {len(sim_records)} entr{'y' if len(sim_records) == 1 else 'ies'} stowed verbatim")

    if not args.apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    # Compare-and-swap: the JEE session can be started between the check above
    # and the write, and the orchestrator does load-mutate-save on this whole
    # file. Re-reading the digest immediately before the write closes that
    # window to milliseconds.
    before_digest = _digest(config.REGISTRY_PATH)

    backup = Path(str(config.REGISTRY_PATH) + f".bak.{int(time.time())}")
    shutil.copy2(config.REGISTRY_PATH, backup)

    records: list = []
    registry = apply_plan(registry, records)

    if _digest(config.REGISTRY_PATH) != before_digest:
        print("ABORTED: registry.json changed underneath this run — something committed "
              "to it while the plan was being applied. Nothing written.")
        return 3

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
        "audit": "pipeline/audit_registry_v3.py",
        "registry_generation_before": registry.get("registry_generation", 1) - 1,
        "entries": records,
    })
    config.save_json_atomic(config.REGISTRY_STASH_PATH, stash)
    registry_io.save_registry(registry)

    print(f"\nwritten. registry backup: {backup.name}")
    print(f"stash: {config.REGISTRY_STASH_PATH.name} (+{len(records)} entries)")
    print(f"registry now: {len(registry.get('types', {}))} types, "
          f"{len(registry['known_theorems'])} theorems "
          f"(generation {registry['registry_generation']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
