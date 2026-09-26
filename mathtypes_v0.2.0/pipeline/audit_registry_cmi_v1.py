"""Registry-level audit of CMI Entrance MSc/PhD (registries/cmi.json).

The first audit of a per-exam registry. Predecessors on JEE Advanced:
`consolidate_theorem_strata.py` (2026-09-14), `audit_registry_v2.py`
(2026-09-15) and `audit_registry_v3.py` (2026-09-16). Same precedence rule,
from prompts/registry_audit.md:

    MERGE first, DEMOTE second, remove only as a last resort.

CMI reached 70 theorems from 22 problems in one day, against 20 types. The
mechanical sweep came back clean -- 0 claim-blind bodies, 0 NEEDS_NEW_VERIFICATION
sentinels, 0 verb-initial ids -- so this pass is mathematical. But executing the
bodies found three that verify FALSE claims:

  * `abs_cos_le_one` and `abs_sin_le_abs_arg` name the reality of the argument
    as "the hypothesis that can fail: cos(i) = cosh(1) > 1" and then never check
    it. `u = I` with the claim `Abs(cos(I)) <= 1` returned True.

  * `pointwise_property_from_exhaustion_of_R` checks only that the exhausting
    interval is symmetric, then prose-matches the conclusion for 'on r' /
    'everywhere'. It verified "f is bounded on R" from "f is bounded on (-M, M)
    for every M", and the uniform-continuity version too. Both are false
    inferences. Locality -- the one hypothesis that makes the statement true --
    was nowhere in the body.

  * `class_equation_necessary_conditions` guards its negative branch with a
    four-word substring list. Group order 8 with class sizes 1,1,2,2,2 (the
    class equation of D4, a real group) plus the claim "no such group exists"
    returned True, because "no such group" is not "no group".

And two entries do not do what their names say:

  * `minimal_polynomial_divides_annihilating_polynomial` is named after the
    general theorem but hardcodes `rem(p, X**order - 1) == 0`, so it accepts
    only the finite-order instance. A step citing it with the ordinary
    annihilator X**2 - 5*X + 6 FAILED.

  * `solve_polynomial`'s description promises the verification "compares the
    solved root set with the claimed roots, so a missing or spurious root
    fails". verify_sympy_solve accepts a claim matching ANY ONE root.

Nothing is removed outright: no entry met the concrete-defect bar that a merge,
a generalisation or a demotion did not serve better. Every entry touched --
including survivors modified in place -- is written VERBATIM to
`registry_stash.json` first, appended as a new batch beside the two JEE ones and
tagged with this registry, so no decision here is irreversible.

    python -m pipeline.audit_registry_cmi_v1              # dry run, writes nothing
    python -m pipeline.audit_registry_cmi_v1 --apply      # backs up, then writes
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
SESSION_KEY = "cmi"
REGISTRY_PATH = config.SESSION_REGISTRY_PATHS[SESSION_KEY]

# ── shared parsing preamble ───────────────────────────────────────────────
# `_get` / `_flag` read a condition under any of its historical spellings,
# which is what lets a merged survivor accept the condition shapes its absorbed
# entries used -- the alias resolves the NAME, but the saved step still passes
# the old KEYS.
PRELUDE = r"""
import re
def _get(*names):
    for n in names:
        if n in conditions and str(conditions[n]).strip() not in ('', 'None'):
            return conditions[n]
    return None
def _need(label, *names):
    v = _get(*names)
    assert v is not None, '%s missing; tried %r, got keys %r' % (label, names, sorted(conditions))
    return v
def _flag(*names):
    v = _get(*names)
    return str(v).strip().lower() in ('true', '1', 'yes') if v is not None else False
def _x(s):
    return sympy.sympify(str(s).replace('^', '**').strip())
def _split_top(s, sep=','):
    # comma-split that does not cut inside brackets: 'Rational(1, 3), x' is two
    # items, not three
    out, depth, cur = [], 0, ''
    for ch in str(s):
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        if ch == sep and depth <= 0:
            out.append(cur)
            cur = ''
        else:
            cur += ch
    out.append(cur)
    return [t.strip() for t in out if t.strip()]
def _real(e):
    # Reality of an argument is a HYPOTHESIS, and a bare Symbol carries no
    # assumption, so re-declare every free symbol real and ask whether the
    # expression is then real. `I` and `x + I` come back False. `x/n` comes back
    # None (n could be 0), so fall back to the imaginary part: im(x/n) == 0 is a
    # positive proof of reality, while im(I) == 1 is not.
    r = e.subs({s: sympy.Symbol(s.name, real=True) for s in e.free_symbols})
    if r.is_real is not None:
        return r.is_real
    return True if sympy.simplify(sympy.im(r)) == 0 else None
"""


def _body(src: str) -> str:
    return ("import sympy" + PRELUDE + src).strip()


# ══════════════════════════════════════════════════════════════════════════
# 1. GENERALISE -- runs BEFORE merge here, unlike audit_registry_v3, because
#    two of this pass's merge survivors are created by a generalisation.
# ══════════════════════════════════════════════════════════════════════════
GENERALISE = {
    "minimal_polynomial_divides_annihilating_polynomial": {
        "new_id": "minimal_polynomial_divides_every_annihilator",
        "domain": "linear_algebra",
        "why": (
            "Named after the general theorem, but the body hardcoded "
            "rem(p, X**order - 1) == 0 and so accepted only the 'element of finite "
            "order' instance -- a step citing it with the ordinary annihilator "
            "X**2 - 5*X + 6 FAILED, verified by execution. The minimal polynomial "
            "divides EVERY annihilating polynomial; no group order is needed. The "
            "finite-order case survives as an optional `order` condition that is "
            "checked when supplied."),
        "conditions": (
            "A nonzero polynomial p (key 'p' or 'annihilator') over a field F (key "
            "'domain', 'QQ' by default or 'GF(q)') with p(g) = 0 for the element or "
            "matrix g in question. The annihilation is the hypothesis and can fail; it "
            "is supplied structurally, or derived from a stated relation g**n = 1 (key "
            "'order'), in which case p is CHECKED to be a multiple of X**n - 1 -- "
            "without that, p(g) = 0 does not follow and the conclusion is unsupported. "
            "Optionally a comma-separated list 'excluded' of monic divisors ruled out "
            "for m_g by side conditions (e.g. X - 1 when g != I)."),
        "conclusion": (
            "The minimal polynomial m_g divides p in F[X], hence divides every multiple "
            "of p. Equivalently -- and this is what the absorbed "
            "min_poly_candidate_set_from_annihilator stated -- m_g is one of the monic "
            "divisors of p of positive degree, minus any excluded by side conditions. "
            "A step may claim either form: 'm divides D' for a D that must be a multiple "
            "of p, or the candidate set itself."),
    },
    "star_shaped_at_origin_is_path_connected": {
        "new_id": "star_shaped_set_is_path_connected",
        "domain": "topology",
        "why": (
            "'At the origin', defined by positively homogeneous constraints, is the "
            "shape one problem's region happened to have. The theorem is that a "
            "nonempty STAR-SHAPED set is path-connected; a cone with apex 0 and a "
            "convex set are two ways of being star-shaped, which is why this survivor "
            "can absorb convex_nonempty_is_path_connected instead of leaving the two "
            "as separate entries with the same conclusion."),
        "conditions": (
            "A subset X of R^n given by a finite list 'constraints' (semicolon- or "
            "comma-separated relations), together with a certificate of star-shapedness "
            "-- key 'certificate', or inferred from the constraint shapes:\n"
            "  * 'homogeneous': every constraint expression (lhs - rhs) is positively "
            "homogeneous of some integer degree k >= 0 and each relation is an equality "
            "or a NON-strict inequality, and the origin satisfies every constraint. "
            "Then t*v stays in X for t in (0, 1] since t^k >= 0 preserves each relation, "
            "and t = 0 lands on the origin, so X is star-shaped at 0.\n"
            "  * 'convex': every constraint is a sublevel relation e < c or e <= c with "
            "e convex (constant positive-semidefinite Hessian, in particular affine or "
            "convex quadratic), or an affine equality, plus a witness 'point' in X. A "
            "convex set is star-shaped about each of its points.\n"
            "Either certificate can fail: an affine constraint x = 1 is homogeneous of "
            "degree 0 but excludes the origin; a strict inequality x > 0 is homogeneous "
            "but the origin fails it; a SUPERLEVEL constraint of a convex function "
            "(1 < x^2 + y^2) makes the set non-convex; and an empty set is not "
            "path-connected."),
        "conclusion": (
            "X is path-connected, hence connected: every point is joined to the centre "
            "by the straight segment that star-shapedness provides, so any two points "
            "are joined through the centre."),
    },
    "pointwise_property_from_exhaustion_of_R": {
        "new_id": "local_property_extends_over_open_cover",
        "domain": "analysis",
        "why": (
            "The body checked only that the exhausting interval was symmetric and then "
            "prose-matched the conclusion. Executed, it verified 'f is bounded on R' "
            "from 'f is bounded on (-M, M) for every M', and the uniform-continuity "
            "version too -- both FALSE. The hypothesis that makes the statement true, "
            "that P is LOCAL, existed only in the prose. Generalised from the symmetric "
            "exhaustion of R to any open cover, and repaired: P must be a recognised "
            "local property, and the non-local ones are rejected by name."),
        "conditions": (
            "A property P (key 'property', or read off the key 'on_interval' / "
            "'holds_on' that states where it holds) which must be LOCAL -- its truth at "
            "a point depends only on the germ of the data there. Continuity, "
            "differentiability, C^k, holomorphy, analyticity, harmonicity, local "
            "boundedness and local constancy qualify. Boundedness, uniform continuity, "
            "uniform convergence, a global Lipschitz constant, integrability on a set, "
            "compactness and attainment of extrema do NOT, and are rejected: that is "
            "exactly the hypothesis whose absence made the previous entry accept 'f is "
            "bounded on R' from 'f is bounded on every (-M, M)'.\n"
            "A cover: either a parametrised family (key 'interval' or 'cover', e.g. "
            "'(-M, M)' with M a free parameter, plus key 'arbitrary' asserting that the "
            "hypothesis holds for EVERY such M, not one fixed M), or a semicolon-"
            "separated explicit list of open intervals whose union is checked against "
            "the target. The target defaults to R (key 'target')."),
        "conclusion": (
            "P holds on the target set: every point lies in some member of the cover, "
            "and P being local, P at that point follows from P on that member. For the "
            "symmetric parametrised family the witness is explicit -- x0 lies in "
            "(-M0, M0) for M0 = |x0| + 1."),
    },
    "fraction_zero_iff_numerator_zero": {
        "new_id": "zero_product_property_in_integral_domain",
        "domain": "algebra",
        "why": (
            "'N/D = 0 iff N = 0 when D != 0' is the unit case of the zero-product "
            "property. The parent has a hypothesis that genuinely can fail -- the ring "
            "must have no zero divisors, and 2*3 = 0 in Z/6 -- which the quotient form "
            "does not, and it covers the factored-equation steps the quotient form "
            "could not."),
        "conditions": (
            "A commutative ring with no zero divisors (key 'domain': 'QQ', 'RR', 'CC', "
            "'ZZ', a field, or 'GF(p)' for p prime; or key 'integral_domain' = true). "
            "This is the hypothesis that can fail and it is checked: a stated modulus "
            "Z/n with n composite is rejected, since 2*3 = 0 in Z/6 makes the "
            "conclusion false. Then EITHER a product, as a comma-separated list "
            "'factors', OR a quotient, as 'numerator' N and 'denominator' D with D "
            "nonzero (checked directly when D is numeric; key 'denominator_nonzero' "
            "must state the assumption when D is symbolic)."),
        "conclusion": (
            "A product vanishes exactly when one of its factors does: "
            "f_1 * ... * f_k = 0 iff f_i = 0 for some i. In the quotient form, D being "
            "a unit gives N = D*(N/D), so N/D = 0 iff N = 0. The conclusion must be "
            "stated as the equivalence of the two equations, or as the disjunction over "
            "the factors."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 2. MERGE -- the survivor keeps the GENERAL statement.
# ══════════════════════════════════════════════════════════════════════════
MERGE = {
    "field_homomorphism_images_of_adjoined_root": [
        ("subfield_copies_of_quotient_by_irreducible",
         "One theorem arriving twice, from train_cmi_2015_0008 and "
         "train_cmi_2018_0006. Both say the field homomorphisms Q(alpha) -> C are "
         "exactly the maps alpha |-> beta for beta a root of the minimal polynomial. "
         "The absorbed entry adds only that the image lies inside R exactly when beta "
         "is real -- an immediate corollary of 'sigma is determined by sigma(alpha)', "
         "not a second theorem. The survivor states both, so the subfield question and "
         "the counting question are one citation."),
    ],
    "minimal_polynomial_divides_every_annihilator": [
        ("min_poly_candidate_set_from_annihilator",
         "Two steps of one problem (train_cmi_2019_0017) promoted to two theorems. "
         "'m_g lies among the monic divisors of p of positive degree' IS 'm_g divides "
         "p' -- the candidate set is the divisibility statement enumerated. The "
         "survivor accepts either claim shape and keeps the `excluded` list as a "
         "condition."),
    ],
    "diagonalizable_iff_min_poly_squarefree_split": [
        ("squarefree_splitting_annihilator_implies_diagonalizable",
         "The absorbed entry is this criterion composed with min-poly divisibility: an "
         "annihilator that is squarefree and splits forces the minimal polynomial, "
         "being a divisor, to be squarefree and split too. The survivor now takes "
         "EITHER the minimal polynomial (and states the iff) or any annihilating "
         "polynomial (and states the sufficient direction only, which is exactly what "
         "the absorbed entry claimed)."),
    ],
    "simple_extension_by_irreducible_annihilator": [
        ("monic_irreducible_annihilator_is_minimal_polynomial",
         "Identical hypotheses to simple_algebraic_extension_degree_and_basis -- m "
         "monic, irreducible over k, m(alpha) = 0 -- and the conclusions overlap on "
         "[k(alpha):k] = deg m. This is one theorem (Kronecker), and the survivor "
         "states it over an arbitrary base field rather than only Q."),
        ("simple_algebraic_extension_degree_and_basis",
         "The same hypotheses again, differing only by also naming the power basis "
         "{1, alpha, ..., alpha^(d-1)}. That is the third conclusion of the one "
         "theorem, not a second theorem."),
    ],
    "real_trigonometric_elementary_bounds": [
        ("abs_sin_le_abs_arg",
         "One hypothesis -- the argument is real -- with the conclusion split across "
         "two entries from the same problem (train_cmi_2015_0019). It is also a "
         "REVERIFY: the entry named reality of u as the hypothesis that can fail and "
         "never checked it, so `u = I` with the claim Abs(sin(I)) <= Abs(I) verified "
         "as True. The survivor asserts the argument is real."),
        ("abs_cos_le_one",
         "The second half of the same bound family, with the same unchecked reality "
         "hypothesis: Abs(cos(I)) <= 1 verified as True, and cos(i) = cosh(1) > 1."),
    ],
    "continuous_image_preserves_compact_connected": [
        ("continuous_image_of_compact_is_compact",
         "Two steps of one problem (train_cmi_2019_0003) promoted to two theorems, "
         "with one hypothesis family -- g continuous on K, K has property P -- and the "
         "conclusion split by P. Textbooks state this once."),
        ("continuous_image_of_connected_is_connected",
         "The connectedness case of the same preservation theorem. Its own conclusion "
         "already cross-references ivt_contrapositive_disconnection as its "
         "contrapositive, which is the tell that it is one statement about continuous "
         "images and not two."),
        ("annulus_is_path_connected",
         "A theorem about one family of subsets of R^2 -- the clearest problem-fitted "
         "entry in the file. What it instantiates is this preservation theorem: the "
         "annulus is the continuous image of the path-connected (sqrt(a), sqrt(b)) x R "
         "under (r, theta) |-> c + (r*cos(theta), r*sin(theta)). Registering the parent "
         "covers it and every other parametrised region, so the survivor states "
         "preservation of path-connectedness alongside compactness and connectedness."),
    ],
    "star_shaped_set_is_path_connected": [
        ("convex_nonempty_is_path_connected",
         "A convex set is star-shaped about every one of its points, so this is a "
         "special case with the same conclusion. The survivor takes the convexity "
         "certificate as one of its two branches, so the sublevel-set checking this "
         "entry did is kept, not discarded."),
    ],
}

# Survivors this pass creates from scratch (the others already exist, or are
# created by GENERALISE above).
NEW_SURVIVORS = {
    "simple_extension_by_irreducible_annihilator": {
        "domain": "algebra",
        "conditions": (
            "A base field k (key 'domain', 'QQ' by default); a monic polynomial m (key "
            "'m', 'poly' or 'min_poly') in k[x]; and an element alpha (key 'alpha', "
            "optional when the claim concerns only the degree or the basis) with "
            "m(alpha) = 0, which is checked when alpha is concrete. The hypothesis that "
            "can fail is IRREDUCIBILITY of m over k, and it is checked whenever m has "
            "numeric coefficients: for reducible m the quotient k[x]/(m) has zero "
            "divisors, the powers of alpha are linearly dependent, and m is not a "
            "minimal polynomial. Monicness is checked too -- a non-monic annihilator is "
            "an associate of the minimal polynomial, not equal to it."),
        "conclusion": (
            "m is THE minimal polynomial of alpha over k; [k(alpha):k] = deg m; and "
            "{1, alpha, ..., alpha^(deg m - 1)} is a k-basis of k(alpha). All three are "
            "the one statement k(alpha) = k[alpha] ~= k[x]/(m) (Kronecker) read off in "
            "three ways: the minimal polynomial divides every annihilator and a monic "
            "irreducible one can only divide as an associate, and division with "
            "remainder by m gives the power basis. A step may claim any of the three, "
            "e.g. 'min_poly(alpha) = m and [k(alpha):k] = d' or "
            "'basis = 1, alpha, ..., alpha**(d-1)'."),
    },
    "real_trigonometric_elementary_bounds": {
        "domain": "analysis",
        "conditions": (
            "An expression u (key 'u', 'arg' or 'argument') which must be REAL. That is "
            "the hypothesis and it is CHECKED, by re-declaring every free symbol of u "
            "real and asking whether u is then real -- so 'n*x' passes and 'I' or "
            "'x + I' does not. Reality is not decorative: at u = i, "
            "Abs(sin(i)) = sinh(1) ~ 1.175 > 1 = Abs(i) and "
            "Abs(cos(i)) = cosh(1) ~ 1.543 > 1, so both bounds fail off the real line."),
        "conclusion": (
            "For real u: Abs(sin(u)) <= 1, Abs(cos(u)) <= 1, and Abs(sin(u)) <= Abs(u). "
            "The third is the absolute-value form; the bare 'sin x <= x' is false for "
            "x < 0 and is NOT an instance. Abs(cos(u)) <= Abs(u) is false (take u = 0) "
            "and is rejected. A step claims exactly one of the three as an inequality."),
    },
    "continuous_image_preserves_compact_connected": {
        "domain": "topology",
        "conditions": (
            "A map g (key 'map' or 'function') and a set K (key 'set' or 'domain_set') "
            "in its domain; continuity of g on K (key 'continuous' = true, checked via "
            "continuous_domain when g and K are both concrete and real); and the "
            "property carried by K, asserted as 'compact', 'connected' or "
            "'path_connected' = true (structural when K is abstract, checked as "
            "closed-and-bounded / as an interval when K is a concrete subset of R). "
            "Both can fail: the image of a compact set under a discontinuous map need "
            "not be compact, and the identity on (0,1) is a continuous image of a "
            "non-compact set."),
        "conclusion": (
            "g(K) carries the same property: continuous maps preserve compactness "
            "(every open cover of g(K) pulls back), connectedness, and "
            "path-connectedness (compose a path in K with g). The path-connected case "
            "is what makes concrete regions instances rather than entries: the annulus "
            "{a < |z - c|^2 < b} is the image of the path-connected "
            "(sqrt(a), sqrt(b)) x R under polar coordinates. The contrapositive of the "
            "connected case is registered separately as ivt_contrapositive_disconnection."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 3. RESTATE in place -- statement widened, id kept.
# ══════════════════════════════════════════════════════════════════════════
RESTATE = {
    "field_homomorphism_images_of_adjoined_root": {
        "domain": "algebra",
        "why": (
            "Widened to state the subfield consequence its absorbed entry held, and "
            "REPAIRED: irreducibility of m was checked by the body but stated nowhere "
            "in the conditions, and without it 'the number of distinct images equals "
            "deg m' is false."),
        "conditions": (
            "A monic polynomial m (key 'm', 'min_poly' or 'f') in Q[x], IRREDUCIBLE "
            "over Q -- that is the hypothesis that can fail, and it is checked whenever "
            "m has numeric coefficients; for reducible m the quotient Q[x]/(m) is not a "
            "field and its 'embeddings' are not the roots. Optionally the element alpha "
            "(key 'alpha'), checked to be a root of m when concrete. When m is generic, "
            "the booleans 'has_real_root' and 'has_nonreal_root' supply what the "
            "problem established elsewhere (by the odd-degree theorem or a discriminant "
            "classification); 'any' means not asserted."),
        "conclusion": (
            "Every field homomorphism sigma: Q(alpha) -> C fixes Q pointwise and is "
            "determined by sigma(alpha), which must be a root of m in C. So the images "
            "of alpha are exactly the roots of m, and there are deg m of them (m is "
            "irreducible over a field of characteristic 0, hence separable). "
            "Consequently the subfields of C isomorphic to Q[x]/(m) are exactly the "
            "Q(beta) for beta a root of m, and such a subfield lies inside R exactly "
            "when beta is real: a subfield of R isomorphic to Q[x]/(m) exists iff m has "
            "a real root, and one not contained in R exists iff m has a non-real root. "
            "A single irreducible m with no non-real root therefore refutes any "
            "universal claim that such a subfield exists for every irreducible m of "
            "that degree."),
    },
    "diagonalizable_iff_min_poly_squarefree_split": {
        "domain": "linear_algebra",
        "why": (
            "Widened to accept an annihilating polynomial as well as the minimal "
            "polynomial, which is what the absorbed entry contributed."),
        "conditions": (
            "A matrix or operator g over a field F (key 'domain', 'QQ', 'RR', 'CC' or "
            "'GF(q)'), together with EITHER its minimal polynomial (key 'min_poly'; a "
            "comma-separated list is allowed when several candidates remain, and the "
            "verdict is then the conjunction over the list) OR any nonzero annihilating "
            "polynomial (key 'annihilator'), the annihilation being a structural "
            "hypothesis supplied by the problem (e.g. from A**2 = -I)."),
        "conclusion": (
            "With the MINIMAL polynomial: g is diagonalizable over F if and only if it "
            "is a product of distinct linear factors over F, i.e. gcd(m, m') = 1 and "
            "every irreducible factor of m over F has degree 1. Either half can fail: "
            "(X - 1)**2 has a repeated root, and over R the polynomial X**2 + 1 is "
            "squarefree but does not split.\n"
            "With any ANNIHILATOR the sufficient direction holds: if some annihilating "
            "polynomial is squarefree and splits over F, then g is diagonalizable, "
            "because the minimal polynomial divides it and inherits both properties. "
            "The converse does not hold in that direction -- a non-squarefree "
            "annihilator says nothing -- so a claim of NON-diagonalizability from an "
            "annihilator alone is rejected."),
    },
    "class_equation_necessary_conditions": {
        "domain": "group_theory",
        "why": (
            "REVERIFY, statement unchanged. The negative branch was guarded by the "
            "substring list ('impossible', 'not possible', 'cannot', 'no group'), and "
            "group order 8 with class sizes 1,1,2,2,2 -- the class equation of D4, a "
            "real group -- plus the claim 'no such group exists' returned True, because "
            "'no such group' is not 'no group'. The verdict is now a declared condition "
            "checked against the computed one, with the prose scan kept only as a "
            "secondary consistency guard over a wider pattern."),
        "conditions": (
            "A positive integer 'group_order' and a list 'class_sizes' of positive "
            "integers claimed to be the complete list of conjugacy class sizes of a "
            "group of that order. Optionally 'verdict', declared as 'possible' or "
            "'impossible', which is checked against what the necessary conditions "
            "actually give -- declaring the wrong verdict fails regardless of how the "
            "conclusion is worded."),
        "conclusion": (
            "The sizes must sum to 'group_order', the list must contain at least one 1 "
            "(the identity class), and every size must divide 'group_order' "
            "(orbit-stabiliser). If any fails, no group has that class equation. If all "
            "hold, these NECESSARY conditions are satisfied and this theorem alone "
            "concludes nothing further -- in particular it does not establish that such "
            "a group exists, and a claim of impossibility is rejected."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 4. DEMOTE -- definitions asserting themselves, moved to `types`.
#    Each names a covering type that this pass ADDS, with a verifier method
#    added to verifier.py in the same change. Demoting into a hole would be a
#    removal with extra steps.
# ══════════════════════════════════════════════════════════════════════════
DEMOTE = {
    "maximum_from_upper_bound_and_attainment": {
        "type_id": "establish_extremum_from_bound",
        "why": (
            "Its own conclusion says 'which is exactly the definition of a maximum'. "
            "The body was a string scraper whose fallback was "
            "re.findall(r'\\b\\d+\\b')[-1] -- the last integer anywhere in the prose -- "
            "and it never checked the universal bound at all, only that three scraped "
            "numbers agreed. A definition asserting itself, verified by scraping. The "
            "covering type parses declared relationals instead, and rejects a strict "
            "bound (never attained) and a minimum claimed from an upper bound."),
        "type": {
            "name": "EstablishExtremumFromBound",
            "category": "order",
            "description": (
                "Conclude that a maximum or minimum equals B from a universal bound on "
                "the quantity together with a witness attaining B. Demoted from the "
                "known_theorems entry maximum_from_upper_bound_and_attainment by the "
                "2026-09-17 CMI audit: 'B bounds f and B is attained, so max f = B' is "
                "the definition of a maximum, not an implication with hypotheses that "
                "can fail. Accepts either bound/attained_value/kind or the theorem's "
                "upper_bound/lower_bound + attained relationals, so steps written "
                "against the demoted entry verify unchanged. The claimed extremum must "
                "be stated as an equation ('max f = 2') or as a bare value."),
            "signature": {
                "inputs": {
                    "bound": "Value",
                    "attained_value": "Value",
                    "kind": "String",
                    "bound_direction": "String",
                },
                "output": "Value",
            },
            "preconditions": [
                "the bound holds for every admissible object, not just the witness",
                "the bound is non-strict: a strict bound is never attained",
                "the bound direction matches the kind of extremum claimed",
            ],
            "verify": {
                "method": "verify_extremum_from_bound",
                "code": (
                    "parse the bound relational, orienting it so the bounded quantity "
                    "is on the left; require the witness value to equal the bound "
                    "(without attainment B is only a supremum) and the claimed extremum "
                    "to equal it; reject a strict bound and a direction that disagrees "
                    "with `kind`."),
            },
            "depends_on": ["apply_theorem", "evaluate_expression"],
            "tags": ["maximum", "minimum", "supremum", "bound", "attained", "extremum"],
        },
    },
    "universal_implication_refuted_by_counterexample": {
        "type_id": "refute_universal_claim",
        "why": (
            "'A universal implication is false if some witness satisfies the hypothesis "
            "and violates the conclusion' is what a universal claim MEANS -- a "
            "definition restated as an implication, per test 1 of the annotation "
            "prompt. Unlike the other demotion its body does real work, evaluating P "
            "and Q at the witness, so the mathematics moves into the covering type "
            "essentially unchanged rather than being lost."),
        "type": {
            "name": "RefuteUniversalClaim",
            "category": "reasoning",
            "description": (
                "Refute a universal claim 'for all x, P(x) implies Q(x)' by exhibiting "
                "one witness at which P holds and Q fails. Demoted from the "
                "known_theorems entry universal_implication_refuted_by_counterexample "
                "by the 2026-09-17 CMI audit. Verification grounds both expressions at "
                "the witness -- a relational evaluates as itself, a bare expression is "
                "read under the nonzero convention -- so a witness satisfying both, or "
                "neither, refutes nothing and FAILS. Accepts the demoted entry's "
                "hypothesis_expr / conclusion_expr key spellings."),
            "signature": {
                "inputs": {
                    "hypothesis": "Expression",
                    "conclusion": "Expression",
                    "witness": "String",
                },
                "output": "Assertion",
            },
            "preconditions": [
                "the witness grounds every free symbol of both expressions",
                "P holds at the witness",
                "Q fails at the witness",
            ],
            "verify": {
                "method": "verify_counterexample",
                "code": (
                    "substitute the witness into both expressions; require P to "
                    "evaluate true/nonzero and Q to evaluate false/zero; reject a "
                    "claimed result that asserts the universal implication holds."),
            },
            "depends_on": ["substitute_value", "evaluate_expression"],
            "tags": ["counterexample", "refute", "universal", "quantifier", "option"],
        },
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 5. TYPE MERGE -- the `types` namespace, which registry_audit.md asks for too
#    and which nothing could do until verifier.resolve_type_alias existed.
# ══════════════════════════════════════════════════════════════════════════
TYPE_MERGE = {
    "solve_polynomial": [
        ("solve_linear",
         "The survivor's own description already says it 'generalises solve_linear "
         "beyond degree 1', both dispatch to the same sympy_solve strategy, and both "
         "take the same inputs (equation, solve_for). A linear equation is a polynomial "
         "equation of degree 1; keeping two entries buys nothing and splits 14 saved "
         "steps across ids that verify identically."),
    ],
}

# The survivor's description overstated what sympy_solve does. Corrected here
# rather than left to mislead: see the module docstring, defect 5.
TYPE_RESTATE = {
    "solve_polynomial": {
        "description": (
            "Solve a single polynomial equation in one variable. Absorbs solve_linear, "
            "of which it is the degree-1 case -- both dispatch to the same strategy. "
            "NOTE on what is actually checked: the verification accepts a claimed value "
            "that matches ANY ONE root of the equation; it does not compare root SETS, "
            "so a claim naming one of several roots passes. Where the completeness of "
            "the root set matters to the argument, say so in the step and check it "
            "explicitly -- do not rely on this type to enforce it."),
        "preconditions": [
            "equation is a polynomial equation in solve_for",
            "the root set is finite (the polynomial in solve_for is not identically zero)",
            "the claimed value is a root; completeness of the root set is NOT checked",
        ],
    },
}

# ══════════════════════════════════════════════════════════════════════════
# 6. VERIFICATION bodies. Every one of these is exercised against a TRUE and a
#    FALSE instance by test_registry_audit_cmi_v1.py before this ships.
# ══════════════════════════════════════════════════════════════════════════
VERIFICATION = {}

VERIFICATION["real_trigonometric_elementary_bounds"] = _body(r"""
arg_u = _x(_need('argument', 'u', 'arg', 'argument'))
assert _real(arg_u) is True, (
    'the argument must be real; at u = I, Abs(cos(I)) = cosh(1) > 1 and '
    'Abs(sin(I)) = sinh(1) > 1 = Abs(I), so both bounds fail off the real line')
s = str(conclusion_claimed).replace('^', '**').strip().rstrip('.')
assert '<=' in s, 'the conclusion must be a non-strict inequality'
ls, rs = s.split('<=', 1)
L, R = _x(ls), _x(rs)
def _is(a, b):
    return sympy.simplify(a - b) == 0
ok = ((_is(L, sympy.Abs(sympy.sin(arg_u))) and _is(R, 1)) or
      (_is(L, sympy.Abs(sympy.cos(arg_u))) and _is(R, 1)) or
      (_is(L, sympy.Abs(sympy.sin(arg_u))) and _is(R, sympy.Abs(arg_u))))
assert ok, (
    'this theorem gives exactly Abs(sin(u)) <= 1, Abs(cos(u)) <= 1 and '
    'Abs(sin(u)) <= Abs(u) for the stated argument. Abs(cos(u)) <= Abs(u) is false '
    'at u = 0 and is not one of them')
""")

VERIFICATION["local_property_extends_over_open_cover"] = _body(r"""
# --- 1. P must be LOCAL. This is the hypothesis the previous entry omitted,
# which is why it verified 'f is bounded on R' from 'f is bounded on (-M, M)'.
LOCAL = ('continuous', 'continuity', 'differentiable', 'differentiability',
         'holomorphic', 'holomorphy', 'analytic', 'analyticity', 'harmonic',
         'smooth', 'c^1', 'c1', 'c^k', 'ck', 'real-analytic')
NONLOCAL = ('uniformly continuous', 'uniform continuity', 'uniformly convergent',
            'uniform convergence', 'uniformly bounded', 'bounded', 'boundedness',
            'lipschitz', 'integrable', 'integrability', 'compact', 'complete',
            'attains', 'supremum', 'infimum', 'maximum', 'minimum', 'total variation')
prop = str(_get('property') or _get('on_interval', 'holds_on', 'local_property') or '').lower()
assert prop.strip(), (
    "name the property P, as 'property' or via the 'on_interval' hypothesis that "
    "states where it holds")
if prop.strip().startswith('local'):
    pass  # 'locally bounded', 'local constancy': local by construction
else:
    bad = [w for w in NONLOCAL if w in prop]
    assert not bad, (
        'P = %r is not a LOCAL property (%s), so it does not pass from the members of '
        'a cover to their union. f(x) = x is bounded on every (-M, M) and unbounded on '
        'R; f(x) = x**2 is uniformly continuous on every (-M, M) and not on R.'
        % (prop.strip(), bad[0]))
    assert any(w in prop for w in LOCAL), (
        'P = %r is not one of the properties this theorem recognises as local (%s). '
        'Locality is what the theorem rests on, so an unrecognised P is refused rather '
        'than assumed local.' % (prop.strip(), ', '.join(LOCAL[:6])))

# --- 2. the cover must actually cover the target
tgt = str(_get('target') or 'R').strip()
cov = str(_need('cover', 'cover', 'interval', 'family')).replace(' ', '')
if ';' in cov or cov.count('(') > 1:
    # explicit list of open intervals: their union is compared with the target
    parts = [p for p in cov.split(';') if p.strip()]
    ivs = []
    for p in parts:
        t = sympy.sympify(p)
        assert isinstance(t, (tuple, sympy.Tuple)) and len(t) == 2, \
            'each cover member must be a pair (a, b)'
        ivs.append(sympy.Interval.open(t[0], t[1]))
    U = sympy.Union(*ivs)
    T = (sympy.S.Reals if tgt.upper() in ('R', 'RR', 'REALS', '(-OO,OO)')
         else sympy.sympify(tgt))
    assert T.is_subset(U) is True, \
        'the cover does not reach every point of %s, so P does not follow there' % tgt
else:
    # parametrised family (-M, M): symmetric, unbounded parameter, quantified
    t = sympy.sympify(cov)
    assert isinstance(t, (tuple, sympy.Tuple)) and len(t) == 2, \
        "the cover must be a pair, e.g. '(-M, M)', or a ';'-separated list of pairs"
    a, b = t[0], t[1]
    assert sympy.simplify(a + b) == 0, \
        'the exhausting intervals must be symmetric, (-M, M); (0, M) never reaches the negatives'
    assert b.free_symbols, 'the half-width must be a free parameter, not a fixed number'
    assert str(_need('quantifier', 'arbitrary', 'quantifier', 'for_all')).strip() != '', \
        ('the hypothesis must hold for EVERY M > 0, not one fixed M; state that as '
         "'arbitrary'")
    assert tgt.upper() in ('R', 'RR', 'REALS', '(-OO,OO)', '(-INF,INF)'), \
        'the symmetric family (-M, M) exhausts R; name R as the target'

# --- 3. the claim must be the global statement, and must not deny P
low = str(conclusion_claimed).lower()
assert any(k in low for k in ('everywhere', 'all real', 'whole real', 'on r', 'on all of r',
                              '(-oo, oo)', '(-inf, inf)', tgt.lower())), \
    'the conclusion must state P on the whole target, not on one member of the cover'
head = prop.strip().split()[0] if prop.strip().split() else ''
assert 'not ' + head not in low and 'non-' + head not in low, \
    'the conclusion denies P, which this theorem concludes'
""")

VERIFICATION["zero_product_property_in_integral_domain"] = _body(r"""
# --- the integral-domain hypothesis, which the quotient-only predecessor lacked.
# Unstated means QQ, the ring these problems work in unless they say otherwise;
# the point of the hypothesis is that a ring which IS named and has zero
# divisors gets rejected, not that every step must recite 'QQ'.
dom = str(_get('domain', 'ring', 'field') or 'QQ').strip()
DOMAINS = ('qq', 'q', 'rationals', 'rr', 'r', 'reals', 'cc', 'c', 'complex', 'zz', 'z',
           'integers', 'field', 'integral domain', 'domain')
low_dom = dom.lower()
if _flag('integral_domain', 'is_domain'):
    pass
elif low_dom.startswith('gf'):
    q = int(low_dom[low_dom.index('(') + 1:low_dom.index(')')])
    assert sympy.isprime(q), \
        'GF(%d) is not a field for composite %d; Z/6 has 2*3 = 0 and the conclusion fails' % (q, q)
elif low_dom.replace('/', '').replace('_', '').startswith(('zn', 'zmod')) or '/' in low_dom:
    n = sympy.sympify(low_dom.split('/')[-1].strip('z '))
    assert n.is_Integer and sympy.isprime(int(n)), \
        'Z/%s has zero divisors unless %s is prime: 2*3 = 0 in Z/6' % (n, n)
else:
    assert any(low_dom == d or low_dom.startswith(d) for d in DOMAINS), (
        "state the ring as a domain ('QQ', 'RR', 'CC', 'ZZ', a field, GF(p) with p "
        "prime) or set integral_domain = true; in a ring with zero divisors a product "
        "can vanish with no factor vanishing")

s = str(conclusion_claimed).replace('^', '**')
parts = re.split(r'\biff\b|\bif and only if\b|<=>|<->|\bexactly when\b', s, flags=re.I)
assert len(parts) == 2, \
    'the conclusion must state an equivalence of exactly two sides, got %d' % len(parts)

def _zero(t):
    t = t.strip().strip('.')
    assert '=' in t, 'expected an equation, got %r' % (t,)
    l, _, r = t.partition('=')
    return sympy.simplify(_x(l) - _x(r))

facs = _get('factors')
if facs is not None:
    # --- product form: (prod f_i = 0) iff (f_1 = 0 or ... or f_k = 0)
    F = [_x(t) for t in _split_top(str(facs))]
    assert len(F) >= 2, 'the product form needs at least two factors'
    prod = sympy.prod(F)
    disj = [d for d in re.split(r'\bor\b|\|\||,', parts[1], flags=re.I) if d.strip()]
    if len(disj) < 2:
        disj = [d for d in re.split(r'\bor\b|\|\||,', parts[0], flags=re.I) if d.strip()]
        prod_side, dis_side = parts[1], disj
    else:
        prod_side, dis_side = parts[0], disj
    assert sympy.simplify(_zero(prod_side) - prod) == 0 or \
           sympy.simplify(_zero(prod_side) + prod) == 0, \
        'one side of the equivalence must be the vanishing of the stated product'
    got = [_zero(d) for d in dis_side]
    assert len(got) == len(F), \
        'the disjunction must have one alternative per factor (%d), got %d' % (len(F), len(got))
    for f in F:
        assert any(sympy.simplify(g - f) == 0 or sympy.simplify(g + f) == 0 for g in got), \
            'factor %s has no matching alternative in the disjunction' % f
else:
    # --- quotient form: (N/D = 0) iff (N = 0), D a unit
    Nx = _x(_need('numerator', 'numerator', 'N'))
    Dx = _x(_need('denominator', 'denominator', 'D'))
    if Dx.is_number:
        assert Dx != 0, 'the denominator must be nonzero'
    else:
        assert str(_get('denominator_nonzero') or '').strip(), \
            'a symbolic denominator needs a stated nonzero hypothesis'
    d1, d2 = _zero(parts[0]), _zero(parts[1])
    fr, n = sympy.simplify(Nx / Dx), sympy.simplify(Nx)
    def _m(d, t):
        return sympy.simplify(d - t) == 0 or sympy.simplify(d + t) == 0
    assert (_m(d1, fr) and _m(d2, n)) or (_m(d2, fr) and _m(d1, n)), \
        'the two sides must be N/D = 0 and N = 0 for the stated numerator and denominator'
""")

VERIFICATION["minimal_polynomial_divides_every_annihilator"] = _body(r"""
X = sympy.Symbol('X')
d = str(_get('domain') or 'QQ').strip()
F = sympy.GF(int(d[d.index('(') + 1:d.index(')')])) if d.upper().startswith('GF') else sympy.QQ
def _P(s):
    t = str(s).replace('^', '**')
    if '=' in t:
        t = t.split('=')[-1]
    e = sympy.sympify(t.strip())
    for q in list(e.free_symbols):
        if q != X:
            e = e.subs(q, X)
    return sympy.Poly(e, X, domain=F).monic()

P = _P(_need('annihilating polynomial', 'p', 'annihilator', 'polynomial'))
assert P.degree() >= 1, 'the annihilating polynomial must be nonconstant'

# When the annihilation is DERIVED from a relation g**n = 1, p must be a multiple
# of X**n - 1 -- otherwise p(g) = 0 does not follow and nothing is supported.
o = _get('order')
if o is not None:
    ordr = int(sympy.sympify(str(o)))
    assert ordr >= 1, 'the order must be a positive integer'
    assert sympy.rem(P.as_expr(), X**ordr - 1, X) == 0, (
        'p(g) = 0 does not follow from g**%d = 1: p is not a multiple of X**%d - 1'
        % (ordr, ordr))

claim = str(conclusion_claimed).replace('^', '**').strip().rstrip('.')
m = re.search(r'\bdivides\b|\bdivide\b|\|', claim, flags=re.I)
if m:
    # --- divisibility shape: 'm_g divides D', D a multiple of p
    Q = _P(claim[m.end():])
    assert sympy.rem(Q.as_expr(), P.as_expr(), X) == 0, (
        'the minimal polynomial divides p and hence every multiple of p, but the '
        'claimed dividend is not a multiple of p')
else:
    # --- candidate-set shape: the monic divisors of p of positive degree,
    # minus those the problem excluded. This IS the divisibility statement.
    divs = [sympy.Poly(1, X, domain=F)]
    for f, e in P.factor_list()[1]:
        divs = [dd * f**k for dd in divs for k in range(e + 1)]
    divs = [dd.monic() for dd in divs if dd.degree() >= 1]
    excl = [_P(t) for t in _split_top(str(_get('excluded') or ''))]
    cands = [dd for dd in divs if not any((dd - ee).is_zero for ee in excl)]
    toks = _split_top(claim.replace('{', '').replace('}', '').replace(' or ', ','))
    claimed = [_P(t) for t in toks]
    assert len(claimed) == len(cands) and \
        all(any((c - q).is_zero for q in claimed) for c in cands), (
        'the claimed candidate set is not the monic divisors of p of positive degree '
        'minus the excluded ones; got %s, expected %s'
        % ([q.as_expr() for q in claimed], [c.as_expr() for c in cands]))
""")

VERIFICATION["simple_extension_by_irreducible_annihilator"] = _body(r"""
M = _x(_need('the polynomial', 'm', 'poly', 'min_poly', 'minimal_polynomial', 'f'))
syms = sorted([s for s in M.free_symbols if s.is_Symbol], key=lambda s: s.name)
assert syms, 'the polynomial must be a polynomial in a variable'
v = _x(_get('var', 'variable')) if _get('var', 'variable') is not None else syms[0]
P = sympy.Poly(M, v)
numeric = all(c.is_number for c in P.coeffs())
d = P.degree()
assert d >= 1, 'the minimal polynomial of an algebraic element is nonconstant'
if numeric:
    assert P.LC() == 1, (
        'm must be monic: a non-monic irreducible annihilator is an associate of the '
        'minimal polynomial, not equal to it')
    assert P.is_irreducible, (
        'm must be IRREDUCIBLE over the base field -- the hypothesis that can fail. '
        'For reducible m the quotient has zero divisors and the powers of alpha are '
        'linearly dependent, so m is no minimal polynomial')
A = _get('alpha', 'element')
if A is not None and numeric:
    Av = _x(A)
    if Av.is_number:
        assert sympy.simplify(sympy.expand(M.subs(v, Av))) == 0, \
            'alpha must be a root of m'

claim = str(conclusion_claimed).replace('^', '**').strip().rstrip('.')
low = claim.lower()
checked = False

# --- the power basis, when claimed
if 'basis' in low or (A is not None and str(A).lower() in low and ',' in claim):
    checked = True
    tail = claim[low.rindex('basis') + 5:] if 'basis' in low else claim
    rhs = tail.split('=', 1)[1] if '=' in tail else tail
    toks = _split_top(rhs.replace('{', '').replace('}', ''))
    assert len(toks) == d, (
        'the power basis of k(alpha) has deg m = %d elements, the claim lists %d'
        % (d, len(toks)))
    if A is not None and '...' not in claim:
        Av = _x(A)
        want = [sympy.simplify(Av**k) for k in range(d)]
        got = [sympy.simplify(_x(t)) for t in toks]
        for w in want:
            assert any(sympy.simplify(g - w) == 0 for g in got), \
                'the claimed basis is not {1, alpha, ..., alpha**(deg m - 1)}'

# --- the degree, when claimed. Read it out of the degree bracket, not by
# scanning the claim for digits: 'min_poly(a) = x^4 - 10*x^2 + 1 and
# [Q(a):Q] = 4' offers 4, 10, 2 and 1 to a digit scan.
deg_claims = [int(g) for g in
              re.findall(r'\[[^\]]*:[^\]]*\]\s*=\s*(\d+)', claim)
              + re.findall(r'deg(?:ree)?[^=\d]{0,20}=\s*(\d+)', low)]
if deg_claims:
    checked = True
    for g in deg_claims:
        assert g == d, \
            '[k(alpha):k] = deg m = %d, but the claim states %d' % (d, g)
elif ':' in claim and '=' in claim:
    raise AssertionError(
        'a degree claim must state the degree as a number, e.g. [k(alpha):k] = %d' % d)

# --- 'm is the minimal polynomial', when claimed
if 'min_poly' in low or 'minimal polynomial' in low:
    checked = True
    rhs = claim.split('=', 1)[1] if '=' in claim else ''
    rhs = rhs.split(' and ')[0].strip()
    if rhs:
        try:
            got = _x(rhs)
        except Exception:
            got = None
        if got is not None and got.free_symbols:
            assert sympy.simplify(sympy.expand(got - M)) == 0, \
                'the claimed minimal polynomial is not the m stated in the conditions'

assert checked, (
    'the conclusion must claim one of: m is the minimal polynomial, [k(alpha):k] = '
    'deg m, or the power basis {1, alpha, ..., alpha**(deg m - 1)}')
""")

VERIFICATION["field_homomorphism_images_of_adjoined_root"] = _body(r"""
M = _x(_need('the minimal polynomial', 'm', 'min_poly', 'minimal_polynomial', 'f', 'poly'))
syms = sorted([s for s in M.free_symbols if s.is_Symbol], key=lambda s: s.name)
assert syms, 'the minimal polynomial must be a polynomial in a variable'
v = syms[0]
P = sympy.Poly(M, v)
numeric = all(c.is_number for c in P.coeffs())
if numeric:
    # NB monicness is deliberately NOT required: Q[x]/(f) is a field and its
    # embeddings are the roots of f for ANY irreducible f, monic or not. Only
    # the minimal-polynomial reading needs the monic associate.
    assert P.is_irreducible, (
        'm must be irreducible over Q -- the hypothesis that can fail. For reducible m '
        'the ring Q[x]/(m) has zero divisors, is not a field, and its homomorphisms to '
        'C are not given by the roots of m')
    n_real = len(P.real_roots())
    has_real = n_real > 0
    has_nonreal = (P.degree() - n_real) > 0
else:
    def _b(k):
        t = str(_get(k) or 'any').strip().lower()
        return True if t in ('true', '1', 'yes') else False if t in ('false', '0', 'no') else None
    has_real, has_nonreal = _b('has_real_root'), _b('has_nonreal_root')
A = _get('alpha')
if A is not None and numeric:
    Av = _x(A)
    if Av.is_number:
        assert sympy.simplify(sympy.expand(M.subs(v, Av))) == 0, 'alpha must be a root of m'

claim = str(conclusion_claimed).strip()
low = claim.lower().replace('\\mathbb{r}', 'r').replace('\\mathbb{c}', 'c')
handled = False

# --- the subfield-of-R consequence (absorbed from subfield_copies_of_...)
if 'subfield' in low or 'subring' in low:
    handled = True
    real_only = re.sub(r'(not\s+contained\s+in|not\s+a\s+subset\s+of|not\s+in|nsubseteq)\s+r\b',
                       '', low)
    if re.search(r'no\s+subfield.*?(of|in|subset of|subseteq)\s+r\b', real_only):
        assert has_real is not True, 'denies a real embedding, but m has a real root'
    elif re.search(r'subfield.*?(of|in|subset of|subseteq)\s+r\b', real_only):
        assert has_real is not False, 'claims a real embedding, but m has no real root'
    if re.search(r'no\s+subfield.*?(not\s+contained\s+in|not\s+a\s+subset\s+of|not\s+in|nsubseteq)\s+r\b', low):
        assert has_nonreal is not True, 'denies a non-real embedding, but m has a non-real root'
    elif re.search(r'subfield.*?(not\s+contained\s+in|not\s+a\s+subset\s+of|not\s+in|nsubseteq)\s+r\b', low):
        assert has_nonreal is not False, 'claims a non-real embedding, but m has no non-real root'

# --- the images / embedding count
if not handled:
    try:
        cv = sympy.sympify(claim)
    except Exception:
        cv = None
    if isinstance(cv, sympy.Integer):
        assert int(cv) == P.degree(), \
            'the number of distinct images of alpha is deg m = %d' % P.degree()
    elif isinstance(cv, (set, frozenset, list, tuple, sympy.Set, sympy.Tuple)):
        rts = sympy.solve(M, v)
        got = list(cv)
        assert len(got) == len(rts), \
            'the images of alpha are the %d roots of m, the claim lists %d' % (len(rts), len(got))
        for c in got:
            assert any(sympy.simplify(sympy.expand(c - r)) == 0 for r in rts), \
                'the claimed image %s is not a root of the minimal polynomial' % c
    else:
        assert any(w in low for w in ('image', 'homomorphism', 'embedding', 'root',
                                      'degree', 'conjugate')), \
            'the conclusion must be about the images of alpha, the embeddings, or a subfield'
        nums = re.findall(r'(?<![\w.])(\d+)(?![\w.])', claim)
        assert len(nums) == 1, \
            'state the count as a number, or the images as a set'
        assert int(nums[0]) == P.degree(), \
            'the number of distinct images of alpha is deg m = %d' % P.degree()
""")

VERIFICATION["diagonalizable_iff_min_poly_squarefree_split"] = _body(r"""
X = sympy.Symbol('X')
d = str(_get('domain', 'field') or 'QQ').strip().upper()
# Whether a polynomial SPLITS depends on the field, but SymPy's CC and RR are
# inexact, so factoring over them is unreliable. Parse exactly over QQ (or the
# finite field) and decide splitting per field by root counting instead.
F = sympy.GF(int(d[d.index('(') + 1:d.index(')')])) if d.startswith('GF') else sympy.QQ
alg_closed = d in ('C', 'CC', 'COMPLEX')
over_reals = d in ('R', 'RR', 'REAL', 'REALS')

def _P(s):
    t = str(s).replace('^', '**')
    if '=' in t:
        t = t.split('=')[-1]
    e = sympy.sympify(t.strip())
    for q in list(e.free_symbols):
        if q != X:
            e = e.subs(q, X)
    return sympy.Poly(e, X, domain=F)

mp = _get('min_poly', 'minimal_polynomial')
ann = _get('annihilator', 'annihilating_polynomial', 'p')
assert mp is not None or ann is not None, \
    "supply the minimal polynomial ('min_poly') or an annihilating polynomial ('annihilator')"
src = mp if mp is not None else ann
is_min = mp is not None

def _splits_squarefree(p):
    # distinct linear factors over the stated field: squarefree, and splitting
    if p.degree() < 1:
        return False
    if sympy.gcd(p, p.diff(X)).degree() != 0:
        return False           # a repeated root: (X - 1)**2 is never diagonalizable
    if alg_closed:
        return True            # everything splits over an algebraically closed field
    if over_reals:
        return len(p.real_roots()) == p.degree()
    return all(f.degree() == 1 for f, _e in p.factor_list()[1])

polys = [_P(t) for t in _split_top(str(src))]
assert polys, 'could not read a polynomial from %r' % (src,)
verdicts = [_splits_squarefree(p) for p in polys]
# a candidate LIST means the verdict must be the conjunction: it has to hold
# whichever candidate is the true minimal polynomial
diagonalizable = all(verdicts)

low = str(conclusion_claimed).lower()
denies = any(w in low for w in ('not diagonalizable', 'non-diagonalizable',
                                'nondiagonalizable', 'not diagonalisable',
                                'is not diagonaliz'))
asserts = ('diagonaliz' in low or 'diagonalis' in low) and not denies
assert asserts or denies, 'the conclusion must state a verdict on diagonalizability'

if is_min:
    if diagonalizable:
        assert asserts, (
            'the minimal polynomial is squarefree and splits over %s, so the operator IS '
            'diagonalizable; the conclusion denies it' % d)
    else:
        assert denies, (
            'the minimal polynomial is not a product of distinct linear factors over %s, '
            'so the operator is NOT diagonalizable; the conclusion asserts it' % d)
else:
    # an annihilator gives only the sufficient direction
    assert not denies, (
        'an annihilator that is not squarefree-and-split says nothing: the minimal '
        'polynomial may still be. Non-diagonalizability cannot be concluded from an '
        'annihilator alone -- cite the minimal polynomial')
    assert diagonalizable, (
        'the stated annihilator is not a product of distinct linear factors over %s, so '
        'it does not force diagonalizability' % d)
""")

VERIFICATION["continuous_image_preserves_compact_connected"] = _body(r"""
x = sympy.Symbol('x', real=True)

# A step written against the absorbed annulus_is_path_connected names the region
# instead of a map. Say what to supply rather than reporting a missing
# hypothesis: the whole point of absorbing it is that the region is an IMAGE.
# This has to come first, or the generic asserts below fire on it and the
# migration instruction never reaches the annotator.
if _get('map', 'function', 'g') is None and _get('inner', 'outer') is not None:
    raise AssertionError(
        'this step cites the absorbed annulus_is_path_connected, which named one '
        'family of plane regions. Re-state it as an image: map = '
        '(h + r*cos(theta), k + r*sin(theta)), set = the rectangle '
        '(sqrt(inner), sqrt(outer)) x R, continuous = true, path_connected = true '
        '(the rectangle is convex, so star_shaped_set_is_path_connected gives that)')

props = [p for p in ('compact', 'connected', 'path_connected') if _flag(p)]
assert props, (
    "assert the hypothesis on the domain set: compact, connected or path_connected = "
    "true. Without it the theorem has nothing to preserve")
assert _flag('continuous'), (
    'continuity of the map is a hypothesis and must be asserted: a discontinuous image '
    'of a compact or connected set need not be either')

gs = str(_need('the map', 'map', 'function', 'g')).replace('^', '**').strip()
ks = str(_need('the set', 'set', 'domain_set', 'K')).replace('^', '**').strip()

# Where both the map and the set are concrete and real, the asserted hypotheses
# are CHECKED rather than taken on trust.
def _interval(t):
    t = t.strip()
    if not t or t[0] not in '[(' or t[-1] not in '])':
        return None
    try:
        a, b = t[1:-1].split(',')
        return sympy.Interval(sympy.sympify(a), sympy.sympify(b),
                              left_open=(t[0] == '('), right_open=(t[-1] == ')'))
    except Exception:
        return None

Kset = _interval(ks)
if Kset is not None:
    if 'compact' in props:
        assert Kset.is_closed and Kset.sup.is_finite and Kset.inf.is_finite, (
            '%s is not compact: a compact subset of R is closed and bounded, and the '
            'identity on (0, 1) is a continuous image of a non-compact set' % ks)
    # an interval is connected and path-connected, so those need no further check
    try:
        ge = sympy.sympify(gs)
    except Exception:
        ge = None
    # sympify builds an assumption-free Symbol, so matching against a real one
    # never fires -- take the expression's OWN variable, or the check silently
    # passes everything (1/x on [0, 1] verified as continuous).
    gv = sorted([v for v in (ge.free_symbols if ge is not None else [])],
                key=lambda v: v.name)
    if ge is not None and len(gv) == 1:
        from sympy.calculus.util import continuous_domain
        assert Kset.is_subset(continuous_domain(ge, gv[0], Kset)) is True, \
            'the map is not continuous on the whole of %s' % ks

low = str(conclusion_claimed).lower()
neg = any(w in low for w in ('not compact', 'non-compact', 'noncompact', 'not connected',
                             'disconnected', 'not path-connected', 'not path connected'))
assert not neg, 'the conclusion denies the property, which this theorem preserves'
want = {'compact': ('compact',), 'connected': ('connected',),
        'path_connected': ('path-connected', 'path connected', 'pathconnected')}
hit = [p for p in props if any(w in low for w in want[p])]
assert hit, (
    'the conclusion must assert, of the image, the property the domain set was given: '
    '%s' % ', '.join(props))
""")

VERIFICATION["star_shaped_set_is_path_connected"] = _body(r"""
raw = _need('the constraints', 'constraints', 'relations', 'definition')
# the constraint list arrives either as a ';'-separated string or as an actual
# JSON list; str() on the list would hand the splitter its brackets and quotes
if isinstance(raw, (list, tuple)):
    parts = [str(c).strip() for c in raw if str(c).strip()]
else:
    txt = str(raw).strip()
    if txt.startswith('[') and txt.endswith(']'):
        try:
            import ast as _ast
            parts = [str(c).strip() for c in _ast.literal_eval(txt)]
        except Exception:
            parts = [c.strip(" '\"") for c in txt[1:-1].split(',')]
    else:
        parts = [c.strip() for c in re.split(r';|\band\b', txt) if c.strip()]
parts = [c for c in parts if c]
assert parts, 'the set must be given by at least one constraint'

def _rel(t):
    t = t.replace('^', '**').strip()
    for op, mk in (('<=', sympy.Le), ('>=', sympy.Ge), ('!=', None),
                   ('<', sympy.Lt), ('>', sympy.Gt), ('=', sympy.Eq)):
        if op in t:
            l, _s, r = t.partition(op)
            return op, sympy.sympify(l.strip()), sympy.sympify(r.strip())
    raise AssertionError('could not read a relation from %r' % (t,))

rels = [_rel(p) for p in parts]
cert = str(_get('certificate', 'star_certificate') or '').strip().lower()
if not cert:
    cert = 'convex' if _get('point', 'witness') is not None else 'homogeneous'

if cert.startswith('hom') or cert.startswith('cone'):
    # cone at the origin: every constraint expression positively homogeneous of
    # degree >= 0, every relation non-strict, and the origin in the set
    s = sympy.Symbol('_s', positive=True)
    for op, L, R in rels:
        assert op in ('<=', '>=', '='), (
            'a STRICT inequality is not preserved by scaling to the origin: x > 0 is '
            'homogeneous but the origin fails it. Got %r' % op)
        e = sympy.expand(L - R)
        vs = sorted([v for v in e.free_symbols], key=lambda v: v.name)
        assert vs, 'a constant constraint carries no set'
        scaled = sympy.expand(e.subs({v: s * v for v in vs}))
        k = None
        for cand in range(0, 9):
            if sympy.simplify(scaled - s**cand * e) == 0:
                k = cand
                break
        assert k is not None, (
            'the constraint expression %s is not positively homogeneous of any degree '
            '>= 0, so the set need not be a cone at the origin (x = 1 is homogeneous of '
            'degree 0 but excludes the origin)' % e)
        at0 = e.subs({v: 0 for v in vs})
        ok = (at0 <= 0) if op == '<=' else (at0 >= 0) if op == '>=' else (at0 == 0)
        assert bool(ok), (
            'the origin fails the constraint %s %s %s, so it is not the star centre' % (L, op, R))
else:
    # convex: sublevel sets of convex expressions, or affine equalities, plus a
    # witness of nonemptiness
    pt = _need('a witness point', 'point', 'witness')
    P = sympy.sympify(str(pt).replace('^', '**'))
    assert isinstance(P, (tuple, sympy.Tuple)) and len(P) >= 1, \
        'the witness must be a point tuple, e.g. (0, 0)'
    for op, L, R in rels:
        assert op in ('<', '<=', '='), (
            'a SUPERLEVEL constraint of a convex expression (1 < x**2 + y**2) makes the '
            'set non-convex; state sublevel relations e < c / e <= c. Got %r' % op)
        e = sympy.expand(L - R)
        vs = sorted([v for v in e.free_symbols], key=lambda v: v.name)
        assert vs, 'a constant constraint carries no set'
        H = sympy.hessian(e, vs)
        assert all(h.is_number for h in H), \
            'convexity is checked via a CONSTANT Hessian; %s is not affine or quadratic' % e
        if op == '=':
            assert all(h == 0 for h in H), 'an equality constraint must be affine'
        else:
            evs = sympy.Matrix(H).eigenvals()
            assert all(sympy.re(ev) >= 0 for ev in evs), \
                '%s is not convex: its Hessian is not positive semidefinite' % e
        sub = dict(zip(vs, list(P)[:len(vs)]))
        val = sympy.simplify(e.subs(sub))
        ok = (val < 0) if op == '<' else (val <= 0) if op == '<=' else (val == 0)
        assert bool(ok), \
            'the witness point does not satisfy %s %s %s, so the set may be empty' % (L, op, R)

low = str(conclusion_claimed).lower()
assert 'connected' in low, 'the conclusion must assert path-connectedness or connectedness'
assert 'not connected' not in low and 'disconnect' not in low, \
    'the conclusion denies connectedness, which this theorem concludes'
""")

VERIFICATION["class_equation_necessary_conditions"] = _body(r"""
n = int(sympy.sympify(str(_need('the group order', 'group_order', 'order'))))
assert n >= 1, 'the group order must be a positive integer'
raw = str(_need('the class sizes', 'class_sizes', 'sizes'))
szs = [int(sympy.sympify(t)) for t in
         raw.replace('(', '').replace(')', '').replace('[', '').replace(']', '').split(',')
         if t.strip()]
assert szs, 'the class-size list must be non-empty'

sum_ok = (sum(szs) == n)
has_one = (1 in szs)
div_ok = all(n % c == 0 for c in szs)
computed = 'possible' if (sum_ok and has_one and div_ok) else 'impossible'

# The verdict is DECLARED and checked against what the conditions give, so the
# outcome no longer rides on which words the claim happens to use.
v = str(_get('verdict') or '').strip().lower()
if v:
    assert v in ('possible', 'impossible'), \
        "verdict must be 'possible' or 'impossible', got %r" % v
    assert v == computed, (
        'the necessary conditions make this list %s (sum=%s, identity class=%s, '
        'divisibility=%s), but the step declares %s'
        % (computed, sum_ok, has_one, div_ok, v))

low = str(conclusion_claimed).lower()
# a wider net than the four-word list this replaces: 'no such group exists'
# slipped through it and verified a real group's class equation as impossible
denies = bool(re.search(
    r'\b(impossible|not possible|cannot exist|can not exist|does not exist|do not exist'
    r'|no such|not a valid|invalid|ruled out|rules? out|refut|violat|contradic)',
    low)) or bool(re.search(r'\bno\b[^.]{0,60}\bgroup\b', low))

if computed == 'impossible':
    reasons = []
    if not sum_ok:
        reasons.append('the sizes sum to %d, not %d' % (sum(szs), n))
    if not has_one:
        reasons.append('there is no class of size 1 for the identity')
    if not div_ok:
        reasons.append('%s does not divide %d'
                       % ([c for c in szs if n % c][0], n))
    assert denies, (
        'the list violates the class equation (%s), so the conclusion must say no such '
        'group exists' % '; '.join(reasons))
else:
    assert not denies, (
        'the list satisfies every necessary condition (sum = %d, an identity class is '
        'present, every size divides %d), so this theorem does not rule the group out. '
        'D4 has class sizes 1,1,2,2,2 in order 8' % (n, n))
""")


# ══════════════════════════════════════════════════════════════════════════
# Safety
# ══════════════════════════════════════════════════════════════════════════
def pipeline_is_live(db_path: Path) -> tuple[bool, str]:
    """Is anything in a position to write registries/cmi.json?

    Scoped to CMI, following audit_registry_v3's post-split reasoning: each
    session writes its own `self.session.registry_path`, so refusing whenever
    the console is up would mean this audit could never run while any of the
    five exams is being annotated.

    One CMI-specific wrinkle. The DB shows 1 CMI problem in ANNOTATING with 0
    PENDING, while the console reports the session `running: False` with no
    current problem -- a stale row from an interrupted run. A direct port of the
    v3 check keys on that row and would refuse forever, so the console's own
    view wins where it is available, and the DB is only consulted as a fallback.
    The residual race is closed by the caller's compare-and-swap on file content.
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
            me = next((x for x in rows if x.get("key") == SESSION_KEY), None)
            if me is None:
                return True, (f"console is up on {CONSOLE_PORT} but did not report a "
                              f"'{SESSION_KEY}' session; refusing rather than guessing")
            if me.get("running") or me.get("current_problem_id"):
                return True, (f"the {SESSION_KEY} session is RUNNING "
                              f"(current problem: {me.get('current_problem_id')}); it "
                              f"writes this very file. Stop it from the console first")
            stale = me.get("counts", {}).get("ANNOTATING", 0)
            note = (f"; DB shows {stale} stale ANNOTATING row(s) from an interrupted run, "
                    f"which the console's own view overrides") if stale else ""
            return False, (f"{SESSION_KEY} is idle per the console "
                           f"(running=False, no current problem){note}")
        except Exception as e:
            return True, (f"console is up on {CONSOLE_PORT} but /api/sessions could not be "
                          f"read ({e}); refusing rather than guessing")

    if not db_path.exists():
        return False, "no state DB, and nothing claims the CMI session"

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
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
        return True, (f"console is down and {busy} CMI problem(s) are mid-flight per the "
                      f"DB; cannot tell a live run from a stale row without the console")
    return False, "CMI is idle, nothing mid-flight"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usage_counts() -> dict[str, int]:
    """How many saved annotation steps cite each theorem / type id."""
    counts: dict[str, int] = {}

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("theorem", "theorem_id", "type_id", "type") and isinstance(v, str):
                    counts[v] = counts.get(v, 0) + 1
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    book = config.SESSIONS[SESSION_KEY].books[0]
    for root in (config.BASE_DIR / "type_annotations" / book,
                 config.ANNOTATIONS_TRAINING_ROOT / book):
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
    for tid, spec in GENERALISE.items():
        if tid in th:
            actions.append(("GENERALISE", tid, f"-> `{spec['new_id']}` — {spec['why']}"))
    for survivor, absorbed in MERGE.items():
        for tid, why in absorbed:
            if tid in th:
                actions.append(("MERGE", tid, f"-> `{survivor}` — {why}"))
    for tid, spec in RESTATE.items():
        if tid in th:
            actions.append(("REVERIFY" if tid == "class_equation_necessary_conditions"
                            else "REPAIR", tid, f"restated in place — {spec['why']}"))
    for tid, spec in DEMOTE.items():
        if tid in th:
            actions.append(("DEMOTE_DEFINITION", tid,
                            f"-> type `{spec['type_id']}` — {spec['why']}"))
    for survivor, absorbed in TYPE_MERGE.items():
        for tid, why in absorbed:
            if tid in ty:
                actions.append(("MERGE_TYPE", tid, f"-> `{survivor}` — {why}"))
    return actions


def apply_plan(registry: dict, stash_records: list) -> dict:
    th = registry["known_theorems"]
    ty = registry.setdefault("types", {})
    today = date.today().isoformat()
    version = registry.get("mathtypes_version", "0.2.0-alpha")

    # Snapshot BEFORE anything is touched. A merge survivor is mutated (its
    # `absorbed` list grows) before the restate step stows it, so stowing from
    # the live dicts would capture this audit's own annotations instead of the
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

    # --- 1. GENERALISE (new id). Runs FIRST, unlike audit_registry_v3: two of
    # this pass's merge survivors are created here, so they must exist before
    # the merge step looks for them.
    for tid, spec in GENERALISE.items():
        if tid not in th:
            continue
        old = th[tid]
        new_id = spec["new_id"]
        stow("known_theorems", tid, "GENERALISE", spec["why"], new_id)
        removed_for[tid] = f"generalised into {new_id}: {spec['why']}"
        th[new_id] = {
            "domain": spec.get("domain", old.get("domain")),
            "conditions": spec["conditions"],
            "conclusion": spec["conclusion"],
            "verification": VERIFICATION.get(new_id, "NEEDS_NEW_VERIFICATION"),
            "added_in": old.get("added_in", version),
            "source_problem": old.get("source_problem"),
            "approved_by": old.get("approved_by", "human"),
            # The old id keeps resolving through this list; verifier.py's
            # resolve_theorem_alias reads it.
            "absorbed": (old.get("absorbed", []) or []) + [
                {"theorem_id": tid, "why": spec["why"]}],
            "generalised_from": tid,
            "consolidation_note": f"generalised {today} by audit_registry_cmi_v1 from {tid}",
        }
        del th[tid]

    # --- 2. MERGE ---------------------------------------------------------
    for survivor, absorbed in MERGE.items():
        if survivor in NEW_SURVIVORS and survivor not in th:
            spec = NEW_SURVIVORS[survivor]
            th[survivor] = {
                "domain": spec["domain"],
                "conditions": spec["conditions"],
                "conclusion": spec["conclusion"],
                "verification": VERIFICATION.get(survivor, "NEEDS_NEW_VERIFICATION"),
                "added_in": version,
                "source_problem": next((th[t].get("source_problem")
                                        for t, _ in absorbed if t in th), None),
                "approved_by": "human",
                "absorbed": [],
                "consolidation_note": (
                    "created by the 2026-09-17 CMI registry audit "
                    "(audit_registry_cmi_v1) to hold what its absorbed entries each "
                    "stated in part"),
            }
        elif survivor in th and survivor not in GENERALISE.values() \
                and survivor not in {s["new_id"] for s in GENERALISE.values()}:
            # An EXISTING survivor whose statement or body this pass widens.
            stow("known_theorems", survivor, "MERGE_SURVIVOR",
                 "survivor widened to state what it absorbed; pre-audit definition kept here",
                 survivor)

        for tid, why in absorbed:
            if tid not in th:
                continue
            stow("known_theorems", tid, "MERGE", why, survivor)
            removed_for[tid] = f"merged into {survivor}: {why}"
            del th[tid]
            if survivor in th:
                th[survivor].setdefault("absorbed", []).append(
                    {"theorem_id": tid, "why": why})

    # --- 3. RESTATE / REVERIFY in place -----------------------------------
    for tid, spec in RESTATE.items():
        if tid not in th:
            continue
        if not any(r["id"] == tid and r["action"] == "MERGE_SURVIVOR"
                   for r in stash_records):
            stow("known_theorems", tid, "RESTATE", spec["why"], tid)
        th[tid]["conditions"] = spec["conditions"]
        th[tid]["conclusion"] = spec["conclusion"]
        if "domain" in spec:
            th[tid]["domain"] = spec["domain"]
        th[tid]["consolidation_note"] = (
            th[tid].get("consolidation_note", "")
            + (" | " if th[tid].get("consolidation_note") else "")
            + f"restated {today} by audit_registry_cmi_v1: {spec['why']}")

    # --- 4. verification bodies -------------------------------------------
    for tid, code in VERIFICATION.items():
        if tid in th and th[tid].get("verification") != code:
            th[tid]["verification"] = code
            th[tid]["repair_note"] = (
                f"{today} audit_registry_cmi_v1: falsifiable body, tested against a true "
                f"and a false instance by test_registry_audit_cmi_v1.py")

    # --- 5. DEMOTE to types -----------------------------------------------
    demotions = registry.setdefault("theorem_demotions", {})
    for tid, spec in DEMOTE.items():
        if tid not in th:
            continue
        old = th[tid]
        type_id = spec["type_id"]
        stow("known_theorems", tid, "DEMOTE_DEFINITION", spec["why"], f"type:{type_id}")
        removed_for[tid] = f"demoted to the type {type_id}: {spec['why']}"
        if type_id not in ty:
            ty[type_id] = dict(spec["type"])
            ty[type_id].update({
                "added_in": version,
                "source_problem": old.get("source_problem"),
                "approved_by": "human",
                "demoted_from": tid,
                "consolidation_note": (
                    f"added {today} by audit_registry_cmi_v1 as the covering type for "
                    f"the demoted theorem {tid}"),
            })
        # verifier.verify_theorem_lookup reads this when a saved step cites the
        # demoted id: a demotion cannot alias through `absorbed`, because the
        # survivor is in the other namespace.
        demotions[tid] = {
            "type_id": type_id,
            "date": today,
            "audit": "pipeline/audit_registry_cmi_v1.py",
            "why": spec["why"],
        }
        del th[tid]

    # --- 6. MERGE in types -------------------------------------------------
    for survivor, absorbed in TYPE_MERGE.items():
        if survivor not in ty:
            continue
        stow("types", survivor, "MERGE_SURVIVOR",
             "type survivor; pre-audit definition kept here", survivor)
        for tid, why in absorbed:
            if tid not in ty:
                continue
            stow("types", tid, "MERGE_TYPE", why, survivor)
            removed_for[tid] = f"type merged into {survivor}: {why}"
            del ty[tid]
            ty[survivor].setdefault("absorbed", []).append({"type_id": tid, "why": why})
    for tid, spec in TYPE_RESTATE.items():
        if tid in ty:
            ty[tid].update(spec)
            ty[tid]["consolidation_note"] = (
                ty[tid].get("consolidation_note", "")
                + (" | " if ty[tid].get("consolidation_note") else "")
                + f"restated {today} by audit_registry_cmi_v1")

    # --- 7. bookkeeping ---------------------------------------------------
    registry["registry_generation"] = registry.get("registry_generation", 1) + 1
    registry["last_updated"] = today
    tc = registry.setdefault("theorem_consolidation", {})
    tc.setdefault("history", [])
    tc["history"].append({
        "date": today,
        "audit": "pipeline/audit_registry_cmi_v1.py",
        "removed": removed_for,
        "note": (
            "First audit of a per-exam registry. Nothing removed outright: no entry met "
            "the concrete-defect bar that a merge, a generalisation or a demotion did "
            "not serve better. Three bodies were verifying FALSE claims and are "
            "replaced (abs_cos_le_one / abs_sin_le_abs_arg never checked the reality of "
            "the argument; pointwise_property_from_exhaustion_of_R never checked "
            "locality and accepted 'bounded on R' from 'bounded on every (-M, M)'; "
            "class_equation_necessary_conditions let 'no such group exists' past a "
            "four-word substring guard and called D4's class equation impossible). Two "
            "definitions asserting themselves moved to `types`, each with a real "
            "verifier method rather than a staging stub. This is also the first pass to "
            "merge a TYPE, which verifier.resolve_type_alias made non-destructive."),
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
        print(f"{REGISTRY_PATH.name} is rewritten wholesale on every merge, so a "
              f"concurrent CMI commit would clobber this surgery or be clobbered by it.")
        return 2
    print(f"pipeline check: {detail}")

    registry = registry_io.load_registry(REGISTRY_PATH)
    before_th = len(registry.get("known_theorems", {}))
    before_ty = len(registry.get("types", {}))
    uses = usage_counts()

    actions = plan(registry)
    by_kind: dict[str, list] = {}
    for kind, tid, why in actions:
        by_kind.setdefault(kind, []).append((tid, why))

    for kind in ["MERGE", "GENERALISE", "DEMOTE_DEFINITION", "REPAIR", "REVERIFY",
                 "MERGE_TYPE", "STASH"]:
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
    for _survivor, absorbed in MERGE.items():
        leaving |= {t for t, _ in absorbed}
    leaving |= set(GENERALISE)
    leaving |= set(DEMOTE)
    leaving &= set(registry.get("known_theorems", {}))
    type_leaving = {t for _s, a in TYPE_MERGE.items() for t, _w in a} & set(
        registry.get("types", {}))

    dangling = sorted(((t, uses.get(t, 0)) for t in leaving | type_leaving),
                      key=lambda kv: -kv[1])
    total = sum(n for _, n in dangling)
    print(f"\nBLAST RADIUS: {total} saved step(s) cite an id this pass retires.")
    for t, n in dangling:
        if n:
            ns = "type" if t in type_leaving else "theorem"
            print(f"  {n:3d}  {t}  ({ns})")
    print("  Merged theorem ids resolve through `absorbed` (resolve_theorem_alias);")
    print("  merged type ids through resolve_type_alias; demoted ids through the")
    print("  registry's `theorem_demotions` map, which verify_theorem_lookup reads.")

    sim_records: list = []
    sim = apply_plan(copy.deepcopy(registry), sim_records)
    print(f"\ntheorems: {before_th} -> {len(sim['known_theorems'])}")
    print(f"types:    {before_ty} -> {len(sim.get('types', {}))}")
    block_before = len(registry_io.format_theorems_for_prompt(registry, include_verification=False))
    block_after = len(registry_io.format_theorems_for_prompt(sim, include_verification=False))
    print(f"theorem block: {block_before:,} -> {block_after:,} chars "
          f"({block_after / block_before:.0%})")
    print(f"stash:    {len(sim_records)} entr{'y' if len(sim_records) == 1 else 'ies'} "
          f"stowed verbatim")

    if not args.apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    # Compare-and-swap: the CMI session can be started between the check above
    # and the write, and the orchestrator does load-mutate-save on this whole
    # file. Re-reading the digest immediately before the write closes that
    # window to milliseconds.
    before_digest = _digest(REGISTRY_PATH)

    backup = Path(str(REGISTRY_PATH) + f".bak.{int(time.time())}")
    shutil.copy2(REGISTRY_PATH, backup)

    records: list = []
    registry = apply_plan(registry, records)

    if _digest(REGISTRY_PATH) != before_digest:
        print(f"ABORTED: {REGISTRY_PATH.name} changed underneath this run — something "
              f"committed to it while the plan was being applied. Nothing written.")
        return 3

    stash = (config.load_json(config.REGISTRY_STASH_PATH)
             if config.REGISTRY_STASH_PATH.exists() else
             {"reason": "entries merged, demoted, generalised, repaired or removed by a "
                        "registry audit; kept so no decision here is irreversible",
              "restore_by": "merge an entry's `definition` back under the named "
                            "registry's `types` / `known_theorems` — the definitions "
                            "here are verbatim and complete, including entries that "
                            "survive in modified form",
              "stashed": []})
    stash["stashed"].append({
        "date": date.today().isoformat(),
        "audit": "pipeline/audit_registry_cmi_v1.py",
        # Earlier batches predate the per-exam split and all targeted
        # registry.json; name the file so a restore cannot go to the wrong one.
        "registry": str(REGISTRY_PATH.relative_to(config.BASE_DIR)).replace("\\", "/"),
        "session": SESSION_KEY,
        "registry_generation_before": registry.get("registry_generation", 1) - 1,
        "entries": records,
    })
    config.save_json_atomic(config.REGISTRY_STASH_PATH, stash)
    registry_io.save_registry(registry, REGISTRY_PATH)

    print(f"\nwritten. registry backup: {backup.name}")
    print(f"stash: {config.REGISTRY_STASH_PATH.name} (+{len(records)} entries, "
          f"tagged registry={REGISTRY_PATH.name})")
    print(f"registry now: {len(registry.get('types', {}))} types, "
          f"{len(registry['known_theorems'])} theorems "
          f"(generation {registry['registry_generation']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
