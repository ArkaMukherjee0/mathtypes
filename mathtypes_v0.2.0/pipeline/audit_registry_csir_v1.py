"""First registry-level audit of CSIR-NET Mathematical Sciences.

`registries/csir_net.json` was split out of `registry.json` at generation 63 on
2026-09-16, so it inherits the 2026-09-15 JEE survivors. Everything added since
-- the ~41 `train_csir_net_26nov2020_*` entries -- has only ever been seen ONE
PROBLEM AT A TIME, which is exactly the scope at which the defects below are
invisible. Precedents: `audit_registry_v2.py` (JEE, 2026-09-15),
`audit_registry_v3.py` (JEE, 2026-09-16), `audit_registry_cmi_v1.py`,
`audit_registry_brazil_v1.py`, `audit_registry_tmua_v1.py` (2026-09-17).

Same precedence rule as every pass before it:

    MERGE first, DEMOTE second, remove only as a last resort.

NOTHING IS REMOVED OUTRIGHT. Every entry this pass touches survives: merged into
a general statement, generalised, or demoted to a type WRITTEN here rather than
assumed. Every one of them -- including the entries that survive in modified
form -- is written verbatim to `registry_stash.json` and to a sidecar named for
this registry, before anything is changed.

What the mechanical sweep found, measured rather than assumed: 0 claim-blind
bodies, 0 dead bodies, 0 tautologies, 0 verb-initial ids. The defects earlier
passes chased are gone. What it found instead, every line of it executed through
the real `verifier.verify_theorem_lookup`:

  * EIGHT CLAIM GATES PASS THE CLAIM'S OWN NEGATION.

        'converg' in s          'the series does not converge'        p_series_convergence
        'converg' in s          'the combined series does not ...'    convergent_series_sum_rule
        'converg' in s          'the series fails to converge'        leibniz_alternating_series_test
        'converg' in low        'the series does not converge'        limit_comparison_test
        'uniform' + 'converg'   'does not converge uniformly'         weierstrass_m_test
        'on' in low             'the point does not lie on ...'       point_circle_position_rule
        'essential' in low      'the singularity is not essential'    essential_singularity_...
        'estimable' in low      'the function is inestimable'         additive_two_way_anova_...

    The last two are a variant the annotation prompt's table does not name: the
    positive substring also matches INSIDE A LONGER WORD, not only after a
    negating prefix. `estimable` is a substring of `inestimable`.

  * A PROSE GATE IS NOT MERELY A NON-GATE, IT IS SELF-PROPAGATING.
    `registry_io.theorem_input_names` advertises every identifier-shaped string
    literal in a body that touches `conditions` as a candidate condition key
    (registry_io.py:256). So `p_series_convergence`'s gate put `converg` and
    `diverg` into the contract the annotator is shown, and the annotator duly
    supplied them -- `{"p": "2", "term": "1/n**2", "converg": "True"}` in one
    saved step, `"converg": "converges"` in another. Two phantom keys, on every
    future annotation, manufactured by the defect itself.

  * ONE SOUNDNESS HOLE. `congruence_polynomial_evaluation` applies its
    `side_relations` key as an unchecked `subs` to its OWN computed residue
    before comparing it with the claim. Executed:

        side_relations = '5=99'  ->  'x**2+1 = 99 (mod 5)'  PASSES

    A condition key that rewrites the value the body is about to compare
    against the claim is a hole, not a hypothesis.

  * FOUR LIVE LOSSES IN THE SAVED CORPUS, each a body bug, not an annotation bug:

    - `cayley_hamilton_theorem` FAILS correct mathematics. It guards against
      `Symbol('I')`, but

        >>> sympify('(A - I)**2').free_symbols
        {A}                       # 'I' became SymPy's ImaginaryUnit

      so the guard never fires and `A` is never substituted. The TMUA pass found
      the same class of bug (Symbol identity) three times; this is its
      reserved-name cousin.
    - `trace_equals_sum_of_eigenvalues` ERRORS on `trace(A^2) = ...`, because
      `sympify('trace(...)')` builds SymPy's `Trace`, which raises on a
      non-matrix. Separately it never checks that the OTHER side is a trace at
      all: `'x = 5'` PASSES for eigenvalues [2, 3].
    - `zero_derivative_implies_constant` ERRORS with KeyError. The body reads
      `derivative_equation`; the very step that proposed it, in the same turn,
      passes `derivative_expr`.
    - `absolute_value_of_negative_real` is cited by a saved step and exists in
      NO registry and NO stash -- a dangling id with no alias. Its
      `witness`/`w_positive` shape is what `absolute_value_rule` documents as
      "backward compatibility", so the merge below reconnects it.

  * TWO ENTRIES REFUSE CORRECT MATHEMATICS THEIR OWN NAMES PROMISE.
    `complex_exp_one_solutions` asserts `d == 0`, so `w = 2*pi*I*n + 2*pi*I` --
    the same kernel, shifted parametrisation -- is REJECTED.
    `polynomial_division_algorithm` calls `solve(eqs, [])`, which returns `[]`
    when the remainder form has no free coefficients, so the correct concrete
    remainder in `x**3 + 1 = (x - 1)*q(x) + 2` is REJECTED.

Baseline on the 38 saved `type_annotations/csir_net/*.json`: 73 apply_theorem
steps, 69 PASS / 1 FAIL / 3 ERROR. Target after this pass: 73 / 0 / 0.

    python -m pipeline.audit_registry_csir_v1              # dry run, writes nothing
    python -m pipeline.audit_registry_csir_v1 --apply      # backs up, then writes
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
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
SESSION_KEY = "csir_net"
REGISTRY_PATH = config.SESSION_REGISTRY_PATHS[SESSION_KEY]
ANNOTATION_SCOPE = "csir_net"
AUDIT = "pipeline/audit_registry_csir_v1.py"
AUDIT_TAG = "audit_registry_csir_v1"
STALE_AFTER_S = 15 * 60


# ── shared parsing preamble ───────────────────────────────────────────────
# `_S` realifies every symbol so `diff` and `subs` see the same objects (the
# lesson of the TMUA pass). `_get` reads a condition under any of its
# historical spellings, which is what lets a merged survivor accept the shapes
# its absorbed entries used: the alias resolves the NAME, but the saved step
# still passes the old KEYS.
#
# `_verdict` is this pass's addition, and it exists because of the table in the
# docstring. A positive substring matches inside its own negation, so every
# NEGATING phrasing is rejected BEFORE the positive one is looked for, and an
# explicit verdict condition key beats the prose entirely.
PRELUDE = r"""
def _real(e):
    try:
        return e.subs({s: sympy.Symbol(s.name, real=True) for s in e.free_symbols})
    except Exception:
        return e
def _S(t):
    return _real(sympy.sympify(str(t).replace('^', '**')))
def _P(t):
    return sympy.sympify(str(t).replace('^', '**'))
def _get(*names):
    for n in names:
        if n in conditions and str(conditions[n]).strip() not in ('', 'None'):
            return conditions[n]
    return None
def _flag(*names):
    v = _get(*names)
    return str(v).strip().lower() in ('true', '1', 'yes') if v is not None else False
def _z(a, b=0):
    d = a - b
    try:
        if d == 0:
            return True
    except Exception:
        return False
    for f in (sympy.simplify,
              lambda z: sympy.simplify(sympy.expand(z)),
              lambda z: sympy.simplify(sympy.powsimp(z, force=True)),
              lambda z: sympy.simplify(sympy.radsimp(z))):
        try:
            if f(d) == 0:
                return True
        except Exception:
            continue
    return False
def _eq(s):
    t = str(s).replace('^', '**').strip()
    if t.startswith('Eq('):
        e = _real(sympy.sympify(t))
        assert isinstance(e, sympy.Equality), 'expected an equation, got %r' % (s,)
        return e
    assert '<' not in t and '>' not in t, 'expected an equation, got the relation %r' % (s,)
    assert '=' in t, 'expected an equation, got %r' % (s,)
    l, _sep, r = t.partition('=')
    return sympy.Eq(_S(l), _S(r), evaluate=False)
def _lst(t):
    v = sympy.sympify(str(t).replace('^', '**'))
    return [_real(x) for x in v] if isinstance(v, (list, tuple, sympy.Tuple)) else [_real(v)]
def _verdict(claim, pos, neg, *keys):
    # A positive substring also matches inside its own negation, and inside a
    # longer word that means the opposite, so the NEGATING patterns are tried
    # FIRST. Returns True / False / None. (The words are kept unquoted here on
    # purpose: registry_io.theorem_input_names advertises every quoted
    # identifier-shaped literal in a body as a candidate condition key, which
    # is how the gate this replaces put two phantom keys into the contract.)
    import re as _re
    for k in keys:
        v = conditions.get(k)
        if v is None:
            continue
        t = str(v).strip().lower()
        if t in ('true', '1', 'yes'):
            return True
        if t in ('false', '0', 'no'):
            return False
    s = ' '.join(str(claim).lower().replace('-', ' ').replace("'", ' ').split())
    for p in neg:
        if _re.search(p, s):
            return False
    for p in pos:
        if _re.search(p, s):
            return True
    return None
def _convergent(t, v):
    # Sum.is_convergent() returns SymPy's BooleanTrue / BooleanFalse, NOT the
    # Python builtins, so `c is not False` -- the idiom every pre-audit series
    # body in this registry used -- is true whatever SymPy decided, and the
    # convergence hypothesis could never fail. Normalised to True/False/None.
    try:
        c = sympy.Sum(t, (v, 1, sympy.oo)).is_convergent()
    except Exception:
        return None
    if c is True or c is sympy.true:
        return True
    if c is False or c is sympy.false:
        return False
    return None
def _opaque(e):
    # An acceptable label on the side of a claimed equation that does NOT carry
    # the value: a bare symbol, or an undefined function applied to anything
    # (P_W1, phi_Z, trace(A**2), center(T - c)). Anything else has to hold.
    return e.is_Symbol or isinstance(e, sympy.core.function.AppliedUndef)
"""

# Which helper each helper needs; only the transitive closure is emitted.
_HELPER_DEPS = {
    "_real": (), "_S": ("_real",), "_P": (), "_get": (), "_flag": ("_get",),
    "_z": (), "_eq": ("_S", "_real"), "_lst": ("_real",), "_verdict": (),
    "_convergent": (), "_opaque": (),
}

# Convergence vocabularies, shared by the five series entries. Every body that
# decides "converges vs does not" uses the same pair, so a phrasing repaired in
# one is repaired in all.
CONV_NEG = (r"\bdiverg", r"\bnot\b[^.]{0,28}\bconverg", r"\bfails?\b[^.]{0,20}\bconverg",
            r"\bnever\b[^.]{0,20}\bconverg", r"\bno\b[^.]{0,12}\bconvergence\b",
            r"\bnon\s*converg", r"\bcannot\b[^.]{0,20}\bconverg")
CONV_POS = (r"\bconverg",)


def _split_prelude(prelude: str) -> dict[str, str]:
    """PRELUDE, cut into one snippet per `def`."""
    out, name, buf = {}, None, []
    for line in prelude.strip("\n").split("\n"):
        if line.startswith("def "):
            if name:
                out[name] = "\n".join(buf)
            name, buf = line[4:].split("(")[0], [line]
        elif name:
            buf.append(line)
    if name:
        out[name] = "\n".join(buf)
    return out


_HELPERS = _split_prelude(PRELUDE)


def _body(src: str) -> str:
    """Emit only the helpers this body actually uses, transitively.

    Every `verification` body is pasted into the review prompt in full and the
    theorem block is pasted on every call forever, so a prelude shipped whole
    with each body is paid whole with each body. The Brazil pass hit this
    first; the TMUA pass measured 67% of combined body size going to helpers
    most of them never call.
    """
    want: set[str] = set()
    pending = [h for h in _HELPERS if re.search(r"\b%s\b" % h, src)]
    while pending:
        h = pending.pop()
        if h in want:
            continue
        want.add(h)
        pending.extend(d for d in _HELPER_DEPS.get(h, ()) if d not in want)
    ordered = [h for h in _HELPERS if h in want]          # PRELUDE order = dep order
    head = "import sympy\n" + "\n".join(_HELPERS[h] for h in ordered)
    return (head + "\n" + src).strip()


# ══════════════════════════════════════════════════════════════════════════
# MERGE
# ══════════════════════════════════════════════════════════════════════════
MERGE: dict[str, list[tuple[str, str]]] = {
    "absolute_value_rule": [
        ("absolute_value_sign_rule",
         "the same definition of Abs, split across two entries by nothing but their "
         "SIGN VOCABULARIES, which are complementary and mutually incompatible: "
         "absolute_value_rule rejects sign='non-negative', absolute_value_sign_rule "
         "rejects sign='zero'. Same source problem, same approver, same day. The "
         "survivor takes the union of both vocabularies AND checks the sign "
         "symbolically where SymPy can decide it, instead of taking it on trust"),
        ("absolute_value_of_negative_real",
         "cited by train_csir_net_26nov2020_0082 step 11 and present in NO registry "
         "and NO stash -- a dangling id whose step ERRORs today. Its "
         "witness/w_positive shape is exactly what absolute_value_rule documents as "
         "'backward compatibility', so the alias reconnects it"),
    ],
    "characteristic_polynomial_invariants": [
        ("characteristic_polynomial_2x2",
         "the n = 2 reading of det(x*I - A) = prod(x - lambda_i). A HARD-CODED ORDER, "
         "and worse than narrow: its one documented failing hypothesis ('the order-2 "
         "hypothesis is essential') is never checked, because only the two scalars are "
         "supplied -- it accepts trace=6, det=6 with no matrix in sight. The survivor "
         "reads the order off the claimed polynomial's degree, so the hypothesis can "
         "finally fail"),
        ("trace_equals_sum_of_eigenvalues",
         "the x**(n-1) coefficient of the same polynomial. Its body also ERRORs on the "
         "natural claim trace(A^2) = ... (sympify builds SymPy's Trace, which raises on "
         "a non-matrix) and violates the one-side rule -- 'x = 5' PASSES for "
         "eigenvalues [2, 3], because nothing checks that the other side is a trace"),
    ],
}

NEW_SURVIVORS: dict[str, dict] = {
    "characteristic_polynomial_invariants": {
        "domain": "linear_algebra",
        "conditions": (
            "A square matrix A of order n, described by any of: 'matrix' (the entries), "
            "'eigenvalues' (the COMPLETE list with multiplicity, complex ones included), "
            "or 'trace' and 'det'. Completeness of the eigenvalue list is the essential "
            "hypothesis and can fail: a partial list gives a polynomial of the wrong "
            "degree and a trace that is too small. When only 'trace' and 'det' are given, "
            "the order is read off the degree of the claimed characteristic polynomial "
            "and must be 2 -- for n > 2 the characteristic polynomial has intermediate "
            "coefficients that trace and determinant do not determine, and the entry "
            "refuses rather than guessing. Any two descriptions supplied together must "
            "agree."),
        "conclusion": (
            "The characteristic polynomial of A is C(x) = det(x*I - A) = prod(x - lambda_i) "
            "over the complete spectrum, so its coefficients are the elementary symmetric "
            "functions of the eigenvalues (equivalently, up to sign, the sums of the k x k "
            "principal minors). In particular trace(A) = sum(lambda_i) and "
            "det(A) = prod(lambda_i); for n = 2 the characteristic equation is "
            "x**2 - trace(A)*x + det(A) = 0. A claim may state the characteristic "
            "equation, or trace(...) = value, or det(...) = value; in the last two the "
            "side that is not the value must actually name the invariant (a bare number "
            "on one side and anything at all on the other is not a claim about the trace)."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# GENERALISE  (old id retires into a new, more general id)
# ══════════════════════════════════════════════════════════════════════════
GENERALISE: dict[str, dict] = {
    "p_series_convergence": {
        "new_id": "p_series_dichotomy",
        "domain": "analysis",
        "why": (
            "the entry holds one branch and its own conditions DOCUMENT the branch it "
            "then refuses ('for p <= 1 the p-series diverges') -- the clearest signal "
            "there is of an entry cut to the shape of one question. A correct "
            "p = 1/2 -> diverges claim FAILS today. Stating the classification once "
            "makes p an input instead of a gate"),
        "conditions": (
            "A real exponent p (key 'p') whose comparison with 1 must be decidable, and "
            "optionally the general term of the series (key 'term'), which must equal "
            "1/n**p. The index variable can be named via key 'var' (default n). Nothing "
            "here can be left undecided: if the sign of p - 1 cannot be settled the entry "
            "refuses, because that sign IS the theorem."),
        "conclusion": (
            "Sum_{n>=1} 1/n**p CONVERGES exactly when p > 1, and DIVERGES for every "
            "p <= 1 (p = 1 is the harmonic series). The claimed conclusion must state "
            "whichever of the two holds for the given p; a claim of the other one fails."),
    },
    "convergent_series_sum_rule": {
        "new_id": "convergent_series_linearity",
        "domain": "analysis",
        "why": (
            "additivity without homogeneity: the two halves of one linearity theorem, "
            "which is the definite_integral_linearity_split defect audit_registry_v3 "
            "found on the JEE side, recurring. Sum(3/n**2) from Sum(1/n**2) has no home "
            "today -- the body asserts sum_term == term1 + term2 and nothing else"),
        "conditions": (
            "Two series general terms term1 and term2 (key 'term2' may be omitted, and is "
            "then 0) in an index variable (key 'var', default n), each of whose series "
            "Sum_{n>=1} converges -- a hypothesis discharged by prior steps and "
            "cross-checked here against SymPy's own convergence decision. Scalars a and b "
            "(keys 'a', 'b', default 1). The general term of the combined series (key "
            "'sum_term') must equal a*term1 + b*term2 identically in the index. The "
            "convergence hypotheses can fail: with term1 = 1/n and term2 = -1/n neither "
            "series converges even though their sum does, and a sum_term that is not the "
            "stated combination says nothing about the series actually named."),
        "conclusion": (
            "The series Sum_{n>=1} (a*term1 + b*term2), i.e. the Sum of 'sum_term', "
            "converges, and its value is a*Sum(term1) + b*Sum(term2). Taking b = 0 gives "
            "the constant-multiple rule and a = b = 1 the sum rule; they are one theorem."),
    },
    "asymptotic_normality_linear_transformation": {
        "new_id": "delta_method",
        "domain": "statistics",
        "why": (
            "a*T + b is g(T) for g(t) = a*t + b, and the entry's own 'a != 0' hypothesis "
            "is g'(mu) != 0. The delta method is the parent, it is the statement a reader "
            "expects to find under this hypothesis, and it is symbolically checkable "
            "(differentiate g, substitute mu) -- so this generalises without "
            "over-generalising into something that cannot be verified"),
        "conditions": (
            "An estimator T (key 'estimator') established by a prior step to be consistent "
            "and asymptotically normal at rate sqrt(n), with asymptotic mean (key "
            "'asymptotic_mean') mu and asymptotic variance (key 'asymptotic_variance') v. "
            "A transformation g, given either as an expression in a placeholder (key "
            "'transform', in the variable named by key 'transform_var', default t) or, for "
            "the affine case, as scalars a and b (keys 'a', 'b') meaning g(t) = a*t + b. "
            "The transformed estimator (key 'transformed_estimator') must equal g(T). Two "
            "hypotheses can fail: the prior asymptotic normality is discharged by the prior "
            "step and taken on trust from it (as cauchy_residue_theorem trusts "
            "meromorphicity), and g'(mu) != 0 is essential and CHECKED here -- where the "
            "derivative vanishes the sqrt(n)-scaled deviation degenerates and the limit is "
            "not this normal law (a second-order expansion is needed instead)."),
        "conclusion": (
            "g(T) is consistent and asymptotically normal at the same rate sqrt(n), with "
            "asymptotic mean g(mu) and asymptotic variance g'(mu)**2 * v. The claimed "
            "equation must equate center(transformed_estimator) or "
            "asymptotic_mean(transformed_estimator) to g(mu), or "
            "asymptotic_variance(transformed_estimator) to g'(mu)**2*v. The affine case "
            "g(t) = a*t + b gives a*mu + b and a**2*v."),
    },
    "median_of_continuous_density": {
        "new_id": "quantile_of_continuous_distribution",
        "domain": "probability",
        "why": (
            "the median is the p = 1/2 case of F(q) = p, and the restriction costs "
            "something concrete: a correct quartile claim on Uniform(0,1) FAILS today, and "
            "sample_quantile_asymptotic_normality -- which already takes an arbitrary p -- "
            "has no entry to get its population quantile from. The general entry also lets "
            "the positivity the old conditions CONCEDE they do not check become a checked "
            "hypothesis, because positivity is what makes the quantile unique"),
        "conditions": (
            "A density (key 'density') on a support interval (key 'support', e.g. '(0, 1)') "
            "which must integrate to 1 there; the order of the quantile (key "
            "'quantile_order', default 1/2 -- the median) which must lie strictly between 0 "
            "and 1. The variable of integration can be named via key 'variable'; note that "
            "the order is NOT read from a key named 'p', because 'p' is commonly the "
            "density's own variable. Strict positivity of the density on the support is the "
            "hypothesis that makes the quantile UNIQUE; it is checked where SymPy can "
            "decide it and may otherwise be discharged via key 'density_positive' = 'True'. "
            "It can fail: a density vanishing on a sub-interval has a whole interval of "
            "medians."),
        "conclusion": (
            "F(q) = Integral(density, (x, lower_bound, q)) is a continuous, strictly "
            "increasing bijection of the support onto (0, 1), so for each order p in (0, 1) "
            "there is exactly one q in the support with F(q) = p. The claimed value must be "
            "that q: it must lie in the support and satisfy F(claimed) = p. The median is "
            "p = 1/2."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# DEMOTE_OPERATION
# ══════════════════════════════════════════════════════════════════════════
DEMOTE: dict[str, dict] = {
    "transitivity_of_equality": {
        "type_id": "chain_equations",
        "why": (
            "its own `conditions` field says it: 'No further hypotheses are needed: "
            "transitivity is a property of equality itself.' Per the audit rubric, if no "
            "hypothesis can fail it is not a theorem -- chaining a = b with b = c is an "
            "equivalence-preserving rewrite, an operation. The covering type is WRITTEN in "
            "this pass rather than assumed, because no existing type accepts the "
            "{eq1, eq2} shape the demotion bridge passes through "
            "(substitute_subexpression wants {equation, old_expr, new_expr}), and demoting "
            "into a hole is a removal with extra steps"),
    },
}

NEW_TYPES: dict[str, dict] = {
    "chain_equations": {
        "name": "ChainEquations",
        "category": "algebra",
        "description": (
            "Chain two established equations that share a side, returning the equation "
            "between the two unshared endpoints: from a = b and b = c, conclude a = c. "
            "Verification finds the shared side symbolically (any of the four pairings) "
            "and requires the claimed equation to relate exactly the two endpoints, in "
            "either order; a broken chain, or a claim about anything but the endpoints, "
            "fails. Replaces the transitivity_of_equality theorem, whose own conditions "
            "conceded that no hypothesis it states can fail -- transitivity is a property "
            "of equality, not an implication with premises to discharge."),
        "signature": {
            "inputs": {"eq1": "Equation", "eq2": "Equation"},
            "output": "Equation",
        },
        "preconditions": [
            "both inputs are equations established by prior steps",
            "the two equations share a side, symbolically (a broken chain fails)",
        ],
        "verify": {
            "method": "verify_chain_equations",
            "code": ("find the shared side of eq1 and eq2; the claim must equate the two "
                     "unshared endpoints, in either order"),
        },
    },
}

# ══════════════════════════════════════════════════════════════════════════
# REPAIR  (body and/or statement; VERIFICATION[tid] is applied when present)
# ══════════════════════════════════════════════════════════════════════════
REPAIR: dict[str, dict] = {
    "cayley_hamilton_theorem": {
        "why": (
            "FAILS correct mathematics on a saved step. The body substitutes the matrix "
            "symbol only after removing the identity, and guards for that with "
            "`Symbol('I') in expr.free_symbols` -- but sympify('(A - I)**2') returns "
            "SymPy's ImaginaryUnit, whose free_symbols is {A}, so the guard never fires "
            "and the claim is compared as (x - i)**2 against (x - 1)**2. Now the "
            "reserved names are shadowed at parse time and the identity is removed "
            "however it was written"),
        "conditions": (
            "A square matrix (key 'matrix') of order n and its characteristic polynomial "
            "C (key 'char_poly'; 'characteristic_polynomial' and 'polynomial' are accepted "
            "spellings) in a variable (key 'variable', default x), i.e. C = det(x*I - A) up "
            "to overall sign. Both hypotheses can fail and both are CHECKED: for a "
            "non-square matrix C(A) is undefined, and for a C that is not the "
            "characteristic polynomial -- a miscomputed determinant, or the minimal "
            "polynomial of a different matrix -- C(A) need not vanish. In the claimed "
            "identity the matrix is named by a single opaque symbol and the identity matrix "
            "is written I (or 1); note that I sympifies to the IMAGINARY UNIT, so the body "
            "shadows it rather than trusting the parse."),
    },
    "zero_derivative_implies_constant": {
        "why": (
            "ERRORs with KeyError on a saved step: the body reads 'derivative_equation', "
            "while the step that proposed it -- in the same turn, from the same model -- "
            "passes 'derivative_expr'. The repaired body reads either spelling, accepts "
            "the derivative as an equation OR as a bare expression asserted to vanish, and "
            "builds the differentiation variable with the same realified symbol table as "
            "the function, so diff and subs see the same objects"),
        "conditions": (
            "A function g (key 'function') differentiable on a connected interval I (key "
            "'interval'); the vanishing derivative, given either as an equation (key "
            "'derivative_equation', e.g. Eq(Derivative(g, x), 0)) or as the bare "
            "expression asserted to be zero (key 'derivative_expr'). Connectedness of I is "
            "essential and can fail: on a disconnected domain a function with vanishing "
            "derivative need only be LOCALLY constant, taking different constants on "
            "different components -- f(x) = -1/x has f' = 1/x**2 on its domain. The "
            "variable of differentiation can be named via key 'variable' (default x)."),
    },
    "complex_exp_one_solutions": {
        "why": (
            "REJECTS correct mathematics. The kernel 2*pi*I*Z is parametrised equally well "
            "by 2*pi*I*n and by 2*pi*I*n + 2*pi*I, but the body asserts the intercept is "
            "0, so the second FAILS. The condition that actually characterises the whole "
            "kernel is that the intercept is itself IN the kernel, i.e. exp(d) = 1 -- "
            "which is what the entry's own conclusion says"),
        "conditions": (
            "A complex expression w (key 'w') and the equation Eq(exp(w), 1) (key "
            "'equation'). The claimed conclusion equates w to a family c*n + d that is "
            "linear in a single parameter n."),
        "conclusion": (
            "exp(w) = 1 holds exactly when w lies in the kernel of the complex "
            "exponential, 2*pi*I*Z. A claimed family c*n + d is the WHOLE solution set "
            "exactly when its step generates the kernel (c = +/- 2*pi*I) and its intercept "
            "lies in the kernel (exp(d) = 1, i.e. d is an integer multiple of 2*pi*I) -- "
            "not only when d = 0, which is one parametrisation of the same set among many."),
    },
    "polynomial_division_algorithm": {
        "why": (
            "REJECTS correct mathematics. The last step solves the coefficient equations "
            "for the remainder form's unknowns, but `solve(eqs, [], dict=True)` returns "
            "[] when the form has NO unknowns, so a correct concrete remainder is refused: "
            "x**3 + 1 = (x - 1)*q(x) + 2 FAILS. A form with no free coefficients has to be "
            "checked by comparing it with the actual remainder, not by solving for nothing"),
    },
    "cf_of_sum_of_independent_rvs": {
        "why": (
            "the conditions state the general independent (not necessarily identical) case "
            "and the body then asserts `'cf_each' in conditions`, refusing exactly the "
            "generality the entry advertises -- the rubric's 'a body that only accepts one "
            "instance of the theorem you named it after'. The repaired body takes a 'cfs' "
            "list for the general case and keeps cf_each/n as the i.i.d. shortcut, and "
            "enforces the one-side rule with the opaque-label exception for phi_Z"),
        "conditions": (
            "Mutually independent random variables X_1,...,X_n, given either by the list of "
            "their characteristic functions (key 'cfs') or, in the i.i.d. case, by a single "
            "common characteristic function (key 'cf_each') and the count (key 'n'). Mutual "
            "independence is the essential hypothesis, discharged by the problem statement "
            "or a prior step: for dependent variables the characteristic function of the "
            "sum is NOT the product of the marginals and the conclusion fails."),
    },
}

# ══════════════════════════════════════════════════════════════════════════
# REVERIFY  (the body cannot fail; VERIFICATION[tid] replaces it)
# ══════════════════════════════════════════════════════════════════════════
REVERIFY_WHY: dict[str, str] = {
    "congruence_polynomial_evaluation": (
        "SOUNDNESS HOLE. 'side_relations' was applied as a free `subs` to the body's own "
        "computed residue before comparing it with the claim, so it could manufacture any "
        "residue at all: with side_relations='5=99' the entry certified "
        "'x**2+1 = 99 (mod 5)' as PASS. A relation is something to REDUCE BY, never a "
        "rewrite to APPLY -- the repaired body refuses a relation between two constants, "
        "refuses one about symbols the polynomial does not contain, and checks the "
        "reduction with sympy.reduced instead of performing it"),
    "leibniz_alternating_series_test": (
        "the claim gate `'converg' in s and 'diverg' not in s` PASSES the claim's own "
        "negation: 'the series fails to converge' verified as a convergence claim"),
    "limit_comparison_test": (
        "same gate, same defect: 'the series does not converge' PASSES as a convergence "
        "claim. Here it matters twice over, because this entry's conclusion is a "
        "DICHOTOMY -- the gate that cannot tell convergence from its negation is the only "
        "thing distinguishing the two branches"),
    "weierstrass_m_test": (
        "'uniform' in low and 'converg' in low PASSES 'does not converge uniformly on R'"),
    "point_circle_position_rule": (
        "`'on' in low` PASSES 'the point does not lie on the circle' at d = r -- the "
        "claim's own negation. The verdict now comes from a condition key where one is "
        "given, and otherwise from the claim with every negating phrasing rejected first; "
        "an undecidable sign of d - r is refused rather than skipped"),
    "essential_singularity_from_pole_in_exponent": (
        "`'essential' in str(conclusion_claimed).lower()` PASSES 'the singularity at 0 is "
        "not essential'. 'essential' is a substring of 'not essential' and of "
        "'inessential'"),
    "additive_two_way_anova_estimability": (
        "the negative guard lists 'not estimable' / 'non estimable' / 'non-estimable' and "
        "so misses 'inestimable', in which 'estimable' is a plain substring: 'beta_1 - "
        "beta_2 is inestimable' PASSES as an ESTIMABILITY claim for an estimable contrast"),
}

# ══════════════════════════════════════════════════════════════════════════
# Verification bodies.  Every one of these is exercised in
# pipeline/test_registry_audit_csir_v1.py against a true instance AND a false
# one, through the real verifier.verify_theorem_lookup.  Hard constraint 3.
# ══════════════════════════════════════════════════════════════════════════
_SRC: dict[str, str] = {}

# ── M1 survivor ───────────────────────────────────────────────────────────
_SRC["absolute_value_rule"] = r"""
e = _S(_get('expr', 'expression'))
raw = _get('sign')
if raw is None:
    w = _get('witness')
    assert w is not None, ("supply 'sign' (positive / negative / zero / non-negative / "
                           "non-positive) or a 'witness' with expr = -witness")
    assert _z(e + _S(w)), 'expr must be identically the negative of the witness'
    sign = 'non-positive'
else:
    sign = str(raw).strip().lower().replace('_', '-')
ALIAS = {'> 0': 'positive', '>0': 'positive', '< 0': 'negative', '<0': 'negative',
         '>= 0': 'non-negative', '>=0': 'non-negative', 'nonnegative': 'non-negative',
         '<= 0': 'non-positive', '<=0': 'non-positive', 'nonpositive': 'non-positive',
         '= 0': 'zero', '=0': 'zero', '0': 'zero'}
sign = ALIAS.get(sign, sign)
assert sign in ('positive', 'negative', 'zero', 'non-negative', 'non-positive'), \
    ("sign must be positive, negative, zero, non-negative or non-positive "
     "(or the relational spellings > 0, < 0, >= 0, <= 0), got %r" % (raw,))
# The sign is discharged by a prior step -- but where SymPy can decide it,
# trust is not needed, and a declared sign SymPy REFUTES is refused.
_known = {'positive': e.is_positive, 'negative': e.is_negative, 'zero': e.is_zero,
          'non-negative': e.is_nonnegative, 'non-positive': e.is_nonpositive}[sign]
assert _known is not False, \
    'SymPy refutes the declared sign: %s is not %s' % (e, sign)
target = (sympy.Integer(0) if sign == 'zero'
          else (e if sign in ('positive', 'non-negative') else -e))
c = _eq(conclusion_claimed)
A = sympy.Abs(e)
if _z(c.lhs - A):
    val = c.rhs
elif _z(c.rhs - A):
    val = c.lhs
else:
    raise AssertionError('one side of the conclusion must be Abs(%s)' % (e,))
assert _z(val - target), \
    'for a %s expression Abs(%s) = %s, not the claimed %s' % (sign, e, target, val)
"""

# ── M2 survivor ───────────────────────────────────────────────────────────
_SRC["characteristic_polynomial_invariants"] = r"""
# `trace` and `det` must be shadowed: sympify('trace(A**2)') builds SymPy's
# Trace, which RAISES on a non-matrix, and that is why the entry this one
# absorbed ERRORed on its own saved step.
_L = {'trace': sympy.Function('trace'), 'Trace': sympy.Function('trace'),
      'tr': sympy.Function('trace'), 'det': sympy.Function('det'),
      'Det': sympy.Function('det'), 'determinant': sympy.Function('det')}

A = None
if _get('matrix') is not None:
    A = sympy.Matrix(sympy.sympify(str(_get('matrix')).replace('^', '**')))
    assert A.rows == A.cols, 'the matrix must be square'
evs = _lst(_get('eigenvalues', 'spectrum')) if _get('eigenvalues', 'spectrum') else None

n = A.rows if A is not None else (len(evs) if evs is not None else None)
if A is not None and evs is not None:
    assert len(evs) == n, \
        ('the eigenvalue list must be COMPLETE with multiplicity: %d given for order %d'
         % (len(evs), n))

T = D = None
if A is not None:
    T, D = sympy.simplify(A.trace()), sympy.simplify(A.det())
if evs is not None:
    eT, eD = sympy.simplify(sum(evs)), sympy.simplify(sympy.prod(evs))
    if T is not None:
        assert _z(T - eT) and _z(D - eD), \
            'the eigenvalue list does not match the matrix: sum %s vs trace %s' % (eT, T)
    T, D = eT, eD
if T is None and _get('trace', 'tr') is not None:
    T = _S(_get('trace', 'tr'))
if D is None and _get('det', 'determinant') is not None:
    D = _S(_get('det', 'determinant'))

# Split BEFORE sympifying: 'x**2 - 3*x + 1 = 0' is not an expression, and
# Eq(...) would evaluate a degenerate claim away.
_cs = str(conclusion_claimed).replace('^', '**').strip()
if _cs.startswith('Eq(') and _cs.endswith(')'):
    _inner, _d, _cut = _cs[3:-1], 0, None
    for _i, _ch in enumerate(_inner):
        if _ch in '([':
            _d += 1
        elif _ch in ')]':
            _d -= 1
        elif _ch == ',' and _d == 0:
            _cut = _i
            break
    assert _cut is not None, 'malformed Eq(...) in the conclusion'
    _l, _r = _inner[:_cut], _inner[_cut + 1:]
else:
    assert '=' in _cs, 'conclusion must be an equation'
    _l, _s, _r = _cs.partition('=')
sides = [sympy.sympify(_l.strip(), locals=_L), sympy.sympify(_r.strip(), locals=_L)]

# Is it an invariant claim -- trace(...) = value or det(...) = value?
_kind = _other = _val = None
for _i, _s2 in enumerate(sides):
    if isinstance(_s2, sympy.core.function.AppliedUndef) and str(_s2.func) in ('trace', 'det'):
        _kind, _other, _val = str(_s2.func), _s2, sides[1 - _i]
        break

if _kind is not None:
    # The one-side rule: the side that is NOT the value has to actually name
    # the invariant. Without this, 'x = 5' PASSED for eigenvalues [2, 3].
    want = T if _kind == 'trace' else D
    assert want is not None, \
        ("the %s cannot be computed from the given conditions; supply 'matrix', "
         "'eigenvalues', or the invariant itself" % _kind)
    assert not isinstance(_val, sympy.core.function.AppliedUndef) or str(_val.func) not in ('trace', 'det'), \
        'both sides name an invariant; one of them must be the value'
    assert _z(_real(_val) - want), \
        ('%s(A) = %s by the coefficient rule (sum of the eigenvalues for the trace, '
         'their product for the determinant); the claim says %s' % (_kind, want, _val))
else:
    # The characteristic equation itself.
    poly = sympy.expand(_real(sides[0]) - _real(sides[1]))
    known = set()
    for _q in (T, D):
        if _q is not None:
            known |= _q.free_symbols
    if evs is not None:
        for _e2 in evs:
            known |= _e2.free_symbols
    xs = sorted(poly.free_symbols - known, key=lambda s: s.name)
    assert len(xs) == 1, \
        'the characteristic equation must be in a single variable, got %s' % (xs or 'none',)
    x = xs[0]
    deg = sympy.Poly(poly, x).degree()
    if A is not None:
        target = sympy.expand((x * sympy.eye(A.rows) - A).det())
    elif evs is not None:
        target = sympy.expand(sympy.prod([x - _e2 for _e2 in evs]))
    else:
        assert T is not None and D is not None, \
            "supply 'matrix', 'eigenvalues', or both 'trace' and 'det'"
        # The order-2 hypothesis the absorbed entry DOCUMENTED and never
        # checked, finally checkable: read the order off the claim's degree.
        assert deg == 2, \
            ('trace and determinant alone determine the characteristic polynomial only '
             'in order 2; the claim has degree %d, so supply the matrix or the complete '
             'spectrum' % deg)
        target = x**2 - T*x + D
    assert deg == sympy.Poly(target, x).degree(), \
        ('the characteristic polynomial has degree %d, the claim degree %d'
         % (sympy.Poly(target, x).degree(), deg))
    assert _z(poly - target) or _z(poly + target), \
        'the characteristic equation is %s = 0, not the claimed %s = 0' % (target, poly)
"""

# ── G1 ────────────────────────────────────────────────────────────────────
_SRC["p_series_dichotomy"] = r"""
v = sympy.Symbol(str(_get('var', 'index', 'variable') or 'n'), integer=True, positive=True)
p = _S(_get('p', 'exponent'))
t = _get('term', 'general_term')
if t is not None:
    T = sympy.sympify(str(t).replace('^', '**'), locals={v.name: v})
    assert _z(T - v**(-p)), 'the general term must be 1/%s**p, got %s' % (v.name, T)
gap = sympy.simplify(p - 1)
conv = gap.is_positive
assert conv is not None, \
    ('the sign of p - 1 decides this theorem, and for p = %s it is undecidable; '
     'undecidable is not permission' % (p,))
want = _verdict(conclusion_claimed, CONV_POS, CONV_NEG,
                'convergence', 'converges', 'verdict')
assert want is not None, \
    'the conclusion must state convergence or divergence of the p-series'
assert want == bool(conv), \
    ('the p-series with p = %s %s; the claim states the opposite'
     % (p, 'converges' if conv else 'diverges'))
"""

# ── G2 ────────────────────────────────────────────────────────────────────
_SRC["convergent_series_linearity"] = r"""
v = sympy.Symbol(str(_get('var', 'index', 'variable') or 'n'), integer=True, positive=True)
def _t(x):
    return sympy.sympify(str(x).replace('^', '**'), locals={v.name: v})
t1 = _t(_get('term1', 'term') if _get('term1', 'term') is not None else 0)
t2 = _t(_get('term2')) if _get('term2') is not None else sympy.Integer(0)
a = _S(_get('a', 'coeff1')) if _get('a', 'coeff1') is not None else sympy.Integer(1)
b = _S(_get('b', 'coeff2')) if _get('b', 'coeff2') is not None else sympy.Integer(1)
st = _t(_get('sum_term', 'combined_term', 'term'))
assert _z(a*t1 + b*t2 - st), \
    ('sum_term must equal a*term1 + b*term2 = %s, not %s'
     % (sympy.simplify(a*t1 + b*t2), st))
for _nm, _t2 in (('term1', t1), ('term2', t2)):
    if _t2 == 0:
        continue
    assert _convergent(_t2, v) is not False, \
        ('Sum of %s diverges, so linearity says nothing about the combination' % _nm)
want = _verdict(conclusion_claimed, CONV_POS, CONV_NEG,
                'convergence', 'converges', 'verdict')
assert want is True, \
    'the conclusion must assert that the combined series CONVERGES'
# The value, when the claim states one.
_s = str(conclusion_claimed).replace('^', '**')
if '=' in _s and 'Sum(' in _s:
    _e = _eq(_s)
    _v1 = sympy.Sum(t1, (v, 1, sympy.oo)).doit()
    _v2 = sympy.Sum(t2, (v, 1, sympy.oo)).doit()
    _target = sympy.simplify(a*_v1 + b*_v2)
    if _target.is_number:
        _side = _e.rhs if _e.lhs.has(sympy.Sum) else _e.lhs
        assert _z(_side - _target), \
            'the sum is a*Sum(term1) + b*Sum(term2) = %s, not %s' % (_target, _side)
"""

# ── G3 ────────────────────────────────────────────────────────────────────
_SRC["delta_method"] = r"""
mu = _S(_get('asymptotic_mean', 'mean', 'center'))
vv = _S(_get('asymptotic_variance', 'variance'))
est = _S(_get('estimator'))
te = _S(_get('transformed_estimator', 'transformed'))
tvar = sympy.Symbol(str(_get('transform_var') or 't'), real=True)
if _get('transform', 'g') is not None:
    g = _S(_get('transform', 'g'))
else:
    a = _S(_get('a')) if _get('a') is not None else sympy.Integer(1)
    b = _S(_get('b')) if _get('b') is not None else sympy.Integer(0)
    g = a*tvar + b
assert g.has(tvar), \
    ("the transform must be an expression in %r (or give the affine case as 'a' and "
     "'b'); a constant transform is degenerate" % tvar.name)
assert _z(te - g.subs(tvar, est)), \
    'the transformed estimator must equal g(estimator) = %s' % g.subs(tvar, est)
gp = sympy.simplify(sympy.diff(g, tvar).subs(tvar, mu))
if gp.is_number:
    assert gp != 0, \
        ("g'(mu) = 0: the sqrt(n)-scaled deviation of g(T) degenerates and the limit is "
         "not this normal law")
else:
    assert gp.is_zero is not True, "g'(mu) = 0: the delta method does not apply"
eq = _real(sympy.sympify(str(conclusion_claimed).replace('^', '**')))
assert isinstance(eq, sympy.Equality), 'conclusion must be an equation'
lhs, rhs = eq.lhs, eq.rhs
if isinstance(rhs, sympy.core.function.AppliedUndef) and \
        str(rhs.func) in ('asymptotic_variance', 'center', 'asymptotic_mean', 'mean'):
    lhs, rhs = rhs, lhs
assert isinstance(lhs, sympy.core.function.AppliedUndef), \
    ('the conclusion must claim center(...), asymptotic_mean(...) or '
     'asymptotic_variance(...) of the transformed estimator')
fn = str(lhs.func)
assert fn in ('asymptotic_variance', 'center', 'asymptotic_mean', 'mean'), \
    'unknown asymptotic functional %r' % fn
assert _z(lhs.args[0] - te), \
    'the functional must be applied to the transformed estimator %s' % te
if fn == 'asymptotic_variance':
    target = sympy.simplify(gp**2 * vv)
    what = "g'(mu)**2 * v"
else:
    target = sympy.simplify(g.subs(tvar, mu))
    what = 'g(mu)'
assert _z(rhs - target), \
    'the asymptotic %s of g(T) is %s = %s, not the claimed %s' % (
        'variance' if fn == 'asymptotic_variance' else 'centre', what, target, rhs)
"""

# ── G4 ────────────────────────────────────────────────────────────────────
_SRC["quantile_of_continuous_distribution"] = r"""
dens_raw = sympy.sympify(str(_get('density')).replace('^', '**'))
s = str(conclusion_claimed).replace('^', '**')
claimed_raw = sympy.sympify(s.split('=')[-1]) if '=' in s else sympy.sympify(s)
if '=' in s:
    _lab = sympy.sympify(s.split('=')[0])
    assert _opaque(_lab) or _z(_lab - claimed_raw), \
        ('the side naming the quantile must be a label (median, q, ...), not the '
         'expression %s' % _lab)
order = (sympy.sympify(str(_get('quantile_order', 'order', 'p_order')))
         if _get('quantile_order', 'order', 'p_order') is not None else sympy.Rational(1, 2))
assert order.is_number and 0 < order < 1, \
    'the quantile order must be a number strictly between 0 and 1, got %s' % (order,)

pos = {sym: sympy.Symbol(sym.name, positive=True)
       for sym in (dens_raw.free_symbols | claimed_raw.free_symbols)}
dens, claimed = dens_raw.subs(pos), claimed_raw.subs(pos)

parts = str(_get('support')).strip('()[] ').split(',')
assert len(parts) == 2, "support must be an interval like '(0, 1)'"
lo, hi = [sympy.sympify(t).subs(pos) for t in parts]

if _get('variable') is not None:
    x = sympy.Symbol(str(_get('variable')).strip(), positive=True)
else:
    names = {sym.name for sym in dens_raw.free_symbols}
    x = sympy.Symbol(
        'p' if 'p' in names else 'x' if 'x' in names else 'theta' if 'theta' in names
        else (list(names)[0] if len(names) == 1 else 'p'), positive=True)

assert _z(sympy.integrate(dens, (x, lo, hi)) - 1), 'the density must integrate to 1 on the support'
# Positivity is what makes the quantile UNIQUE -- the hypothesis the entry this
# one generalises conceded it did not check.
_p = dens.is_positive
assert _p is True or _flag('density_positive'), \
    ("strict positivity of the density on the support is what makes the quantile unique; "
     "SymPy cannot decide it for %s, so discharge it with density_positive='True'" % dens)
for _b in (lo, hi):
    _d = sympy.simplify(claimed - _b)
    assert _d.is_zero is not True, 'the quantile must lie strictly inside the support'
F = sympy.integrate(dens, (x, lo, claimed))
assert _z(F - order), \
    ('the order-%s quantile q satisfies Integral(density, (%s, %s, q)) = %s; the claimed '
     '%s gives %s' % (order, x.name, lo, order, claimed, sympy.simplify(F)))
"""

# ── R1 ────────────────────────────────────────────────────────────────────
_SRC["cayley_hamilton_theorem"] = r"""
A = sympy.Matrix(sympy.sympify(str(_get('matrix')).replace('^', '**')))
assert A.rows == A.cols, 'Cayley-Hamilton requires a square matrix'
x = sympy.Symbol(str(_get('variable', 'var') or 'x'))
C = sympy.sympify(
    str(_get('char_poly', 'characteristic_polynomial', 'polynomial', 'C')).replace('^', '**'),
    locals={x.name: x})
cp = sympy.expand((x*sympy.eye(A.rows) - A).det())
assert sympy.expand(C - cp) == 0 or sympy.expand(C + cp) == 0, \
    'char_poly must be det(x*I - A) = %s up to sign, not %s' % (cp, C)
# sympify('(A - I)**2') returns SymPy's ImaginaryUnit, NOT Symbol('I'), so a
# guard written against Symbol('I') never fires and the matrix is never
# substituted -- which is why this entry FAILED correct mathematics. Shadow
# the reserved names at parse time and strip the identity however it was written.
ident = sympy.Symbol('__Id__')
_loc = {'I': ident, 'Id': ident, 'E': ident, x.name: x}
_cs = str(conclusion_claimed).replace('^', '**').strip()
if _cs.startswith('Eq(') and _cs.endswith(')'):
    _inner, _d, _cut = _cs[3:-1], 0, None
    for _i, _ch in enumerate(_inner):
        if _ch in '([':
            _d += 1
        elif _ch in ')]':
            _d -= 1
        elif _ch == ',' and _d == 0:
            _cut = _i
            break
    assert _cut is not None, 'malformed Eq(...) in the conclusion'
    _l, _r = _inner[:_cut], _inner[_cut + 1:]
else:
    assert '=' in _cs, 'conclusion must be an equation C(A) = 0'
    _l, _s, _r = _cs.partition('=')
expr = sympy.expand((sympy.sympify(_l.strip(), locals=_loc)
                     - sympy.sympify(_r.strip(), locals=_loc)).subs({ident: 1, sympy.I: 1}))
syms = sorted(expr.free_symbols - C.free_symbols - {x}, key=lambda s: s.name)
assert len(syms) == 1, \
    ('the claimed identity must name the matrix by a single opaque symbol, got %s'
     % (syms or 'none',))
got = sympy.expand(expr.subs(syms[0], x))
assert sympy.expand(got - C) == 0 or sympy.expand(got + C) == 0, \
    ('the claim must be C(A) = 0 with C = %s; substituting the matrix symbol gives %s'
     % (C, got))
"""

# ── R2 ────────────────────────────────────────────────────────────────────
_SRC["zero_derivative_implies_constant"] = r"""
xs = str(_get('variable', 'var') or 'x').strip()
x = sympy.Symbol(xs, real=True)
g = _S(_get('function', 'g'))
I = sympy.sympify(str(_get('interval', 'domain')).replace('^', '**'))
assert isinstance(I, sympy.Interval), \
    ('the domain must be an INTERVAL (connected): on a disconnected domain a vanishing '
     'derivative gives only LOCAL constancy, as -1/x shows')
# The proposing step passed 'derivative_expr' while the body read only
# 'derivative_equation', so it raised KeyError and the step lost its verdict.
d = _get('derivative_equation', 'derivative_expr', 'derivative', 'zero_derivative')
assert d is not None, \
    ("supply the vanishing derivative as 'derivative_equation' (d/dx g = 0) or "
     "'derivative_expr' (d/dx g)")
ds = str(d).replace('^', '**')
if ds.strip().startswith('Eq(') or '=' in ds:
    e = _eq(ds)
    assert _z(e.rhs) or _z(e.lhs), 'derivative_equation must set the derivative equal to 0'
    side = e.lhs if _z(e.rhs) else e.rhs
else:
    side = _S(ds)
target = sympy.diff(g, x).doit()
assert _z(side.doit() - target) or _z(side.doit() + target), \
    'the stated derivative must be d/d%s of the given function, which is %s' % (xs, target)
c = _eq(conclusion_claimed)
if _z(c.lhs - g):
    k = c.rhs
elif _z(c.rhs - g):
    k = c.lhs
else:
    raise AssertionError('the claimed equation must equate the given function to a constant')
assert not k.has(x), 'the constant side must be free of %s, got %s' % (xs, k)
"""

# ── R3 ────────────────────────────────────────────────────────────────────
_SRC["complex_exp_one_solutions"] = r"""
w = _S(_get('w'))
# _S on BOTH, or the equation's symbols are plain while w's are real and the
# two never compare equal -- the symbol-identity trap again.
eq = _S(_get('equation'))
assert isinstance(eq, sympy.Equality), "conditions must supply Eq(exp(w), 1)"
assert (_z(eq.lhs - sympy.exp(w)) and _z(eq.rhs - 1)) or \
       (_z(eq.rhs - sympy.exp(w)) and _z(eq.lhs - 1)), 'conditions must supply Eq(exp(w), 1)'
c_eq = _eq(conclusion_claimed)
if _z(c_eq.lhs - w):
    expr = c_eq.rhs
elif _z(c_eq.rhs - w):
    expr = c_eq.lhs
else:
    raise AssertionError('the conclusion must equate w to the claimed family')
ps = expr.free_symbols
assert len(ps) == 1, 'the claimed family must be parametrised by a single integer parameter'
k = sympy.Symbol(list(ps)[0].name, integer=True)
poly = sympy.Poly(expr.subs(list(ps)[0], k), k)
assert poly.degree() == 1, 'the claimed family must be linear in the parameter'
c, d = poly.all_coeffs()
assert _z(c**2 - (2*sympy.pi*sympy.I)**2), \
    'the step must be +/- 2*pi*I, so the family generates the whole kernel 2*pi*I*Z'
# NOT d == 0. 2*pi*I*n and 2*pi*I*n + 2*pi*I describe the SAME set, and the old
# body rejected the second. What characterises the whole kernel is that the
# intercept lies IN it.
assert _z(sympy.simplify(sympy.exp(d)) - 1), \
    ('the intercept must itself lie in the kernel, i.e. exp(d) = 1 (d an integer multiple '
     'of 2*pi*I); d = %s gives exp(d) = %s' % (d, sympy.simplify(sympy.exp(d))))
"""

# ── R4 ────────────────────────────────────────────────────────────────────
_SRC["polynomial_division_algorithm"] = r"""
from sympy.core.function import AppliedUndef
def _atomize(e):
    for _fn in list(e.atoms(AppliedUndef)):
        e = e.subs(_fn, sympy.Symbol(str(_fn.func.__name__)))
    return e

x = sympy.Symbol(str(_get('var', 'variable') or 'x'))
f = _P(_get('dividend'))
g = _P(_get('divisor'))
rform = _atomize(_P(_get('remainder_form')))
dg = sympy.degree(g, x)
assert dg > 0, 'the divisor must be a nonzero polynomial of positive degree'
assert sympy.degree(rform, x) < dg, 'the claimed remainder form must have degree below the divisor'
Q, R = sympy.div(f, g, x)

s = str(conclusion_claimed).replace('^', '**')
if s.strip().startswith('Eq('):
    _e = sympy.sympify(s)
    L, Rc = _e.lhs, _e.rhs
else:
    assert '=' in s, 'conclusion must be an equation'
    _l, _sep, _r = s.partition('=')
    L, Rc = sympy.sympify(_l), sympy.sympify(_r)
if sympy.expand(L - f) == 0:
    rhs_e = _atomize(Rc)
elif sympy.expand(Rc - f) == 0:
    rhs_e = _atomize(L)
else:
    raise AssertionError('one side of the claimed identity must be the dividend')
_q, _rem = sympy.div(sympy.expand(rhs_e - rform), g, x)
assert _rem == 0, 'the rhs must be the divisor times a quotient plus the claimed remainder form'

coeffs = sorted(rform.free_symbols - {x}, key=lambda s2: s2.name)
eqs = [sympy.expand(sympy.Poly(rform, x).coeff_monomial(x**i)
                    - sympy.Poly(R, x).coeff_monomial(x**i)) for i in range(dg)]
if coeffs:
    assert sympy.solve(eqs, coeffs, dict=True), \
        'the remainder form %s cannot represent the actual remainder %s' % (rform, R)
else:
    # solve(eqs, [], dict=True) returns [] even when every equation is 0, so
    # the pre-audit body REJECTED a correct concrete remainder. With no
    # unknowns to solve for, the form has to be compared with the remainder.
    assert all(e == 0 for e in eqs), \
        'the claimed remainder %s is not the actual remainder %s' % (rform, R)
"""

# ── R5 ────────────────────────────────────────────────────────────────────
_SRC["cf_of_sum_of_independent_rvs"] = r"""
if _get('cfs', 'characteristic_functions', 'cf_list') is not None:
    lst = _lst(_get('cfs', 'characteristic_functions', 'cf_list'))
    if _get('n') is not None and str(_get('n')).strip().isdigit():
        assert len(lst) == int(str(_get('n')).strip()), \
            "the 'cfs' list must hold all n characteristic functions, got %d" % len(lst)
    target = sympy.Integer(1)
    for _e in lst:
        target = target*_e
else:
    cf = _get('cf_each', 'cf', 'phi')
    assert cf is not None, \
        ("supply 'cfs' (the summands' characteristic functions) or, in the i.i.d. case, "
         "'cf_each' with 'n'")
    target = _S(cf)**_S(_get('n'))
e = _eq(conclusion_claimed)
if _z(e.rhs - target):
    lab, val = e.lhs, e.rhs
elif _z(e.lhs - target):
    lab, val = e.rhs, e.lhs
else:
    raise AssertionError(
        'the characteristic function of a sum of INDEPENDENT summands is the product of '
        'theirs, %s; the claim differs' % target)
assert _opaque(lab), \
    ("the other side must be an opaque label for the sum's characteristic function "
     "(phi_Z, phi_Z(t)), not %s" % lab)
"""

# ── V1 ────────────────────────────────────────────────────────────────────
_SRC["congruence_polynomial_evaluation"] = r"""
import re as _re
n_val = _P(_get('modulus'))
n = sympy.Symbol(n_val.name, integer=True, nonzero=True) if isinstance(n_val, sympy.Symbol) else n_val
f = _P(_get('polynomial'))
congr = {}
raw = str(_get('congruences') or '').strip()
if raw:
    for item in raw.replace(' ', '').split(','):
        if not item:
            continue
        v, _s, r = item.partition('=')
        congr[sympy.Symbol(v)] = sympy.sympify(r)
f_r = f.subs(congr)

# A side relation is something to REDUCE BY, never a rewrite to APPLY. The
# pre-audit body did `f_r = f_r.subs(lhs, rhs)` for each relation, which can
# manufacture any residue at all: side_relations='5=99' certified
# 'x**2+1 = 99 (mod 5)' as PASS.
rels = []
for item in str(_get('side_relations') or '').replace(';', ',').split(','):
    if not item.strip():
        continue
    l_rel, _s, r_rel = item.partition('=')
    assert _s, 'a side relation must be written lhs=rhs, got %r' % item
    L, Rr = _P(l_rel), _P(r_rel)
    assert not (L.is_number and Rr.is_number), \
        ('a side relation must relate EXPRESSIONS, not two constants: %r is a rewrite, '
         'not a hypothesis' % item)
    assert L.free_symbols and L.free_symbols <= (f.free_symbols | set(congr)), \
        ('a side relation must be about the symbols of the polynomial; %r mentions %s'
         % (item, L.free_symbols - (f.free_symbols | set(congr))))
    rels.append(sympy.expand(L - Rr))

def _reduces(e):
    e = sympy.expand(e)
    if not rels:
        return sympy.simplify(e) == 0
    gens = set(e.free_symbols)
    for _g in rels:
        gens |= _g.free_symbols
    if not gens:
        return sympy.simplify(e) == 0
    return sympy.expand(sympy.reduced(e, rels, *sorted(gens, key=lambda s: s.name))[1]) == 0

claimed = _P(_get('claimed_residue'))
assert _reduces(f_r - claimed), \
    ('f at the given residues is %s, which does not reduce to the claimed %s under the '
     'stated side relations' % (f_r, claimed))

# f(x) = f(r) (mod n) needs INTEGER coefficients: for f = x/2 and x = 0 (mod 2)
# the value need not be congruent to f(0).
ks = [sympy.Symbol('k%d' % i, integer=True) for i in range(len(congr))]
fsub = f
for (v, r), k in zip(congr.items(), ks):
    fsub = fsub.subs(v, r + n*k)
diff = sympy.expand(fsub - f.subs(congr))
gq = sympy.expand(diff/n)
gens = sorted(gq.free_symbols, key=lambda s: s.name)
if gens:
    poly = gq.as_poly(*gens)
    assert poly is not None and all(c.is_integer for c in poly.coeffs()), \
        'f(x) - f(r) must be an integer-coefficient multiple of n'
else:
    assert sympy.simplify(diff) == 0

s = _re.sub(r'\bmod\s+.*$', '',
            _re.sub(r'\(\s*mod\s+[^)]+\)', '', str(conclusion_claimed).replace('^', '**'))).strip()
if '==' in s:
    l_claim, r_claim = s.split('==')
elif '=' in s:
    l_claim, r_claim = s.split('=')
else:
    l_claim, r_claim = None, s
assert _reduces(_P(r_claim) - f_r), \
    'the conclusion residue %s does not reduce to the computed %s' % (r_claim.strip(), f_r)
if l_claim is not None and l_claim.strip():
    assert sympy.simplify(_P(l_claim) - f) == 0, \
        'the conclusion polynomial %s is not f = %s' % (l_claim.strip(), f)
"""

# ── V2 ────────────────────────────────────────────────────────────────────
_SRC["leibniz_alternating_series_test"] = r"""
n = sympy.Symbol('n', integer=True, positive=True)
b = sympy.sympify(str(_get('b_n', 'b')).replace('^', '**'), locals={'n': n})
a = sympy.sympify(str(_get('term', 'general_term')).replace('^', '**'), locals={'n': n})
assert any(_z(a - s*b) for s in ((-1)**n, (-1)**(n - 1), (-1)**(n + 1),
                                 -(-1)**n, -(-1)**(n - 1))), \
    'the series term must equal +/- (-1)**n * b_n'
assert sympy.limit(b, n, sympy.oo) == 0, 'b_n must tend to 0'
db = sympy.diff(b, n)
dec = (db.is_negative or db.is_nonpositive
       or sympy.simplify(b.subs(n, n + 1) - b).is_negative)
pos = b.is_positive or b.is_nonnegative
# NOT `conv is True` / `conv is not False`: is_convergent() answers with
# SymPy's BooleanTrue/BooleanFalse, so both identities were constant and
# neither the monotonicity fallback nor the divergence guard could ever fire.
conv = _convergent(a, n)
assert (dec and pos) or conv is True, \
    'b_n must be positive and decreasing, or SymPy must decide the convergence directly'
assert conv is not False, 'SymPy decides the alternating series diverges'
# The pre-audit gate, `'converg' in s and 'diverg' not in s`, PASSED 'the
# series fails to converge' -- the claim's own negation.
assert _verdict(conclusion_claimed, CONV_POS, CONV_NEG,
                'convergence', 'converges', 'verdict') is True, \
    'the conclusion must assert that the alternating series CONVERGES'
"""

# ── V3 ────────────────────────────────────────────────────────────────────
_SRC["limit_comparison_test"] = r"""
v = sympy.Symbol(str(_get('var', 'index', 'variable') or 'n'), integer=True, positive=True)
a = sympy.sympify(str(_get('term', 'a_n')).replace('^', '**'), locals={v.name: v})
b = sympy.sympify(str(_get('majorant', 'b_n', 'minorant')).replace('^', '**'), locals={v.name: v})
assert a.is_positive is not False and b.is_positive is not False, \
    'limit comparison requires eventually positive terms'
L = sympy.limit(a/b, v, sympy.oo)
# Tri-state, and it has to be, because this entry's conclusion is a dichotomy:
# the gate that could not tell convergence from its negation was the only
# thing distinguishing the two branches. 'does not converge' PASSED as a
# convergence claim.
want = _verdict(conclusion_claimed, CONV_POS, CONV_NEG,
                'convergence', 'converges', 'verdict')
assert want is not None, \
    'the conclusion must state convergence or divergence of the series of the given term'
flag = _flag('majorant_convergent', 'comparison_convergent')
finite_pos = bool(L.is_finite and L.is_number and L > 0)
if want:
    assert flag, 'convergence of Sum(a_n) by comparison needs a CONVERGENT majorant'
    assert L == 0 or finite_pos, \
        'with L = %s the convergence of the majorant does not transfer' % (L,)
else:
    assert not flag, 'divergence of Sum(a_n) by comparison needs a DIVERGENT minorant b_n'
    assert L == sympy.oo or finite_pos, \
        'with L = %s the divergence of b_n does not transfer' % (L,)
"""

# ── V4 ────────────────────────────────────────────────────────────────────
_SRC["weierstrass_m_test"] = r"""
nsym = sympy.Symbol('n', positive=True, integer=True)
xnames = [t.strip() for t in str(_get('domain_variables', 'variables')).replace(',', ' ').split()
          if t.strip()]
def _rb(e):
    return e.subs({s: (nsym if s.name == 'n' else sympy.Symbol(s.name, real=True))
                   for s in e.free_symbols})
T = _rb(sympy.sympify(str(_get('term', 'f_n')).replace('^', '**')))
M = _rb(sympy.sympify(str(_get('majorant', 'M_n')).replace('^', '**')))
for xn in xnames:
    assert not M.has(sympy.Symbol(xn, real=True)), \
        'the majorant must be independent of the domain variables, or there is no uniformity'
ratio = sympy.simplify(sympy.Abs(T)/M)
ok = (ratio - 1).is_nonpositive is True
if not ok:
    ok = sympy.simplify(1 - ratio**2).is_nonnegative is True
if not ok and xnames:
    try:
        from sympy.calculus.util import function_range
        ok = function_range(ratio, sympy.Symbol(xnames[0], real=True), sympy.S.Reals).sup <= 1
    except Exception:
        ok = False
assert ok, 'the pointwise bound |f_n| <= M_n does not hold on the domain'
assert _flag('majorant_convergent', 'M_convergent'), \
    'Sum(M_n) must converge (discharged by a prior step)'
# `'uniform' in low and 'converg' in low` PASSED 'does not converge uniformly'.
low = ' '.join(str(conclusion_claimed).lower().split())
assert 'uniform' in low, 'the conclusion must assert UNIFORM convergence'
assert _verdict(conclusion_claimed, CONV_POS, CONV_NEG,
                'convergence', 'converges', 'verdict') is True, \
    'the conclusion must assert that the series converges uniformly, not that it fails to'
"""

# ── V5 ────────────────────────────────────────────────────────────────────
_SRC["point_circle_position_rule"] = r"""
import re as _re
d = _S(_get('distance', 'd'))
r = _S(_get('radius', 'r'))
assert r.is_positive is not False, 'the radius must be positive for a circle'
src = _get('position', 'claimed_position', 'verdict')
low = ' '.join(str(src if src is not None else conclusion_claimed).lower()
               .replace('-', ' ').replace("'", ' ').split())
# `'on' in low` PASSED 'the point does not lie on the circle' at d = r.
assert not _re.search(r'\b(not|never|neither|cannot|isn t|doesn t|no)\b', low), \
    ("state the position positively as inside / on / outside: a negated claim matched "
     "the positive gate and PASSED. %r" % low)
if _re.search(r'\b(inside|interior|within)\b', low):
    claimed = 'inside'
elif _re.search(r'\b(outside|exterior)\b', low):
    claimed = 'outside'
elif _re.search(r'\bon\b', low):
    claimed = 'on'
else:
    raise AssertionError("the conclusion must state 'inside', 'on' or 'outside'")
gap = sympy.simplify(d - r)
if gap.is_negative:
    expected = 'inside'
elif gap.is_positive:
    expected = 'outside'
elif gap.is_zero:
    expected = 'on'
else:
    raise AssertionError(
        'the sign of d - r = %s is not decidable, and undecidable is not permission' % gap)
assert claimed == expected, \
    'd = %s against r = %s puts the point %s, not %s' % (d, r, expected, claimed)
"""

# ── V6 ────────────────────────────────────────────────────────────────────
_SRC["essential_singularity_from_pole_in_exponent"] = r"""
import re as _re
f = _S(_get('f'))
g = _S(_get('g'))
z0 = _S(_get('z0'))
syms = (f.free_symbols | g.free_symbols) - z0.free_symbols
z = list(syms)[0] if syms else sympy.Symbol('z')
assert sympy.limit(1/g, z, z0) == 0, \
    'g must have a pole at z0 (|g| -> oo), which is what forces infinitely many principal-part terms'
assert sympy.limit(sympy.simplify(f - sympy.exp(g)), z, z0).is_finite, \
    'f - exp(g) must be analytic (finite) at z0'
# `'essential' in low` PASSED 'the singularity at 0 is not essential'.
low = ' '.join(str(conclusion_claimed).lower().replace('-', ' ').replace("'", ' ').split())
assert not _re.search(r'\b(not|non|never|no|isn t|neither)\b[^.]{0,28}\bessential\b', low) \
       and not _re.search(r'\b(inessential|removable)\b', low), \
    ("the conclusion must ASSERT an essential singularity; 'not essential' and "
     "'inessential' both contain the word the old gate looked for. %r" % low)
assert _re.search(r'\bessential\b', low), \
    'the conclusion must name the essential singularity at z0'
"""

# ── V7 ────────────────────────────────────────────────────────────────────
_SRC["additive_two_way_anova_estimability"] = r"""
def _clist(v):
    if v is None:
        return [sympy.Integer(0)]
    if isinstance(v, (list, tuple)):
        return [sympy.sympify(str(t)) for t in v]
    s = str(v).strip()
    if not s:
        return [sympy.Integer(0)]
    return [sympy.sympify(t) for t in s.replace(';', ',').split(',') if t.strip()]

la = sympy.sympify(str(_get('alpha_coeff') or 0))
sb = sum(_clist(_get('beta_coeffs')), sympy.Integer(0))
sg = sum(_clist(_get('gamma_coeffs')), sympy.Integer(0))
ok = sympy.simplify(sb - la) == 0 and sympy.simplify(sg - la) == 0
# The old negative guard listed 'not estimable' / 'non estimable' /
# 'non-estimable' and so missed 'inestimable', in which 'estimable' is a plain
# substring: 'beta_1 - beta_2 is inestimable' PASSED as an ESTIMABILITY claim.
want = _verdict(conclusion_claimed,
                (r'\bestimable\b',),
                (r'\binestimable\b', r'\bunestimable\b', r'\bnon\s*estimable\b',
                 r'\b(not|never|isn t|cannot|no)\b[^.]{0,28}\bestimable\b',
                 r'\bcannot be estimated\b', r'\bnot\b[^.]{0,20}\bestimated\b'),
                'estimable', 'verdict')
assert want is not None, 'the conclusion must state an estimability verdict'
assert want == ok, \
    ('sum(beta coeffs) = %s and sum(gamma coeffs) = %s against the alpha coeff %s make '
     'the function %sestimable; the claim says the opposite'
     % (sb, sg, la, '' if ok else 'IN'))
"""


def _expand_shared(src: str) -> str:
    """Inline the shared convergence vocabularies, so each body is self-contained."""
    return (src.replace("CONV_POS", repr(list(CONV_POS)))
               .replace("CONV_NEG", repr(list(CONV_NEG))))


VERIFICATION: dict[str, str] = {k: _body(_expand_shared(v)) for k, v in _SRC.items()}


# ══════════════════════════════════════════════════════════════════════════
# Safety
# ══════════════════════════════════════════════════════════════════════════
def pipeline_is_live(db_path: Path) -> tuple[bool, str]:
    """Refuse while anything could commit to THIS registry.

    `merge_proposals` does load-mutate-save on the whole file. The check is
    scoped to csir_net rather than to all activity, because the per-exam split
    gave each session its own file (`config.SESSION_REGISTRY_PATHS`), so a TMUA
    or Brazil commit cannot reach this one -- and at the time this was written
    two other sessions were running while csir_net had been idle for 8.5 hours.
    Refusing on their activity would mean never being able to audit anything.
    Cross-session activity is reported, not acted on.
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
            mine = next((x for x in rows if x.get("key") == SESSION_KEY), None)
            if mine is None:
                return True, (f"the console is up on {CONSOLE_PORT} but did not report a "
                              f"'{SESSION_KEY}' session; refusing rather than guessing")
            if mine.get("running"):
                return True, (f"the {SESSION_KEY} session is RUNNING; it writes this very "
                              f"file. Stop it from the console first")
            others = [x.get("key") for x in rows if x.get("running")]
        except Exception as e:
            return True, (f"the console is up on {CONSOLE_PORT} but /api/sessions could not "
                          f"be read ({e}); refusing rather than guessing")
    else:
        others = []

    if not db_path.exists():
        return False, "no state DB, and nothing claims the CSIR-NET session"

    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    now = time.time()
    books = config.SESSIONS[SESSION_KEY].books
    marks = ",".join("?" * len(books))
    row = cur.execute(
        f"SELECT MAX(l.ts) t FROM llm_calls l JOIN problems p USING (problem_id) "
        f"WHERE p.book IN ({marks})", books).fetchone()
    newest = row["t"] or 0
    if newest and now - newest < STALE_AFTER_S:
        con.close()
        return True, (f"a CSIR-NET llm_call landed {(now - newest) / 60:.0f} min ago; "
                      f"that session is running and may commit to this registry")
    rows = cur.execute(
        f"SELECT problem_id FROM problems WHERE book IN ({marks}) "
        "AND status IN ('ANNOTATING','CORRECTING','MERGING')", books).fetchall()
    stale = []
    for r in rows:
        last = cur.execute("SELECT MAX(ts) t FROM llm_calls WHERE problem_id = ?",
                           (r["problem_id"],)).fetchone()["t"] or 0
        if now - last < STALE_AFTER_S:
            con.close()
            return True, (f"{r['problem_id']} is mid-flight with activity "
                          f"{(now - last) / 60:.0f} min ago")
        stale.append((r["problem_id"], (now - last) / 3600))
    con.close()

    note = ""
    if others:
        note += ("; OTHER sessions are running (%s) -- they write their own registry "
                 "files, not this one" % ", ".join(sorted(others)))
    if stale:
        note += ("; stale mid-flight row(s) ignored: "
                 + ", ".join(f"{p} (last activity {h:.1f} h ago)" for p, h in stale))
    age = f"{(now - newest) / 3600:.1f} h" if newest else "never"
    return False, f"CSIR-NET is idle; its newest llm_call is {age} old{note}"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usage_counts() -> dict[str, int]:
    """How many saved CSIR-NET steps cite each id. Scoped to this exam: the
    other registries hold their own copies of ids like transitivity_of_equality
    and are not touched by this pass."""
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

    root = config.BASE_DIR / "type_annotations" / ANNOTATION_SCOPE
    if root.exists():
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
    out: list[tuple[str, str, str]] = []
    for survivor, absorbed in MERGE.items():
        for tid, why in absorbed:
            out.append(("MERGE", tid, f"-> `{survivor}` -- {why}"))
    for tid, spec in GENERALISE.items():
        if tid in th:
            out.append(("GENERALISE", tid, f"-> `{spec['new_id']}` -- {spec['why']}"))
    for tid, spec in DEMOTE.items():
        if tid in th:
            out.append(("DEMOTE_OPERATION", tid,
                        f"-> type `{spec['type_id']}` -- {spec['why']}"))
    for tid, spec in REPAIR.items():
        if tid in th:
            out.append(("REPAIR", tid, spec["why"]))
    for tid, why in REVERIFY_WHY.items():
        if tid in th:
            out.append(("REVERIFY", tid, why))
    return out


def apply_plan(registry: dict, stash_records: list) -> dict:
    th = registry["known_theorems"]
    ty = registry.setdefault("types", {})
    today = date.today().isoformat()

    # Snapshot BEFORE anything is touched: a merge survivor is mutated (its
    # `absorbed` list grows) before later steps stow it, so stowing from the
    # live dict would capture this audit's own annotations instead of the
    # pre-audit entry. "Verbatim" has to mean verbatim, or the stash is not a
    # reliable way back.
    pristine = {"known_theorems": copy.deepcopy(th), "types": copy.deepcopy(ty)}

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
                    f"created {today} by {AUDIT_TAG} to hold what its absorbed entries "
                    "each stated in part"),
            }
        elif survivor in th:
            stow("known_theorems", survivor, "MERGE_SURVIVOR",
                 "survivor widened to state what it absorbed; the pre-audit definition "
                 "is kept here", survivor)
            if survivor in VERIFICATION:
                th[survivor]["verification"] = VERIFICATION[survivor]
            th[survivor]["consolidation_note"] = (
                th[survivor].get("consolidation_note", "")
                + (" | " if th[survivor].get("consolidation_note") else "")
                + f"widened {today} by {AUDIT_TAG} to cover its absorbed entries")

        for tid, why in absorbed:
            # A dangling id (absolute_value_of_negative_real is cited by a saved
            # step and defined nowhere) is aliased even though there is nothing
            # to stow: the alias is what gives its step a verdict back.
            if tid in th:
                stow("known_theorems", tid, "MERGE", why, survivor)
                del th[tid]
            removed_for[tid] = f"merged into {survivor}: {why}"
            if survivor in th and not any(
                    (r.get("theorem_id") if isinstance(r, dict) else r) == tid
                    for r in th[survivor].get("absorbed", []) or []):
                th[survivor].setdefault("absorbed", []).append(
                    {"theorem_id": tid, "why": why})

    # --- 2. GENERALISE ----------------------------------------------------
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
            "absorbed": (old.get("absorbed", []) or [])
                        + [{"theorem_id": tid, "why": spec["why"]}],
            "generalised_from": tid,
            "consolidation_note": f"generalised {today} by {AUDIT_TAG} from {tid}",
        }
        del th[tid]

    # --- 3. DEMOTE_OPERATION ----------------------------------------------
    demotions = registry.setdefault("theorem_demotions", {})
    for tid, spec in DEMOTE.items():
        type_id = spec["type_id"]
        if type_id in NEW_TYPES and type_id not in ty:
            ty[type_id] = dict(
                NEW_TYPES[type_id],
                added_in=registry.get("mathtypes_version", "0.2.0-alpha"),
                source_problem=(th.get(tid) or {}).get("source_problem"),
                approved_by="human",
                depends_on=[],
                tags=["operation", "equality"],
                consolidation_note=(
                    f"written {today} by {AUDIT_TAG} to cover the demoted theorem {tid}"),
            )
        if tid not in th:
            continue
        stow("known_theorems", tid, "DEMOTE_OPERATION", spec["why"], type_id)
        removed_for[tid] = f"demoted to the type {type_id}: {spec['why']}"
        # The bridge verifier._verify_via_demoted_type reads. A demotion cannot
        # alias through `absorbed`, because the survivor is in the other
        # namespace -- without this the citing steps land as ERROR, which the
        # rubric calls "demoting into a hole".
        demotions[tid] = {"type_id": type_id, "why": spec["why"], "date": today}
        del th[tid]

    # --- 4. REPAIR (statement and/or body) --------------------------------
    for tid, spec in REPAIR.items():
        if tid not in th:
            continue
        stow("known_theorems", tid, "REPAIR", spec["why"], tid)
        for field in ("conditions", "conclusion", "domain"):
            if field in spec:
                th[tid][field] = spec[field]
        if tid in VERIFICATION:
            th[tid]["verification"] = VERIFICATION[tid]
        th[tid]["repair_note"] = f"{today} {AUDIT_TAG}: {spec['why']}"

    # --- 5. REVERIFY ------------------------------------------------------
    for tid, why in REVERIFY_WHY.items():
        if tid not in th or tid not in VERIFICATION:
            continue
        if not any(r["id"] == tid and r["namespace"] == "known_theorems"
                   for r in stash_records):
            stow("known_theorems", tid, "REVERIFY", why, tid)
        th[tid]["verification"] = VERIFICATION[tid]
        th[tid]["repair_note"] = f"{today} {AUDIT_TAG}: {why}"

    # --- 6. bookkeeping ---------------------------------------------------
    registry["registry_generation"] = registry.get("registry_generation", 1) + 1
    registry["last_updated"] = today
    tc = registry.setdefault("theorem_consolidation", {})
    tc.setdefault("history", [])
    tc["history"].append({
        "date": today,
        "audit": AUDIT,
        "removed": removed_for,
        "note": (
            "First registry-level audit of CSIR-NET. Nothing removed outright: every "
            "entry touched survives, merged into a general statement, generalised, or "
            "demoted to a type WRITTEN in the same pass. The mechanical defects earlier "
            "passes chased were already gone (0 claim-blind, 0 dead, 0 verb-initial). "
            "What this pass found was eight claim gates that pass the claim's own "
            "negation -- including two where the positive substring sits inside a LONGER "
            "WORD ('estimable' in 'inestimable') -- one soundness hole where a condition "
            "key rewrote the body's own computed value before comparing it with the claim "
            "(side_relations='5=99' certified a false residue), and four saved steps "
            "losing their verdicts to reserved SymPy names (sympify('(A - I)**2') gives "
            "the ImaginaryUnit, sympify('trace(A**2)') gives Trace, which raises) and to "
            "a condition key spelled two ways by one model in one turn "
            "(derivative_equation vs derivative_expr). It also found that a prose gate is "
            "SELF-PROPAGATING: registry_io.theorem_input_names advertises every "
            "identifier-shaped string literal as a candidate condition key, so 'converg' "
            "and 'diverg' entered the advertised contract and the annotator supplied "
            "them."),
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
        print("registries/csir_net.json is rewritten wholesale on every merge, so a "
              "concurrent commit would clobber this surgery or be clobbered by it.")
        return 2
    print(f"pipeline check: {detail}")

    registry = registry_io.load_registry(REGISTRY_PATH)
    before_th = len(registry.get("known_theorems", {}))
    before_ty = len(registry.get("types", {}))
    uses = usage_counts()

    by_kind: dict[str, list] = {}
    for kind, tid, why in plan(registry):
        by_kind.setdefault(kind, []).append((tid, why))

    for kind in ["MERGE", "GENERALISE", "DEMOTE_OPERATION", "REPAIR", "REVERIFY", "STASH"]:
        rows = by_kind.get(kind, [])
        if not rows:
            continue
        print(f"\n{kind}  ({len(rows)})")
        for tid, why in rows:
            u = uses.get(tid, 0)
            tag = f"  [{u} saved CSIR step{'s' if u != 1 else ''}]" if u else "  [unused]"
            print(f"  - {tid}{tag}\n      {why}")

    leaving = set()
    for _survivor, absorbed in MERGE.items():
        leaving |= {t for t, _ in absorbed}
    leaving |= set(GENERALISE) | set(DEMOTE)
    dangling = sorted(((t, uses.get(t, 0)) for t in leaving), key=lambda kv: -kv[1])
    total = sum(n for _, n in dangling)
    print(f"\nBLAST RADIUS: {total} saved CSIR step(s) cite an id this pass retires.")
    for t, n in dangling:
        if n:
            how = "theorem_demotions" if t in DEMOTE else "`absorbed`"
            print(f"  {n:3d}  {t}   (resolves through {how})")
    print("  Every one of these still verifies: merges record the old id in the survivor's "
          "`absorbed` list (verifier.resolve_theorem_alias follows it), and demotions are "
          "bridged by `theorem_demotions` (verifier._verify_via_demoted_type).")

    sim_records: list = []
    sim = apply_plan(copy.deepcopy(registry), sim_records)
    print(f"\ntheorems: {before_th} -> {len(sim['known_theorems'])}")
    print(f"types:    {before_ty} -> {len(sim.get('types', {}))}")
    print(f"stash:    {len(sim_records)} entr{'y' if len(sim_records) == 1 else 'ies'} "
          f"stowed verbatim")

    if not args.apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    before_digest = _digest(REGISTRY_PATH)
    # A `.bak.<int(time.time())>` name collides when the script runs twice in
    # the same second -- the second run then overwrites the first run's backup
    # with post-first-run content and the true pre-audit state is gone. Name the
    # backup for what it is, and never clobber an existing one.
    backup = Path(str(REGISTRY_PATH) + ".bak.pre-audit-csir-v1")
    if backup.exists():
        print(f"REFUSING: {backup.name} already exists, so this registry has already been "
              f"audited by this pass. Restore from it first if you mean to re-run.")
        return 4
    shutil.copy2(REGISTRY_PATH, backup)

    records: list = []
    registry = apply_plan(registry, records)

    if _digest(REGISTRY_PATH) != before_digest:
        print("ABORTED: the registry changed underneath this run -- something committed to "
              "it while the plan was being applied. Nothing written.")
        return 3

    stash = (config.load_json(config.REGISTRY_STASH_PATH)
             if config.REGISTRY_STASH_PATH.exists() else
             {"reason": "entries merged, demoted, generalised, repaired or removed by a "
                        "registry audit; kept so no decision here is irreversible",
              "restore_by": "merge an entry's `definition` back under the registry's "
                            "`types` / `known_theorems` -- the definitions here are "
                            "verbatim and complete, including entries that survive in "
                            "modified form",
              "stashed": []})
    # registry_stash.json is SHARED by every exam's audit and by
    # drain_verify_method_staging, each of which does load-mutate-save on the
    # whole file, so a batch written here is lost if any of them held an older
    # copy in memory -- which happened to the TMUA batch on 2026-09-17. The
    # authoritative copy is a sidecar named for THIS registry, which nothing
    # else writes; the shared file gets the same batch and the append is read
    # back to confirm it landed.
    sidecar = Path(str(REGISTRY_PATH).replace(".json", ".stash.audit-csir-v1.json"))
    config.save_json_atomic(sidecar, records)

    stash["stashed"].append({
        "date": date.today().isoformat(),
        "audit": AUDIT,
        "registry": "registries/csir_net.json",
        "session": SESSION_KEY,
        "registry_generation_before": registry.get("registry_generation", 1) - 1,
        "also_at": sidecar.name,
        "entries": records,
    })
    config.save_json_atomic(config.REGISTRY_STASH_PATH, stash)
    registry_io.save_registry(registry, REGISTRY_PATH)

    landed = any(b.get("audit", "").endswith("audit_registry_csir_v1.py")
                 for b in config.load_json(config.REGISTRY_STASH_PATH).get("stashed", []))
    print(f"\nwritten. registry backup: {backup.name}")
    print(f"stash sidecar: {sidecar.name} ({len(records)} entries, authoritative)")
    print(f"stash: {config.REGISTRY_STASH_PATH.name} (+{len(records)} entries) "
          f"-- append confirmed: {landed}")
    if not landed:
        print("  WARNING: the shared stash does not contain this batch -- another tool "
              "clobbered it. The sidecar above is complete; re-append from it.")
    print(f"registry now: {len(registry.get('types', {}))} types, "
          f"{len(registry['known_theorems'])} theorems "
          f"(generation {registry['registry_generation']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
