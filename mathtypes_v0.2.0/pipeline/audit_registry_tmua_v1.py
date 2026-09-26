"""First registry-level audit of Oxford TMUA: merge, generalise, demote, repair, reverify.

Precedents on the JEE registry: `consolidate_theorem_strata.py` (2026-09-14)
restratified the theorem namespace, `audit_registry_v2.py` (2026-09-15) merged
and repaired, `audit_registry_v3.py` (2026-09-16) merged and generalised. TMUA
has never had this pass. Its 59 theorems inherit the 2026-09-15 survivors via
`split_registries.py`, but everything added since -- the `train_tmua_*` entries
-- has only ever been seen one problem at a time, which is precisely the scope
at which the defects below are invisible.

Same precedence rule as every pass before it:

    MERGE first, DEMOTE second, remove only as a last resort.

Nothing is removed outright. Every entry this pass touches survives: merged
into a general statement, generalised in place, or demoted to a type that is
WRITTEN here rather than assumed. Every one of them -- including the entries
that survive in modified form -- is written verbatim to `registry_stash.json`
first, appended as a third batch beside the 2026-09-15 and 2026-09-16 ones.

What the mechanical sweep found, measured rather than assumed: 0 claim-blind
bodies, 0 dead bodies, 0 sampling-based sign checks, 0 tautologies. The defects
earlier passes chased are gone from this registry. What it found instead:

  * Nine entries are the same theorem as another entry, in a different
    vocabulary (transitivity of =, of <=, and their memberwise addition),
    coordinate system (perpendicularity by slopes and by direction vectors),
    or branch (cos on (0, pi) and a**x are both strict monotonicity).

  * Six entries hold the branch one problem needed, and three of them DOCUMENT
    the case they then refuse to cover -- `quadratic_vertex_form_minimum` says
    "for a < 0 the vertex is a maximum" in its conditions and then asserts
    `A > 0` in its body. That is the `definite_integral_linearity_split` defect
    audit_registry_v3 found on the JEE side, recurring here.

  * Five claim gates pass the claim's own NEGATION. Executed, not read:
        'there is no root in the interval'       -> intermediate_value_theorem
        'f(x)=0 holds more than once'            -> strictly_monotone_..._root
        'the quadratic is positive between ...'  -> quadratic_negative_between_roots
        'f is not integer-valued'                -> integer_valued_from_...
        'the conditional is not false'           -> counterexample_refutes_conditional
    all PASS today.

  * THREE ENTRIES HAVE NEVER VERIFIED A CORRECT INSTANCE. `intermediate_value_theorem`,
    `monotone_function_inequality_direction` and `strictly_monotone_function_at_most_one_root`
    each build `Symbol(name, real=True)` and then `sympify()` the expression
    separately. Those are DIFFERENT symbols, so `diff()` returns 0 and `subs()`
    silently does nothing:

        >>> f = sympify('2**x + x'); xr = Symbol('x', real=True)
        >>> f.subs(xr, -1)
        2**x + x                      # substitution did nothing
        >>> diff(sympify('x**2'), xr)
        0                             # derivative silently zero

    All five saved steps citing those three entries FAIL today, on correct
    mathematics. `sign_constancy_of_continuous_function` alone got this right,
    with a `_real()` helper; the `_S()` parser in the PRELUDE below makes that
    the default for every body this pass authors.

    python -m pipeline.audit_registry_tmua_v1              # dry run, writes nothing
    python -m pipeline.audit_registry_tmua_v1 --apply      # backs up, then writes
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
SESSION_KEY = "oxford_tmua"
REGISTRY_PATH = config.SESSION_REGISTRY_PATHS[SESSION_KEY]
ANNOTATION_SCOPE = "oxford_tmua"

# ── shared parsing preamble ───────────────────────────────────────────────
# `_S` is the one that matters. Every expression AND every variable goes
# through a symbol table where the symbols are real, so `diff` and `subs`
# see the same objects. Three entries in this registry had never verified a
# correct instance for want of exactly this.
#
# `_get` / `_flag` read a condition under any of its historical spellings,
# which is what lets a merged survivor accept the condition shapes its
# absorbed entries used -- the alias resolves the NAME, but the saved step
# still passes the old KEYS.
PRELUDE = r"""
def _real(e):
    try:
        return e.subs({s: sympy.Symbol(s.name, real=True) for s in e.free_symbols})
    except Exception:
        return e
def _S(t):
    return _real(sympy.sympify(str(t).replace('^', '**')))
def _num(t):
    s = str(t).strip()
    if s in ('-oo', '-inf', '-infinity'):
        return -sympy.oo
    if s in ('oo', 'inf', 'infinity'):
        return sympy.oo
    return _S(s)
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
              lambda z: sympy.simplify(sympy.trigsimp(z)),
              lambda z: sympy.simplify(sympy.expand_log(z, force=True)),
              lambda z: sympy.simplify(sympy.powsimp(z, force=True)),
              lambda z: sympy.simplify(sympy.powdenest(z, force=True))):
        try:
            if f(d) == 0:
                return True
        except Exception:
            continue
    return False
def _zs(a, b=0):
    # STRICT zero test. `_z` above tries expand_log/powsimp/powdenest with
    # force=True, which ASSUMES positivity -- sound where positivity is the
    # asserted hypothesis (the logarithm laws), unsound where the sign is the
    # very thing being decided. force=True rewrites Abs(c) to c, which would
    # make sqrt(c**2) = c pass for a c asserted NEGATIVE.
    d = a - b
    try:
        if d == 0:
            return True
    except Exception:
        return False
    for f in (sympy.simplify, lambda z: sympy.simplify(sympy.expand(z))):
        try:
            if f(d) == 0:
                return True
        except Exception:
            continue
    return False
def _relraw(s):
    # Split the relation on its operator and parse each side separately, so a
    # claim SymPy can decide is not collapsed before it can be checked:
    # sympify('(2*a)**2 >= 0') with a real folds to BooleanTrue, and there is
    # then no relational left to compare against the entry's target.
    t = str(s).replace('^', '**').strip()
    for op in ('>=', '<=', '>', '<'):
        if op in t:
            l, _sep, r = t.partition(op)
            L, R = _S(l), _S(r)
            if op == '<':
                return (R, L, '>')
            if op == '<=':
                return (R, L, '>=')
            return (L, R, op)
    assert False, 'expected an inequality, got %r' % (s,)
def _solset(b, v):
    # solveset cannot take an And/Or (it raises "not a valid SymPy
    # expression"), so conjunctions intersect and disjunctions union.
    if isinstance(b, sympy.Or):
        s = _solset(b.args[0], v)
        for a in b.args[1:]:
            s = sympy.Union(s, _solset(a, v))
        return s
    if isinstance(b, sympy.And):
        s = _solset(b.args[0], v)
        for a in b.args[1:]:
            s = s.intersect(_solset(a, v))
        return s
    return sympy.solveset(b, v, sympy.S.Reals)
def _eq(s):
    t = str(s).replace('^', '**').strip()
    if t.startswith('Eq('):
        e = _real(sympy.sympify(t))
        assert isinstance(e, sympy.Equality), 'expected an equation, got %r' % (s,)
        return e
    assert '<' not in t and '>' not in t, 'expected an equation, got the inequality %r' % (s,)
    assert '=' in t, 'expected an equation, got %r' % (s,)
    l, _sep, r = t.partition('=')
    return sympy.Eq(_S(l), _S(r), evaluate=False)
def _rel(s):
    e = _real(sympy.sympify(str(s).replace('^', '**').strip()))
    assert isinstance(e, sympy.core.relational.Relational), \
        'expected an inequality, got %r' % (s,)
    return e
def _norm(r):
    # every inequality normalised to the '>' / '>=' direction, so premises
    # written either way round combine without case analysis
    if isinstance(r, sympy.StrictLessThan):
        return (r.rhs, r.lhs, '>')
    if isinstance(r, sympy.LessThan):
        return (r.rhs, r.lhs, '>=')
    if isinstance(r, sympy.StrictGreaterThan):
        return (r.lhs, r.rhs, '>')
    if isinstance(r, sympy.GreaterThan):
        return (r.lhs, r.rhs, '>=')
    assert False, 'expected an inequality, got %r' % (r,)
def _monotone_sense(d, x, I):
    # 'inc' / 'dec' / None, plus whether the derivative's zero set still has
    # to be checked. A derivative certified STRICTLY signed everywhere cannot
    # vanish, so that check is only needed on the solveset route.
    if d.is_positive is True:
        return 'inc', False
    if d.is_negative is True:
        return 'dec', False
    try:
        if sympy.solveset(d < 0, x, domain=I) == sympy.S.EmptySet:
            return 'inc', True
        if sympy.solveset(d > 0, x, domain=I) == sympy.S.EmptySet:
            return 'dec', True
    except Exception:
        pass
    try:
        if sympy.solve_univariate_inequality(d > 0, x, relational=False, domain=I) == I:
            return 'inc', True
        if sympy.solve_univariate_inequality(d < 0, x, relational=False, domain=I) == I:
            return 'dec', True
    except Exception:
        pass
    return None, True
"""


# Which helper each helper needs. Used to emit the transitive closure only.
_HELPER_DEPS = {
    "_real": (), "_S": ("_real",), "_num": ("_S",), "_get": (), "_flag": ("_get",),
    "_z": (), "_zs": (), "_relraw": ("_S",), "_solset": (), "_eq": ("_S", "_real"),
    "_rel": ("_real",), "_norm": (), "_monotone_sense": (),
}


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

    Every `verification` body is pasted into the REVIEW prompt in full, and
    the theorem block is pasted on every call forever -- so a prelude shipped
    whole with each body is paid whole with each body. Measured on this pass:
    13 authored bodies x 5310 chars of prelude = 69,030 chars, 67% of their
    combined size, for helpers most of them do not call. The same finding as
    the 2026-09-17 Brazil ITA/IME audit, which hit it first.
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
# 1. MERGE -- highest precedence. The survivor keeps the GENERAL statement.
# ══════════════════════════════════════════════════════════════════════════
MERGE = {
    "cubic_root_count_by_stationary_values": [
        ("cubic_one_real_root_by_stationary_values",
         "The survivor's own conclusion field already announced 'This merges and "
         "replaces the former cubic_one_real_root_by_stationary_values' -- but it "
         "carried no `absorbed` list, which is the only field resolve_theorem_alias "
         "reads, and the predecessor was never removed. Both ran live. The survivor's "
         "body handles the Or form (1 root) AND the And form (3 roots); the absorbed "
         "entry handles only the Or form, a strict subset. The survivor also dropped "
         "the absorbed entry's correct boundary statement -- a local extremum value of "
         "exactly 0 gives exactly TWO distinct real roots, which is why the "
         "inequalities must be strict -- and it is restored here."),
    ],
    "perpendicular_lines_criterion": [
        ("perpendicular_lines_direction_vector_dot_product",
         "One theorem in two coordinate systems. The vector form is the general one: "
         "d1 . d2 = 0 covers vertical lines, which the slope form has to exclude by "
         "hypothesis. The survivor states the chain -- perpendicular <=> d1 . d2 = 0 "
         "<=> m1*m2 = -1 where both slopes exist, hence m_perp = -1/m1 -- and takes "
         "either input shape."),
        ("perpendicular_lines_slope_product",
         "The slope reading of the same criterion, with its extra non-vertical and "
         "m1 != 0 hypotheses, which exist only because that coordinate system cannot "
         "express a vertical line."),
    ],
    "strictly_monotone_order_equivalence": [
        ("monotone_function_inequality_direction",
         "The survivor renames and widens this entry: a strictly monotone f on an "
         "interval is an order isomorphism onto its image, so s < t <=> f(s) < f(t) "
         "(increasing) or <=> f(s) > f(t) (decreasing). Stating it as an EQUIVALENCE "
         "rather than a one-way implication is what lets the same entry invert a bound "
         "on f(x) into a bound on x, which is what both absorbed entries did. The old "
         "body also never verified anything: it built Symbol(var, real=True) separately "
         "from sympify(function_expr), so diff() returned 0 and both saved steps FAILED "
         "with 'derivative vanishes on a subinterval' on correct mathematics."),
        ("base_gt_one_monotone_order_equivalence",
         "This is the survivor at f = a**x (and its inverse log_a). Its base_gt_one "
         "hypothesis exists only because the general statement handles 0 < a < 1 by "
         "reversing the direction; the survivor does, so the case split is an input, "
         "not a separate theorem."),
        ("cos_strictly_decreasing_on_zero_pi",
         "This is the survivor at f = cos on (0, pi). Its body literally asserted "
         "`lo == 0 and hi == pi` and then never used monotonicity at all -- it solved "
         "both the premise and the claim on that fixed interval and compared solution "
         "sets. An entry that hard-codes a numeric interval is fitted to one problem; "
         "the property that interval has is that cos is strictly monotone on it, and "
         "the survivor hypothesises THAT, certifying it from the derivative's sign set."),
    ],
    "order_relation_combination": [
        ("transitivity_of_equality",
         "One fact about an ordered field, registered four times. Chaining two "
         "relations through a shared middle term IS memberwise addition followed by "
         "cancelling the shared term, and equality is the symmetric, non-strict case: "
         "A = B and B = C give A = C. audit_registry_v3 already merged the two "
         "inequality readings into `inequality_combination` on exactly this reasoning; "
         "these are the same fold with one or both premises an equality."),
        ("transitivity_of_equality_and_inequality",
         "A = B with B > C giving A > C is the mixed chaining case -- substituting "
         "equals into a relation. Same fact, third vocabulary."),
        ("transitivity_of_inequality",
         "x > y and y > z giving x > z is the chaining case with both premises "
         "inequalities."),
        ("addition_of_inequalities",
         "u > v and w > z giving u + w > v + z is the memberwise addition that the "
         "three chaining readings are all a cancellation of. One strictness rule now "
         "governs all four: the conclusion is strict iff at least one premise is."),
    ],
    "intermediate_value_theorem": [
        ("sign_constancy_of_continuous_function",
         "Sign constancy is the intermediate value theorem's contrapositive: a "
         "continuous f taking both signs on [a, b] has a zero in (a, b), so a "
         "continuous f vanishing nowhere in (a, b) keeps the sign of f(c) throughout. "
         "Same hypothesis family -- continuity on a closed interval, certified with "
         "continuous_domain in both bodies -- with the conclusion split between the "
         "existence and the non-existence of a sign change. The absorbed body was the "
         "better of the two (it SOLVES for the zero set rather than trusting a flag), "
         "so the survivor keeps its code path for that branch."),
    ],
    "real_product_sign_rule": [
        ("product_nonnegative_iff_same_sign",
         "The survivor renames and widens this entry to the sign rule for a product of "
         "two reals. The merge also REPAIRS it: its conditions said 'Real-valued "
         "expressions a and b' but nothing asserted or checked reality, and over the "
         "complexes the statement is meaningless. Its body also compared claims with "
         "structural == on relationals and hand-special-cased b*a >= 0 beside a*b >= 0, "
         "so 2*a*b/2 >= 0 was rejected by an entry that should accept it; the survivor "
         "compares symbolically."),
        ("square_of_real_nonnegative",
         "t**2 >= 0 is the b = a case: a real number trivially has the same sign as "
         "itself. This entry is where the reality hypothesis was stated and checked "
         "properly (real = True plus an is_real certificate), and the survivor inherits "
         "that -- which is what fixes the absorbed sibling above."),
    ],
}

# Survivors that do not exist yet and are WRITTEN here, not assumed.
NEW_SURVIVORS = {
    "perpendicular_lines_criterion": {
        "domain": "coordinate_geometry",
        "conditions": (
            "Two lines, given EITHER by nonzero direction vectors ('direction1', "
            "'direction2', as coordinate lists) or by their slopes ('m1' and, where "
            "known, 'm2'). Nonzeroness of both direction vectors is essential. Where "
            "only 'm1' is given, perpendicularity is the HYPOTHESIS and must be asserted "
            "('perpendicular' = True); it can fail, and for non-perpendicular lines the "
            "product of slopes is not -1. The slope form additionally needs both lines "
            "non-vertical (so both slopes exist) and m1 != 0, since the perpendicular to "
            "a horizontal line is vertical and has no slope -- the vector form needs "
            "neither, which is why it is the general one."),
        "conclusion": (
            "Two lines are perpendicular exactly when their direction vectors are "
            "orthogonal, d1 . d2 = 0; equivalently, where both slopes exist, exactly "
            "when m1*m2 = -1. Hence the slope perpendicular to m1 is m_perp = -1/m1. "
            "A claimed equation must give that value on one of its sides; a claim in "
            "prose must agree with the vanishing of the dot product, and a denial "
            "('not perpendicular') verifies exactly when the dot product is nonzero."),
    },
    "strictly_monotone_order_equivalence": {
        "domain": "algebra",
        "conditions": (
            "A function f on an interval I, supplied as 'function_expr' with "
            "'interval_lower' / 'interval_upper' (either may be infinite), or as an "
            "exponential 'base' a (f = a**x, I = R), or as a 'cos_inequality' (f = cos "
            "on the stated interval). STRICT monotonicity on I is the hypothesis and it "
            "can fail: it is certified from the derivative's sign SET on the interval, "
            "never sampled, and a derivative vanishing on a subinterval is rejected "
            "(isolated zeros are tolerated, as for x**3 on R). Where the sign cannot be "
            "decided symbolically -- an abstract base a with only a > 1 known -- the "
            "'decreasing' / 'base_gt_one' flag supplies it, and where the sign CAN be "
            "decided the flag is checked against it rather than believed. For the "
            "forward reading, both sides of the input 'inequality' must lie in I "
            "('sides_in_interval' = True); this is essential, since x |-> x**2 preserves "
            "order on (0, oo) and reverses it on (-oo, 0)."),
        "conclusion": (
            "A strictly monotone f is an order isomorphism onto its image: for s, t in "
            "I, s < t <=> f(s) < f(t) when f is increasing and s < t <=> f(s) > f(t) "
            "when f is decreasing. Because it is an EQUIVALENCE it reads both ways. "
            "Forwards it transports an inequality through f -- B > b > 0 hence B**2 > "
            "b**2, and B**2 > b**2 hence c - B**2 < c - b**2. Backwards it INVERTS a "
            "bound on f(x) into a bound on x -- cos(t) < c with t in (0, pi) hence "
            "t > acos(c), and u > v <=> a**u > a**v for a > 1, which is the same "
            "statement for the exponential and, read through its inverse, for the "
            "logarithm."),
    },
    "order_relation_combination": {
        "domain": "algebra",
        "conditions": (
            "Two premises over an ordered field, each an equality or an inequality, "
            "supplied under any of the historical key pairs: 'eq1'/'eq2', 'ineq1'/'ineq2', "
            "'eq'/'ineq', or 'premise1'/'premise2'. Inequalities are normalised to the "
            "'>' / '>=' direction before use, so premises written either way round are "
            "accepted. For the CHAINING reading the two premises must share a middle "
            "term -- that is the hypothesis, and it can fail; an equality may be read in "
            "either direction, an inequality only in its normalised one. For the "
            "ADDITION reading the two premises must run in the same direction; premises "
            "in opposite directions are not combinable."),
        "conclusion": (
            "Relations compose through a shared middle term, and same-direction "
            "relations add memberwise. A = B with B = C gives A = C; A = B with B > C "
            "gives A > C; x > y with y > z gives x > z; and u > v with w > z gives "
            "u + w > v + z, of which the three chaining readings are that addition "
            "followed by cancelling the shared term. ONE strictness rule governs all "
            "four: the conclusion is strict exactly when at least one premise is, so "
            "two non-strict premises cannot give a strict conclusion and a claim that "
            "they do is rejected. Two equality premises give an equality, which may be "
            "claimed in either order."),
    },
    "real_product_sign_rule": {
        "domain": "algebra",
        "conditions": (
            "Two REAL expressions 'a' and 'b', or a single real expression 'expr' for "
            "the square case (asserted via 'real' = True). Reality is essential and is "
            "checked: for t = I, t**2 = -1 is not nonnegative, and over the complexes "
            "there is no sign to speak of."),
        "conclusion": (
            "For real a and b, a*b >= 0 holds exactly when (a >= 0 and b >= 0) or "
            "(a <= 0 and b <= 0) -- the product of two reals is nonnegative exactly "
            "when they share a sign. The square is the b = a case, since a real number "
            "trivially has the same sign as itself: t**2 >= 0 for every real t, and any "
            "nonnegative multiple of a real square is nonnegative by scaling. The claim "
            "may be the full equivalence (written with '<=>') or the square inequality; "
            "both are non-strict, because the product vanishes when either factor does."),
    },
}


# ══════════════════════════════════════════════════════════════════════════
# 2. GENERALISE -- replace a problem-specific entry with what it instantiates
# ══════════════════════════════════════════════════════════════════════════
GENERALISE = {
    "sqrt_of_square_of_negative": {
        "new_id": "sqrt_of_square_is_absolute_value",
        "domain": "algebra",
        "why": (
            "The entry held ONE BRANCH of sqrt(t**2) = |t|, the t < 0 one, because one "
            "problem needed that branch -- and its own conditions field spells out the "
            "positive branch it then declines to cover. The parent identity is true for "
            "every real t and has both branches as its cases."),
        "conditions": (
            "A REAL expression t (key 'variable' or 'expr'). Where a branch is claimed "
            "rather than the identity itself, the SIGN of t is the hypothesis and can "
            "fail: 'negative' = True (or a t SymPy knows is nonpositive) licenses the "
            "-t branch, and 'positive' / 'nonnegative' licenses the +t branch. At t = 0 "
            "both branches agree."),
        "conclusion": (
            "sqrt(t**2) = |t| for every real t. The two branches are its cases: |t| = t "
            "for t >= 0 and |t| = -t for t <= 0, so the sign of t decides which one may "
            "be claimed. A claim of |t| itself needs no sign hypothesis; a claim of -t "
            "needs t <= 0, and of +t needs t >= 0."),
    },
    "quadratic_negative_between_roots": {
        "new_id": "quadratic_sign_by_roots",
        "domain": "algebra",
        "why": (
            "The entry covered only a > 0 and only the 'negative between the roots' "
            "branch -- the single cell of the sign table one problem asked about. The "
            "fact is the whole sign pattern. Its claim gate was also `'between' in claim "
            "or '<' in claim`, which accepts 'the quadratic is POSITIVE between the "
            "roots' -- the claim's own negation -- and never checked WHICH roots."),
        "conditions": (
            "A quadratic, given as 'quadratic' (or 'quadratic_expr') in a 'variable', or "
            "reconstructed from a 'leading_coeff' a and the two roots. Two DISTINCT real "
            "roots 'root1', 'root2' -- distinctness is essential, since with a repeated "
            "root the quadratic never changes sign -- and a leading coefficient whose "
            "SIGN is known and nonzero: a = 0 leaves a linear expression with no "
            "between-the-roots region, and the sign of a is what decides which region is "
            "negative. Where 'claimed_lower' / 'claimed_upper' are supplied they are "
            "checked to BE the two roots rather than believed."),
        "conclusion": (
            "a*q(x) < 0 exactly on the open interval between the roots, a*q(x) > 0 "
            "strictly outside the closed interval, and q = 0 at the roots. So for a > 0 "
            "the quadratic is negative between the roots and positive outside, and for "
            "a < 0 it is the other way round -- which is the case the predecessor "
            "excluded. A claim stated symbolically is checked by comparing SOLUTION "
            "SETS; a claim in prose must name both the region and the correct sign, and "
            "the opposite sign word is rejected."),
    },
    "quadratic_vertex_form_minimum": {
        "new_id": "quadratic_vertex_extremum",
        "domain": "algebra",
        "why": (
            "The entry's conditions field says 'for a < 0 the vertex is a maximum' and "
            "its body then asserts a > 0: it documents the mathematics it rejects. That "
            "is the defect audit_registry_v3 found in definite_integral_linearity_split, "
            "recurring. The vertex is an extremum for every a != 0; only WHICH kind "
            "depends on the sign."),
        "conditions": (
            "A real 'variable', an expression 'quadratic_expr' equal to "
            "a*(variable - h)**2 + k, and the vertex parameters 'a', 'h', 'k' (h and k "
            "are completed from the expression when omitted). a != 0 is essential -- "
            "with a = 0 the expression is constant and has no vertex -- and the SIGN of "
            "a is the hypothesis that decides the two cases; it must be known."),
        "conclusion": (
            "a*(variable - h)**2 + k attains its unique global extremum over the reals "
            "at variable = h, with extreme value k: a MINIMUM when a > 0 and a MAXIMUM "
            "when a < 0. The claim may state the extremiser (variable = h) or the "
            "extreme value (k); where it names the kind of extremum in words, that name "
            "is checked against the sign of a."),
    },
    "log_quotient_rule": {
        "new_id": "logarithm_laws",
        "domain": "algebra",
        "why": (
            "Halves of one operator property, the same pattern as "
            "definite_integral_linearity_split and integral_constant_multiple on the JEE "
            "side. Registering the quotient rule alone leaves the product and power "
            "rules unregistered and invites a log_product_rule to be proposed six "
            "problems later; stating all of them leaves nowhere for it to land."),
        "conditions": (
            "A base b with b > 0 and b != 1 (key 'base'), and logarithm arguments that "
            "are positive. Positivity of every argument is essential: over the reals log "
            "is undefined at a non-positive argument, and SymPy's complex log otherwise "
            "lets the identity appear to hold where the real statement is meaningless. "
            "Only what is DEFINITIVELY non-positive is rejected -- for a bare symbol "
            "SymPy returns no verdict, and writing log(x) already presupposes x > 0, so "
            "positivity stays a STATED hypothesis for symbolic arguments and a CHECKED "
            "one for concrete values."),
        "conclusion": (
            "The logarithm turns multiplication into addition: log_b(u*v) = log_b(u) + "
            "log_b(v), log_b(u/v) = log_b(u) - log_b(v), log_b(u**p) = p*log_b(u), and "
            "change of base log_b(u) = log_c(u)/log_c(b). These are one law read four "
            "ways, not four facts. Any claimed equation that follows from them is "
            "verified symbolically; a claim whose two sides are syntactically identical "
            "applies no law and is rejected."),
    },
    "parabola_focal_distance_parametric": {
        "new_id": "parabola_focal_distance",
        "domain": "geometry",
        "why": (
            "The entry was restricted to the parametrisation the source problem used. "
            "The focal distance is a property of the POINT, not of how it was named."),
        "conditions": (
            "A parabola y**2 = 4*a*x with a != 0 (key 'a'), and a point on it given "
            "either by its parameter 't' -- the point (a*t**2, 2*a*t) -- or directly as "
            "a 'point' coordinate pair, in which case it is CHECKED to lie on the "
            "parabola rather than believed."),
        "conclusion": (
            "By the focus-directrix definition the focal distance of a point (x0, y0) on "
            "y**2 = 4*a*x equals its distance to the directrix x = -a, namely |x0 + a|. "
            "The classical parametric formula |a|*(1 + t**2) is the x0 = a*t**2 instance "
            "of it, not a separate fact."),
    },
}

# Restated in place -- same id, more general statement.
RESTATE = {
    "intermediate_value_theorem": {
        "domain": "calculus",
        "why": (
            "Named for the intermediate value theorem but stating only Bolzano's root "
            "theorem, the f(a)*f(b) < 0 case -- the same defect audit_registry_v3 "
            "repaired on the JEE copy, and repaired identically here so the two "
            "registries do not drift. The general statement has the root case as its "
            "target_value = 0 instance and costs nothing to check. The claim gate also "
            "accepted 'there is no root in the interval', because that string contains "
            "'root'; and the body built Symbol(variable, real=True) separately from "
            "sympify(function_expr), so f.subs() did nothing and the one saved step "
            "citing it FAILED on a correct value."),
        "conditions": (
            "A function f ('function_expr') in a 'variable', continuous on the CLOSED "
            "interval [interval_lower, interval_upper] -- continuity is certified with "
            "continuous_domain, not taken on a flag's word -- and a 'target_value' v "
            "lying STRICTLY between f(a) and f(b). Omitting target_value means v = 0, "
            "which is the root case and is exactly the condition f(a)*f(b) < 0. Where "
            "'value_at_lower' / 'value_at_upper' are supplied they are checked against f "
            "rather than believed. For the SIGN-CONSTANCY reading (absorbed from "
            "sign_constancy_of_continuous_function) supply a 'test_point' c in the "
            "interval with f(c) != 0; f is then required to vanish nowhere in the OPEN "
            "interval, which is solved for, not sampled."),
        "conclusion": (
            "There exists r in the OPEN interval with f(r) = v. The theorem gives "
            "EXISTENCE only -- not uniqueness, not a method of location, and never "
            "non-existence; claims of uniqueness or of no solution are rejected. The "
            "v = 0 case is Bolzano's theorem. Read contrapositively it is sign "
            "constancy: since a continuous function changes sign only by passing through "
            "zero, a continuous f that vanishes nowhere in the open interval keeps the "
            "sign of f(c) on the whole interval -- f >= 0 when f(c) > 0 and f <= 0 when "
            "f(c) < 0, non-strict because f may still vanish at an endpoint."),
    },
    "cubic_root_count_by_stationary_values": {
        "domain": "algebra",
        "why": (
            "Restores the boundary case the absorbed predecessor stated and this entry "
            "dropped, which is the whole reason its inequalities are strict."),
        "conditions": (
            "A cubic 'function_expr' f in 'variable' (degree exactly 3, so the leading "
            "coefficient is nonzero) whose derivative has two DISTINCT real roots, "
            "giving exactly one local maximum and one local minimum; 'local_max_value' "
            "and 'local_min_value' are the values of f there, and which is which is "
            "verified by checking local_max_value > local_min_value, universally true "
            "for a cubic with two distinct stationary points. The two-distinct-real-roots "
            "hypothesis can fail: a cubic whose derivative has no real root is strictly "
            "monotone and has exactly one real root unconditionally, so this criterion "
            "does not apply to it."),
        "conclusion": (
            "The number of real roots of f(x) = 0 is decided by the signs of the two "
            "stationary values: THREE distinct real roots when local_max_value > 0 and "
            "local_min_value < 0; ONE when local_max_value < 0 or local_min_value > 0. "
            "The strict inequalities are essential, and the boundary is the reason: when "
            "local_max_value = 0 or local_min_value = 0 the graph is tangent to the axis "
            "there and f has exactly TWO distinct real roots. The claimed conclusion "
            "must be the corresponding strict inequalities -- a conjunction for three "
            "roots, a disjunction for one -- each disjunct possibly in an equivalent "
            "solved form with the same lhs-rhs difference (a - 4 > 0 or a > 4)."),
    },
}


# ══════════════════════════════════════════════════════════════════════════
# 3. DEMOTE_OPERATION -- belongs in `types`. Both covering types are WRITTEN.
# ══════════════════════════════════════════════════════════════════════════
DEMOTE = {
    "real_inequality_implication": {
        "type_id": "check_condition_implication",
        "why": (
            "Its conclusion is Implies(antecedent, consequent) and its body asserts "
            "cl.args[0] == ant and cl.args[1] == cons against the antecedent and "
            "consequent taken VERBATIM from its own conditions: the conclusion restates "
            "the hypothesis, which is the 'definition asserting itself' stratum. What it "
            "actually does is decide real solution-set containment with solveset, which "
            "is a computation. Nothing is lost -- the covering type does the same check, "
            "in the namespace where a decision procedure belongs. 0 saved steps cite it."),
    },
    "reflection_in_horizontal_line": {
        "type_id": "transform_graph",
        "why": (
            "y = 2*c - g(x), for any g and any c. NO HYPOTHESIS CAN FAIL, which is the "
            "rubric's test of whether something is a theorem; it is the computation of a "
            "reflection. The covering type is written here rather than assumed, and "
            "covers the standard graph transformations -- translation, scaling, and "
            "reflection in the axes, in y = c and in x = c -- so the demotion lands "
            "somewhere real rather than in a hole. The 3 saved steps citing it keep "
            "their verdict through `theorem_demotions`."),
    },
}

NEW_TYPES = {
    "check_condition_implication": {
        "name": "CheckConditionImplication",
        "category": "algebra",
        "description": (
            "Decide whether one condition on a real variable implies another, by "
            "comparing their real SOLUTION SETS: the antecedent implies the consequent "
            "exactly when the antecedent's solution set is contained in the consequent's. "
            "Conjunctions and disjunctions are handled. Replaces the "
            "real_inequality_implication theorem, whose 'conclusion' was "
            "Implies(antecedent, consequent) built verbatim from its own conditions -- a "
            "definition asserting itself. An empty antecedent is rejected: it implies "
            "everything vacuously, and in problem solving it is almost always a mistake."),
        "signature": {
            "inputs": {"antecedent": "Relational | Boolean",
                       "consequent": "Relational | Boolean",
                       "variable": "Symbol"},
            "output": "Implication",
        },
        "preconditions": [
            "both conditions are over the same real variable",
            "the antecedent's solution set is non-empty (an empty one implies anything)",
        ],
        "verify": {
            "method": "verify_condition_implication",
            "code": "solveset(antecedent) subset solveset(consequent) over the reals",
        },
    },
    "transform_graph": {
        "name": "TransformGraph",
        "category": "geometry",
        "description": (
            "Apply a standard transformation to the graph y = g(x) and return the "
            "transformed equation: translation (y = g(x - h) + k), scaling "
            "(y = A*g(B*x)), reflection in the x-axis (y = -g(x)), in the y-axis "
            "(y = g(-x)), in the horizontal line y = c (y = 2*c - g(x)) and in the "
            "vertical line x = c (y = g(2*c - x)). Verification compares the claimed "
            "equation symbolically against the transformation named by the inputs. "
            "Replaces the reflection_in_horizontal_line theorem, which stated one of "
            "these six and had no hypothesis that could fail."),
        "signature": {
            "inputs": {"graph_expr": "Expression",
                       "line_y | line_x | reflect | scale_a, scale_b | "
                       "translate_h, translate_k": "Parameter"},
            "output": "Equation",
        },
        "preconditions": [
            "exactly one transformation is named",
            "a horizontal scale factor must be nonzero",
        ],
        "verify": {
            "method": "verify_graph_transformation",
            "code": "claimed equation == y = <the named transformation of graph_expr>",
        },
    },
}


# ══════════════════════════════════════════════════════════════════════════
# 4. REPAIR -- statement sound, a hypothesis or its wording wrong
# ══════════════════════════════════════════════════════════════════════════
REPAIR = {
    "definite_integral_substitution_rule": {
        "why": (
            "The conditions field read '...a continuously differentiable change of "
            "variable phi given as an expression in the variable (here affine, "
            "phi(u) = u + c)'. The BODY is fully general in phi -- it differentiates it "
            "and composes symbolically -- so the parenthetical is one problem's "
            "substitution written into permanent shared vocabulary, and it will make "
            "future annotators believe the entry only handles translations. Continuity "
            "also moves from a flag's word to a singularity check where the integrand is "
            "concrete."),
        "conditions": (
            "A function f integrable on [a, b] and a continuously differentiable change "
            "of variable phi, given as an expression 'substitution' in the variable "
            "'variable'. The claimed conclusion is an equation whose two sides are "
            "definite integrals: one the integral of f over [a, b], the other the "
            "integral over [alpha, beta] of f(phi(u)) * phi'(u), with phi(alpha) = a and "
            "phi(beta) = b -- both endpoint conditions are checked. Integrability is a "
            "hypothesis that can fail and is checked for singularities on the interval "
            "where the integrand is concrete, falling back to the 'continuous' flag for "
            "an abstract f. phi is arbitrary: the affine case phi(u) = u + c, with "
            "phi' = 1, is one instance and gives the translation "
            "Integral_a^b f(x) dx = Integral_{a-c}^{b-c} f(x + c) dx."),
    },
    "law_of_sines": {
        "why": (
            "The conditions field read, in full, 'Two sides of a triangle and their "
            "respective opposite angles' -- no positivity, no non-degeneracy, no angle "
            "range. Its sibling law_of_cosines, added in the same era from the same "
            "problem family, states all of them. An angle of 0 or pi makes the "
            "denominator vanish, and an angle NOT opposite its named side pairs the "
            "wrong quantities, which is the error this hypothesis exists to prevent."),
        "conditions": (
            "Two sides of a genuine (non-degenerate) triangle, with POSITIVE lengths, "
            "and their respective OPPOSITE angles, each strictly between 0 and pi. Every "
            "part of that can fail: sin vanishes at 0 and at pi, so a degenerate angle "
            "makes the ratio undefined; and each angle must be the one opposite its "
            "named side, otherwise the equality pairs the wrong side with the wrong "
            "angle and is simply false."),
    },
}


# ══════════════════════════════════════════════════════════════════════════
# 5. REVERIFY -- gates that pass the claim's own negation. Every body below
#    was tested through the real verifier.verify_theorem_lookup against a true
#    instance AND the negation that passes today. See
#    test_registry_audit_tmua_v1.py.
# ══════════════════════════════════════════════════════════════════════════
REVERIFY_WHY = {
    "strictly_monotone_function_at_most_one_root": (
        "The gate was `any(k in low for k in (..., 'once', ...))`, and 'more than once' "
        "CONTAINS 'once': the claim's own negation passed. The replacement requires an "
        "at-most-one phrase and rejects an un-negated multiplicity phrase. The body also "
        "built Symbol(variable, real=True) separately from sympify(function_expr), so "
        "diff() returned 0 and the supplied derivative was rejected as wrong -- both "
        "saved steps citing this entry FAIL today on a CORRECT derivative."),
    "integer_valued_from_consecutive_product_factors": (
        "The gate was `'integer' in low`, which accepts 'f is not integer-valued'. Now "
        "the negating phrasings are rejected first."),
    "counterexample_refutes_conditional": (
        "The gate was `any(k in low for k in ('false', 'not true', 'refuted', 'fails'))`, "
        "which accepts 'the conditional is not false'. Now the negating phrasings are "
        "rejected first. This is the most-cited entry this pass touches, at 20 saved "
        "steps across 7 files."),
}

VERIFICATION: dict[str, str] = {}

VERIFICATION["perpendicular_lines_criterion"] = _body(r"""
def _vec(t):
    if isinstance(t, (list, tuple)):
        return sympy.Matrix([_S(c) for c in t])
    s = str(t).strip().strip('[]() ')
    return sympy.Matrix([_S(p) for p in s.split(',') if p.strip() != ''])

d1, d2 = _get('direction1', 'dir1', 'vector1'), _get('direction2', 'dir2', 'vector2')
m1r, m2r = _get('m1', 'slope1'), _get('m2', 'slope2')
m1 = _S(m1r) if m1r is not None else None

# The vector entry defaulted this to True; the slope entry required it.
pc_raw = _get('perpendicular_claimed', 'perpendicular', 'is_perpendicular')
claimed_perp = True if pc_raw is None else str(pc_raw).strip().lower() in ('true', '1', 'yes')

if d1 is not None and d2 is not None:
    v, w = _vec(d1), _vec(d2)
    assert v.shape == w.shape, 'direction vectors must have the same dimension'
    assert not all(_z(c) for c in v), 'the first direction vector must be nonzero'
    assert not all(_z(c) for c in w), 'the second direction vector must be nonzero'
    dot = sympy.simplify(v.dot(w))
    perp = _z(dot)
    why = 'the dot product of the direction vectors is %s' % (dot,)
elif m1 is not None and m2r is not None:
    m2 = _S(m2r)
    prod = sympy.simplify(m1 * m2)
    perp = _z(prod + 1)
    why = 'the product of the slopes is %s' % (prod,)
elif m1 is not None:
    # Only one slope: perpendicularity is the HYPOTHESIS, not a conclusion.
    assert claimed_perp, \
        'with a single slope, perpendicularity is the hypothesis and must be asserted'
    perp = True
    why = 'perpendicularity is the stated hypothesis'
else:
    assert False, ('supply two direction vectors, two slopes, or one slope together '
                   'with perpendicular = True')

txt = str(conclusion_claimed).strip()
low = txt.lower()

if ('=' in txt) and ('<' not in txt) and ('>' not in txt):
    # The slope reading: the conclusion computes m_perp.
    assert m1 is not None, 'the perpendicular-slope equation needs m1'
    assert perp, 'the lines are not perpendicular (%s), so m_perp = -1/m1 does not apply' % why
    assert not _z(m1), \
        'a horizontal line (m1 = 0) has a vertical perpendicular, which has no slope'
    C = _eq(txt)
    target = sympy.simplify(-1 / m1)
    assert _z(C.lhs - target) or _z(C.rhs - target), \
        'conclusion must state the perpendicular slope -1/m1 = %s' % (target,)
else:
    says = any(k in low for k in ('perpendicular', 'orthogonal', 'right angle', 'right angles'))
    assert says, ('conclusion must be an equation for the perpendicular slope, or state '
                  'that the lines are (or are not) perpendicular')
    denies = any(k in low for k in ('not perpendicular', 'non-perpendicular', 'nonperpendicular',
                                    'not orthogonal', 'non-orthogonal', 'not at right'))
    if perp:
        assert not denies, 'the lines ARE perpendicular (%s); the claim denies it' % why
    else:
        assert denies, 'the lines are NOT perpendicular (%s); the claim asserts they are' % why
""")

VERIFICATION["strictly_monotone_order_equivalence"] = _body(r"""
vn = str(_get('variable', 'var') or 'x')
x = sympy.Symbol(vn, real=True)
fx = _get('function_expr', 'function', 'f')
base = _get('base')
cos_ineq = _get('cos_inequality')

lo = _num(_get('interval_lower', 'lower') or '-oo')
hi = _num(_get('interval_upper', 'upper') or 'oo')
assert bool(lo < hi), 'the interval must be non-degenerate'
I = sympy.Interval.open(lo, hi)

if fx is not None:
    f = _S(fx)
elif base is not None:
    b = _S(base)
    assert b.is_positive is not False, 'an exponential base must be positive'
    assert not _z(b - 1), 'base 1 gives the constant function, which is not monotone'
    f = b ** x
elif cos_ineq is not None:
    f = sympy.cos(x)
else:
    assert False, ("supply the monotone function ('function_expr'), an exponential "
                   "'base', or a 'cos_inequality'")

# STRICT monotonicity is the hypothesis and it is CERTIFIED, not sampled.
d = sympy.diff(f, x)
sense, check_zeros = _monotone_sense(d, x, I)
if sense is not None and check_zeros:
    zeros = sympy.solveset(d, x, domain=I)
    assert zeros == sympy.S.EmptySet or isinstance(zeros, sympy.FiniteSet), \
        'the derivative vanishes on a subinterval, so f is not STRICTLY monotone there'

if sense is None:
    # Undecidable symbolically -- an abstract base with only a > 1 known. The
    # flag then SUPPLIES the hypothesis, exactly as a prior step established it.
    if _get('decreasing') is not None:
        sense = 'dec' if _flag('decreasing') else 'inc'
    elif _flag('base_gt_one'):
        sense = 'inc'
    elif _flag('base_lt_one', 'base_between_zero_and_one'):
        sense = 'dec'
    else:
        assert False, ('strict monotonicity on the interval could not be certified '
                       "symbolically, and no hypothesis ('decreasing', 'base_gt_one') states it")
elif _get('decreasing') is not None:
    # Decidable AND asserted: the assertion is checked rather than believed.
    assert (_flag('decreasing') and sense == 'dec') or (not _flag('decreasing') and sense == 'inc'), \
        "the 'decreasing' flag contradicts the derivative's sign on the interval (f is %sreasing)" \
        % ('dec' if sense == 'dec' else 'inc',)
dec = sense == 'dec'

REV = {'>': '<', '<': '>', '>=': '<=', '<=': '>='}
premise = _get('inequality', 'input_inequality', 'premise')
relA, relB = _get('relational_A', 'relational_a'), _get('relational_B', 'relational_b')

if premise is not None:
    # ---- FORWARD: transport an inequality between two ARGUMENTS through f.
    rel = _rel(premise)
    assert _flag('sides_in_interval'), \
        ('both sides of the input inequality must be asserted to lie in the interval; '
         'x |-> x**2 preserves order on (0, oo) and reverses it on (-oo, 0)')
    s, t = rel.lhs, rel.rhs
    fs, ft = sympy.simplify(f.subs(x, s)), sympy.simplify(f.subs(x, t))
    expected = REV[rel.rel_op] if dec else rel.rel_op
    C = _rel(conclusion_claimed)
    ok = ((_z(C.lhs - fs) and _z(C.rhs - ft) and C.rel_op == expected)
          or (_z(C.lhs - ft) and _z(C.rhs - fs) and C.rel_op == REV[expected]))
    assert ok, ('conclusion must be f applied to each side of the premise, %s direction: '
                'expected %s %s %s' % ('reversing the' if dec else 'preserving the',
                                       fs, expected, ft))
elif relA is not None and relB is not None:
    # ---- PAIR: two comparisons, one the f-image of the other. This is the
    # EQUIVALENCE, so either may be concluded from the other.
    A, B = _rel(relA), _rel(relB)
    al, ar, aop = _norm(A)
    bl, br, bop = _norm(B)
    want = REV[aop] if dec else aop     # direction of B's normalised form
    want = {'<': '>', '<=': '>='}.get(want, want)
    fbl, fbr = sympy.simplify(f.subs(x, bl)), sympy.simplify(f.subs(x, br))
    fal, far = sympy.simplify(f.subs(x, al)), sympy.simplify(f.subs(x, ar))
    if dec:
        b_is_image = _z(fbr - al) and _z(fbl - ar) and bop == aop
        a_is_image = _z(far - bl) and _z(fal - br) and bop == aop
    else:
        b_is_image = _z(fbl - al) and _z(fbr - ar) and bop == aop
        a_is_image = _z(fal - bl) and _z(far - br) and bop == aop
    assert b_is_image or a_is_image, \
        ('one comparison must be the f-image of the other with the %s direction '
         '(e.g. u > v and a**u > a**v)' % ('reversed' if dec else 'same',))
    cl, cr, cop = _norm(_rel(conclusion_claimed))
    ok = ((cop == aop and _z(cl - al) and _z(cr - ar))
          or (cop == bop and _z(cl - bl) and _z(cr - br)))
    assert ok, 'the conclusion must be one of the two equivalent comparisons'
else:
    # ---- INVERT: a bound on f(x) becomes a bound on x. This is the backward
    # reading of the same equivalence; it is what "cos is strictly decreasing
    # on (0, pi), so cos(t) < c gives t > acos(c)" says.
    P = _rel(_get('cos_inequality', 'function_bound', 'bound'))
    C = _rel(conclusion_claimed)
    assert P.has(x), 'the premise must constrain the variable'
    assert C.has(x), 'the conclusion must bound the variable'
    cl, cr, _cop = _norm(C)
    assert (_z(cl - x) and not cr.has(x)) or (_z(cr - x) and not cl.has(x)), \
        ('the conclusion must be a ONE-SIDED bound on %s -- which is what strict '
         'monotonicity buys; a non-monotone f gives no such bound' % (x,))
    ps = sympy.solve_univariate_inequality(P, x, relational=False, domain=I)
    cs = sympy.solve_univariate_inequality(C, x, relational=False, domain=I)
    assert ps == cs, \
        ('on %s the premise holds exactly on %s, but the claimed bound holds on %s'
         % (I, ps, cs))
""")

VERIFICATION["order_relation_combination"] = _body(r"""
def _parse(t):
    s = str(t).replace('^', '**').strip()
    for op in ('>=', '<=', '>', '<'):
        if op in s:
            l, _sep, r = s.partition(op)
            L, R = _S(l), _S(r)
            if op == '<':
                return (R, L, '>')
            if op == '<=':
                return (R, L, '>=')
            return (L, R, op)
    if s.startswith('Eq('):
        e = _real(sympy.sympify(s))
        assert isinstance(e, sympy.Equality), 'expected an equation, got %r' % (t,)
        return (e.lhs, e.rhs, '=')
    assert '=' in s, 'each premise must be an equation or an inequality, got %r' % (t,)
    l, _sep, r = s.partition('=')
    return (_S(l), _S(r), '=')

p1 = _get('eq1', 'ineq1', 'premise1', 'first', 'eq', 'relation1', 'inequality1')
p2 = _get('eq2', 'ineq2', 'premise2', 'second', 'ineq', 'relation2', 'inequality2')
assert p1 is not None and p2 is not None, \
    "two premises are required ('eq1'/'eq2', 'ineq1'/'ineq2', 'eq'/'ineq' or 'premise1'/'premise2')"
P1, P2 = _parse(p1), _parse(p2)

def _orients(p):
    # An equality may be read in either direction; a normalised inequality may not.
    l, r, op = p
    return [(l, r, op), (r, l, op)] if op == '=' else [(l, r, op)]

def _combine(o1, o2):
    if o1 == '=' and o2 == '=':
        return '='
    if o1 == '=':
        return o2
    if o2 == '=':
        return o1
    return '>' if (o1 == '>' or o2 == '>') else '>='

cands = []
for a, b in ((P1, P2), (P2, P1)):
    for l1, r1, o1 in _orients(a):
        for l2, r2, o2 in _orients(b):
            if _z(r1 - l2):
                cands.append((l1, r2, _combine(o1, o2),
                              'chaining through the shared term %s' % (r1,)))
# Memberwise addition. Everything is normalised to '>' / '>=' or '=', so
# "same direction" is automatic and opposite-direction premises cannot arise.
cands.append((P1[0] + P2[0], P1[1] + P2[1], _combine(P1[2], P2[2]), 'memberwise addition'))

cl, cr, cop = _parse(conclusion_claimed)

def _licenses(cand_op, claim_op):
    # A '>' candidate licenses '>' and the weaker '>='; a '>=' candidate can
    # never license a strict claim, which is the strictness rule all four
    # absorbed entries had separately.
    if cand_op == '=':
        return claim_op == '='
    if cand_op == '>':
        return claim_op in ('>', '>=')
    return claim_op == '>='

matched = None
strictness_miss = False
for L, R, op, why in cands:
    if op == '=':
        same = (_z(cl - L) and _z(cr - R)) or (_z(cl - R) and _z(cr - L))
    else:
        same = _z(cl - L) and _z(cr - R)
    if not same:
        continue
    if _licenses(op, cop):
        matched = why
        break
    strictness_miss = True

assert not (matched is None and strictness_miss), \
    ('both premises are non-strict, so the conclusion cannot be strict')
assert matched is not None, (
    'the conclusion is neither the chain through a shared middle term nor the '
    'memberwise sum; candidates were %s'
    % ([(str(L), op, str(R)) for L, R, op, _w in cands],))
""")

VERIFICATION["intermediate_value_theorem"] = _body(r"""
from sympy.calculus.util import continuous_domain
vn = str(_get('variable', 'var') or 'x')
x = sympy.Symbol(vn, real=True)
f = _S(_get('function_expr', 'function', 'f'))
a = _num(_get('interval_lower', 'lower'))
b = _num(_get('interval_upper', 'upper'))
assert bool(a < b), 'the interval must be non-degenerate'
I = sympy.Interval(a, b)

# Continuity is CERTIFIED on the whole closed interval, not taken on a flag.
dom = continuous_domain(f, x, I)
assert I.is_subset(dom), \
    'f must be continuous on all of [%s, %s]; it is continuous only on %s' % (a, b, dom)

fa = sympy.simplify(f.subs(x, a))
fb = sympy.simplify(f.subs(x, b))
for key, want in (('value_at_lower', fa), ('value_at_upper', fb)):
    given = _get(key)
    if given is not None:
        assert _z(_S(given) - want), '%s is %s, not %s' % (key, want, _S(given))

low = str(conclusion_claimed).lower()
tp = _get('test_point', 'sign_test_point')

if tp is not None:
    # ---- SIGN CONSTANCY: the contrapositive reading. A continuous function
    # changes sign only by passing through zero, so one that vanishes nowhere
    # in the open interval keeps the sign it has at the test point.
    zeros = sympy.solveset(f, x, sympy.Interval(a, b, True, True))
    assert zeros == sympy.S.EmptySet, \
        'f vanishes inside the open interval (at %s), so it may change sign there' % (zeros,)
    c = _S(tp)
    assert sympy.simplify(I.contains(c)) != sympy.false, 'the test point must lie in the interval'
    v = sympy.simplify(f.subs(x, c))
    assert v.is_positive is True or v.is_negative is True, \
        'the sign of f at the test point must be decidable and nonzero (got %s)' % (v,)
    rel = _rel(conclusion_claimed)
    assert rel.rel_op in ('>=', '<='), \
        'the sign conclusion must be NON-strict: f may still vanish at an endpoint'
    side = rel.lhs if _z(rel.rhs) else rel.rhs
    assert _z(side - f), 'the conclusion must be a sign claim about the given function'
    want = '>=' if v.is_positive is True else '<='
    if not _z(rel.rhs):
        want = {'>=': '<=', '<=': '>='}[want]
    assert rel.rel_op == want, \
        'f(%s) = %s, so the sign on the interval is %s 0, not %s' % (c, v, want, rel.rel_op)
else:
    # ---- EXISTENCE: the full intermediate value theorem. The root case is
    # target_value = 0, which is exactly f(a)*f(b) < 0.
    tv = _get('target_value', 'target', 'value')
    val = _S(tv) if tv is not None else sympy.Integer(0)
    between = sympy.simplify((val - fa) * (val - fb))
    assert between.is_negative is True or (between.is_number and bool(between < 0)), \
        ('the target %s must lie STRICTLY between f(%s) = %s and f(%s) = %s'
         % (val, a, fa, b, fb))
    # The theorem gives EXISTENCE. The old gate accepted 'there is no root in
    # the interval', because that contains 'root'.
    for n in ('no root', 'no real root', 'no solution', 'no zero', 'has no ', 'does not exist',
              'never zero', 'cannot be solved', 'there is no'):
        assert n not in low, \
            ('the intermediate value theorem gives EXISTENCE; it can never establish '
             'non-existence (claim says %r)' % n)
    for n in ('exactly one', 'exactly 1', 'unique', 'only one', 'precisely one', 'at most one'):
        assert n not in low, \
            ('the intermediate value theorem gives existence only, not uniqueness '
             '(claim says %r)' % n)
    assert any(k in low for k in ('root', 'solution', 'exist', 'zero', 'crosses', '= 0', '=0')), \
        'conclusion must state that a root (or the target value) is attained in the interval'
    if 'negative' in low:
        assert bool(b <= 0), 'a negative root requires interval_upper <= 0'
    if 'positive' in low:
        assert bool(a >= 0), 'a positive root requires interval_lower >= 0'
""")

VERIFICATION["real_product_sign_rule"] = _body(r"""
ar, br = _get('a', 'first', 'expr1'), _get('b', 'second', 'expr2')
sq = _get('expr', 't', 'square_base', 'base_expr')
if ar is not None and br is not None:
    A, B = _S(ar), _S(br)
    is_square = False
else:
    assert sq is not None, "supply the two factors ('a' and 'b') or the squared expression ('expr')"
    A = B = _S(sq)
    is_square = True

for nm, E in (('a', A), ('b', B)):
    assert E.is_real is not False, \
        '%s is definitively not real; over the complexes there is no sign to speak of' % nm
if is_square:
    assert _flag('real') or A.is_real is True, \
        "the squared expression must be asserted real (real = True): for t = I, t**2 = -1"

def _is(r, L, R, op):
    l, rr, o = _norm(r)
    return o == op and _z(l - L) and _z(rr - R)

txt = str(conclusion_claimed).strip()
sep = '<=>' if '<=>' in txt else ('iff' if 'iff' in txt.lower() else None)
if sep is not None:
    i = txt.lower().find(sep)
    # _relraw on the left: sympify('(2*a)**2 >= 0') with a real folds to
    # BooleanTrue, leaving no relational to compare against a*b >= 0.
    ll, lr, lop = _relraw(txt[:i])
    R = _real(sympy.sympify(txt[i + len(sep):].strip().replace('^', '**')))
    assert lop == '>=' and _z(ll - A * B) and _z(lr), \
        'the left side must be a*b >= 0 (here %s >= 0)' % (sympy.simplify(A * B),)
    assert isinstance(R, sympy.Or) and len(R.args) == 2, \
        'the right side must be the two-branch sign split, as an Or of two Ands'
    branches = []
    for arg in R.args:
        assert isinstance(arg, sympy.And) and len(arg.args) == 2, \
            'each branch must be a conjunction of two sign relationals'
        branches.append(list(arg.args))
    # a <= 0 normalises to 0 >= a, which is why the second branch is written
    # with the zero on the left here.
    want = [[(A, 0, '>='), (B, 0, '>=')], [(0, A, '>='), (0, B, '>=')]]

    def _match(br, w):
        for perm in ((0, 1), (1, 0)):
            if all(_is(br[i], w[perm[i]][0], w[perm[i]][1], w[perm[i]][2]) for i in (0, 1)):
                return True
        return False

    ok = ((_match(branches[0], want[0]) and _match(branches[1], want[1]))
          or (_match(branches[0], want[1]) and _match(branches[1], want[0])))
    assert ok, 'the right side must be (a >= 0 and b >= 0) or (a <= 0 and b <= 0)'
else:
    l, r, o = _relraw(conclusion_claimed)
    assert o == '>=', \
        'the sign claim must be NON-strict (>= 0): the product vanishes when either factor does'
    assert _z(r), 'the smaller side must be 0'
    assert _z(l - A * B), \
        'the larger side must be the product a*b (here %s)' % (sympy.simplify(A * B),)
""")

VERIFICATION["sqrt_of_square_is_absolute_value"] = _body(r"""
t = _S(_get('variable', 'expr', 't', 'argument'))
assert t.is_real is not False, 'sqrt(t**2) = |t| is a statement about REAL t'
neg = _flag('negative') or t.is_negative is True or t.is_nonpositive is True
pos = (_flag('positive', 'nonnegative') or t.is_positive is True or t.is_nonnegative is True)

C = _eq(conclusion_claimed)
src = sympy.sqrt(t ** 2)
# _zs, not _z: deciding WHICH branch was claimed is exactly the case where a
# force=True simplifier would rewrite Abs(t) to t and accept both.
if _zs(C.lhs - src):
    target = C.rhs
elif _zs(C.rhs - src):
    target = C.lhs
else:
    assert False, 'one side of the claim must be sqrt(%s**2)' % (t,)

if _zs(target - sympy.Abs(t)):
    pass                       # the identity itself: true for EVERY real t
elif _zs(target + t):
    assert neg, 'sqrt(t**2) = -t is the t <= 0 branch; for t > 0 the branch is +t'
elif _zs(target - t):
    assert pos, 'sqrt(t**2) = t is the t >= 0 branch; for t < 0 the branch is -t'
else:
    assert False, ('sqrt(t**2) is |t|, which is t for t >= 0 and -t for t <= 0; '
                   'the claim is neither branch')
""")

VERIFICATION["quadratic_sign_by_roots"] = _body(r"""
vn = str(_get('variable', 'var') or 'x')
v = sympy.Symbol(vn, real=True)
r1 = _S(_get('root1', 'lower_root', 'smaller_root'))
r2 = _S(_get('root2', 'upper_root', 'larger_root'))
assert not _z(r1 - r2), \
    'the two roots must be DISTINCT: with a repeated root the quadratic never changes sign'

qr = _get('quadratic', 'quadratic_expr', 'expression')
if qr is not None:
    Q = _S(qr)
    p = sympy.Poly(Q, v)
    assert p.degree() == 2, 'the expression must be a quadratic in %s' % (v,)
    a = p.LC()
    assert _z(Q.subs(v, r1)), 'root1 = %s is not a root of the quadratic' % (r1,)
    assert _z(Q.subs(v, r2)), 'root2 = %s is not a root of the quadratic' % (r2,)
else:
    a = _S(_get('leading_coeff', 'a', 'leading_coefficient') or '1')
    Q = sympy.expand(a * (v - r1) * (v - r2))
assert not _z(a), 'a = 0 leaves a linear expression, with no between-the-roots region'

if a.is_positive is True:
    between, outside = 'negative', 'positive'
elif a.is_negative is True:
    between, outside = 'positive', 'negative'
else:
    assert False, ('the SIGN of the leading coefficient must be known: it decides which '
                   'region is negative')

lo_c, hi_c = _get('claimed_lower'), _get('claimed_upper')
if lo_c is not None and hi_c is not None:
    L, H = _S(lo_c), _S(hi_c)
    assert (_z(L - r1) and _z(H - r2)) or (_z(L - r2) and _z(H - r1)), \
        'the claimed endpoints must BE the two roots (%s and %s)' % (r1, r2)

txt = str(conclusion_claimed)
low = txt.lower()
solved = False
try:
    Cb = _real(sympy.sympify(txt.replace('^', '**')))
except Exception:
    Cb = None
if Cb is not None and (getattr(Cb, 'is_Relational', False) or isinstance(Cb, (sympy.And, sympy.Or))):
    try:
        between_set = _solset(a * Q < 0, v)
        outside_set = _solset(a * Q > 0, v)
        got_set = _solset(Cb, v)
        decidable = not any(isinstance(s, sympy.ConditionSet)
                            for s in (between_set, outside_set, got_set))
    except Exception:
        decidable = False
    if decidable:
        # Either region is a legitimate conclusion -- they are the two cells of
        # the sign table -- but a region that is NEITHER is not, which is what
        # the predecessor's `'between' in claim` gate could not tell.
        assert got_set in (between_set, outside_set), \
            ('a*q < 0 exactly on %s and a*q > 0 exactly on %s, but the claimed region '
             'is %s' % (between_set, outside_set, got_set))
        solved = True

if not solved:
    # Prose. The old gate was `'between' in claim or '<' in claim`, which
    # accepted "the quadratic is POSITIVE between the roots".
    assert 'between' in low, 'the conclusion must name the between-the-roots region'
    NEGW = ('negative', '< 0', '<0', 'less than zero', 'below zero', 'below the axis')
    POSW = ('positive', '> 0', '>0', 'greater than zero', 'above zero', 'above the axis')
    sayneg = any(w in low for w in NEGW)
    saypos = any(w in low for w in POSW)
    assert sayneg or saypos, 'the conclusion must name the SIGN the quadratic takes there'
    assert sayneg == (between == 'negative') and saypos == (between == 'positive'), \
        ('with leading coefficient %s the quadratic is %s between the roots and %s '
         'outside them; the claim says otherwise' % (a, between, outside))
""")

VERIFICATION["quadratic_vertex_extremum"] = _body(r"""
q = _S(_get('quadratic_expr', 'quadratic', 'expression'))
vraw = _get('variable', 'var')
if vraw is not None:
    v = sympy.Symbol(str(vraw), real=True)
else:
    syms = sorted([s for s in q.free_symbols if s.is_Symbol], key=str)
    v = syms[0] if syms else sympy.Symbol('x', real=True)

p = sympy.Poly(q, v)
assert p.degree() == 2, 'the expression must be a quadratic in %s' % (v,)
araw = _get('a', 'leading_coeff')
A = _S(araw) if araw is not None else p.LC()
hraw, kraw = _get('h', 'vertex_x'), _get('k', 'vertex_value')
if hraw is not None and kraw is not None:
    H, K = _S(hraw), _S(kraw)
else:
    c2, c1, c0 = p.all_coeffs()
    H = sympy.simplify(-c1 / (2 * c2))
    K = sympy.simplify(c0 - c1 ** 2 / (4 * c2))

assert not _z(A), 'a = 0 makes the expression linear: no vertex, and no extremum'
assert _z(sympy.expand(q - (A * (v - H) ** 2 + K))), \
    'quadratic_expr must equal a*(variable - h)**2 + k'

# The a < 0 case is NOT excluded: it is the maximum. The predecessor named it
# in its conditions and then asserted a > 0 in its body.
if A.is_positive is True:
    sense, other = 'minimum', 'maximum'
elif A.is_negative is True:
    sense, other = 'maximum', 'minimum'
else:
    assert False, 'the SIGN of a must be known: it is what decides minimum from maximum'

txt = str(conclusion_claimed)
low = txt.lower()
MINW = ('minimum', 'minimise', 'minimize', 'minimal', 'least value', 'smallest value')
MAXW = ('maximum', 'maximise', 'maximize', 'maximal', 'greatest value', 'largest value')
says_min, says_max = any(w in low for w in MINW), any(w in low for w in MAXW)
if says_min or says_max:
    assert not (says_min and says_max), 'the conclusion names both a minimum and a maximum'
    assert (sense == 'minimum') == says_min, \
        'a = %s, so the vertex is a %s, not a %s' % (A, sense, other)

if ('=' in txt) and ('<' not in txt) and ('>' not in txt):
    C = _eq(txt)
    ok_where = (_z(C.lhs - v) and _z(C.rhs - H)) or (_z(C.rhs - v) and _z(C.lhs - H))
    ok_value = ((_z(C.rhs - K) and not _z(C.lhs - v)) or (_z(C.lhs - K) and not _z(C.rhs - v)))
    assert ok_where or ok_value, \
        ('conclusion must state the extremiser (%s = %s) or the extreme value (%s)'
         % (v, H, K))
else:
    assert says_min or says_max, \
        'conclusion must be an equation for the extremiser or the extreme value, or name the extremum'
""")

VERIFICATION["logarithm_laws"] = _body(r"""
braw = _get('base', 'b')
if braw is not None:
    b = _S(braw)
    if b.is_number:
        assert bool(b > 0) and b != 1, 'the base must be positive and not 1'
    else:
        assert b.is_positive is not False, 'the base must be positive'
        assert not _z(b - 1), 'base 1 has no logarithm'

C = _eq(conclusion_claimed)
L, R = C.lhs, C.rhs
assert L.has(sympy.log) or R.has(sympy.log), \
    'a logarithm law relates logarithms, and none appears in the claim'
assert L != R, 'the two sides are syntactically identical: no logarithm law has been applied'

# Positivity of every logarithm argument. Only what is DEFINITIVELY
# non-positive is rejected: for a bare symbol SymPy returns no verdict, and
# writing log(x) at all presupposes x > 0, so positivity stays a STATED
# hypothesis there and a CHECKED one for concrete values. (Inherited verbatim
# from log_quotient_rule, whose handling of this was already right.)
args = set()
for side in (L, R):
    for lg in side.atoms(sympy.log):
        args.add(sympy.simplify(lg.args[0]))
for nm in ('numerator', 'denominator', 'factor1', 'factor2', 'argument', 'u', 'v'):
    g = _get(nm)
    if g is not None:
        args.add(sympy.simplify(_S(g)))
for g in args:
    assert g.is_positive is not False, \
        'log argument %s is non-positive; the real logarithm is undefined there' % (g,)
    assert not _z(g), 'log argument %s is zero' % (g,)

# force=True expands log(u*v) -> log(u) + log(v) ASSUMING positivity, which is
# exactly the hypothesis asserted just above. It does not let false claims
# through: log(u/v) = log(u) + log(v) expands to -2*log(v), not 0.
D = sympy.expand_log(sympy.expand(L - R), force=True)
assert _z(sympy.simplify(D)), \
    'the claimed identity does not follow from the logarithm laws (residual %s)' \
    % (sympy.simplify(D),)
""")

VERIFICATION["parabola_focal_distance"] = _body(r"""
a = _S(_get('a', 'focal_parameter'))
assert not _z(a), 'y**2 = 4*a*x is a parabola only for a != 0'
traw, praw = _get('t', 'parameter', 'param'), _get('point', 'x0', 'abscissa')
if traw is not None:
    t = _S(traw)
    x0, y0 = a * t ** 2, 2 * a * t
elif praw is not None:
    P = _real(sympy.sympify(str(praw).replace('^', '**')))
    pts = list(P) if isinstance(P, (sympy.Tuple, tuple, list)) else [P]
    if len(pts) == 2:
        x0, y0 = pts[0], pts[1]
    else:
        x0, y0 = pts[0], None
else:
    assert False, "supply the parameter 't' or the 'point' on the parabola"
if y0 is not None:
    assert _z(sympy.expand(y0 ** 2 - 4 * a * x0)), \
        'the point (%s, %s) does not lie on y**2 = 4*a*x' % (x0, y0)

# Focus (a, 0), directrix x = -a. The focus-directrix definition gives the
# focal distance as the distance to the directrix, |x0 + a|; the parametric
# |a|*(1 + t**2) is the x0 = a*t**2 instance of that, not a separate fact.
target = sympy.Abs(x0 + a)
C = _eq(conclusion_claimed)
assert _z(C.lhs - target) or _z(C.rhs - target), \
    'the focal distance is |x0 + a| = %s' % (sympy.simplify(target),)
""")

VERIFICATION["strictly_monotone_function_at_most_one_root"] = _body(r"""
vn = str(_get('variable', 'var') or 'x')
x = sympy.Symbol(vn, real=True)
f = _S(_get('function_expr', 'function', 'f'))
lo = _num(_get('interval_lower', 'lower') or '-oo')
hi = _num(_get('interval_upper', 'upper') or 'oo')
assert bool(lo < hi), 'the interval must be non-degenerate'
I = sympy.Interval.open(lo, hi)
d = sympy.diff(f, x)

draw = _get('derivative_expr', 'derivative')
if draw is not None:
    # Checked, not trusted -- and checked against a derivative taken with the
    # SAME symbol the expression was parsed with. The predecessor built
    # Symbol(variable, real=True) separately from sympify(function_expr), so
    # diff() returned 0 and this assertion rejected a CORRECT derivative:
    # both saved steps citing this entry failed for that reason alone.
    assert _z(_S(draw) - d), \
        'derivative_expr is %s, but the derivative of %s is %s' % (_S(draw), f, d)

sense, check_zeros = _monotone_sense(d, x, I)
assert sense is not None, \
    ('the derivative does not keep ONE strict sign on the interval, so f need not be '
     'injective there (f = x**2 - 1 on R has two roots)')
if check_zeros:
    zeros = sympy.solveset(d, x, domain=I)
    assert zeros == sympy.S.EmptySet or isinstance(zeros, sympy.FiniteSet), \
        'the derivative vanishes on a subinterval, so f is not STRICTLY monotone there'

low = str(conclusion_claimed).lower()
POS = ('at most one', 'at most 1', 'at most once', 'only once', 'exactly one',
       'exactly 1', 'unique', 'only one', 'a single root', 'a single solution',
       'no more than one')
assert any(p in low for p in POS), \
    ('conclusion must state that the root count is at most one (strict monotonicity '
     'gives injectivity, hence at most one solution)')
# The old gate was `'once' in low`, and "more than once" CONTAINS "once", so
# the claim's own negation passed. A multiplicity phrase is acceptable only
# where it is itself negated ("cannot have two distinct solutions").
for n in ('more than one', 'more than once', 'at least two', 'at least 2',
          'two or more', 'infinitely many', 'several roots', 'several solutions'):
    i = low.find(n)
    while i != -1:
        before = low[max(0, i - 30):i]
        assert any(g in before for g in ('cannot', 'can not', "can't", 'not ', 'no ',
                                         'never', 'at most', 'rather than', 'instead of',
                                         'impossible')), \
            'the claim asserts %r, which is the negation of what this theorem concludes' % n
        i = low.find(n, i + 1)
""")

VERIFICATION["integer_valued_from_consecutive_product_factors"] = _body(r"""
x = sympy.Symbol(str(_get('variable', 'var') or 'x'), integer=True)
f = sympy.sympify(str(_get('function_expr', 'function', 'f')).replace('^', '**')).subs(
    {s: x for s in sympy.sympify(str(_get('function_expr', 'function', 'f')).replace('^', '**')).free_symbols})

raw = _get('factors')
factors = raw if isinstance(raw, (list, tuple)) else sympy.sympify(str(raw))
factors = list(factors) if isinstance(factors, (list, tuple, sympy.Tuple)) else [factors]
cof = sympy.sympify(str(_get('cofactor') or '1').replace('^', '**')).subs(
    {s: x for s in sympy.sympify(str(_get('cofactor') or '1').replace('^', '**')).free_symbols})
assert sympy.Poly(cof, x).all_coeffs() == [sympy.nsimplify(c) for c in sympy.Poly(cof, x).all_coeffs()], ''
for c in sympy.Poly(cof, x).all_coeffs():
    assert sympy.nsimplify(c).is_integer, 'the cofactor must have INTEGER coefficients (got %s)' % (c,)

prod = sympy.Integer(1)
denom = sympy.Integer(1)
for fac in factors:
    F = sympy.sympify(str(fac).replace('^', '**'))
    F = F.subs({s: x for s in F.free_symbols})
    roots = sympy.Poly(F, x).all_roots() if sympy.Poly(F, x).degree() > 0 else []
    offs = sorted([sympy.nsimplify(-r) for r in roots], key=lambda z: sympy.re(z))
    assert offs, 'each factor must be a product of monic linear factors (x + c)'
    for o in offs:
        assert o.is_integer, 'the linear factors must have INTEGER offsets (got %s)' % (o,)
    assert all(offs[i + 1] - offs[i] == 1 for i in range(len(offs) - 1)), \
        ('the offsets %s are not a CONSECUTIVE run, so the product is not a product of '
         'consecutive integers and k! need not divide it' % (offs,))
    assert _z(sympy.expand(F - sympy.prod([x + o for o in offs]))), \
        'the factor must be exactly the monic product of those linear factors'
    prod *= F
    denom *= sympy.factorial(len(offs))

assert _z(sympy.expand(sympy.together(f - cof * prod / denom))), \
    ('the identity f = cofactor * prod(factors) / prod(k_i!) does not hold: '
     'f = %s but the right-hand side is %s' % (f, sympy.expand(cof * prod / denom)))

low = str(conclusion_claimed).lower()
# The old gate was `'integer' in low`, which accepts "f is not integer-valued".
for n in ('not an integer', 'not integer', 'non-integer', 'noninteger', 'never an integer',
          'fails to be an integer', 'not always an integer', 'need not be an integer'):
    assert n not in low, \
        'the claim asserts %r, which is the negation of what this theorem concludes' % n
assert 'integer' in low, 'conclusion must state that f is integer-valued on the integers'
""")

VERIFICATION["counterexample_refutes_conditional"] = _body(r"""
w = sympy.sympify(str(_get('witness_assignments', 'witness')))
assert isinstance(w, dict), 'witness_assignments must be a dict of parameter values'
ae = _get('antecedent_expr')
ce = _get('consequent_expr')
if ae is not None:
    av = sympy.sympify(str(ae)).subs(w)
    assert av == sympy.true or av is True, 'the antecedent must evaluate to True at the witness'
    ant_ok = True
else:
    ant_ok = _flag('antecedent_holds')
    assert ant_ok, 'the antecedent holding at the witness must be asserted by a prior step'
if ce is not None:
    cv = sympy.sympify(str(ce)).subs(w)
    assert cv == sympy.false or cv is False, 'the consequent must evaluate to False at the witness'
    cons_ok = False
else:
    cons_ok = _flag('consequent_holds')
    assert not cons_ok, 'the consequent failing at the witness must be asserted by a prior step'
assert ant_ok and not cons_ok, \
    'a refutation needs the antecedent TRUE and the consequent FALSE at the witness'

low = str(conclusion_claimed).lower()
# The old gate was `any(k in low for k in ('false', 'not true', 'refuted', 'fails'))`,
# which accepts "the conditional is not false" -- the claim's own negation.
for n in ('not false', 'is true', 'still holds', 'cannot be refuted', 'is not refuted',
          'does not fail', 'never false', 'is not disproved', 'no counterexample'):
    assert n not in low, \
        'the claim asserts %r, which is the negation of what a counterexample establishes' % n
assert any(k in low for k in ('false', 'not true', 'refute', 'fails', 'fail',
                              'counterexample', 'disprove', 'does not follow',
                              'not a sufficient', 'not sufficient')), \
    'conclusion must state that the conditional is false / refuted'
""")


# ══════════════════════════════════════════════════════════════════════════
# 6. REPAIR of the flag-trusted integrability hypotheses (R4). These four
#    accept `integrable` / `continuous` = True with no check, while
#    intermediate_value_theorem in the SAME registry certifies continuity with
#    continuous_domain. The rubric names integrability explicitly: 1/x is odd,
#    its integral over [-1, 1] diverges, and only its principal value is 0.
#
#    Applied as a PATCH to the existing body rather than a rewrite, so the
#    mathematics those bodies already check is untouched.
# ══════════════════════════════════════════════════════════════════════════
INTEGRABILITY_GUARD = r'''
def _integrable_on(_expr, _var, _lo, _hi):
    """Singularity check where the integrand is concrete; the flag is the
    fallback for an abstract f, which sympy.singularities cannot decide."""
    try:
        if _expr is None or not hasattr(_expr, 'free_symbols'):
            return
        if _expr.atoms(sympy.core.function.AppliedUndef):
            return                      # abstract f: nothing to look for
        _lo, _hi = sympy.sympify(_lo), sympy.sympify(_hi)
        if not (_lo.is_number and _hi.is_number):
            return
        _p = sympy.singularities(_expr, _var, sympy.Interval(_lo, _hi))
    except Exception:
        return
    assert _p == sympy.S.EmptySet, (
        'the integrand is singular on the interval of integration (at %s), so '
        'integrability is not established -- 1/x is odd, but its integral over '
        '[-1, 1] diverges and only its principal value is 0' % (_p,))
'''

INTEGRABILITY_PATCH = {
    # NB the lookups below are spelled with LITERAL keys, never a loop
    # variable. `conditions.get(_nm)` for a module-level `_nm` reads as a
    # dynamic scan to registry_io._scans_conditions_dynamically, which then
    # pastes this entry's whole 3.6k body into every annotation prompt in
    # place of its key list.
    "definite_integral_linearity": (
        "_lo = conditions.get('lower', conditions.get('interval_lower', 0))\n"
        "_hi = conditions.get('upper', conditions.get('interval_upper', 0))\n"
        "_v = sympy.Symbol(str(conditions.get('variable', 'x')))\n"
        "for _g in (conditions.get('integrand1'), conditions.get('integrand2'),\n"
        "           conditions.get('integrand')):\n"
        "    if _g:\n"
        "        _integrable_on(sympy.sympify(str(_g).replace('^', '**')), _v, _lo, _hi)\n"),
    "fundamental_theorem_of_calculus": (
        "_g = conditions.get('function_expr')\n"
        "if _g:\n"
        "    _integrable_on(sympy.sympify(str(_g).replace('^', '**')),\n"
        "                   sympy.Symbol(str(conditions.get('variable', 'x'))),\n"
        "                   conditions.get('lower', conditions.get('interval_lower', 0)),\n"
        "                   conditions.get('upper', conditions.get('interval_upper', 0)))\n"),
    "point_symmetry_integral_cancellation": (
        "_g = conditions.get('function_expr', conditions.get('function'))\n"
        "if _g and conditions.get('center') is not None and conditions.get('half_width') is not None:\n"
        "    _c = sympy.sympify(str(conditions['center']))\n"
        "    _h = sympy.sympify(str(conditions['half_width']))\n"
        "    _integrable_on(sympy.sympify(str(_g).replace('^', '**')),\n"
        "                   sympy.Symbol(str(conditions.get('variable', 'x'))), _c - _h, _c + _h)\n"),
    "definite_integral_substitution_rule": (
        "_g = conditions.get('function_expr', conditions.get('integrand'))\n"
        "if _g:\n"
        "    _integrable_on(sympy.sympify(str(_g).replace('^', '**')),\n"
        "                   sympy.Symbol(str(conditions.get('variable', 'u'))),\n"
        "                   conditions.get('lower', 0), conditions.get('upper', 0))\n"),
}


# ══════════════════════════════════════════════════════════════════════════
# Live-pipeline guard
# ══════════════════════════════════════════════════════════════════════════
# A problem row is only evidence of a LIVE run if something has actually
# happened for it recently. Rows are left in ANNOTATING/CORRECTING by any
# interrupted run and never swept, so status alone reports a run that ended
# hours ago as live -- which would make this guard unusable rather than safe.
STALE_AFTER_S = 30 * 60


def pipeline_is_live(db_path: Path) -> tuple[bool, str]:
    """`merge_proposals` does load-mutate-save on this whole file, so a
    concurrent TMUA commit would clobber this surgery or be clobbered by it.

    Three independent signals, any one of which refuses: the console being up
    (it can start the session), ANY llm_call anywhere in the last
    STALE_AFTER_S (the orchestrator may be mid-problem without having logged a
    call for it yet), and a TMUA problem mid-flight WITH recent activity of its
    own. A mid-flight row with no recent activity is reported as the stale row
    it is, rather than treated as a live run.
    """
    console_up = False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.4)
            console_up = s.connect_ex(("127.0.0.1", CONSOLE_PORT)) == 0
    except Exception:
        pass
    if console_up:
        # The console being merely OPEN is not a run: it sits idle between
        # sessions for hours. Ask it, the way audit_registry_v3 does, and
        # refuse if this session is running -- or if the answer cannot be read,
        # since refusing beats guessing.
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
        except Exception as e:
            return True, (f"the console is up on {CONSOLE_PORT} but /api/sessions could not "
                          f"be read ({e}); refusing rather than guessing")
    if not db_path.exists():
        return False, "no state DB, and nothing claims the TMUA session"

    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    now = time.time()

    newest = cur.execute("SELECT MAX(ts) t FROM llm_calls").fetchone()["t"] or 0
    if now - newest < STALE_AFTER_S:
        con.close()
        return True, (f"an llm_call landed {(now - newest) / 60:.0f} min ago; some "
                      f"session is running and may commit to a registry")

    books = ",".join("?" * len(config.SESSIONS[SESSION_KEY].books))
    rows = cur.execute(
        f"SELECT problem_id FROM problems WHERE book IN ({books}) "
        "AND status IN ('ANNOTATING','CORRECTING','MERGING')",
        config.SESSIONS[SESSION_KEY].books).fetchall()
    stale = []
    for r in rows:
        last = cur.execute("SELECT MAX(ts) t FROM llm_calls WHERE problem_id = ?",
                           (r["problem_id"],)).fetchone()["t"] or 0
        if now - last < STALE_AFTER_S:
            con.close()
            return True, (f"{r['problem_id']} is mid-flight with activity "
                          f"{(now - last) / 60:.0f} min ago")
        stale.append((r["problem_id"], (now - last) / 60))
    con.close()

    note = ""
    if stale:
        note = ("; stale mid-flight row(s) ignored: "
                + ", ".join(f"{p} (last activity {a / 60:.1f} h ago)" for p, a in stale))
    return False, (f"TMUA is idle; newest llm_call anywhere is "
                   f"{(now - newest) / 60:.0f} min old{note}")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usage_counts() -> dict[str, int]:
    """How many saved TMUA steps cite each theorem id. Scoped to this exam:
    the other registries hold their own copies of ids like
    transitivity_of_equality and are not touched by this pass."""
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
            if tid in th:
                out.append(("MERGE", tid, f"-> `{survivor}` -- {why}"))
    for tid, spec in GENERALISE.items():
        if tid in th:
            out.append(("GENERALISE", tid, f"-> `{spec['new_id']}` -- {spec['why']}"))
    for tid, spec in RESTATE.items():
        if tid in th:
            out.append(("GENERALISE", tid, f"restated in place -- {spec['why']}"))
    for tid, spec in DEMOTE.items():
        if tid in th:
            out.append(("DEMOTE_OPERATION", tid,
                        f"-> type `{spec['type_id']}` -- {spec['why']}"))
    for tid, spec in REPAIR.items():
        if tid in th:
            out.append(("REPAIR", tid, spec["why"]))
    for tid in INTEGRABILITY_PATCH:
        if tid in th:
            out.append(("REPAIR", tid,
                        "integrability/continuity was taken on a flag's word; now checked "
                        "for singularities on the interval where the integrand is concrete, "
                        "with the flag kept as the fallback for an abstract f"))
    for tid, why in REVERIFY_WHY.items():
        if tid in th:
            out.append(("REVERIFY", tid, why))
    return out


def apply_plan(registry: dict, stash_records: list) -> dict:
    th = registry["known_theorems"]
    ty = registry.setdefault("types", {})
    today = date.today().isoformat()

    # Snapshot BEFORE anything is touched. A merge survivor is mutated (its
    # `absorbed` list grows) before later steps stow it, so stowing from the
    # live dict would capture this audit's own annotations instead of the
    # pre-audit entry. "Verbatim" has to mean verbatim, or the stash is not a
    # reliable way back.
    pristine = {
        "known_theorems": copy.deepcopy(th),
        "types": copy.deepcopy(ty),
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
                    f"created {today} by audit_registry_tmua_v1 to hold what its "
                    "absorbed entries each stated in part"),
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
                + f"widened {today} by audit_registry_tmua_v1 to cover its absorbed entries")

        for tid, why in absorbed:
            if tid not in th:
                continue
            stow("known_theorems", tid, "MERGE", why, survivor)
            removed_for[tid] = f"merged into {survivor}: {why}"
            del th[tid]
            if survivor in th:
                th[survivor].setdefault("absorbed", []).append(
                    {"theorem_id": tid, "why": why})

    # --- 2. GENERALISE (new id) -------------------------------------------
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
            "consolidation_note": f"generalised {today} by audit_registry_tmua_v1 from {tid}",
        }
        del th[tid]

    # --- 3. RESTATE in place ----------------------------------------------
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
            + f"restated {today} by audit_registry_tmua_v1: {spec['why']}")

    # --- 4. DEMOTE_OPERATION ----------------------------------------------
    demotions = registry.setdefault("theorem_demotions", {})
    for tid, spec in DEMOTE.items():
        type_id = spec["type_id"]
        if type_id in NEW_TYPES and type_id not in ty:
            ty[type_id] = dict(NEW_TYPES[type_id],
                               added_in=registry.get("mathtypes_version", "0.2.0-alpha"),
                               source_problem=(th.get(tid) or {}).get("source_problem"),
                               approved_by="human",
                               consolidation_note=(
                                   f"written {today} by audit_registry_tmua_v1 to cover "
                                   f"the demoted theorem {tid}"))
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

    # --- 5. REPAIR --------------------------------------------------------
    for tid, spec in REPAIR.items():
        if tid not in th:
            continue
        stow("known_theorems", tid, "REPAIR", spec["why"], tid)
        for field in ("conditions", "conclusion"):
            if field in spec:
                th[tid][field] = spec[field]
        th[tid]["repair_note"] = f"{today} audit_registry_tmua_v1: {spec['why']}"

    # --- 6. REVERIFY ------------------------------------------------------
    for tid, why in REVERIFY_WHY.items():
        if tid not in th or tid not in VERIFICATION:
            continue
        if not any(r["id"] == tid and r["namespace"] == "known_theorems"
                   for r in stash_records):
            stow("known_theorems", tid, "REVERIFY", why, tid)
        th[tid]["verification"] = VERIFICATION[tid]
        th[tid]["repair_note"] = f"{today} audit_registry_tmua_v1: {why}"

    # --- 7. integrability guard (R4) --------------------------------------
    for tid, patch in INTEGRABILITY_PATCH.items():
        if tid not in th:
            continue
        body = th[tid].get("verification", "")
        if "_integrable_on" in body:
            continue
        if not any(r["id"] == tid and r["namespace"] == "known_theorems"
                   for r in stash_records):
            stow("known_theorems", tid, "REPAIR",
                 "integrability/continuity was taken on a flag's word", tid)
        lines = body.split("\n")
        at = 0
        for i, ln in enumerate(lines):
            if ln.strip().startswith(("import ", "from ")):
                at = i + 1
        th[tid]["verification"] = "\n".join(
            lines[:at] + [INTEGRABILITY_GUARD, patch] + lines[at:])
        th[tid]["repair_note"] = (
            f"{today} audit_registry_tmua_v1: integrability is now CHECKED for "
            "singularities on the interval where the integrand is concrete, with the "
            "flag kept as the fallback for an abstract f")

    # --- 8. bookkeeping ---------------------------------------------------
    registry["registry_generation"] = registry.get("registry_generation", 1) + 1
    registry["last_updated"] = today
    tc = registry.setdefault("theorem_consolidation", {})
    tc.setdefault("history", [])
    tc["history"].append({
        "date": today,
        "audit": "pipeline/audit_registry_tmua_v1.py",
        "removed": removed_for,
        "note": (
            "First registry-level audit of TMUA. Nothing removed outright: every entry "
            "touched survives, merged into a general statement, generalised in place, or "
            "demoted to a type WRITTEN in the same pass. The mechanical defects earlier "
            "passes chased were already gone (0 claim-blind, 0 dead, 0 sampling); what "
            "this pass found was nine entries restating one theorem in a second "
            "vocabulary, six holding the branch one problem needed, five claim gates "
            "that passed the claim's own negation, and three entries that had never "
            "verified a correct instance because they built Symbol(name, real=True) "
            "separately from sympify(expr) -- different symbols, so diff() returned 0 "
            "and subs() did nothing."),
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
        print("registries/oxford_tmua.json is rewritten wholesale on every merge, so a "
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
            tag = f"  [{u} saved TMUA step{'s' if u != 1 else ''}]" if u else "  [unused]"
            print(f"  - {tid}{tag}\n      {why}")

    leaving = set()
    for survivor, absorbed in MERGE.items():
        leaving |= {t for t, _ in absorbed}
    leaving |= set(GENERALISE)
    leaving |= set(DEMOTE)
    leaving &= set(registry.get("known_theorems", {}))
    dangling = sorted(((t, uses.get(t, 0)) for t in leaving), key=lambda kv: -kv[1])
    total = sum(n for _, n in dangling)
    print(f"\nBLAST RADIUS: {total} saved TMUA step(s) cite an id this pass retires.")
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
    print(f"stash:    {len(sim_records)} entr{'y' if len(sim_records) == 1 else 'ies'} stowed verbatim")

    if not args.apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    before_digest = _digest(REGISTRY_PATH)
    # A `.bak.<int(time.time())>` name collides when the script is run twice in
    # the same second -- the second run then OVERWRITES the first run's backup
    # with post-first-run content, and the true pre-audit state is gone. Name
    # the backup for what it is instead, and never clobber an existing one.
    backup = Path(str(REGISTRY_PATH) + ".bak.pre-audit-tmua-v1")
    if backup.exists():
        print(f"REFUSING: {backup.name} already exists, so this registry has already "
              f"been audited by this pass. Restore from it first if you mean to re-run.")
        return 4
    shutil.copy2(REGISTRY_PATH, backup)

    records: list = []
    registry = apply_plan(registry, records)

    if _digest(REGISTRY_PATH) != before_digest:
        print("ABORTED: the registry changed underneath this run -- something committed "
              "to it while the plan was being applied. Nothing written.")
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
    # drain_verify_method_staging, and each of them does load-mutate-save on
    # the whole file. A batch written here is lost if any of them held an older
    # copy in memory -- which is not hypothetical: it happened to this batch on
    # 2026-09-17. So the authoritative copy of this pass's stash is a sidecar
    # named for THIS registry, which nothing else writes; the shared file gets
    # the same batch, and the append is read back to confirm it landed.
    sidecar = Path(str(REGISTRY_PATH).replace(".json", "")) .with_suffix(
        ".stash.audit-tmua-v1.json")
    config.save_json_atomic(sidecar, records)

    stash["stashed"].append({
        "date": date.today().isoformat(),
        "audit": "pipeline/audit_registry_tmua_v1.py",
        "registry": "registries/oxford_tmua.json",
        "registry_generation_before": registry.get("registry_generation", 1) - 1,
        "also_at": sidecar.name,
        "entries": records,
    })
    config.save_json_atomic(config.REGISTRY_STASH_PATH, stash)
    registry_io.save_registry(registry, REGISTRY_PATH)

    landed = any(b.get("audit", "").endswith("audit_registry_tmua_v1.py")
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
