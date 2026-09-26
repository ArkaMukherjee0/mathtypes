# -*- coding: utf-8 -*-
"""Registry-level audit of `registries/brazil_ita_ime.json` (2026-09-17).

Run: python pipeline/audit_registry_brazil_v1.py [--dry-run]

The file was split out of registry.json at generation 63 carrying nine
already-audited theorems; an annotation run over the ITA/IME training set then
added twenty-five more, all approved by `gemini-3-1-pro` and none by a human.
Five of those twenty-five share a `source_problem` with another, which is test 7
of `annotate_fused.md` going unenforced, and four are demonstrably broken. Every
defect cited in a `reason` below was reproduced by executing the real verifier,
not by reading:

  * `law_of_sines` PASSED the claim `1 = 99` on valid triangle data -- its
    central assertion is an algebraic identity and the claim is only consulted
    when an optional `claimed_relation` condition happens to be supplied.
  * `mutually_exclusive_events_sum`'s only saved use ERRORed.
  * `geometric_series_sum` PASSED `Sum((5/36)**k, (k, 0, oo)) = 1/(1 - 4/36)`,
    whose left-hand series is not the one summed on the right.
  * `tangent_circles_centre_distance` PASSED r1 = r2 = 3, internal, d = 0 --
    two identical circles declared internally tangent.
  * `cyclic_quadrilateral_opposite_angles_supplementary` PASSED "not cyclic" for
    two symbolic angles, concluding from ignorance.
  * `angles_in_same_segment_equal` PASSED `angle1 = angle2` for 40 and 55.
  * `quadratic_extremum` PASSED both `max` and `min` for one symbolic
    coefficient of undetermined sign.

Nothing is deleted. Every entry touched -- including those that survive in
modified form -- is copied verbatim and complete into `registry_stash.json`
under a new batch, so any decision here is reversible by pasting its
`definition` back.

Companion test: `pipeline/test_registry_audit_brazil.py`.
"""
import copy
import json
import os
import socket
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REGISTRY = os.path.join(ROOT, 'registries', 'brazil_ita_ime.json')
STASH = os.path.join(ROOT, 'registry_stash.json')
DB = os.path.join(ROOT, 'pipeline_state.sqlite3')

DATE = '2026-09-17'
AUDIT = 'pipeline/audit_registry_brazil_v1.py'
REGISTRY_REL = 'registries/brazil_ita_ime.json'
IDLE_SECONDS = 900


# ═══════════════════════════════════════════════════════════════════
# SAFETY GATES
# ═══════════════════════════════════════════════════════════════════

def check_pipeline_idle():
    """`merge_proposals` does load-mutate-save on the whole registry, so a
    concurrent commit silently clobbers one side. Refuse if a run is live."""
    problems = []
    s = socket.socket()
    s.settimeout(0.4)
    try:
        s.connect(('127.0.0.1', 8420))
        problems.append('the pipeline console is listening on 8420 -- a run may be in progress')
    except Exception:
        pass
    finally:
        s.close()
    try:
        con = sqlite3.connect('file:%s?mode=ro' % DB.replace('\\', '/'), uri=True)
        row = con.execute('select ts, stage, problem_id from llm_calls order by ts desc limit 1').fetchone()
        con.close()
        if row:
            age = time.time() - row[0]
            if age < IDLE_SECONDS:
                problems.append('llm_calls has activity %.1f min ago (%s / %s)' % (age / 60, row[1], row[2]))
            else:
                print('  gate: newest llm_call %.1f min ago (%s / %s) -- idle' % (age / 60, row[1], row[2]))
    except Exception as exc:
        problems.append('could not read llm_calls: %s' % exc)
    return problems


# ═══════════════════════════════════════════════════════════════════
# THE AUTHORED VERIFICATION BODIES
# ═══════════════════════════════════════════════════════════════════

# The prelude is split so each body carries only the helpers it uses. It is
# pasted into every annotation prompt whenever registry_io falls through to
# printing a body (which happens for any body that scans `conditions`
# dynamically), and a helper nobody calls costs tokens on every problem
# forever. Compose with `_pre(...)`.

_P_HEAD = r'''
import sympy

def _txt(x):
    return str(x).replace('^', '**').strip()

def _get(*names):
    for _n in names:
        if _n in conditions and str(conditions[_n]).strip() not in ('', 'None'):
            return conditions[_n]
    return None
'''

_P_FLAG = r'''
def _flag(*names):
    _v = _get(*names)
    return str(_v).strip().lower() in ('true', '1', 'yes') if _v is not None else False
'''

_P_ZERO = r'''
def _zero(e):
    """Is e identically zero? `simplify` alone is not enough. At n = 5 it cannot
    reduce cos(pi/5) - sin(pi/5)*cot(pi/5) past a nested surd whose value is 0,
    which would FAIL a correct pentagon claim; and an unevaluated Sum has to be
    done before it can be compared."""
    try:
        e = sympy.sympify(e)
    except Exception:
        return False
    try:
        e = e.doit()
    except Exception:
        pass
    for _f in (lambda z: z, sympy.radsimp, sympy.expand_trig, sympy.expand_func):
        try:
            if sympy.simplify(_f(e)) == 0:
                return True
        except Exception:
            pass
    try:
        if not e.free_symbols:
            _terms = list(e.args) if e.is_Add else [e]
            _scale = max([abs(complex(sympy.N(_t, 40))) for _t in _terms] + [1.0])
            if abs(complex(sympy.N(e, 40))) < 1e-30 * _scale:
                return True
    except Exception:
        pass
    return False
'''

_P_EXPR = r'''
def _names_as_symbols(text):
    """S, N, O, Q, beta, gamma, zeta ... resolve to SymPy singletons and function
    classes, not to expressions, so 'S = 35' and 'alpha + beta = pi' blow up on
    the arithmetic. Bind every such bare name -- one not being called -- to a
    plain Symbol before parsing."""
    import re as _re
    _loc = {}
    for _nm in set(_re.findall(r'[A-Za-z_][A-Za-z_0-9]*(?!\s*\()', str(text))):
        try:
            _v = sympy.sympify(_nm)
        except Exception:
            _loc[_nm] = sympy.Symbol(_nm)
            continue
        if not isinstance(_v, sympy.Expr) or isinstance(_v, sympy.logic.boolalg.BooleanAtom):
            _loc[_nm] = sympy.Symbol(_nm)
    return _loc

def _expr(t):
    """Parse one side of a claim, tolerating names that shadow SymPy objects."""
    _s = _txt(t)
    assert _s, 'empty side in the claimed conclusion'
    _v = sympy.sympify(_s, locals=_names_as_symbols(_s))
    if isinstance(_v, sympy.Expr) and not isinstance(_v, sympy.logic.boolalg.BooleanAtom):
        return _v
    if _s.isidentifier():
        return sympy.Symbol(_s)
    raise ValueError('could not parse %r as an expression' % (t,))
'''

_P_PARTS = r'''
def _parts(s):
    """(lhs, rhs) of a claimed equation; (None, value) when it is a bare value."""
    _t = _txt(s)
    assert _t, 'no conclusion claimed'
    if _t.startswith('Eq('):
        _e = sympy.sympify(_t, evaluate=False)
        assert isinstance(_e, sympy.Equality), 'conclusion must be an equation'
        return _e.lhs, _e.rhs
    if '=' in _t:
        _l, _sep, _r = _t.partition('=')
        return _expr(_l), _expr(_r)
    return None, _expr(_t)
'''

_P_STATES = r'''
from sympy.core.function import AppliedUndef

def _is_label(e):
    """An opaque name standing for the quantity computed -- `P_W1`, `d`, `total`,
    `P(A)`. Annotators legitimately write `P_W1 = 3/5`, so such a side carries no
    mathematical claim. Anything with structure does. A name that is itself a
    condition key is NOT opaque: it has a declared value."""
    if isinstance(e, sympy.Symbol):
        return str(e) not in set(map(str, conditions))
    if isinstance(e, AppliedUndef):
        return e.func.__name__ not in set(map(str, conditions))
    return False

def _states(claim, target, why):
    """THE ONE-SIDE RULE. A claimed equation states `target` when one side equals
    it AND the other side is either an opaque label or equal to it too.

    Checking only `lhs == target or rhs == target` accepts any equation with one
    correct side: it passed `Sum((5/36)**k, (k, 0, oo)) = 1/(1 - 4/36)`, whose
    left-hand series is not the one summed on the right, and
    `Sum(2**k, (k, 1, n)) = 2*(2**n - 1)/(2 - 2)`, whose right side is zoo."""
    _L, _R = _parts(claim)
    if _L is None:
        assert _zero(_R - target), '%s: expected %s, the claim gives %s' % (why, target, _R)
        return
    _lo = _zero(_L - target)
    _ro = _zero(_R - target)
    assert _lo or _ro, '%s: neither side of the claim equals %s' % (why, target)
    _other = _R if _lo else _L
    assert _is_label(_other) or _zero(_other - target), (
        '%s: one side is %s, but the other side %s is neither an opaque label nor '
        'equal to it -- the claimed equation is false' % (why, target, _other))
'''


def _pre(*parts):
    return ''.join(parts)


PRELUDE = _pre(_P_HEAD, _P_FLAG, _P_ZERO, _P_EXPR, _P_PARTS, _P_STATES)
# every helper except _flag
_PRE_STATES = _pre(_P_HEAD, _P_ZERO, _P_EXPR, _P_PARTS, _P_STATES)
# parsing and comparison, no _states
_PRE_PARTS = _pre(_P_HEAD, _P_ZERO, _P_EXPR, _P_PARTS)
# comparison only
_PRE_ZERO = _pre(_P_HEAD, _P_ZERO)


GEOMETRIC_SERIES_SUM = _PRE_STATES + r'''
r = _expr(_get('ratio', 'common_ratio', 'r'))
_a_raw = _get('first_term', 'a')
a = _expr(_a_raw) if _a_raw is not None else sympy.Integer(1)
_n_raw = _get('num_terms', 'n', 'number_of_terms')

if _n_raw is not None:
    # FINITE partial sum. r = 1 is not an excluded case, it is a branch:
    # the closed form has a zero denominator there and the sum is n*a.
    n = _expr(_n_raw)
    if n.is_number:
        assert n.is_integer and n > 0, 'the number of terms must be a positive integer'
    if _zero(r - 1):
        target = sympy.simplify(n * a)
        why = 'at r = 1 the sum of n terms is n*a'
    else:
        target = sympy.simplify(a * (r**n - 1) / (r - 1))
        why = 'the sum of the first n terms is a*(r**n - 1)/(r - 1)'
else:
    # INFINITE series. Convergence is the hypothesis that can fail.
    if r.is_number:
        assert sympy.Abs(r) < 1, \
            'a + a*r + a*r**2 + ... converges only for |r| < 1; got r = %s' % (r,)
    else:
        assert not _zero(r - 1), 'r = 1 diverges'
    target = sympy.simplify(a / (1 - r))
    why = 'the infinite geometric series sums to a/(1 - r)'

_states(conclusion_claimed, target, why)
'''


PROBABILITY_ADDITIVITY = PRELUDE + r'''
def _prob(x):
    _v = _expr(x)
    if _v.is_number:
        assert 0 <= _v <= 1, 'a probability must lie in [0, 1]; got %s' % (_v,)
    return _v

px = _get('prob_x', 'prob_a', 'p_x')
py = _get('prob_y', 'prob_b', 'p_y')
pxy = _get('prob_xy', 'prob_ab', 'intersection_prob')
comp = _get('complement_prob', 'complement_event')
ev = _get('event_prob', 'event', 'p')
lst = _get('probabilities', 'event_probs')

if px is not None and py is not None and pxy is not None:
    target = sympy.simplify(_prob(px) + _prob(py) - _prob(pxy))
    why = 'P(X union Y) = P(X) + P(Y) - P(X and Y)'
elif comp is not None or ev is not None:
    # The complement reading: additivity on the disjoint pair {A, A^c}
    # together with P(omega) = 1.
    _known = comp if comp is not None else ev
    target = sympy.simplify(1 - _prob(_known))
    why = 'P(A) = 1 - P(A complement)'
else:
    if lst is not None:
        # `probabilities` is, by this entry's contract, the list of probabilities
        # of PAIRWISE DISJOINT events -- supplying it is the disjointness
        # assertion. It arrives as a JSON list or as a bracketed string; reading
        # it through the bare name instead is what killed the absorbed
        # `mutually_exclusive_events_sum` ('str' has no attribute 'is_real').
        if isinstance(lst, (list, tuple)):
            _items = [str(t) for t in lst]
        else:
            _items = [t.strip() for t in _txt(lst).strip('[]()').split(',') if t.strip()]
        assert _items, 'the individual event probabilities must be supplied'
        _vals = [_prob(t) for t in _items]
    else:
        assert _flag('mutually_exclusive', 'disjoint', 'pairwise_disjoint'), (
            'without the intersection probability the events must be asserted '
            'pairwise disjoint -- additivity is false for overlapping events')
        # Probed by literal name rather than by scanning `conditions`, so the
        # input contract stays static and registry_io can advertise the keys
        # instead of pasting this whole body into every annotation prompt.
        _vals = []
        for _nm in ('event1_prob', 'event2_prob', 'event3_prob', 'event4_prob',
                    'event5_prob', 'event6_prob', 'event7_prob', 'event8_prob'):
            _v = _get(_nm)
            if _v is not None:
                _vals.append(_prob(_v))
        assert _vals, ('the individual event probabilities must be supplied, as a '
                       "'probabilities' list or as event1_prob, event2_prob, ...")
    target = sympy.simplify(sum(_vals, sympy.Integer(0)))
    if target.is_number:
        assert target <= 1, \
            ('the probabilities sum to %s > 1, so the events cannot be pairwise '
             'disjoint' % (target,))
    why = 'P(disjoint union) = the sum of the individual probabilities'

_states(conclusion_claimed, target, why)
'''


CIRCLE_PAIR = _PRE_STATES + r'''
import re
r1 = _expr(_get('r1', 'circle1_radius', 'radius1'))
r2 = _expr(_get('r2', 'circle2_radius', 'radius2'))
for _nm, _v in (('r1', r1), ('r2', r2)):
    if _v.is_number:
        assert _v > 0, '%s must be a positive radius' % _nm
lo = sympy.Abs(r1 - r2)
hi = r1 + r2
_d_raw = _get('d', 'center_distance', 'centre_distance', 'distance')
_kind = str(_get('tangency', 'tangency_type') or '').strip().lower()

if _kind:
    # -- TANGENCY READING -- the configuration is the hypothesis and the centre
    # distance is the conclusion. Tangency is characterised by d: externally
    # tangent exactly when d = r1 + r2, internally tangent exactly when
    # d = |r1 - r2|.
    assert _kind.startswith('ext') or _kind.startswith('int'), \
        "tangency must be 'external' or 'internal'"
    if _kind.startswith('int'):
        # |r1 - r2| = 0 is two IDENTICAL circles, which meet everywhere rather
        # than at one point. Internal tangency needs distinct radii.
        assert not _zero(r1 - r2), (
            'equal radii and d = 0 are two identical circles, not internally '
            'tangent ones; internal tangency requires r1 != r2')
    target = sympy.simplify(hi if _kind.startswith('ext') else lo)
    if _d_raw is not None:
        _d = _expr(_d_raw)
        assert _zero(_d - target), \
            '%s tangency forces d = %s, but d = %s was supplied' % (_kind, target, _d)
    _states(conclusion_claimed, target,
            'the centre distance of %sernally tangent circles' % _kind[:3])
else:
    # -- CLASSIFICATION READING -- d is known and decides the configuration,
    # and with it the number of common tangents.
    assert _d_raw is not None, \
        'either the centre distance or the tangency type must be supplied'
    d = _expr(_d_raw)
    if d.is_number:
        assert d >= 0, 'the centre distance must be non-negative'
    assert not (_zero(d) and _zero(r1 - r2)), \
        'identical circles share infinitely many common tangents; the classification does not apply'
    dlo = sympy.simplify(d - lo)
    dhi = sympy.simplify(d - hi)
    assert dlo.is_number and dhi.is_number, 'radii and centre distance must be numeric to classify'
    if dhi > 0:
        expected, config = 4, 'separate'
    elif dhi == 0:
        expected, config = 3, 'externally tangent'
    elif dlo > 0:
        expected, config = 2, 'intersecting'
    elif dlo == 0:
        expected, config = 1, 'internally tangent'
    else:
        expected, config = 0, 'one inside the other'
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
    assert got == expected, (
        'd = %s against |r1 - r2| = %s and r1 + r2 = %s puts the circles %s, which '
        'gives %d common tangents, not %d' % (d, lo, hi, config, expected, got))
'''


TRIANGLE_CONGRUENCE = _pre(_P_HEAD, _P_FLAG, _P_ZERO, _P_EXPR) + r'''
VALID = {'SSS': 3, 'SAS': 3, 'ASA': 3, 'AAS': 3, 'SAA': 3, 'HL': 2, 'RHS': 2}
REFUTED = {
    'SSA': 'SSA is the ambiguous case: two sides and a non-included angle do not '
           'determine the triangle. Its one valid instance is HL, where the angle '
           'is right.',
    'ASS': 'ASS is SSA written backwards; see SSA.',
    'AAA': 'AAA gives similarity, not congruence.',
}
_crit = str(_get('criterion', 'congruence_criterion', 'rule') or '').strip().upper().replace('-', '').replace(' ', '')
_right = _flag('right_angle1') and _flag('right_angle2')
if not _crit:
    # An entry cited with the right-angle flags and a hypotenuse pair is HL;
    # that is the contract hypotenuse_leg_congruence had before it was absorbed.
    assert _right and _get('hypotenuse1') is not None, \
        'the congruence criterion must be named (one of %s)' % sorted(VALID)
    _crit = 'HL'
assert _crit not in REFUTED, REFUTED.get(_crit, '')
assert _crit in VALID, \
    "'%s' is not a congruence criterion; use one of %s" % (_crit, sorted(VALID))

# The corresponding parts, named from a fixed vocabulary rather than found by
# scanning `conditions`: an annotator can read the accepted keys off this list,
# and the entry's input contract stays static, so registry_io can advertise the
# keys instead of pasting this whole body into every annotation prompt.
PART_NAMES = ('side', 'sidea', 'sideb', 'sidec', 'side_a', 'side_b', 'side_c',
              'base', 'leg', 'lega', 'legb', 'hypotenuse',
              'angle', 'anglea', 'angleb', 'anglec', 'angle_a', 'angle_b', 'angle_c',
              'included_angle', 'included_side')
_pairs = []
for _base in PART_NAMES:
    _v1, _v2 = _get(_base + '1'), _get(_base + '2')
    if _v1 is None and _v2 is None:
        continue
    assert _v1 is not None and _v2 is not None, \
        'part %s was given for only one of the two triangles' % _base
    _e1, _e2 = _expr(_v1), _expr(_v2)
    assert _zero(_e1 - _e2), \
        'corresponding parts %s1 = %s and %s2 = %s are not equal' % (_base, _e1, _base, _e2)
    _pairs.append(_base)
assert _pairs, (
    'the corresponding equal parts must be supplied as matched pairs from %s, '
    'suffixed 1 and 2 (side1/side2, anglea1/anglea2, ...)' % (PART_NAMES,))

if _crit in ('HL', 'RHS'):
    assert _right, 'HL/RHS requires both triangles to be right-angled'
    _h = _get('hypotenuse1', 'hyp1')
    _l = _get('leg1')
    assert _h is not None and _l is not None, 'HL/RHS needs a hypotenuse pair and a leg pair'
    _diff = sympy.simplify(_expr(_h) - _expr(_l))
    if _diff.is_number:
        assert _diff > 0, 'in a right triangle the hypotenuse must exceed the leg'
assert len(_pairs) >= VALID[_crit], \
    '%s needs %d pairs of corresponding equal parts; %d supplied' % (_crit, VALID[_crit], len(_pairs))

low = str(conclusion_claimed).lower()
assert 'congruent' in low or 'congruence' in low or '≅' in str(conclusion_claimed), \
    'the conclusion must state the congruence of the two triangles'
assert not any(_n in low for _n in ('not congruent', 'are not', 'is not', 'similar but')), \
    'the criterion holds, so the triangles ARE congruent; the claim denies it'
'''


REGULAR_POLYGON_METRICS = _PRE_STATES + r'''
nv = _expr(_get('n', 'sides', 'num_sides'))
if nv.is_number:
    assert nv.is_integer and nv >= 3, 'a regular polygon needs an integer n >= 3'

# The relations are carried by a circumradius R: s = 2 R sin(pi/n),
# apo = R cos(pi/n), P = n s, Area = (1/2) apo P. Everything else follows.
_R = sympy.Symbol('_R_polygon', positive=True)
_side_of_R = 2 * _R * sympy.sin(sympy.pi / nv)
_apo_of_R = _R * sympy.cos(sympy.pi / nv)
MODEL = {
    'circumradius': _R,
    'side': _side_of_R,
    'apothem': _apo_of_R,
    'perimeter': nv * _side_of_R,
    'area': sympy.Rational(1, 2) * _apo_of_R * nv * _side_of_R,
}
ALIAS = {'r': 'circumradius', 'radius': 'circumradius', 'circumradius': 'circumradius',
         's': 'side', 'side': 'side', 'side_length': 'side', 'l': 'side',
         'a': 'apothem', 'apothem': 'apothem', 'inradius': 'apothem',
         'p': 'perimeter', 'perimeter': 'perimeter',
         'area': 'area'}

# Symbol-name mode: the conditions name the symbols the claim is written in
# ('apothem': 'a_8', 'side': 'l_8'), so substitute each named symbol by its
# model value and require the claimed equation to become an identity.
_subs = {}
for _key, _canon in ALIAS.items():
    _v = _get(_key)
    if _v is None:
        continue
    _sym = _expr(_v)
    if isinstance(_sym, sympy.Symbol):
        _subs[_sym] = MODEL[_canon]

if _subs:
    L, Rr = _parts(conclusion_claimed)
    assert L is not None, 'the conclusion must be an equation between the named quantities'
    _d = (L - Rr).subs(_subs)
    _d = sympy.simplify(_d.rewrite(sympy.sin))
    assert _zero(_d), (
        'the claimed relation is not a regular-polygon identity: with '
        'side = 2 R sin(pi/n) and apothem = R cos(pi/n) it does not reduce to 0 '
        '(residual %s)' % (_d,))
else:
    # Value mode: one quantity is known, another is claimed.
    _known = None
    for _key, _canon in ALIAS.items():
        _v = _get(_key)
        if _v is None:
            continue
        _e = _expr(_v)
        if not isinstance(_e, sympy.Symbol):
            _known = (_canon, _e)
            break
    assert _known is not None, \
        'supply one metric quantity (side, apothem, circumradius, perimeter or area)'
    _want = str(_get('quantity', 'find', 'target') or '').strip().lower()
    if not _want:
        L, _Rr = _parts(conclusion_claimed)
        _want = str(L).strip().lower() if L is not None and isinstance(L, sympy.Symbol) else ''
    _want = ALIAS.get(_want, _want)
    assert _want in MODEL, \
        "name the quantity claimed ('quantity': one of %s)" % sorted(MODEL)
    # solve the difference rather than building an Eq: a concrete Eq collapses to
    # True/False, which is why this registry requires evaluate=False everywhere.
    _sols = sympy.solve(sympy.together(MODEL[_known[0]] - _known[1]), _R, dict=True)
    assert _sols, 'could not solve for the circumradius from %s = %s' % _known
    target = sympy.simplify(MODEL[_want].subs(_sols[0]))
    _states(conclusion_claimed, target,
            'the %s of a regular %s-gon with %s = %s' % (_want, nv, _known[0], _known[1]))
'''


REGULAR_TETRAHEDRON_METRICS = _PRE_STATES + r'''
a = _expr(_get('edge', 'edge_length', 'a', 'side'))
if a.is_number:
    assert a > 0, 'the edge length must be positive'
MODEL = {
    'height': a * sympy.sqrt(6) / 3,
    'volume': a**3 * sympy.sqrt(2) / 12,
    'circumradius': a * sympy.sqrt(6) / 4,
    'inradius': a * sympy.sqrt(6) / 12,
    'face_area': a**2 * sympy.sqrt(3) / 4,
    'surface_area': a**2 * sympy.sqrt(3),
    'edge': a,
}
ALIAS = {'height': 'height', 'h': 'height', 'altitude': 'height',
         'volume': 'volume', 'v': 'volume',
         'circumradius': 'circumradius', 'circumsphere_radius': 'circumradius',
         'r_circ': 'circumradius',
         'inradius': 'inradius', 'insphere_radius': 'inradius', 'r_in': 'inradius',
         'face_area': 'face_area', 'area_of_face': 'face_area',
         'surface_area': 'surface_area', 'total_area': 'surface_area'}

_want = str(_get('quantity', 'find', 'target') or '').strip().lower()
if not _want:
    # the claim names it: 'height = x*sqrt(6)/3'
    L, _R = _parts(conclusion_claimed)
    if L is not None and isinstance(L, sympy.Symbol):
        _want = str(L).strip().lower()
_want = ALIAS.get(_want, _want)
assert _want in MODEL and _want != 'edge', \
    ("name the quantity claimed, as a 'quantity' condition or as the left-hand "
     'side of the claim: one of %s' % sorted(ALIAS))
target = sympy.simplify(MODEL[_want])
_states(conclusion_claimed, target,
        'the %s of a regular tetrahedron of edge %s' % (_want, a))
'''


LAW_OF_SINES = _PRE_STATES + r'''
# Collect the (side, opposite angle) pairs. Standard naming: the side opposite
# angle A is a, so a bare angle name recovers its side when only one was given.
PAIRS = [(('side1', 'side_a', 'a'),
          ('angle1', 'opposite_angle1', 'side_a_opposite', 'angle_A', 'A')),
         (('side2', 'side_b', 'side_c', 'b', 'c'),
          ('angle2', 'opposite_angle2', 'side_c_opposite', 'angle_B', 'angle_C', 'B', 'C')),
         (('side3',), ('angle3',))]
pairs = []
for _sk, _ak in PAIRS:
    _s, _ang = _get(*_sk), _get(*_ak)
    if _s is None and _ang is not None and str(_ang).isalpha():
        _s = str(_ang).lower()
    if _s is not None and _ang is not None:
        pairs.append((_expr(_s), _expr(_ang)))
assert len(pairs) >= 2, \
    'the law of sines needs at least two (side, opposite angle) pairs; got keys %s' % sorted(conditions)

for _s, _ang in pairs:
    if _ang.is_number:
        assert 0 < _ang < sympy.pi, 'an interior angle must lie strictly between 0 and pi'

# The common ratio. That every pair gives the SAME ratio is the law, and it is
# the hypothesis that fails when the data do not come from one triangle.
k = sympy.simplify(pairs[0][0] / sympy.sin(pairs[0][1]))
for _s, _ang in pairs[1:]:
    if not (_s.free_symbols or _ang.free_symbols
            or pairs[0][0].free_symbols or pairs[0][1].free_symbols):
        assert _zero(_s - k * sympy.sin(_ang)), (
            'the supplied data are not from one triangle: %s/sin(%s) = %s but '
            '%s/sin(%s) = %s' % (pairs[0][0], pairs[0][1], k, _s, _ang,
                                 sympy.simplify(_s / sympy.sin(_ang))))
_Rr = _get('circumradius', 'R')
if _Rr is not None:
    _Rv = _expr(_Rr)
    assert _zero(k - 2 * _Rv), \
        'a/sin(A) = 2R: the common ratio is %s, but 2R = %s' % (k, 2 * _Rv)

claim = _get('claimed_relation') or conclusion_claimed
_unknown_angle = _get('unknown_angle', 'solve_for_angle')
if _unknown_angle is not None:
    # Solving for a side from its opposite angle.
    target = sympy.simplify(k * sympy.sin(_expr(_unknown_angle)))
    _states(claim, target, 'the side opposite %s is (a/sin A)*sin of it' % _unknown_angle)
else:
    # The claim must BE the law of sines for these pairs. Asserting an algebraic
    # identity between the ratio and cross-multiplied forms, as this body used
    # to, is true whatever is claimed -- it passed the claim `1 = 99`.
    #
    # Two readings, because a step may either state the relation while a side is
    # still unknown (p/sin(pi/6) = 2/sin(pi/2), whose content is 2p - 2 = 0) or
    # state it once everything is numeric (where the relation is already 0 and
    # the claim has to be an identity).
    L, R = _parts(claim)
    assert L is not None, \
        'the conclusion must be a relation between the sides and the sines of their opposite angles'
    diff = sympy.simplify(L - R)
    ok = False
    for _i in range(len(pairs)):
        for _j in range(len(pairs)):
            if _i == _j:
                continue
            _si, _ai = pairs[_i]
            _sj, _aj = pairs[_j]
            for _rel in (sympy.simplify(_si / sympy.sin(_ai) - _sj / sympy.sin(_aj)),
                         sympy.simplify(_si * sympy.sin(_aj) - _sj * sympy.sin(_ai))):
                if _zero(_rel):
                    ok = ok or _zero(diff)
                    continue
                if _zero(diff):
                    continue
                _ratio = sympy.simplify(diff / _rel)
                if not _ratio.free_symbols and _ratio.is_number and _ratio != 0:
                    ok = True
            if ok:
                break
        if ok:
            break
    assert ok, (
        'the claimed relation is not the law of sines for the given pairs: '
        'a/sin(A) = %s, and the claim reduces to %s = 0' % (k, diff))
'''


CYCLIC_QUAD = _PRE_PARTS + r'''
a1 = _get('angle1')
a2 = _get('angle2')
assert a1 is not None and a2 is not None, 'both opposite angles must be supplied'
v1 = _expr(a1)
v2 = _expr(a2)
s = sympy.simplify(v1 + v2)
low = str(conclusion_claimed).lower()
is_cyclic_cond = conditions.get('is_cyclic')

if is_cyclic_cond is not None:
    # Reverse reading: cyclicity is the hypothesis, the angle sum the conclusion.
    assert str(is_cyclic_cond).strip().lower() in ('true', '1', 'yes'), \
        'the reverse direction requires is_cyclic to be True'
    L, R = _parts(conclusion_claimed)
    assert L is not None, 'the conclusion must be an equation relating the angles'
    assert _zero((L - R) - (s - sympy.pi)) or _zero((L - R) + (s - sympy.pi)), \
        'the quadrilateral is cyclic, so its opposite angles must sum to pi'
else:
    # Forward reading: the angle sum decides cyclicity -- but only when it is
    # DECIDABLE. Two symbolic angles do not sum to pi syntactically, and this
    # branch used to read that as a proof of non-cyclicity.
    _supplementary = _zero(s - sympy.pi)
    if not _supplementary:
        assert s.is_number, (
            'angle1 + angle2 = %s cannot be compared with pi symbolically, so '
            'cyclicity is undecided here; supply numeric angles or a prior step '
            'establishing the sum' % (s,))
    denies = any(w in low for w in ('not cyclic', 'not inscrib', 'no circle',
                                    'cannot be inscribed', 'not concyclic'))
    if _supplementary:
        assert not denies, \
            'opposite angles sum to pi, so the quadrilateral IS cyclic; the claim denies it'
        assert any(w in low for w in ('cyclic', 'inscrib', 'concyclic', 'circle')), \
            'the conclusion must state cyclicity'
    else:
        assert denies, (
            'opposite angles sum to %s != pi, so the quadrilateral is NOT cyclic; '
            'the claim asserts it is' % (s,))
'''


SAME_SEGMENT = _PRE_PARTS + r'''
flag = str(conditions.get('same_segment', '')).strip().lower()
assert flag in ('true', '1', 'yes', 'same'), \
    'hypothesis: both angles stand on the same chord from the same arc'
angle_keys = [k for k in conditions if str(k).startswith('angle')]
assert len(angle_keys) == 2, 'must provide exactly two angles (e.g. angle1 and angle2)'
k1, k2 = angle_keys
sym_k1, sym_k2 = sympy.Symbol(str(k1)), sympy.Symbol(str(k2))
v1, v2 = _expr(conditions[k1]), _expr(conditions[k2])

# The conditions must not already contradict the conclusion. Matching only the
# condition KEYS let (40, 55) be declared equal.
if v1.is_number and v2.is_number:
    assert _zero(v1 - v2), (
        'the supplied angles %s = %s and %s = %s are unequal, so they cannot be '
        'inscribed angles on the same arc of the same chord' % (k1, v1, k2, v2))

L, R = _parts(conclusion_claimed)
assert L is not None, 'the conclusion must equate the two inscribed angles'
keys_eq = (_zero(L - sym_k1) and _zero(R - sym_k2)) or (_zero(L - sym_k2) and _zero(R - sym_k1))
vals_eq = (_zero(L - v1) and _zero(R - v2)) or (_zero(L - v2) and _zero(R - v1))
assert keys_eq or vals_eq, (
    'the conclusion must equate the two angles (by their names %s, %s or their '
    'values %s, %s)' % (k1, k2, v1, v2))
'''


SIDE_ANGLE = _PRE_ZERO + r'''
raw = _txt(_get('sides', 'side_lengths'))
s = [sympy.sympify(t.strip()) for t in raw.split(',') if t.strip()]
assert len(s) == 3, 'need exactly three sides'

def _pos(expr):
    e = sympy.simplify(expr)
    if e.is_positive:
        return True
    try:
        return float(e.evalf()) > 0
    except Exception:
        return False

a, b, c = s
assert _pos(a + b - c) and _pos(a + c - b) and _pos(b + c - a), 'degenerate or invalid triangle'

claim = str(conclusion_claimed).lower()
assert 'opposite' in claim, "the conclusion must name the side using 'opposite'"

def _side(tok):
    """Read a side out of a phrase. Only a parse that is ACTUALLY one of the
    three sides is accepted, so 'opposite 4 is greater than' yields 4 and a
    number that is not a side is refused rather than silently used."""
    t = tok.strip().rstrip('.,;').replace('^', '**')
    parts = t.split()
    cands = [t]
    for i in range(len(parts)):
        cands.append(' '.join(parts[i:]))
        cands.append(' '.join(parts[:len(parts) - i]))
    for c in cands:
        c = c.strip().rstrip('.,;')
        if not c:
            continue
        try:
            v = sympy.sympify(c)
        except Exception:
            continue
        if isinstance(v, sympy.Expr) and any(_zero(x - v) for x in s):
            return v
    raise AssertionError("could not read one of the triangle's sides out of %r" % (tok,))

is_smallest = 'smallest' in claim or 'least' in claim
is_largest = 'largest' in claim or 'greatest' in claim or 'biggest' in claim

if is_smallest or is_largest:
    claimed_side = _side(claim.split('opposite')[-1])
    others = [x for x in s if not _zero(x - claimed_side)]
    assert len(others) == 2, 'the extreme side must be unique'
    if is_smallest:
        assert all(_pos(x - claimed_side) for x in others), \
            'the claimed side is not the strictly smallest'
    else:
        assert all(_pos(claimed_side - x) for x in others), \
            'the claimed side is not the strictly largest'
else:
    # The general ordering the conclusion promises: the angle opposite the
    # longer side is the larger. Restricting the body to smallest/largest made
    # the entry refuse the statement it is named after.
    _tokens = claim.split('opposite')
    assert len(_tokens) >= 3, (
        "state which angle is larger, as 'the angle opposite X is greater than "
        "the angle opposite Y', or name the smallest/largest angle")
    _mid = _tokens[1]
    _cut, bigger_first = None, None
    for _w, _big in (('greater', True), ('larger', True), ('exceeds', True),
                     ('bigger', True), ('>', True), ('less', False),
                     ('smaller', False), ('below', False), ('<', False)):
        _i = _mid.lower().find(_w)
        if _i >= 0 and (_cut is None or _i < _cut):
            _cut, bigger_first = _i, _big
    assert _cut is not None, \
        'say whether the first angle is greater or less than the second'
    first = _side(_mid[:_cut])
    second = _side(_tokens[2])
    hi, lo = (first, second) if bigger_first else (second, first)
    assert _pos(hi - lo), (
        'the angle opposite %s exceeds the angle opposite %s only when %s > %s, '
        'which is false here' % (hi, lo, hi, lo))
'''


QUADRATIC_EXTREMUM = _pre(_P_HEAD, _P_ZERO, _P_EXPR) + r'''
var = sympy.Symbol(str(_get('var') or 'x'))
e = _expr(conditions['expr'])
ca = _expr(conditions['a'])
cb = _expr(conditions['b'])
cc = _expr(conditions['c'])
ps = [sympy.Symbol(t.strip(), positive=True)
      for t in str(conditions.get('positive_symbols', '')).split(',') if t.strip()]
mapping = {sympy.Symbol(p.name): p for p in ps}
ca2, cb2, cc2, e2 = ca.subs(mapping), cb.subs(mapping), cc.subs(mapping), e.subs(mapping)
assert sympy.simplify(ca2) != 0, 'the leading coefficient is zero: not a quadratic, no vertex extremum'
assert _zero(e2 - (ca2 * var**2 + cb2 * var + cc2)), \
    'expr does not equal a*var^2 + b*var + c with the supplied coefficients'

s_low = str(conclusion_claimed).lower()
kind = 'max' if 'max' in s_low else ('min' if 'min' in s_low else None)
assert kind is not None, 'the conclusion must state whether the extremum is a max or a min'

# The SIGN of the leading coefficient is what decides max from min, so it has to
# be DECIDED. `is_negative is not False` treats SymPy's None as permission, and
# let the same symbolic coefficient carry both a max and a min claim.
neg, pos = ca2.is_negative, ca2.is_positive
assert neg is True or pos is True, (
    'the sign of the leading coefficient %s is undetermined, so the vertex is '
    'neither a proven maximum nor a proven minimum; declare the sign of its '
    "parameters via 'positive_symbols'" % (ca2,))
if kind == 'max':
    assert neg is True, 'the leading coefficient %s is positive, so the vertex is a MINIMUM' % (ca2,)
else:
    assert pos is True, 'the leading coefficient %s is negative, so the vertex is a MAXIMUM' % (ca2,)

s_raw = _txt(conclusion_claimed)
loc, head = None, s_raw
if ' at ' in s_raw.lower():
    i = s_raw.lower().rindex(' at ')
    head, tail = s_raw[:i], s_raw[i + 4:].strip()
    loc = sympy.sympify(tail.split('=', 1)[1].strip() if '=' in tail else tail)
assert '=' in head, 'the conclusion must give the extremal value as max/min = value'
val = sympy.sympify(head.split('=', 1)[1].strip())
target = cc2 - cb2**2 / (4 * ca2)
assert _zero(val.subs(mapping) - target), \
    'the claimed extremal value is not c - b^2/(4a) = %s' % (sympy.simplify(target),)
if loc is not None:
    assert _zero(loc.subs(mapping) - (-cb2 / (2 * ca2))), \
        'the claimed location is not -b/(2a) = %s' % (sympy.simplify(-cb2 / (2 * ca2)),)
'''


READ_CORRESPONDING_PART = r'''import re
corr_str = str(correspondence).replace('->', ':').upper()
corr = {}
if ':' in corr_str and ',' not in corr_str and len(corr_str.split(':')) == 2:
    left, right = corr_str.split(':')
    left = re.sub(r'[^A-Z]', '', left)
    right = re.sub(r'[^A-Z]', '', right)
    assert len(left) == len(right), 'correspondence strings must have the same length'
    for a, b in zip(left, right):
        corr[a] = b
        corr[b] = a
else:
    for pair in corr_str.split(','):
        if ':' not in pair:
            continue
        a, b = pair.split(':')
        a = re.sub(r'[^A-Z]', '', a)
        b = re.sub(r'[^A-Z]', '', b)
        corr[a] = b
        corr[b] = a
assert str(congruence).strip() != '', 'the triangle congruence must be supplied by a prior step'

def _key(tok):
    letters = re.sub(r'[^A-Z]', '', str(tok).upper())
    for w in ('ANGLE', 'SIDE', 'SEG', 'TRIANGLE', 'MEASURE'):
        letters = letters.replace(w, '')
    assert len(letters) in (1, 2, 3), 'unrecognised part name %r' % (tok,)
    if len(letters) == 3:
        return ('angle', letters[1], frozenset((letters[0], letters[2])))
    elif len(letters) == 2:
        return ('side', frozenset(letters))
    else:
        return ('angle_1', letters[0])

def _img(k):
    try:
        if k[0] == 'angle':
            _, v, arms = k
            return ('angle', corr[v], frozenset(corr[a] for a in arms))
        elif k[0] == 'side':
            _, arms = k
            return ('side', frozenset(corr[a] for a in arms))
        else:
            return ('angle_1', corr[k[1]])
    except KeyError as e:
        raise AssertionError('vertex %s not found in correspondence' % e)

k1, k2 = _key(part1), _key(part2)
assert k1[0] == k2[0], 'a side cannot correspond to an angle'
assert _img(k1) == k2 or _img(k2) == k1, \
    'the named parts are not corresponding parts under the given correspondence'
'''


# ═══════════════════════════════════════════════════════════════════
# THE EDIT
# ═══════════════════════════════════════════════════════════════════

def apply_audit(reg):
    """Mutate `reg` in place; return the list of stash records."""
    th = reg['known_theorems']
    ty = reg['types']
    stashed = []

    def stash(ns, entry_id, action, reason, replaced_by, definition):
        stashed.append({
            'id': entry_id,
            'namespace': ns,
            'action': action,
            'reason': reason,
            'replaced_by': replaced_by,
            'source_problem': (definition or {}).get('source_problem'),
            'approved_by': (definition or {}).get('approved_by'),
            'definition': copy.deepcopy(definition),
        })

    # ── MERGE 1 ──────────────────────────────────────────────────────
    stash('known_theorems', 'finite_geometric_series_sum', 'MERGE',
          'One theorem about the geometric series, registered twice. The infinite '
          'sum is the finite closed form as n -> oo under |r| < 1, so it is a '
          'corollary of an entry already present. Both bodies also accepted false '
          'equations whenever one side matched: geometric_series_sum passed '
          'Sum((5/36)**k, (k, 0, oo)) = 1/(1 - 4/36), and finite_geometric_series_sum '
          'passed Sum(3**k, (k, 1, n)) = 2*(2**n - 1)/(2 - 1) and a right-hand side '
          'of zoo. The survivor states both closed forms and adds the r = 1 branch, '
          'which neither entry held.',
          'geometric_series_sum', th['finite_geometric_series_sum'])
    stash('known_theorems', 'geometric_series_sum', 'MERGE_SURVIVOR',
          'survives in modified form: absorbed finite_geometric_series_sum, gained '
          'the r = 1 branch, and its verification was rewritten against the one-side rule.',
          'geometric_series_sum', th['geometric_series_sum'])

    th['geometric_series_sum'] = {
        'domain': 'algebra',
        'conditions': (
            "A common ratio 'ratio' r and a first term 'first_term' a (default 1). "
            "Supplying 'num_terms' n asks for the PARTIAL sum of n terms; omitting "
            'it asks for the infinite series, whose convergence hypothesis |r| < 1 '
            'can fail -- for |r| >= 1 the series a + a*r + a*r^2 + ... diverges and '
            'has no sum. For the partial sum, r = 1 is not excluded: it is the '
            'branch where the closed form has a zero denominator.'),
        'conclusion': (
            'For the geometric progression a, a*r, a*r^2, ...: the sum of the first '
            'n terms is S_n = a*(r^n - 1)/(r - 1) when r != 1, and S_n = n*a when '
            'r = 1; and when |r| < 1 the infinite series converges to a/(1 - r), '
            'which is S_n as n -> oo. One statement, three readings.'),
        'verification': GEOMETRIC_SERIES_SUM,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ime_2015_16_discursiva_0007',
        'approved_by': 'gemini-3-1-pro',
        'absorbed': [{
            'theorem_id': 'finite_geometric_series_sum',
            'why': 'The partial sum and the infinite sum are one theorem about the '
                   'geometric series; the second is the first under |r| < 1 as n -> oo.',
        }],
        'consolidation_note': (
            'merged by the 2026-09-17 brazil_ita_ime registry audit. The r = 1 '
            'branch (S_n = n*a) is new: neither entry held it, because neither '
            "problem needed it. The body now applies the one-side rule -- a claimed "
            'equation must not merely have one correct side.'),
    }
    del th['finite_geometric_series_sum']

    # ── MERGE 2 ──────────────────────────────────────────────────────
    for _id, _why in (
        ('complement_rule_probability',
         'P(A) = 1 - P(A^c) is finite additivity on the disjoint pair {A, A^c} '
         'together with P(omega) = 1 -- a one-line corollary of the entry it now lives in.'),
        ('mutually_exclusive_events_sum',
         'The sum rule for pairwise disjoint events is the P(X and Y) = 0 case of '
         'additivity. Its body was also dead: its only saved use ERRORed with '
         "\"'str' object has no attribute 'is_real'\", because it read the bare name "
         '`probabilities`, which arrives as a JSON list.'),
    ):
        stash('known_theorems', _id, 'MERGE', _why, 'probability_additivity', th[_id])

    th['probability_additivity'] = {
        'domain': 'probability',
        'conditions': (
            "Either: 'prob_x', 'prob_y' and the intersection probability 'prob_xy' "
            'for two events; or the probabilities of pairwise DISJOINT events, as a '
            "list under 'probabilities' or as 'event1_prob', 'event2_prob', ... with "
            "'mutually_exclusive' = True; or a complement pair, as 'p' (equivalently "
            "'event_prob' or 'complement_prob'). Disjointness is the hypothesis in "
            'the second form and it can fail -- additivity is false for overlapping '
            'events, which is exactly what the correction term in the first form '
            "measures. Supplying 'probabilities' IS the assertion that the events are "
            'pairwise disjoint.'),
        'conclusion': (
            'A probability measure is additive: P(X union Y) = P(X) + P(Y) - '
            'P(X and Y) in general; P of a pairwise disjoint union is the sum of the '
            'individual probabilities; and P(A) = 1 - P(A complement) is that on the '
            'disjoint pair {A, A^c} with P(omega) = 1. One statement, three readings.'),
        'verification': PROBABILITY_ADDITIVITY,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2017_matematica_0019',
        'approved_by': 'registry-audit-2026-09-17',
        'absorbed': [
            {'theorem_id': 'complement_rule_probability',
             'why': 'P(A) = 1 - P(A^c) is additivity on {A, A^c} with P(omega) = 1.'},
            {'theorem_id': 'mutually_exclusive_events_sum',
             'why': 'The disjoint sum rule is the P(X and Y) = 0 case of the general statement.'},
        ],
        'consolidation_note': (
            'created by the 2026-09-17 brazil_ita_ime audit, and deliberately the '
            'same entry registry.json reached in its 2026-09-16 audit, so the two '
            'registries state this theorem identically. The key vocabulary accepts '
            "both files' conventions -- 'p' and a 'probabilities' list as well as "
            "'prob_x'/'prob_y'/'prob_xy' and 'event1_prob' -- so saved annotations "
            'from either side keep verifying.'),
    }
    del th['complement_rule_probability']
    del th['mutually_exclusive_events_sum']

    # ── MERGE 3 ──────────────────────────────────────────────────────
    stash('known_theorems', 'tangent_circles_centre_distance', 'MERGE',
          "'Externally tangent implies d = r1 + r2' is the d = r1 + r2 branch of the "
          'classification the survivor already held, read in the other direction. Its '
          'hypotheses were also incomplete: with r1 = r2 and tangency internal it '
          'accepted d = 0, which is two IDENTICAL circles, not internally tangent ones.',
          'common_tangent_count_by_centre_distance', th['tangent_circles_centre_distance'])
    stash('known_theorems', 'common_tangent_count_by_centre_distance', 'MERGE_SURVIVOR',
          'survives in modified form: absorbed tangent_circles_centre_distance and '
          'gained the reading that deduces the centre distance from a declared tangency.',
          'common_tangent_count_by_centre_distance', th['common_tangent_count_by_centre_distance'])

    _cp = copy.deepcopy(th['common_tangent_count_by_centre_distance'])
    _cp['conditions'] = (
        "Two circles with radii r1, r2 > 0. Then EITHER the distance 'd' >= 0 "
        "between their centres, which decides the configuration, OR a 'tangency' of "
        "'external' or 'internal', which decides d. The circles must not be identical "
        '(d = 0 with r1 = r2), which admits infinitely many common tangents and falls '
        'outside the classification; for the same reason internal tangency requires '
        'r1 != r2.')
    _cp['conclusion'] = (
        'The mutual position of two circles is decided by d against |r1 - r2| and '
        'r1 + r2, and each position is characterised by that comparison: separate '
        'and 4 common tangents when d > r1 + r2; externally tangent and 3 when '
        'd = r1 + r2; intersecting and 2 when |r1 - r2| < d < r1 + r2; internally '
        'tangent and 1 when d = |r1 - r2| != 0; one inside the other and none when '
        'd < |r1 - r2|. Read backwards, external tangency forces d = r1 + r2 and '
        'internal tangency d = |r1 - r2|.')
    _cp['verification'] = CIRCLE_PAIR
    _cp['absorbed'] = (_cp.get('absorbed') or []) + [{
        'theorem_id': 'tangent_circles_centre_distance',
        'why': 'The centre distance of tangent circles is the tangent branch of this '
               'classification read from the configuration to d.',
    }]
    _cp['consolidation_note'] = (
        (_cp.get('consolidation_note', '') + ' ') +
        'The 2026-09-17 brazil audit absorbed tangent_circles_centre_distance and '
        'added the hypothesis it was missing: internal tangency needs r1 != r2, since '
        'equal radii with d = 0 are two identical circles. The id understates the '
        'entry, which now carries the whole classification and not only the tangent '
        'count; it was kept so registry.json, which holds the same id, does not fork.')
    th['common_tangent_count_by_centre_distance'] = _cp
    del th['tangent_circles_centre_distance']

    # ── MERGE 4 (types) ──────────────────────────────────────────────
    stash('types', 'solve_linear', 'MERGE_TYPE',
          "solve_equation's own description says it generalises solve_linear, and both "
          'dispatch to the identical sympy_solve verifier, so one operation was '
          'registered twice. Saved steps alias to the survivor through '
          'verifier.resolve_type_alias, and no step changes verdict.',
          'solve_equation', ty['solve_linear'])
    stash('types', 'solve_equation', 'MERGE_SURVIVOR',
          'survives in modified form: absorbed solve_linear, and its own depends_on '
          'was repointed at itself.',
          'solve_equation', ty['solve_equation'])
    _se = ty['solve_equation']
    _se['absorbed'] = (_se.get('absorbed') or []) + [{
        'type_id': 'solve_linear',
        'why': 'Solving a linear equation is solving an equation; same operation, same '
               'sympy_solve verification, two entries.',
    }]
    _se['description'] = (
        'Solve a single equation in one variable: linear, polynomial, radical, '
        'logarithmic or exponential. The verification checks that the claimed root '
        'satisfies the equation. ABSORBS solve_linear, which was the degree-1 case.')
    del ty['solve_linear']
    # Every other type whose `depends_on` names the absorbed id is rewritten to
    # the survivor, and stashed too -- a mutation nothing recorded would be a
    # change that cannot be reversed by pasting a `definition` back.
    _already_stashed = {r['id'] for r in stashed if r['namespace'] == 'types'}
    for _tid, _t in ty.items():
        if not isinstance(_t.get('depends_on'), list) or 'solve_linear' not in _t['depends_on']:
            continue
        if _tid not in _already_stashed:
            stash('types', _tid, 'DEPENDS_ON_REWRITE',
                  "its depends_on named solve_linear, which this audit absorbed into "
                  'solve_equation; the reference was repointed at the survivor so no '
                  'dangling id is left in the vocabulary annotators read.',
                  _tid, _t)
        _seen, _new = set(), []
        for _d in _t['depends_on']:
            _d = 'solve_equation' if _d == 'solve_linear' else _d
            if _d not in _seen:
                _seen.add(_d)
                _new.append(_d)
        _t['depends_on'] = _new

    # ── GENERALISE 5 ─────────────────────────────────────────────────
    stash('known_theorems', 'hypotenuse_leg_congruence', 'GENERALISE',
          'HL was registered because one problem used HL. The registry holds the '
          'congruence criteria, not the one a problem happened to need: SSS, SAS, ASA, '
          'AAS and HL establish congruence, while SSA and AAA do not. The survivor '
          'states all of them and refuses the two that are not criteria.',
          'triangle_congruence_criteria', th['hypotenuse_leg_congruence'])
    th['triangle_congruence_criteria'] = {
        'domain': 'geometry',
        'conditions': (
            "A named 'criterion' -- SSS, SAS, ASA, AAS or HL (equivalently RHS) -- "
            'together with the corresponding parts of the two triangles as matched '
            "pairs of keys ending in '1' and '2' ('side1'/'side2', 'anglea1'/'anglea2', "
            "'hypotenuse1'/'hypotenuse2', 'leg1'/'leg2', ...). HL additionally needs "
            "the flags 'right_angle1' and 'right_angle2'. Two hypotheses can fail: the "
            'named parts may not actually be equal, and the criterion may not be one '
            'that establishes congruence -- SSA is the ambiguous case (equal '
            'hypotenuse and one equal leg without the right angle do NOT force '
            'congruence) and AAA gives only similarity.'),
        'conclusion': (
            'The two triangles are congruent. SSS, SAS, ASA and AAS each need three '
            'corresponding equal parts in the stated arrangement; HL needs a right '
            'angle in each triangle plus equal hypotenuses and one equal leg, and is '
            'exactly the case of SSA in which the non-included angle is right.'),
        'verification': TRIANGLE_CONGRUENCE,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2019_fase1_0003',
        'approved_by': 'registry-audit-2026-09-17',
        'generalised_from': 'hypotenuse_leg_congruence',
        'absorbed': [{
            'theorem_id': 'hypotenuse_leg_congruence',
            'why': 'HL is one of the five congruence criteria; the entry now holds them all.',
        }],
        'consolidation_note': (
            "generalised by the 2026-09-17 brazil audit. annotate_fused.md names "
            "'SAS/ASA/SSS' as examples of theorems to propose, which is how one "
            'problem produced a criterion-sized entry; there is now one entry to cite '
            'instead. The absorbed HL contract (right-angle flags plus a hypotenuse '
            'pair, no criterion named) still verifies.'),
    }
    del th['hypotenuse_leg_congruence']

    # ── GENERALISE 6 ─────────────────────────────────────────────────
    stash('known_theorems', 'regular_polygon_apothem_side_ratio', 'GENERALISE',
          'The apothem/side ratio is one relation among six for a regular n-gon. A '
          'problem asking for the area or the circumradius would have had to propose a '
          'second entry for the same figure, which is how this class of duplicate '
          'arrives. The survivor holds the metric relations together.',
          'regular_polygon_metrics', th['regular_polygon_apothem_side_ratio'])
    th['regular_polygon_metrics'] = {
        'domain': 'geometry',
        'conditions': (
            "The number of sides 'n' >= 3 of a REGULAR polygon, together with either "
            "the symbol NAMES the claim is written in ('apothem': 'a_8', 'side': "
            "'l_8'), or one known quantity and the name of the quantity claimed "
            "('quantity'). Regularity and n >= 3 are the hypotheses that can fail: for "
            'a non-regular polygon the apothem is not defined side-independently and '
            'none of these relations hold.'),
        'conclusion': (
            'For a regular n-gon with circumradius R, side s, apothem a, perimeter P '
            'and area S: s = 2*R*sin(pi/n), a = R*cos(pi/n), a = (s/2)*cot(pi/n), '
            'P = n*s, and S = (1/2)*a*P = (n*s^2/4)*cot(pi/n) = (1/2)*n*R^2*sin(2*pi/n). '
            'Any one of R, s, a, P, S determines the rest.'),
        'verification': REGULAR_POLYGON_METRICS,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2016_matematica_0006',
        'approved_by': 'registry-audit-2026-09-17',
        'generalised_from': 'regular_polygon_apothem_side_ratio',
        'absorbed': [{
            'theorem_id': 'regular_polygon_apothem_side_ratio',
            'why': 'a = (s/2)*cot(pi/n) is one of the metric relations this entry holds.',
        }],
        'consolidation_note': (
            'generalised by the 2026-09-17 brazil audit. Note for anyone editing the '
            'body: sympy.simplify ALONE cannot prove a - (s/2)*cot(pi/n) = 0 at n = 5 '
            '-- it returns a nested surd that is numerically 0 -- so the comparison '
            'goes through radsimp/expand_trig with a high-precision numeric fallback. '
            'The pentagon case is in test_registry_audit_brazil.py for that reason.'),
    }
    del th['regular_polygon_apothem_side_ratio']

    # ── GENERALISE 7 ─────────────────────────────────────────────────
    stash('known_theorems', 'regular_tetrahedron_height', 'GENERALISE',
          'The height is one measurement of a standard solid. A problem asking for the '
          'volume -- far more common than the height in ITA/IME -- would have had to '
          'propose a second entry about the same tetrahedron. The survivor holds the '
          'metric relations together.',
          'regular_tetrahedron_metrics', th['regular_tetrahedron_height'])
    th['regular_tetrahedron_metrics'] = {
        'domain': 'geometry',
        'conditions': (
            "The edge length 'edge' = a > 0 of a REGULAR tetrahedron, and the quantity "
            "claimed -- as a 'quantity' condition or as the left-hand label of the "
            'claim. Regularity and positivity are the hypotheses that can fail: for a '
            'non-regular tetrahedron none of these is determined by one edge length.'),
        'conclusion': (
            'For a regular tetrahedron of edge a: the height (vertex to opposite face) '
            'is a*sqrt(6)/3, the volume a^3*sqrt(2)/12, the circumsphere radius '
            'a*sqrt(6)/4, the insphere radius a*sqrt(6)/12 (a quarter of the height), '
            'each face area a^2*sqrt(3)/4 and the total surface area a^2*sqrt(3). The '
            'height follows from h^2 = a^2 - (a/sqrt(3))^2, the apex projecting to the '
            'circumcentre of the equilateral face, whose circumradius is a/sqrt(3).'),
        'verification': REGULAR_TETRAHEDRON_METRICS,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ime_2012_13_discursiva_0010',
        'approved_by': 'registry-audit-2026-09-17',
        'generalised_from': 'regular_tetrahedron_height',
        'absorbed': [{
            'theorem_id': 'regular_tetrahedron_height',
            'why': 'The height is one of the metric relations this entry holds.',
        }],
        'consolidation_note': (
            'generalised by the 2026-09-17 brazil audit. All six quantities were '
            'checked against an explicit coordinate tetrahedron in SymPy before being '
            'written down, and each has a true/false pair in '
            'test_registry_audit_brazil.py.'),
    }
    del th['regular_tetrahedron_height']

    # ── GENERALISE 8 / REVERIFY ──────────────────────────────────────
    stash('known_theorems', 'law_of_sines', 'GENERALISE',
          'Two defects at once. The body was CLAIM-BLIND: its central assertion, '
          'cross - ratio*sin(A1)*sin(A2) == 0, is an algebraic identity, and the claim '
          "was only consulted when an optional 'claimed_relation' condition happened "
          'to be supplied -- on valid data (a = 1, A = pi/6, c = 2, C = pi/2) it PASSED '
          'the claim `1 = 99`. And the statement omitted the circumdiameter, which is '
          'the half of the law that names what the common ratio IS.',
          'law_of_sines', th['law_of_sines'])
    _los = copy.deepcopy(th['law_of_sines'])
    _los['conditions'] = (
        'At least two (side, opposite angle) pairs of one triangle, as '
        "'side1'/'angle1', 'side2'/'angle2' (and optionally 'side3'/'angle3'), "
        "optionally the circumradius 'circumradius'. Each angle must lie strictly "
        'between 0 and pi. The hypothesis that can fail is that the data come from '
        'ONE triangle: when every side and angle is numeric, the ratios are required '
        "to agree. To solve for an unknown side, give its opposite angle as "
        "'unknown_angle'.")
    _los['conclusion'] = (
        'In any triangle a/sin(A) = b/sin(B) = c/sin(C) = 2R, where R is the '
        'circumradius. Equivalently a*sin(C) = c*sin(A) for any two of the pairs. A '
        'claimed relation must be that relation for the supplied pairs -- either an '
        'identity once everything is numeric, or the equation whose content is the '
        'law when a side is still unknown.')
    _los['verification'] = LAW_OF_SINES
    _los['consolidation_note'] = (
        'repaired and generalised by the 2026-09-17 brazil audit; see the stash for '
        'the claim-blind original. registry.json holds its own copy of this entry, '
        'which still carries the defect and should get the same treatment when that '
        'file is next audited.')
    th['law_of_sines'] = _los

    # ── REPAIR 9 ─────────────────────────────────────────────────────
    stash('known_theorems', 'cyclic_quadrilateral_opposite_angles_supplementary', 'REPAIR',
          'The forward branch concluded from ignorance: with symbolic angles A and B '
          'the sum does not equal pi SYNTACTICALLY, which it read as a proof of '
          'non-cyclicity and PASSED the claim "the quadrilateral is not cyclic". A '
          'verdict is now returned only when the angle sum is decidable.',
          'cyclic_quadrilateral_opposite_angles_supplementary',
          th['cyclic_quadrilateral_opposite_angles_supplementary'])
    _cq = copy.deepcopy(th['cyclic_quadrilateral_opposite_angles_supplementary'])
    _cq['conditions'] = (
        "One pair of opposite interior angles of a SIMPLE quadrilateral, as 'angle1' "
        "and 'angle2'. To use the reverse direction (deducing the angle sum from "
        "cyclicity), provide the boolean flag 'is_cyclic'. In the forward direction "
        'the angle sum must be DECIDABLE against pi -- two unconstrained symbolic '
        'angles settle nothing, and the entry refuses rather than guessing.')
    _cq['conclusion'] = (
        'A simple quadrilateral is cyclic exactly when a pair of its opposite angles '
        "sums to pi (Euclid III.22 and its converse). If 'is_cyclic' is provided, the "
        'conclusion must be the angle-sum equation; otherwise it must assert or deny '
        'cyclicity in accordance with the sum. This is a corollary of the inscribed '
        'angle theorem in the forward direction only: the converse is its own result.')
    _cq['verification'] = CYCLIC_QUAD
    _cq['consolidation_note'] = 'hypothesis repaired by the 2026-09-17 brazil audit; see the stash.'
    th['cyclic_quadrilateral_opposite_angles_supplementary'] = _cq

    # ── REPAIR 10 ────────────────────────────────────────────────────
    stash('known_theorems', 'angles_in_same_segment_equal', 'REPAIR',
          'The body matched the condition KEYS and never the values, so it accepted '
          'conditions that contradict its own conclusion: angle1 = 40, angle2 = 55, '
          'claim "angle1 = angle2" PASSED. Numeric angles that disagree are now refused.',
          'angles_in_same_segment_equal', th['angles_in_same_segment_equal'])
    _ss = copy.deepcopy(th['angles_in_same_segment_equal'])
    _ss['conditions'] = (
        "A chord 'chord' of a circle and two inscribed angles standing on that chord "
        "from the SAME arc, recorded by the flag 'same_segment' = True, together with "
        "their values under exactly two keys starting with 'angle' (e.g. 'angle1', "
        "'angle2', or 'angle_BDC', 'angle_BAC'). The same-segment hypothesis is the "
        'one that can fail: angles on opposite arcs are supplementary, not equal. If '
        'both values are given numerically they must agree, or the conditions '
        'contradict the conclusion.')
    _ss['conclusion'] = (
        'The two inscribed angles are equal (Euclid III.21), a corollary of the '
        'inscribed angle theorem: each is half the central angle on the same arc. A '
        'claimed equality must equate the two angles provided in the conditions '
        '(either by their condition keys or their values).')
    _ss['verification'] = SAME_SEGMENT
    _ss['consolidation_note'] = 'hypothesis repaired by the 2026-09-17 brazil audit; see the stash.'
    th['angles_in_same_segment_equal'] = _ss

    # ── REPAIR 11 ────────────────────────────────────────────────────
    stash('known_theorems', 'triangle_side_angle_inequality', 'REPAIR',
          "Two repairs. The body accepted only 'smallest'/'largest' claims although "
          'the conclusion promises the whole ordering, so it FAILED "the angle '
          'opposite 4 exceeds the angle opposite 3" on sides 3, 4, 5 -- a body that '
          'refuses the statement it is named after. And the saved step in '
          'train_ita_2015_matematica_0009 cites the id '
          'smallest_angle_opposite_smallest_side, which resolved nowhere and ERRORed; '
          'it is now recorded as absorbed, so the alias finds this entry.',
          'triangle_side_angle_inequality', th['triangle_side_angle_inequality'])
    _sa = copy.deepcopy(th['triangle_side_angle_inequality'])
    _sa['conclusion'] = (
        'The ordering of the angles matches the ordering of the opposite sides '
        '(Euclid I.18/I.19): the angle opposite the longer of two sides is the '
        'larger. State it either as a comparison -- "the angle opposite X is greater '
        'than the angle opposite Y" -- or by naming the smallest or largest angle and '
        "the side it is opposite (e.g. 'the smallest angle is opposite sqrt(5)'). "
        "Either way the word 'opposite' identifies the side.")
    _sa['verification'] = SIDE_ANGLE
    _sa['absorbed'] = (_sa.get('absorbed') or []) + [{
        'theorem_id': 'smallest_angle_opposite_smallest_side',
        'why': 'The id a saved annotation cites for this theorem. The smallest-angle '
               'case is one reading of the side/angle ordering, not a separate result.',
    }]
    _sa['consolidation_note'] = (
        'repaired by the 2026-09-17 brazil audit: the body now expresses the general '
        'ordering its conclusion promises, and the alias a saved step needed is recorded.')
    th['triangle_side_angle_inequality'] = _sa

    # ── REPAIR 12 (prose) ────────────────────────────────────────────
    stash('known_theorems', 'count_integers_in_interval_by_residue', 'REPAIR',
          'Prose-only: the conditions said that for a > b "the formula still holds", '
          'while the body asserts a <= b. The assertion is right -- for a > b the '
          'expression goes negative and counts nothing -- so the prose was corrected '
          'to match.',
          'count_integers_in_interval_by_residue', th['count_integers_in_interval_by_residue'])
    th['count_integers_in_interval_by_residue']['conditions'] = (
        "Integers 'a' <= 'b' defining the interval [a, b], a modulus 'm' >= 1, and a "
        "residue 'r' with 0 <= r <= m-1. The hypotheses that can fail: m < 1 (no "
        'residue classes), a > b (the interval is empty and the expression below goes '
        'negative rather than counting anything), or r outside [0, m-1] (not a residue '
        'mod m).')

    # ── REVERIFY 13 ──────────────────────────────────────────────────
    stash('known_theorems', 'quadratic_extremum', 'REVERIFY',
          "The kind of extremum was gated with `assert neg is not False`, which treats "
          "SymPy's undecided None as permission. For a = k of unknown sign the entry "
          'PASSED both "max = 0 at x = 0" and "min = 0 at x = 0" -- it could not fail '
          'on the one thing the sign of a decides. The sign must now be DECIDED.',
          'quadratic_extremum', th['quadratic_extremum'])
    _qe = copy.deepcopy(th['quadratic_extremum'])
    _qe['verification'] = QUADRATIC_EXTREMUM
    _qe['conclusion'] = (
        _qe['conclusion'] +
        ' The SIGN of a must be decidable -- from a numeric coefficient or from '
        "'positive_symbols' -- since it is what distinguishes the two cases; an "
        'undetermined sign proves neither.')
    _qe['consolidation_note'] = (
        'verification repaired by the 2026-09-17 brazil audit; see the stash for the '
        'body that accepted a max and a min for the same coefficient.')
    th['quadratic_extremum'] = _qe

    # ── RESTATE: cpctc (considered for demotion, kept) ───────────────
    stash('known_theorems', 'cpctc', 'RESTATE',
          'Considered for DEMOTE_DEFINITION: congruence of triangles IS the existence '
          'of a part-matching correspondence, so "corresponding parts are equal" '
          'unpacks the definition rather than deducing from it. Kept because no method '
          "in verifier.STRATEGY_TABLE covers the vertex-correspondence check, and "
          'demoting into a hole is a removal with extra steps. The covering type is '
          "parked in the registry's `deferred_demotions` block -- NOT in "
          'staging/needs_new_verify_method/, whose drain test requires every staged '
          'proposal to carry a PROMOTE/COVERED/ABSORBED decision, and this one is '
          'blocked precisely because none is available yet. The conditions now say '
          'what the entry is.',
          'cpctc', th['cpctc'])
    th['cpctc']['conditions'] = (
        "A congruence of two triangles supplied by a prior step (key 'congruence'), "
        "together with a vertex correspondence (key 'correspondence', e.g. "
        "'P:P, T:S, O:O' or 'PTO:PSO') listing the image of each vertex of the first "
        'triangle in the second. The congruence and the correspondence are the '
        'hypotheses: without a congruence established first, or for parts that do not '
        'correspond under the stated map, the equality fails. Note that this entry '
        'UNPACKS THE DEFINITION of congruence rather than deducing from it -- what it '
        'checks is that the two named parts correspond under the stated map; the '
        'mathematics is in the congruence step that precedes it.')

    # The demotion cpctc is owed, parked where it can be found. This key is not
    # one of the three (`types`, `known_theorems`, `categories`) that
    # registry_io merges into the annotation prompt, so it costs no prompt
    # tokens; and it is deliberately not in staging/needs_new_verify_method/,
    # whose drain test requires every staged proposal to carry a decision.
    reg_deferred = {
        'read_corresponding_part': {
            'blocks': 'known_theorems.cpctc',
            'blocked_on': 'a verifier.STRATEGY_TABLE method that can check a vertex correspondence',
            'staged_date': DATE,
            'staged_by': AUDIT,
            'why': (
                'The 2026-09-17 audit judged cpctc a definition restated as an '
                'implication: congruence of triangles IS the existence of a vertex '
                'correspondence matching every part, so "corresponding parts of '
                'congruent triangles are equal" unpacks that definition rather than '
                'deducing from it. registry_audit.md calls that DEMOTE_DEFINITION, and '
                'also says a demotion into a hole is a removal with extra steps -- so '
                'the entry stays until this type can exist. The body below is the one '
                'cpctc already runs, kept because it does check something real: that '
                'the two named parts correspond under the stated map.'),
            'type_proposal': {
                'id': 'read_corresponding_part',
                'name': 'ReadCorrespondingPart',
                'category': 'geometry',
                'description': (
                    'Given a triangle congruence established by a prior step and a '
                    'vertex correspondence, read off the equality of one named pair of '
                    'corresponding parts (a side or an angle). This is the definitional '
                    'unpacking of congruence, not a theorem: nothing about it can fail '
                    'except the correspondence bookkeeping, which is what the '
                    'verification checks. The mathematics lives in the congruence step '
                    'before it, where the criterion (SSS/SAS/ASA/AAS/HL) has hypotheses '
                    'that can fail -- see triangle_congruence_criteria.'),
                'signature': {
                    'inputs': {'congruence': 'String', 'correspondence': 'String',
                               'part1': 'String', 'part2': 'String'},
                    'output': 'Equality',
                },
                'preconditions': [
                    'a congruence of the two triangles was established by a prior step',
                    'the correspondence names the image of each vertex of the first triangle in the second',
                    'both named parts are sides or angles of their respective triangles',
                ],
                'verify': {'method': 'NEEDS_NEW_METHOD', 'code': READ_CORRESPONDING_PART},
                'depends_on': ['apply_theorem'],
                'tags': ['geometry', 'congruence', 'cpctc', 'corresponding parts', 'triangle'],
            },
        },
    }

    return stashed, reg_deferred


def main(dry_run=False):
    print('safety gates:')
    problems = check_pipeline_idle()
    if problems:
        print('REFUSING TO WRITE -- a run may be in progress:')
        for p in problems:
            print('  *', p)
        return 1
    print('  gate: no listener on 8420')

    reg = json.load(open(REGISTRY, encoding='utf-8'))
    before = (len(reg['known_theorems']), len(reg['types']), reg.get('registry_generation'))

    stashed, deferred = apply_audit(reg)

    reg['deferred_demotions'] = deferred
    reg['registry_generation'] = before[2] + 1
    reg['last_updated'] = DATE
    reg.setdefault('theorem_consolidation', {})
    reg['theorem_consolidation'] = {
        'date': DATE,
        'audit': AUDIT,
        'registry_generation_before': before[2],
        'removed': {r['id']: '%s into %s: %s' % (r['action'].lower().replace('_', ' '),
                                                 r['replaced_by'], r['reason'])
                    for r in stashed
                    if r['action'] in ('MERGE', 'GENERALISE')
                    and r['id'] not in reg['known_theorems']
                    and r['namespace'] == 'known_theorems'},
        'modified': {r['id']: r['reason'] for r in stashed
                     if r['id'] in reg['known_theorems'] or r['namespace'] == 'types'},
        'stash': 'registry_stash.json (batch %s / %s) holds every touched entry verbatim' % (DATE, AUDIT),
    }
    after = (len(reg['known_theorems']), len(reg['types']), reg['registry_generation'])

    stash_doc = json.load(open(STASH, encoding='utf-8'))
    stash_doc['stashed'].append({
        'date': DATE,
        'audit': AUDIT,
        'registry': REGISTRY_REL,
        'registry_generation_before': before[2],
        'entries': stashed,
    })

    print('\nknown_theorems %d -> %d | types %d -> %d | generation %s -> %s'
          % (before[0], after[0], before[1], after[1], before[2], after[2]))
    print('stashed %d entries' % len(stashed))
    for r in stashed:
        print('  %-16s %-18s %s' % (r['action'], r['namespace'], r['id']))

    if dry_run:
        print('\n--dry-run: nothing written')
        return 0

    with open(REGISTRY, 'w', encoding='utf-8') as fh:
        json.dump(reg, fh, indent=2, ensure_ascii=False)
        fh.write('\n')
    with open(STASH, 'w', encoding='utf-8') as fh:
        json.dump(stash_doc, fh, indent=2, ensure_ascii=False)
        fh.write('\n')
    print('\nwrote %s and %s' % (REGISTRY_REL, 'registry_stash.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main(dry_run='--dry-run' in sys.argv))
