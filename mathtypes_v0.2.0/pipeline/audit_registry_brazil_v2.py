# -*- coding: utf-8 -*-
"""Registry-level audit of `registries/brazil_ita_ime.json` (2026-09-19).

Run: python pipeline/audit_registry_brazil_v2.py [--dry-run]

The v1 audit left this file at generation 21. An annotation run has since taken
it to generation 42: thirty-one new theorems, every one approved by
`gemini-3-1-pro` and none by a human. This pass audits those.

Every defect cited in a `reason` below was reproduced by EXECUTING the real
verifier against the real registry, not by reading:

  * `even_power_real_solution_count` PASSED `number_of_real_solutions = 2` for
    `(x**3 - 3*x)**2 = 4`, whose real solutions are -2, -1, 1, 2 -- and REJECTED
    the true count. It counts real values of the BASE and reports them as
    solutions of the equation.
  * `complex_modulus_cartesian` has never verified anything: it asserts
    `L.has(sympy.Abs)`, but SymPy rewrites `Abs(a + b*I)` to `sqrt(a**2 + b**2)`
    at parse time once a and b are real, so the guard can never hold. Both of
    its saved uses FAIL.
  * `am_gm_inequality` and `equality_case_of_sum_of_upper_bounds` parse their
    conditions with `Symbol(name, real=True)` and their claims without it, so
    the two `x`s are different objects and nothing cancels. Both of their only
    saved uses FAIL.
  * Five bodies compare the claim's own difference against a target difference
    computed from the conditions, which is identically 0 whenever the conditions
    are numeric and consistent -- so every true identity verifies.
    `power_of_a_point` PASSED `1 = 1`, `similar_solids_volume_ratio` PASSED
    `1 = 1`, `section_formula_2d` PASSED `1 = 1, 2 = 2`,
    `geometric_progression_middle_term` PASSED `5 = 5` and
    `arithmetic_progression_middle_term` PASSED `7 = 7`.
  * The `or simplify(diff + target) == 0` clause in those bodies admits any
    claim whose error is exactly the negation of the target:
    `power_of_a_point` PASSED `99 = 5**2 - 3**2` with `power = 99`.
  * `linear_system_spi_proportionality` asserts in its own conditions that SPI
    forces the ratio denominators nonzero. It does not: `0x + y = 1,
    0x + 2y = 2` is SPI with a2 = 0 and `x + y = 0, 2x + 2y = 0` is SPI with
    c1 = c2 = 0, so every homogeneous SPI system sits outside the entry.
  * A saved step at `train_ime_2012_13_objetiva_0012` cites
    `section_formula_internal_division`, which is in no registry and has no
    alias -- the single ERROR in the brazil corpus.

Nothing is deleted. Every entry touched -- including those that survive in
modified form -- is copied verbatim and complete into
`registries/brazil_ita_ime.stash.audit-brazil-v2.json`, so any decision here is
reversible by pasting its `definition` back.

Companion test: `pipeline/test_registry_audit_brazil_v2.py`.
"""
import copy
import json
import os
import shutil
import socket
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REGISTRY = os.path.join(ROOT, 'registries', 'brazil_ita_ime.json')
STASH = os.path.join(ROOT, 'registries', 'brazil_ita_ime.stash.audit-brazil-v2.json')
DB = os.path.join(ROOT, 'pipeline_state.sqlite3')

DATE = '2026-09-19'
AUDIT = 'pipeline/audit_registry_brazil_v2.py'
REGISTRY_REL = 'registries/brazil_ita_ime.json'
STASH_REL = 'registries/brazil_ita_ime.stash.audit-brazil-v2.json'
APPROVER = 'registry-audit-2026-09-19'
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

# The prelude is split so each body carries only the helpers it uses: it is
# pasted into the annotation prompt whenever registry_io falls through to
# printing a body, and a helper nobody calls costs tokens on every problem
# forever. Compose with `_pre(...)`.
#
# NOTE for anyone editing these: parse the conditions AND the claim through the
# SAME function. `am_gm_inequality` and `equality_case_of_sum_of_upper_bounds`
# built their condition expressions from `Symbol(name, real=True)` and their
# claim expressions from a bare `sympify`, which makes two different `x`s that
# never cancel -- both entries then FAILED their own true statements.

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
    """Is e identically zero? `simplify` alone is not enough -- at n = 5 it
    cannot reduce cos(pi/5) - sin(pi/5)*cot(pi/5) past a nested surd whose value
    is 0, which would FAIL a correct pentagon claim."""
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
    classes, not to expressions, so 'S = 35' blows up on the arithmetic. Bind
    every such bare name -- one not being called -- to a plain Symbol."""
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
    """Parse one side of a claim, or one condition. USE THIS FOR BOTH: parsing
    the conditions and the claim with different assumptions makes two different
    symbols of the same name, and then nothing ever cancels."""
    _s = _txt(t)
    assert _s, 'empty side in the claimed conclusion'
    _v = sympy.sympify(_s, locals=_names_as_symbols(_s))
    if isinstance(_v, sympy.Expr) and not isinstance(_v, sympy.logic.boolalg.BooleanAtom):
        return _v
    if _s.isidentifier():
        return sympy.Symbol(_s)
    raise ValueError('could not parse %r as an expression' % (t,))
'''

_P_REAL = r'''
def _real_expr(t):
    """Parse a condition, or a side of a claim, with every ordinary name taken
    REAL. Use it for BOTH: parsing the conditions with real symbols and the
    claim without them makes two different `x`s, so `tan(x)**2 + cot(x)**2`
    minus itself came back as `-tan(x)**2 + tan(x)**2 + cot(x)**2 - cot(x)**2`
    and this check FAILED its own true statement."""
    import re as _re
    _s = _txt(t)
    assert _s, 'empty expression'
    _loc = {}
    for _nm in set(_re.findall(r'[A-Za-z_][A-Za-z_0-9]*(?!\s*\()', _s)):
        if _nm in ('pi', 'E', 'I', 'oo', 'zoo', 'nan'):
            continue
        _loc[_nm] = sympy.Symbol(_nm, real=True)
    _v = sympy.sympify(_s, locals=_loc)
    if isinstance(_v, sympy.Expr) and not isinstance(_v, sympy.logic.boolalg.BooleanAtom):
        return _v
    if _s.isidentifier():
        return sympy.Symbol(_s, real=True)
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
    """An opaque name standing for the quantity computed -- `P_W1`, `area`, `S`.
    Annotators legitimately write `P_W1 = 3/5`, so such a side carries no
    mathematical claim. A name that is itself a condition key is NOT opaque."""
    if isinstance(e, sympy.Symbol):
        return str(e) not in set(map(str, conditions))
    if isinstance(e, AppliedUndef):
        return e.func.__name__ not in set(map(str, conditions))
    return False

def _states(claim, target, why):
    """THE ONE-SIDE RULE. A claimed equation states `target` when one side equals
    it AND the other side is either an opaque label or equal to it too.

    Do NOT instead compare the claim's own difference against a target
    DIFFERENCE computed from the conditions: that quantity is identically 0
    whenever the conditions are numeric and consistent, and then every true
    identity passes -- `power_of_a_point` verified `1 = 1` that way."""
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

_P_BOTH = r'''
def _both_sides(claim, lhs_target, rhs_target, why):
    """The claim must state the two-sided relation `lhs_target = rhs_target`,
    in either order, with an opaque label allowed on at most one side.

    This is the two-sided form of the one-side rule, for a conclusion whose BOTH
    sides are determined by the conditions. Comparing `(L - R)` against
    `(lhs_target - rhs_target)` instead is the trap: for a genuine progression,
    genuinely similar solids or a consistent numeric configuration that target
    difference is identically 0, so `5 = 5` and `1 = 1` verified."""
    _L, _R = _parts(claim)
    assert _L is not None, '%s: the conclusion must be an equation' % why
    _ok = ((_zero(_L - lhs_target) and _zero(_R - rhs_target))
           or (_zero(_L - rhs_target) and _zero(_R - lhs_target)))
    if not _ok and _is_label(_L):
        _ok = _zero(_R - lhs_target) or _zero(_R - rhs_target)
    if not _ok and _is_label(_R):
        _ok = _zero(_L - lhs_target) or _zero(_L - rhs_target)
    assert _ok, '%s: the claim must state %s = %s, got %s = %s' % (
        why, lhs_target, rhs_target, _L, _R)
'''


def _pre(*parts):
    return ''.join(parts)


_PRE_STATES = _pre(_P_HEAD, _P_ZERO, _P_EXPR, _P_PARTS, _P_STATES)
_PRE_BOTH = _pre(_P_HEAD, _P_ZERO, _P_EXPR, _P_PARTS, _P_BOTH)
_PRE_BOTH_LABEL = _pre(_P_HEAD, _P_ZERO, _P_EXPR, _P_PARTS, _P_STATES, _P_BOTH)
_PRE_FLAG_BOTH = _pre(_P_HEAD, _P_FLAG, _P_ZERO, _P_EXPR, _P_PARTS, _P_STATES, _P_BOTH)
_PRE_EXPR = _pre(_P_HEAD, _P_ZERO, _P_EXPR)
_PRE_FLAG_STATES = _pre(_P_HEAD, _P_FLAG, _P_ZERO, _P_EXPR, _P_PARTS, _P_STATES)
_PRE_REAL = _pre(_P_HEAD, _P_ZERO, _P_REAL)


# ── M1 ───────────────────────────────────────────────────────────────
ZERO_PRODUCT_PROPERTY = _PRE_EXPR + r'''
def _disj_sep(txt):
    return ' or ' if ' or ' in txt else ('∨' if '∨' in txt else None)

def _parse_disj(txt):
    _sep = _disj_sep(txt)
    assert _sep, 'expected a disjunction joined by "or"'
    _p = [t.strip() for t in txt.split(_sep)]
    assert len(_p) == 2, 'disjunction must have exactly two parts'
    _z = []
    for _t in _p:
        assert '=' in _t and '!=' not in _t, 'each disjunct must be an equation'
        _l, _r = _t.split('=', 1)
        _z.append(sympy.expand(_expr(_l) - _expr(_r)))
    return _z

def _parse_eq(txt):
    _t = _txt(txt)
    if _t.startswith('Eq('):
        _e = sympy.sympify(_t, evaluate=False)
        assert isinstance(_e, sympy.Equality), 'expected an equation'
        return sympy.expand(_e.lhs - _e.rhs), _e.rhs
    assert '=' in _t, 'equation must have ='
    _l, _r = _t.split('=', 1)
    return sympy.expand(_expr(_l) - _expr(_r)), _expr(_r)

def _match(e, t):
    return _zero(e - t) or _zero(e + t)

s = _txt(conclusion_claimed)

if '!=' in s or '≠' in s:
    # CONTRAPOSITIVE reading (absorbed nonzero_product_implies_nonzero_factors):
    # a*b = c with c != 0 forces a != 0 and b != 0.
    _eq_txt = _get('equation')
    assert _eq_txt, "the contrapositive reading needs the product equation under 'equation'"
    _lhs_minus_rhs, _rhs = _parse_eq(_eq_txt)
    _prod = sympy.expand(_lhs_minus_rhs + _rhs)
    assert _rhs.is_zero is False, (
        'the contrapositive needs a product that is provably NONZERO; with a zero '
        'right-hand side the factors may vanish')
    _f1 = _get('factor1')
    _f2 = _get('factor2')
    if _f1 is not None and _f2 is not None:
        _g1, _g2 = sympy.expand(_expr(_f1)), sympy.expand(_expr(_f2))
    else:
        _fs = sympy.Mul.make_args(sympy.factor(_prod))
        assert len(_fs) >= 2, 'the left-hand side must be a product of two factors'
        _g1 = sympy.expand(_fs[0])
        _g2 = sympy.expand(sympy.Mul(*_fs[1:]))
    assert _zero(sympy.expand(_g1 * _g2) - _prod), 'factor1*factor2 must be the product in the equation'
    _sep = ' and ' if ' and ' in s else ('∧' if '∧' in s else None)
    assert _sep, 'the contrapositive conclusion must be a conjunction "a != 0 and b != 0"'
    _cs = [t.strip() for t in s.split(_sep)]
    assert len(_cs) == 2, 'the conjunction must have exactly two conjuncts'
    _z = []
    for _t in _cs:
        _t = _t.replace('≠', '!=')
        assert '!=' in _t, 'each conjunct must be a non-equality'
        _l, _r = _t.split('!=', 1)
        _z.append(sympy.expand(_expr(_l) - _expr(_r)))
    assert ((_match(_z[0], _g1) and _match(_z[1], _g2))
            or (_match(_z[0], _g2) and _match(_z[1], _g1))), \
        'the conclusion must assert that BOTH factors are nonzero'
elif _disj_sep(s):
    # FORWARD: factor1*factor2 = 0, therefore factor1 = 0 or factor2 = 0.
    _g1 = sympy.expand(_expr(conditions['factor1']))
    _g2 = sympy.expand(_expr(conditions['factor2']))
    _eq_txt = _get('equation')
    assert _eq_txt, "missing condition 'equation' for forward use"
    _eq_val, _ = _parse_eq(_eq_txt)
    assert _match(_eq_val, sympy.expand(_g1 * _g2)), 'hypothesis equation must be factor1*factor2 = 0'
    _z = _parse_disj(s)
    assert ((_match(_z[0], _g1) and _match(_z[1], _g2))
            or (_match(_z[0], _g2) and _match(_z[1], _g1))), \
        'conclusion must be factor1 = 0 or factor2 = 0'
else:
    # BACKWARD: factor1 = 0 or factor2 = 0, therefore the product vanishes.
    _g1 = sympy.expand(_expr(conditions['factor1']))
    _g2 = sympy.expand(_expr(conditions['factor2']))
    _disj_txt = _get('disjunction')
    assert _disj_txt, "missing condition 'disjunction' for backward use"
    _z = _parse_disj(str(_disj_txt))
    assert ((_match(_z[0], _g1) and _match(_z[1], _g2))
            or (_match(_z[0], _g2) and _match(_z[1], _g1))), \
        'hypothesis must be factor1 = 0 or factor2 = 0'
    _eq_val, _ = _parse_eq(s)
    assert _match(_eq_val, sympy.expand(_g1 * _g2)), 'conclusion must be factor1*factor2 = 0'
'''


# ── M2 ───────────────────────────────────────────────────────────────
PROGRESSION_MIDDLE_TERM = _PRE_FLAG_BOTH + r'''
_kind = str(_get('kind', 'progression') or '').strip().lower()
if _kind in ('ap', 'arithmetic', 'arithmetic_progression'):
    _kind = 'arithmetic'
elif _kind in ('gp', 'geometric', 'geometric_progression'):
    _kind = 'geometric'
elif _flag('is_ap'):
    _kind = 'arithmetic'
elif _flag('is_gp'):
    _kind = 'geometric'
else:
    raise AssertionError(
        "declare which progression this is: 'kind' of 'arithmetic' or 'geometric' "
        "(equivalently the flag is_ap = true or is_gp = true). Consecutiveness in "
        'the stated order is the hypothesis, and it is taken on trust from prior steps')

t1 = _expr(conditions['term1'])
t2 = _expr(conditions['term2'])
t3 = _expr(conditions['term3'])

if _kind == 'arithmetic':
    _lhs, _rhs = sympy.expand(2 * t2), sympy.expand(t1 + t3)
    _why = 'three consecutive A.P. terms satisfy 2*term2 = term1 + term3'
else:
    _lhs, _rhs = sympy.expand(t2 ** 2), sympy.expand(t1 * t3)
    _why = 'three consecutive G.P. terms satisfy term2**2 = term1*term3'

_both_sides(conclusion_claimed, _lhs, _rhs, _why)
'''


# ── M4 ───────────────────────────────────────────────────────────────
COMPLEX_MODULUS_LAWS = _PRE_EXPR + r'''
_reals = [t.strip() for t in str(_get('real_symbols', 'reals') or '').split(',') if t.strip()]
_loc = {n: sympy.Symbol(n, real=True) for n in _reals}

def _cx(t):
    """One parse, one assumption set, for conditions and claim alike."""
    _s = _txt(t)
    _m = dict(_names_as_symbols(_s))
    _m.update(_loc)
    return sympy.sympify(_s, locals=_m)

def _abs_arg(text):
    """The argument of the first Abs(...) in the RAW text.

    Needed because SymPy evaluates `Abs(a + b*I)` to `sqrt(a**2 + b**2)` the
    moment a and b are real -- so `parsed.has(Abs)` is False for the very
    identity this entry exists to state, which is why the absorbed
    complex_modulus_cartesian could never verify anything."""
    _i = str(text).find('Abs(')
    if _i < 0:
        return None
    _d, _j = 0, _i + 3
    while _j < len(str(text)):
        _ch = str(text)[_j]
        if _ch == '(':
            _d += 1
        elif _ch == ')':
            _d -= 1
            if _d == 0:
                return str(text)[_i + 4:_j]
        _j += 1
    return None

s = _txt(conclusion_claimed)
assert '=' in s and '!=' not in s and '<' not in s and '>' not in s, 'conclusion must be an equation'
l, r = [x.strip() for x in s.split('=', 1)]
assert 'Abs' in l or 'Abs' in r, 'conclusion must involve a modulus Abs(...)'
assert l != r, 'the two sides must differ: an identity restated is not a law'
L, R = _cx(l), _cx(r)

form = str(_get('form') or '').strip().lower()

if form == 'power':
    z = _cx(conditions['z'])
    n = _cx(conditions['n'])
    assert n.is_integer is True, 'the power law needs an INTEGER exponent'
    assert _zero(L - sympy.Abs(z ** n)), 'lhs must be |z**n| for the supplied z and n'
    assert _zero(R - sympy.Abs(z) ** n), 'rhs must be |z|**n for the supplied z and n'
    _rr = sympy.Symbol('_r_mod', positive=True)
    _tt = sympy.Symbol('_t_mod', real=True)
    _p = _rr * sympy.exp(sympy.I * _tt)
    assert _zero(sympy.simplify((_p ** n) * sympy.conjugate(_p ** n))
                 - sympy.simplify((_p * sympy.conjugate(_p)) ** n)), \
        'the squared moduli |z**n|**2 and (|z|**n)**2 disagree on the polar model'
elif form == 'quotient':
    z = _cx(conditions['z'])
    w = _cx(conditions['w'])
    assert w.is_zero is not True, 'the quotient law needs a nonzero denominator'
    assert _zero(L - sympy.Abs(z / w)), 'lhs must be |z/w| for the supplied z and w'
    assert _zero(R - sympy.Abs(z) / sympy.Abs(w)), 'rhs must be |z|/|w| for the supplied z and w'
elif form == 'product':
    z = _cx(conditions['z'])
    w = _cx(conditions['w'])
    assert _zero(L - sympy.Abs(z * w)), 'lhs must be |z*w| for the supplied z and w'
    assert _zero(R - sympy.Abs(z) * sympy.Abs(w)), 'rhs must be |z|*|w| for the supplied z and w'
else:
    # CARTESIAN (absorbed complex_modulus_cartesian): |a + b*i| = sqrt(a**2 + b**2)
    # for REAL a, b, and the conjugate reading |a + b*i| = |a - b*i|.
    assert _reals, "declare the real variables under 'real_symbols'; the cartesian form is false for complex a, b"
    _la, _ra = _abs_arg(l), _abs_arg(r)
    assert _la is not None or _ra is not None, 'the modulus must be written as Abs(...)'
    if _la is not None and _ra is not None:
        _u, _v = _cx(_la), _cx(_ra)
        _tu = sympy.sqrt(sympy.re(_u) ** 2 + sympy.im(_u) ** 2)
        _tv = sympy.sqrt(sympy.re(_v) ** 2 + sympy.im(_v) ** 2)
        assert _zero(_tu - _tv), 'the two moduli are not equal: %s vs %s' % (_tu, _tv)
    else:
        _arg = _la if _la is not None else _ra
        _other = R if _la is not None else L
        _z = _cx(_arg)
        _target = sympy.sqrt(sympy.re(_z) ** 2 + sympy.im(_z) ** 2)
        assert _zero(_other - _target), (
            'for real parts the modulus is sqrt(re**2 + im**2) = %s; the claim gives %s'
            % (_target, _other))
    assert _zero(L - R), 'the claimed modulus identity does not hold'
'''


# ── G1 ───────────────────────────────────────────────────────────────
TANGENT_TO_TWO_LINES = _pre(_P_HEAD, _P_ZERO, _P_EXPR, _P_PARTS) + r'''
def _line(i):
    """(A, B, C) of A*x + B*y + C = 0, from general form or from a slope."""
    _A = _get('A%d' % i, 'a%d' % i)
    _B = _get('B%d' % i, 'b%d' % i)
    if _A is not None and _B is not None:
        _C = _get('C%d' % i, 'c%d' % i)
        _a, _b = _expr(_A), _expr(_B)
        assert not (_zero(_a) and _zero(_b)), 'line %d is degenerate: (A, B) = (0, 0)' % i
        return _a, _b, (_expr(_C) if _C is not None else sympy.Integer(0))
    _m = _get('slope%d' % i, 'm%d' % i)
    assert _m is not None, 'line %d needs either A/B/C or a slope' % i
    _m = _expr(_m)
    _k = _get('intercept%d' % i, 'y_int%d' % i)
    return _m, sympy.Integer(-1), (_expr(_k) if _k is not None else sympy.Integer(0))

A1, B1, C1 = _line(1)
A2, B2, C2 = _line(2)
assert not _zero(A1 * B2 - A2 * B1), 'the two lines must INTERSECT; parallel lines have no vertex'

s = _txt(conclusion_claimed)
assert '=' in s, 'conclusion must be an equation'
_lt, _rt = [x.strip() for x in s.split('=', 1)]

if _get('cx', 'centre_x', 'center_x') is not None or 'x' in str(_get('centre', 'center') or ''):
    _c = _get('centre', 'center')
    if _c is not None:
        import ast as _ast
        _p = _ast.literal_eval(str(_c))
        _X, _Y = _expr(_p[0]), _expr(_p[1])
    else:
        _X = _expr(_get('cx', 'centre_x', 'center_x'))
        _Y = _expr(_get('cy', 'centre_y', 'center_y'))
    _d1sq = (A1 * _X + B1 * _Y + C1) ** 2 * (A2 ** 2 + B2 ** 2)
    _d2sq = (A2 * _X + B2 * _Y + C2) ** 2 * (A1 ** 2 + B1 ** 2)
    assert _zero(sympy.expand(_d1sq - _d2sq)), (
        'the centre of a circle tangent to both lines is EQUIDISTANT from them, so it '
        'lies on an angle bisector; the supplied centre is not')
    _r = _get('radius', 'r')
    if _r is not None:
        _rr = _expr(_r)
        assert _zero(sympy.expand((A1 * _X + B1 * _Y + C1) ** 2 - _rr ** 2 * (A1 ** 2 + B1 ** 2))), \
            'the distance from the centre to each line must equal the radius'
else:
    # DIRECTION-ANGLE reading: the vertex-to-centre ray runs along a bisector, so
    # its direction angle is (theta1 + theta2)/2 modulo pi/2, where theta_i is the
    # direction angle of line i. This is the bisector statement in polar form.
    _th1 = sympy.atan2(-A1, B1) if not _zero(B1) else sympy.pi / 2
    _th2 = sympy.atan2(-A2, B2) if not _zero(B2) else sympy.pi / 2
    _bis = sympy.simplify((_th1 + _th2) / 2)
    _cands = [sympy.simplify(_bis + _k * sympy.pi / 2) for _k in (0, 1, 2, -1)]
    _L, _R = _parts(s)
    _vals = [v for v in (_L, _R) if v is not None and not (isinstance(v, sympy.Symbol) and not v.is_number)]
    assert _vals, 'the claimed bisector angle must have a numeric side'
    _ok = any(_zero(v - c) for v in _vals for c in _cands)
    assert _ok, (
        'the centre lies on an angle bisector, so the direction angle from the vertex '
        'is one of %s; the claim gives %s' % (_cands, _vals))
'''


# ── G2 ───────────────────────────────────────────────────────────────
REAL_NTH_ROOT_COUNT = _PRE_EXPR + r'''
_names = [t.strip() for t in str(_get('reals', 'real_symbols') or '').split(',') if t.strip()]
assert _names, "declare the real variables under 'reals'; over the complexes every c has n roots"
_loc = {n: sympy.Symbol(n, real=True) for n in _names}

def _rx(t):
    _s = _txt(t)
    _m = dict(_names_as_symbols(_s))
    _m.update(_loc)
    return sympy.sympify(_s, locals=_m)

_eq = _txt(conditions['equation'])
assert '=' in _eq, "condition 'equation' must be an equation base**n = c"
_el, _er = [x.strip() for x in _eq.split('=', 1)]
L = _rx(_el)
c = sympy.simplify(_rx(_er))

base, n = L.as_base_exp()
assert n.is_integer is True and n.is_positive is True, 'the left side must be a positive integer power'
assert base.free_symbols and base.free_symbols.issubset(set(_loc.values())), \
    'the base must be built from the declared real variables'
assert c.is_real is True, 'the right side must be real'

if n.is_even:
    if c.is_negative is True:
        _k = 0
    elif c.is_zero is True:
        _k = 1
    elif c.is_positive is True:
        _k = 2
    else:
        raise AssertionError('the sign of the right side is undecidable: %s' % (c,))
else:
    _k = 1                     # x -> x**n is a bijection of R for odd n

# WHAT IS COUNTED. _k counts real values of the BASE. When the base is a bare
# declared variable the two coincide; when it is a compound expression they need
# not, and saying otherwise is a false statement the verifier would certify:
# (x**3 - 3*x)**2 = 4 has TWO real values of the base and FOUR real solutions.
_bare = isinstance(base, sympy.Symbol)

s = _txt(conclusion_claimed).lower()
_about_base = ('base' in s) or ('value' in s)
if not _bare:
    assert _about_base, (
        'the base %s is a compound expression, so %d is the number of real values of '
        'the BASE, not of the equation: state it as number_of_real_base_values = %d '
        'and solve for the variable in a further step' % (base, _k, _k))

_cr = _txt(conclusion_claimed)
_cr = _cr.split('=')[-1].strip() if '=' in _cr else _cr
_claimed = int(sympy.sympify(_cr))
assert _claimed == _k, (
    'a positive %s power of a real has %d real %s here, not %d'
    % ('even' if n.is_even else 'odd', _k, 'base value' if not _bare else 'solution', _claimed))
'''


# ── G3 ───────────────────────────────────────────────────────────────
PARABOLA_FOCAL_DISTANCE = _PRE_STATES + r'''
a = _expr(conditions['a'])
assert not _zero(a), 'y**2 = 4*a*x is a parabola only for a != 0'

_x0 = _get('x0', 'x', 'abscissa')
_t = _get('t', 'parameter')
if _x0 is not None:
    x0 = _expr(_x0)
    _y0 = _get('y0', 'y')
    if _y0 is not None:
        assert _zero(_expr(_y0) ** 2 - 4 * a * x0), 'the point must lie ON y**2 = 4*a*x'
elif _t is not None:
    x0 = sympy.expand(a * _expr(_t) ** 2)
else:
    raise AssertionError("supply the point as 'x0' (cartesian) or 't' (parametric (a*t**2, 2*a*t))")

# FOCUS-DIRECTRIX. Focus (a, 0), directrix x = -a, and
# (x0 - a)**2 + y0**2 = (x0 - a)**2 + 4*a*x0 = (x0 + a)**2, so the focal distance
# is |x0 + a| -- the distance to the directrix. The parametric reading x0 = a*t**2
# gives |a|*(1 + t**2).
target_sq = sympy.expand((x0 + a) ** 2)
assert _zero(sympy.expand((x0 - a) ** 2 + 4 * a * x0) - target_sq), 'internal check: focus-directrix'

_L, _R = _parts(conclusion_claimed)
_side = None
for _v in (_R, _L):
    if _v is None:
        continue
    if not _is_label(_v):
        _side = _v
        break
assert _side is not None, 'the claim must give the focal distance on one side'
assert _zero(sympy.expand(_side ** 2) - target_sq), (
    'the focal distance of a point on y**2 = 4*a*x is |x0 + a| (its distance to the '
    'directrix), of square %s; the claim squares to %s'
    % (target_sq, sympy.expand(_side ** 2)))
if _side.is_number:
    assert _side.is_nonnegative is not False, 'a distance cannot be negative'
'''


# ── G4 ───────────────────────────────────────────────────────────────
SIMILAR_FIGURES_MEASURE_RATIO = _PRE_FLAG_BOTH + r'''
assert _flag('similar'), (
    'the two figures must be SIMILAR: for figures that are not, one pair of '
    'corresponding lengths determines nothing about the other measures')

L1 = _expr(conditions['linear1'])
L2 = _expr(conditions['linear2'])
assert not _zero(L2), 'the reference linear dimension must be nonzero'

_dim = _get('dimension', 'dim', 'd')
_ratio_key = None
for _k in ('measure_ratio', 'volume_ratio', 'area_ratio', 'length_ratio'):
    if _get(_k) is not None:
        _ratio_key = _k
        break

if _dim is not None:
    d = sympy.Integer(int(sympy.sympify(str(_dim))))
elif _ratio_key == 'area_ratio':
    d = sympy.Integer(2)
elif _ratio_key == 'length_ratio':
    d = sympy.Integer(1)
else:
    d = sympy.Integer(3)       # volume_ratio, and the default
assert d >= 1, 'the measure dimension must be at least 1'

if _ratio_key is not None:
    MR = _expr(_get(_ratio_key))
else:
    _m1 = _get('measure1', 'volume1', 'area1', 'v1')
    _m2 = _get('measure2', 'volume2', 'area2', 'v2')
    assert _m1 is not None and _m2 is not None, \
        'supply the measure ratio, or both measures individually'
    _M1, _M2 = _expr(_m1), _expr(_m2)
    assert not _zero(_M2), 'the reference measure must be nonzero'
    MR = _M1 / _M2

target = sympy.simplify((L1 / L2) ** d)
# NB the two sides are NOT asserted equal to each other: the equation is often
# what a problem SOLVES for -- the saved IME step pins the linear ratio from a
# known volume ratio. What is checked is that the claim states the relation.
_both_sides(conclusion_claimed, sympy.simplify(MR), target,
            'similar figures with corresponding lengths in ratio k have their '
            '%d-dimensional measures in ratio k**%d' % (int(d), int(d)))
'''


# ── G5 ───────────────────────────────────────────────────────────────
EQUALITY_CASE_OF_SUM_OF_BOUNDS = _PRE_REAL + r'''
_expr = _real_expr          # ONE parser, one assumption set, conditions and claim alike

def _series(stem):
    """expr1, expr2, ... (any n), or a single list-valued key."""
    _out = []
    _i = 1
    while True:
        _v = _get('%s%d' % (stem, _i))
        if _v is None:
            break
        _out.append(_v)
        _i += 1
    return _out

exprs = _series('expr')
bounds = _series('bound')
certs = _series('cert')
assert len(exprs) >= 2, "supply the summands as 'expr1', 'expr2', ... (at least two)"
assert len(bounds) == len(exprs) and len(certs) == len(exprs), \
    'each summand needs its own bound and nonnegativity certificate'

E = [_expr(t) for t in exprs]
M = [_expr(t) for t in bounds]
C = [_expr(t) for t in certs]

for _i in range(len(E)):
    assert C[_i].is_nonnegative is True, (
        'certificate %d must be PROVABLY nonnegative; without it "bound%d" is not a bound'
        % (_i + 1, _i + 1))
    assert _zero(M[_i] - E[_i] - C[_i]), \
        'cert%d must equal bound%d - expr%d identically' % (_i + 1, _i + 1, _i + 1)

sg = _txt(conditions['sum_ge'])
assert '>=' in sg, "'sum_ge' must be a >= relation"
_sl, _sr = sg.split('>=', 1)
assert _zero(_expr(_sl) - sum(E, sympy.Integer(0))), 'sum_ge left side must be the sum of the summands'
assert _zero(_expr(_sr) - sum(M, sympy.Integer(0))), 'sum_ge right side must be the sum of the bounds'

targets = [sympy.simplify(E[_i] - M[_i]) for _i in range(len(E))]
parts = [p.strip() for p in _txt(conclusion_claimed).split(' and ') if p.strip()]
assert len(parts) == len(E), \
    'the conclusion must be a conjunction of %d equations, one per summand' % len(E)

used = []
for _p in parts:
    assert '=' in _p, 'each conjunct must be an equation'
    _pl, _pr = _p.split('=', 1)
    _d = sympy.simplify(_expr(_pl) - _expr(_pr))
    _hit = [_i for _i, _t in enumerate(targets)
            if _i not in used and (_zero(_d - _t) or _zero(_d + _t))]
    assert _hit, 'conjunct %s is not expr_i = bound_i for any remaining i' % _p
    used.append(_hit[0])
assert sorted(used) == list(range(len(E))), 'every summand must be concluded to attain its bound'
'''


# ── G7 ───────────────────────────────────────────────────────────────
NTH_ROOTS_COUNT = _PRE_EXPR + r'''
n = int(sympy.sympify(str(conditions['n'])))
assert n >= 1, 'n must be a positive integer: z**0 = 1 holds for every nonzero z'

_w = _get('w', 'value', 'rhs')
w = _expr(_w) if _w is not None else sympy.Integer(1)
assert w.is_zero is not True, 'z**n = 0 has the single root 0 with multiplicity n, not n distinct roots'

# z**n - w has degree n and is separable when w != 0: gcd(z**n - w, n*z**(n-1)) = 1,
# since the only root of the derivative is 0 and 0**n = 0 != w.
z = sympy.Symbol('_z_root')
p = z ** n - w
assert sympy.Poly(p, z).degree() == n, 'degree must be n'
g = sympy.gcd(p, sympy.diff(p, z))
assert sympy.Poly(g, z).degree() == 0, 'z**n - w must be separable'

_cr = _txt(conclusion_claimed)
_cr = _cr.split('=')[-1].strip() if '=' in _cr else _cr
claimed = int(sympy.sympify(_cr))
assert claimed == n, 'z**n = w with w != 0 has exactly n = %d distinct complex roots, not %d' % (n, claimed)
_cc = _get('count')
if _cc is not None:
    assert int(sympy.sympify(str(_cc))) == n, "the 'count' condition disagrees with n"
'''


# ── R1 ───────────────────────────────────────────────────────────────
LINEAR_SYSTEM_SPI = _PRE_FLAG_STATES + r'''
assert _flag('spi', 'infinitely_many'), (
    'hypothesis: the 2x2 system is compatible indeterminate (infinitely many solutions)')

a1, b1, c1 = _expr(conditions['a1']), _expr(conditions['b1']), _expr(conditions['c1'])
a2, b2, c2 = _expr(conditions['a2']), _expr(conditions['b2']), _expr(conditions['c2'])
assert not _zero(a1 ** 2 + b1 ** 2) and not _zero(a2 ** 2 + b2 ** 2), 'both rows must be nonzero'

# The DIVISION-FREE statement: SPI makes the augmented matrix rank 1, so every
# 2x2 minor vanishes. This is what holds in general -- the ratio chain below
# needs nonzero denominators, which SPI does NOT supply: 0x + y = 1, 0x + 2y = 2
# is SPI with a2 = 0, and x + y = 0, 2x + 2y = 0 is SPI with c1 = c2 = 0.
MINORS = [sympy.expand(a1 * b2 - a2 * b1),
          sympy.expand(a1 * c2 - a2 * c1),
          sympy.expand(b1 * c2 - b2 * c1)]

s = _txt(conclusion_claimed)
parts = [p.strip() for p in s.split('=')]

if len(parts) == 3:
    # RATIO-CHAIN reading, available only where the denominators do not vanish.
    for _n, _d in (('a2', a2), ('b2', b2), ('c2', c2)):
        assert _d.is_zero is not True, (
            'the ratio chain needs %s != 0; use the cross-multiplied form '
            'a1*b2 = a2*b1, a1*c2 = a2*c1, b1*c2 = b2*c1 when a denominator may vanish' % _n)
    targets = [sympy.simplify(a1 / a2), sympy.simplify(b1 / b2), sympy.simplify(c1 / c2)]
    used = []
    for _p in parts:
        _v = sympy.simplify(_expr(_p))
        _hit = None
        for _i, _t in enumerate(targets):
            if _i not in used and _zero(_v - _t):
                _hit = _i
                break
        assert _hit is not None, (
            'each term of the chain must be one of a1/a2, b1/b2, c1/c2, all three used once')
        used.append(_hit)
else:
    # CROSS-MULTIPLIED reading: one or more of the three vanishing minors.
    _cs = [p.strip() for p in s.replace(' and ', ',').split(',') if p.strip()]
    assert _cs, 'the conclusion must state the proportionality'
    _seen = []
    for _p in _cs:
        assert '=' in _p, 'each conjunct must be an equation'
        _l, _r = _p.split('=', 1)
        _d = sympy.expand(_expr(_l) - _expr(_r))
        _hit = [_i for _i, _m in enumerate(MINORS)
                if _i not in _seen and (_zero(_d - _m) or _zero(_d + _m))]
        assert _hit, (
            'conjunct %s is not one of the rank-one relations a1*b2 = a2*b1, '
            'a1*c2 = a2*c1, b1*c2 = b2*c1' % _p)
        _seen.append(_hit[0])
'''


# ── R2 ───────────────────────────────────────────────────────────────
POWER_OF_A_POINT = _PRE_BOTH_LABEL + r'''
d = _expr(conditions['distance'])
r = _expr(conditions['radius'])
p = _expr(_get('power', 'p'))
assert r.is_negative is not True, 'the radius must be positive'
assert d.is_negative is not True, 'a distance cannot be negative'

target = sympy.expand(d ** 2 - r ** 2)

# When everything is numeric the relation is DECIDABLE, and a contradictory
# triple must not be certified: the old body accepted `99 = 5**2 - 3**2` with
# power = 99, because it compared differences and `diff + target == 0`.
if d.is_number and r.is_number and p.is_number:
    assert _zero(p - target), (
        'the power of a point at distance %s from the centre of a circle of radius %s '
        'is %s, not the declared %s' % (d, r, target, p))

_both_sides(conclusion_claimed, p, target,
            'the power of a point is p = d**2 - r**2 (SIGNED: negative inside the circle)')
'''


# ── R3 ───────────────────────────────────────────────────────────────
TRIANGLE_AREA_BASE_HEIGHT = _PRE_STATES + r'''
b = _expr(conditions['base'])
h = _expr(conditions['height'])
if b.is_number and h.is_number:
    assert b.is_nonnegative is not False and h.is_nonnegative is not False, \
        'base and height must be non-negative'

# THE HYPOTHESIS. The height is the PERPENDICULAR distance from the vertex
# opposite the base to the LINE containing the base -- without that, base and
# height are two unrelated numbers and the formula says nothing. Checked
# whenever the configuration is supplied.
def _point(text):
    """(x, y) of a coordinate pair. NOT ast.literal_eval: a real vertex reads
    '(-sqrt(2)/2, 0)', which is not a Python literal, and swallowing that
    failure would silently skip the check below."""
    _s = _txt(text).strip()
    assert _s.startswith('(') and _s.endswith(')'), 'a vertex must be a coordinate pair'
    _in, _d, _cut = _s[1:-1], 0, None
    for _i, _ch in enumerate(_in):
        if _ch in '([':
            _d += 1
        elif _ch in ')]':
            _d -= 1
        elif _ch == ',' and _d == 0:
            _cut = _i
            break
    assert _cut is not None, 'a vertex must have two components'
    return _expr(_in[:_cut]), _expr(_in[_cut + 1:])

_pts = {}
for _n in ('A', 'B', 'C'):
    _v = _get(_n)
    if _v is not None:
        _pts[_n] = _point(_v)
_bs = str(_get('base_side', 'base_vertices') or '').strip().upper()
_bs = ''.join(ch for ch in _bs if ch in 'ABC')
if len(_pts) == 3 and len(_bs) == 2 and _bs[0] != _bs[1]:
    _P, _Q = _pts[_bs[0]], _pts[_bs[1]]
    _R = _pts[[n for n in 'ABC' if n not in _bs][0]]
    _len_sq = (_Q[0] - _P[0]) ** 2 + (_Q[1] - _P[1]) ** 2
    assert _zero(sympy.expand(b ** 2 - _len_sq)), \
        'the declared base is not the length of side %s' % _bs
    _cross = (_Q[0] - _P[0]) * (_R[1] - _P[1]) - (_Q[1] - _P[1]) * (_R[0] - _P[0])
    assert _zero(sympy.expand(h ** 2 * _len_sq - _cross ** 2)), (
        'the declared height is not the perpendicular distance from %s to the line '
        'through %s' % ([n for n in 'ABC' if n not in _bs][0], _bs))

_states(conclusion_claimed, sympy.simplify(sympy.Rational(1, 2) * b * h),
        'the area of a triangle is (1/2)*base*height, the height measured '
        'perpendicular to the line containing the base')
'''


# ── R6 ───────────────────────────────────────────────────────────────
SECTION_FORMULA = _PRE_STATES + r'''
def _pt(*names):
    _v = _get(*names)
    return _expr(_v) if _v is not None else None

Ax, Ay = _pt('Ax', 'x1'), _pt('Ay', 'y1')
Bx, By = _pt('Bx', 'x2'), _pt('By', 'y2')
Px, Py = _pt('Px', 'x'), _pt('Py', 'y')
assert Ax is not None and Ay is not None, 'coordinates of A (Ax, Ay) must be provided'
assert Bx is not None and By is not None, 'coordinates of B (Bx, By) must be provided'
assert Px is not None and Py is not None, 'coordinates of P (Px, Py) must be provided'
assert not (_zero(Ax - Bx) and _zero(Ay - By)), 'A and B must be distinct'

_ratio = _get('ratio')
if _ratio is not None:
    k = _expr(_ratio)
else:
    _m, _n = _get('m'), _get('n')
    assert _m is not None and _n is not None, "provide 'ratio', or both 'm' and 'n'"
    k = _expr(_m) / _expr(_n)

_dt = str(_get('division_type', 'internal') or 'internal').strip().lower()
_is_int = _dt in ('internal', 'true', '1', 'yes')
_is_ext = _dt in ('external', 'false', '0', 'no')
assert _is_int or _is_ext, "division_type must be 'internal' or 'external'"

if k.is_number:
    assert k > 0, 'the division ratio must be positive'
if _is_int:
    t = k / (k + 1)
else:
    assert not _zero(k - 1), (
        'external division needs m != n: for m = n the two distances are equal and the '
        'external division point is at infinity')
    t = k / (k - 1)

tx = sympy.simplify(Ax + t * (Bx - Ax))
ty = sympy.simplify(Ay + t * (By - Ay))

parts = [p.strip() for p in _txt(conclusion_claimed).replace(' and ', ',').split(',') if p.strip()]
assert len(parts) == 2, 'the conclusion must give the two component equations'

def _component(claim, target, declared, shift, delta):
    """SOLVED form: one side is the target value and the other is the declared
    coordinate or an opaque label for it. DISPLACED form: the same statement
    written as a vector, P - A = t*(B - A), which is how the formula is usually
    applied when the coordinate is still unknown.

    Not `_states`: here the coordinate name IS a condition key, so `_is_label`
    would refuse the very `Py = 0` the annotator writes. And the displaced route
    is gated on its own target being non-zero -- for a numeric, consistent P it
    is identically 0, and comparing differences against 0 is what let
    `1 = 1, 2 = 2` verify."""
    _L, _R = _parts(claim)
    assert _L is not None, 'each component of the conclusion must be an equation'
    for _a, _b in ((_L, _R), (_R, _L)):
        if _zero(_a - target) and (_is_label(_b) or _zero(_b - declared) or _zero(_b - target)):
            return True
    _disp = sympy.simplify((declared - shift) - delta)
    if not _zero(_disp) and (declared.free_symbols & (_L.free_symbols | _R.free_symbols)):
        _d = sympy.simplify(_L - _R)
        if _zero(_d - _disp) or _zero(_d + _disp):
            return True
    return False

_why = ('the section formula gives P = A + (m/(m %s n))*(B - A); the claimed components '
        'must be Px = %s and Py = %s, or the same in displaced form '
        'Px - Ax = t*(Bx - Ax)' % ('+' if _is_int else '-', tx, ty))
assert ((_component(parts[0], tx, Px, Ax, t * (Bx - Ax))
         and _component(parts[1], ty, Py, Ay, t * (By - Ay)))
        or (_component(parts[0], ty, Py, Ay, t * (By - Ay))
            and _component(parts[1], tx, Px, Ax, t * (Bx - Ax)))), _why
'''


# ── R7 ───────────────────────────────────────────────────────────────
THEORETICAL_PROBABILITY = _PRE_STATES + r'''
f = _expr(conditions['favorable'])
n = _expr(conditions['total'])
assert n.is_zero is not True, 'the number of possible outcomes must be nonzero'
if f.is_number and n.is_number:
    assert f >= 0 and n > 0, 'counts must be nonnegative with a positive total'
    assert f <= n, 'there cannot be more favourable outcomes than possible ones'
_states(conclusion_claimed, sympy.simplify(f / n),
        'for EQUALLY LIKELY outcomes the probability is favorable/total')
'''


# ── V3 ───────────────────────────────────────────────────────────────
AM_GM_INEQUALITY = _PRE_REAL + r'''
_expr = _real_expr          # ONE parser, one assumption set, conditions and claim alike

a = _expr(conditions['a'])
b = _expr(conditions['b'])

def _nonneg(e):
    if e.is_nonnegative is True:
        return True
    if e.is_Pow and e.exp.is_integer and e.exp.is_even:
        return True
    if e.is_Mul and len(e.args) > 1 and all(_nonneg(g) for g in e.args):
        return True
    return False

assert _nonneg(a), 'AM-GM requires a >= 0: for a = b = -1 the claim is false'
assert _nonneg(b), 'AM-GM requires b >= 0: for a = b = -1 the claim is false'

s = _txt(conclusion_claimed)
assert '>=' in s, 'the conclusion must be a >= inequality'
_l, _r = s.split('>=', 1)
L, R = _expr(_l), _expr(_r)
bound = sympy.simplify(2 * sympy.sqrt(sympy.simplify(a * b)))
assert _zero(L - (a + b)), 'the left side must be a + b, got %s' % L
assert _zero(R - bound), 'the right side must be 2*sqrt(a*b) = %s, got %s' % (bound, R)
'''


# ═══════════════════════════════════════════════════════════════════
# THE AUDIT
# ═══════════════════════════════════════════════════════════════════

def apply_audit(reg):
    """Mutate `reg` in place; return the list of stash records."""
    th = reg['known_theorems']
    stashed = []

    def stash(entry_id, action, reason, replaced_by, definition):
        stashed.append({
            'id': entry_id,
            'namespace': 'known_theorems',
            'action': action,
            'reason': reason,
            'replaced_by': replaced_by,
            'source_problem': (definition or {}).get('source_problem'),
            'approved_by': (definition or {}).get('approved_by'),
            'definition': copy.deepcopy(definition),
        })

    def survivor(entry_id, reason):
        stash(entry_id, 'SURVIVOR', reason, entry_id, th[entry_id])

    # ── MERGE 1 ──────────────────────────────────────────────────────
    stash('nonzero_product_implies_nonzero_factors', 'MERGE',
          "The entry's own conclusion reads 'contrapositive of the zero-product "
          "property, in its conjunction form'. A biconditional and its contrapositive "
          'are one theorem, not two: a*b = c with c != 0 forces a != 0 and b != 0 '
          'precisely because a*b = 0 would follow otherwise. The survivor states both '
          'directions and the contrapositive reading.',
          'zero_product_property', th['nonzero_product_implies_nonzero_factors'])
    survivor('zero_product_property',
             'survives in modified form: absorbed nonzero_product_implies_nonzero_factors '
             'as a third reading, and its parsing moved onto the shared _expr helper so '
             'names that shadow SymPy singletons (I, E, S, Q, beta, ...) no longer blow up.')

    th['zero_product_property'] = {
        'domain': 'algebra',
        'conditions': (
            "Expressions 'factor1' and 'factor2' taking values in a domain without "
            'zero divisors (e.g. the real or complex numbers; the hypothesis fails for '
            'matrices, and for the integers mod n with n composite). For the forward '
            "direction supply the equation under 'equation'; for the backward direction "
            "the disjunction under 'disjunction'; for the CONTRAPOSITIVE reading supply "
            "the product equation a*b = c under 'equation' with a right-hand side that "
            'is provably nonzero -- that nonvanishing is the hypothesis that can fail, '
            'since a zero product admits zero factors.'),
        'conclusion': (
            'One biconditional: factor1*factor2 = 0 exactly when factor1 = 0 or '
            'factor2 = 0. The forward direction deduces the disjunction from the '
            'product; the backward direction deduces the product from the disjunction; '
            'and the contrapositive (formerly nonzero_product_implies_nonzero_factors) '
            'reads it as a*b != 0 implies a != 0 and b != 0, claimed as the conjunction '
            "'a != 0 and b != 0'."),
        'verification': ZERO_PRODUCT_PROPERTY,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ime_2015_16_objetiva_0012',
        'approved_by': APPROVER,
        'absorbed': [{
            'theorem_id': 'nonzero_product_implies_nonzero_factors',
            'why': 'The contrapositive of a biconditional is that biconditional. Its own '
                   'conclusion said so.',
        }],
        'consolidation_note': (
            'merged by the 2026-09-19 brazil_ita_ime audit. registry.json and '
            'registries/oxford_tmua.json hold their own copies of zero_product_property; '
            'they were NOT touched and should get the same third reading when those files '
            'are next audited.'),
    }
    del th['nonzero_product_implies_nonzero_factors']

    # ── MERGE 2 ──────────────────────────────────────────────────────
    for _id, _why in (
        ('arithmetic_progression_middle_term',
         'The middle of three consecutive A.P. terms is their arithmetic mean: '
         '2*t2 = t1 + t3. One reading of the one statement this entry now holds.'),
        ('geometric_progression_middle_term',
         'The middle of three consecutive G.P. terms is their geometric mean: '
         't2**2 = t1*t3. Same hypothesis shape, same source problem '
         '(train_ime_2017_18_discursiva_0004), conclusion split across two entries. '
         'Both bodies were also vacuous: they compared the claim\'s own difference '
         'against t2**2 - t1*t3, which is identically 0 for a genuine progression, '
         'so `5 = 5` and `7 = 7` both verified.'),
    ):
        stash(_id, 'MERGE', _why, 'progression_middle_term', th[_id])

    th['progression_middle_term'] = {
        'domain': 'algebra',
        'conditions': (
            "Three consecutive terms of ONE progression, as 'term1', 'term2', 'term3', "
            "together with 'kind' = 'arithmetic' or 'geometric' (equivalently the flag "
            "'is_ap' = true or 'is_gp' = true). Consecutiveness in the stated order is "
            'the hypothesis that can fail: for non-consecutive terms of an A.P. the '
            'middle term is not the mean of the two named, and for a G.P. the relation '
            'involves the common ratio raised to a different power.'),
        'conclusion': (
            'The middle term is the mean of its neighbours -- the arithmetic mean for an '
            'A.P., 2*term2 = term1 + term3, and the geometric mean for a G.P., '
            'term2^2 = term1*term3. One statement, two readings. (The G.P. direction '
            'holds even when a term is zero, since the terms are x, x*r, x*r^2; its '
            'converse additionally requires all three terms nonzero.) A claimed equation '
            'must BE that relation -- both of its sides -- and not merely a true '
            'identity: on the terms 2, 4, 8 the relation reads 4^2 = 2*8, and 5 = 5 is '
            'refused.'),
        'verification': PROGRESSION_MIDDLE_TERM,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ime_2017_18_discursiva_0004',
        'approved_by': APPROVER,
        'absorbed': [
            {'theorem_id': 'arithmetic_progression_middle_term',
             'why': 'the arithmetic reading of this entry'},
            {'theorem_id': 'geometric_progression_middle_term',
             'why': 'the geometric reading of this entry'},
        ],
        'consolidation_note': (
            'merged by the 2026-09-19 brazil_ita_ime audit. Both absorbed entries came '
            'from one problem -- test 7 of annotate_fused.md going unenforced. The new '
            'body applies the two-sided rule: it rejects `5 = 5` on terms 2, 4, 8, which '
            'both old bodies accepted because they compared differences and the target '
            'difference of a genuine progression is identically 0.'),
    }
    del th['arithmetic_progression_middle_term']
    del th['geometric_progression_middle_term']

    # ── MERGE 3 ──────────────────────────────────────────────────────
    for _id, _why in (
        ('complex_modulus_cartesian',
         'The cartesian form |a + b*i| = sqrt(a^2 + b^2) is one of the laws of the '
         'complex modulus, and it arrived from the same problem as the multiplicative '
         'ones. Its body was also DEAD: it asserted L.has(sympy.Abs), but SymPy rewrites '
         'Abs(a + b*I) to sqrt(a**2 + b**2) at parse time once a and b are declared '
         'real, so the guard could never hold -- both of its saved uses FAILED and the '
         'entry had never verified anything.'),
        ('complex_modulus_multiplicative',
         'Multiplicativity, with its quotient and power corollaries, is the other half '
         'of the same set of laws. Held apart, each invited its siblings to arrive as '
         'further proposals -- the pattern logarithm_laws already resolves by holding '
         'its four laws together.'),
    ):
        stash(_id, 'MERGE', _why, 'complex_modulus_laws', th[_id])

    th['complex_modulus_laws'] = {
        'domain': 'algebra',
        'conditions': (
            "The names of the REAL symbols under 'real_symbols' (all other free symbols "
            "are arbitrary complex), and the law being used under 'form': 'product' or "
            "'quotient' (with 'z' and 'w') or 'power' (with 'z' and an integer 'n'). "
            "Omitting 'form' selects the CARTESIAN law, for which reality of the named "
            'symbols is the hypothesis that can fail -- for complex a, b the identity '
            '|a + b*i| = sqrt(a^2 + b^2) is false. The other hypotheses that can fail: '
            'a zero denominator in the quotient form, and a non-integer exponent in the '
            'power form. The claim must carry the modulus written as Abs(...).'),
        'conclusion': (
            'The laws of the complex modulus, held together as one entry. Multiplicative: '
            '|z*w| = |z|*|w|, hence |z/w| = |z|/|w| for w != 0 and |z^n| = |z|^n for '
            'integer n. Cartesian: for real a, b, |a + b*i| = |a - b*i| = '
            'sqrt(a^2 + b^2) -- the modulus is unchanged by conjugation. The claimed '
            'equation must be exactly one of these identities for the supplied '
            'expressions.'),
        'verification': COMPLEX_MODULUS_LAWS,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2017_matematica_0015',
        'approved_by': APPROVER,
        'absorbed': [
            {'theorem_id': 'complex_modulus_cartesian',
             'why': 'the cartesian law of this entry; its own body could never verify it'},
            {'theorem_id': 'complex_modulus_multiplicative',
             'why': 'the multiplicative law of this entry'},
        ],
        'consolidation_note': (
            'merged by the 2026-09-19 brazil_ita_ime audit. Note for anyone editing the '
            'body: SymPy EVALUATES Abs(a + b*I) to sqrt(a**2 + b**2) as soon as a and b '
            'are real, so a guard of the form `parsed.has(Abs)` can never fire for the '
            'cartesian identity -- the argument of the modulus has to be recovered from '
            'the RAW claim text, which is what _abs_arg does. '
            'train_ita_2017_matematica_0015 produced FIVE registry entries; this merge '
            'takes two of them back to one.'),
    }
    del th['complex_modulus_cartesian']
    del th['complex_modulus_multiplicative']

    # ── GENERALISE 1 ─────────────────────────────────────────────────
    survivor('circle_tangent_to_two_lines_center_on_bisector',
             'generalised: the entry stated one problem\'s parametrisation, '
             'theta = (atan(m1) + atan(m2))/2 + k*pi/2, and never mentioned the bisector '
             'its own id names; the slope-only contract also excluded vertical lines.')
    th['circle_tangent_to_two_lines_center_on_bisector'] = {
        'domain': 'coordinate_geometry',
        'conditions': (
            'Two INTERSECTING lines, each given either in general form '
            "('A1','B1','C1' and 'A2','B2','C2' for A*x + B*y + C = 0, with "
            "(A, B) != (0, 0)) or by a slope ('slope1', 'slope2', optionally "
            "'intercept1', 'intercept2'). Intersection is the non-degeneracy hypothesis: "
            'A1*B2 - A2*B1 must be nonzero, since parallel lines have no vertex. Supply '
            "the centre as 'cx' and 'cy' (optionally with 'radius') and the equidistance "
            'is checked directly; supply neither and the claim is read instead as the '
            'direction angle of the ray from the vertex to the centre.'),
        'conclusion': (
            'A point is equidistant from two intersecting lines exactly when it lies on '
            'one of their two angle bisectors: |A1*x + B1*y + C1|/sqrt(A1^2 + B1^2) = '
            '|A2*x + B2*y + C2|/sqrt(A2^2 + B2^2). Hence the centre of a circle tangent '
            'to both lines lies on a bisector, at its own radius from each. Read as a '
            'direction, the ray from the vertex to the centre has direction angle '
            '(theta1 + theta2)/2 + k*pi/2 for k in {0, 1, 2, -1}, where theta_i is the '
            'direction angle of line i -- the four rays of the two bisector lines.'),
        'verification': TANGENT_TO_TWO_LINES,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2015_matematica_0019',
        'approved_by': APPROVER,
        'generalised_from': 'circle_tangent_to_two_lines_center_on_bisector',
        'consolidation_note': (
            'generalised by the 2026-09-19 brazil audit. The pre-audit entry held only '
            'the direction-angle formula one problem needed, said nothing about '
            'bisectors, and could not express a vertical line. The equidistance form is '
            'the theorem; the angle form is kept as a second reading so the saved step '
            '(slopes 0 and 1, theta = pi/8) keeps verifying.'),
    }

    # ── GENERALISE 2 ─────────────────────────────────────────────────
    stash('even_power_real_solution_count', 'GENERALISE',
          'Two defects. (1) WRONG AS STATED: the body counts real values of the BASE and '
          'the conclusion reports them as real solutions of the equation, while the body '
          'permits any compound base. Executed: for (x**3 - 3*x)**2 = 4 it PASSED '
          "'number_of_real_solutions = 2' and REJECTED the truth, 4 (the real solutions "
          'are -2, -1, 1, 2); for (x**3 - x)**2 = 0 it passed 1 where the answer is 3. '
          "(2) Its own conditions documented a branch it refused -- 'n odd ... the count "
          "below is wrong' -- which is the per-branch fingerprint test 6 of "
          'annotate_fused.md names. The survivor states both parities and refuses the '
          'solutions phrasing for a compound base.',
          'real_nth_root_count', th['even_power_real_solution_count'])
    th['real_nth_root_count'] = {
        'domain': 'algebra',
        'conditions': (
            "An equation 'equation' of the form base**n = c, with n a positive integer, "
            "the base built from the REAL variables declared in 'reals', and c a real "
            'quantity whose sign is decidable. Reality of the base is the hypothesis '
            'that can fail: over the complexes every nonzero c has n distinct n-th '
            'roots, whatever the parity of n.'),
        'conclusion': (
            'Over the reals the count of n-th roots is decided by the parity of n and '
            'the sign of c: for n EVEN, base^n = c has 0 real values of the base when '
            'c < 0, exactly 1 when c = 0 and exactly 2 when c > 0 (an even power of a '
            'real is nonnegative, and each positive value is attained at two opposite '
            'bases); for n ODD, exactly 1 for every real c, since x -> x^n is a '
            'bijection of R. What is counted is the number of real values of the BASE. '
            'When the base is the bare declared variable, that count is also the number '
            'of real solutions of the equation, and the claim may say so '
            "('number_of_real_solutions = k'). When the base is a compound expression "
            'the two counts differ -- (x^3 - 3*x)^2 = 4 has two base values but four '
            'real solutions -- so the claim must then be phrased about the base '
            "('number_of_real_base_values = k'), and the variable recovered in a "
            'further step.'),
        'verification': REAL_NTH_ROOT_COUNT,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2017_matematica_0015',
        'approved_by': APPROVER,
        'absorbed': [{
            'theorem_id': 'even_power_real_solution_count',
            'why': 'the n-even branch of this classification, with the base/solution '
                   'conflation that made it certify false counts removed',
        }],
        'generalised_from': 'even_power_real_solution_count',
        'consolidation_note': (
            'generalised and repaired by the 2026-09-19 brazil audit. The saved step '
            "(v**500 = -2, claim 'number_of_real_solutions = 0') keeps verifying: its "
            'base is the bare declared variable v, so the two counts coincide.'),
    }
    del th['even_power_real_solution_count']

    # ── GENERALISE 3 ─────────────────────────────────────────────────
    stash('parabola_focal_distance_parametric', 'GENERALISE',
          'The entry held the focal distance of the parametric point (a*t^2, 2*a*t) and '
          'nothing else, so the next problem asking for the focal distance of a point '
          'given by its abscissa would have had to propose a cartesian sibling. The fact '
          'is the focus-directrix property: the focal distance of any point on '
          'y^2 = 4*a*x is |x0 + a|, its distance to the directrix x = -a, and the '
          'parametric case is x0 = a*t^2.',
          'parabola_focal_distance', th['parabola_focal_distance_parametric'])
    th['parabola_focal_distance'] = {
        'domain': 'geometry',
        'conditions': (
            "The parameter 'a' of the parabola y^2 = 4*a*x, with a != 0 (for a = 0 the "
            "curve degenerates to a line and there is no focus), and a point on it, as "
            "its abscissa 'x0' (optionally with 'y0', which is then checked to lie on "
            "the curve) or as the parameter 't' of the parametric point (a*t^2, 2*a*t)."),
        'conclusion': (
            'FOCUS-DIRECTRIX: the distance from a point of y^2 = 4*a*x to the focus '
            '(a, 0) equals its distance to the directrix x = -a, so the focal distance '
            'is |x0 + a|. For a > 0 and a point of the parabola this is x0 + a; in '
            'parametric form x0 = a*t^2 it is |a|*(1 + t^2). The identity behind it is '
            '(x0 - a)^2 + y0^2 = (x0 - a)^2 + 4*a*x0 = (x0 + a)^2.'),
        'verification': PARABOLA_FOCAL_DISTANCE,
        'added_in': '0.2.0-alpha',
        'source_problem': 'wiley_objective_ch13_0029',
        'approved_by': APPROVER,
        'absorbed': [{
            'theorem_id': 'parabola_focal_distance_parametric',
            'why': 'the parametric reading, x0 = a*t^2, of this entry',
        }],
        'generalised_from': 'parabola_focal_distance_parametric',
        'consolidation_note': (
            'generalised by the 2026-09-19 brazil audit; no saved step cited the old '
            'entry, so the blast radius is zero. registry.json, registries/cmi.json and '
            'registries/csir_net.json hold their own copies of '
            'parabola_focal_distance_parametric and should get the same treatment when '
            'those files are next audited.'),
    }
    del th['parabola_focal_distance_parametric']

    # ── GENERALISE 4 ─────────────────────────────────────────────────
    stash('similar_solids_volume_ratio', 'GENERALISE',
          'The d = 3 case of the scaling law for similar figures, registered because one '
          'problem asked for a volume ratio; a problem asking for a surface-area ratio '
          'would have had to propose the sibling. The body was also vacuous: it compared '
          "the claim's own difference against VR - (L1/L2)**3, which is identically 0 "
          'whenever the data are numeric and consistent, so `1 = 1` verified on '
          'l1 = 2, l2 = 1, ratio = 8.',
          'similar_figures_measure_ratio', th['similar_solids_volume_ratio'])
    th['similar_figures_measure_ratio'] = {
        'domain': 'geometry',
        'conditions': (
            "Two SIMILAR figures (flag 'similar' = true) with a pair of corresponding "
            "linear dimensions 'linear1' and 'linear2' (linear2 != 0), the dimension d of "
            "the measure in question under 'dimension' (1 for length, 2 for area, 3 for "
            'volume; inferred from the ratio key when omitted, defaulting to 3), and the '
            'measure '
            "ratio, given as 'measure_ratio' (equivalently 'volume_ratio', 'area_ratio', "
            "'length_ratio') or as the two measures individually. Similarity is the "
            'hypothesis that can fail: for figures that are not similar one pair of '
            'corresponding lengths determines nothing about any other measure.'),
        'conclusion': (
            'Similar figures whose corresponding lengths are in ratio k have their '
            'd-dimensional measures in ratio k^d: lengths scale as k, areas as k^2 and '
            'volumes as k^3. So M1/M2 = (linear1/linear2)^d. A claimed conclusion must '
            'state that equation with its two sides -- the declared measure ratio on one '
            'and (linear1/linear2)^d on the other (a label quotient such as V/(3*V) is '
            'accepted once simplified).'),
        'verification': SIMILAR_FIGURES_MEASURE_RATIO,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ime_2014_15_discursiva_0005',
        'approved_by': APPROVER,
        'absorbed': [{
            'theorem_id': 'similar_solids_volume_ratio',
            'why': 'the d = 3 reading of this entry',
        }],
        'generalised_from': 'similar_solids_volume_ratio',
        'consolidation_note': (
            'generalised and re-verified by the 2026-09-19 brazil audit. Same shape as '
            'the v1 audit\'s regular_tetrahedron_height generalisation: one measurement '
            'of a standard relation is an instance of the relation.'),
    }
    del th['similar_solids_volume_ratio']

    # ── GENERALISE 5 ─────────────────────────────────────────────────
    survivor('equality_case_of_sum_of_upper_bounds',
             'generalised from exactly two summands to n, and re-verified: the body '
             'parsed its conditions with Symbol(name, real=True) and its claim without, '
             'so the two `x`s never cancelled and its only saved use FAILED.')
    th['equality_case_of_sum_of_upper_bounds'] = {
        'domain': 'algebra',
        'conditions': (
            "Real expressions 'expr1', 'expr2', ... (any number, at least two) with "
            "upper bounds 'bound1', 'bound2', ..., each bound certified by a NONNEGATIVE "
            "expression 'cert1', 'cert2', ... with bound_i - expr_i = cert_i "
            "identically, together with 'sum_ge' stating "
            'expr1 + ... + exprN >= bound1 + ... + boundN. The hypotheses that can fail: '
            'a certificate that is not provably nonnegative (then the "bound" is not a '
            'bound) and the sum relation having the wrong direction or sides.'),
        'conclusion': (
            'Every summand attains its bound: expr_i = bound_i for every i. (Since '
            'expr_i <= bound_i pointwise, a sum equal to or above the sum of the bounds '
            'leaves no slack anywhere.) The claimed conclusion must be exactly this '
            'conjunction, one equation per summand, up to multiplying an equation '
            'by -1.'),
        'verification': EQUALITY_CASE_OF_SUM_OF_BOUNDS,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ime_2014_15_objetiva_0008',
        'approved_by': APPROVER,
        'generalised_from': 'equality_case_of_sum_of_upper_bounds',
        'consolidation_note': (
            'generalised to n summands and re-verified by the 2026-09-19 brazil audit. '
            'The two-summand contract (expr1/expr2, bound1/bound2, cert1/cert2) is '
            'unchanged, so the saved step keeps its shape -- and now passes, which it '
            'did not before.'),
    }

    # ── GENERALISE 6 ─────────────────────────────────────────────────
    stash('roots_of_unity_count', 'GENERALISE',
          'The w = 1 case of "z^n = w has exactly n distinct complex roots for w != 0". '
          'ITA/IME asks the general form constantly (z^4 = -1), and the separability '
          'argument the entry already gave works verbatim for any nonzero w.',
          'nth_roots_of_complex_number_count', th['roots_of_unity_count'])
    th['nth_roots_of_complex_number_count'] = {
        'domain': 'algebra',
        'conditions': (
            "A positive integer 'n' and a nonzero complex 'w' (default 1, giving the "
            'n-th roots of unity). Two hypotheses can fail: n < 1 (for n = 0 the '
            'equation z^0 = 1 holds for every nonzero z, infinitely many roots) and '
            'w = 0 (z^n = 0 has the single root 0 with multiplicity n, not n distinct '
            "roots). Optionally the expected count under 'count'."),
        'conclusion': (
            'For w != 0 and n >= 1 the equation z^n = w has exactly n distinct complex '
            'solutions -- the n-th roots of w, |w|^(1/n)*exp(i*(arg(w) + 2*k*pi)/n) for '
            'k = 0..n-1. The polynomial z^n - w has degree n and is separable, since '
            "gcd(z^n - w, n*z^(n-1)) = 1 when w != 0. The roots of unity are the w = 1 "
            'case. The claimed conclusion is the bare count n.'),
        'verification': NTH_ROOTS_COUNT,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2017_matematica_0015',
        'approved_by': APPROVER,
        'absorbed': [{
            'theorem_id': 'roots_of_unity_count',
            'why': 'the w = 1 reading of this entry',
        }],
        'generalised_from': 'roots_of_unity_count',
        'consolidation_note': (
            'generalised by the 2026-09-19 brazil audit. The separability hypothesis now '
            'carries its real content: w != 0 is what makes gcd(z^n - w, n*z^(n-1)) '
            'constant, and w = 0 is refused rather than silently mis-counted.'),
    }
    del th['roots_of_unity_count']

    # ── REPAIR 1 ─────────────────────────────────────────────────────
    survivor('linear_system_spi_proportionality',
             "repaired: the conditions asserted that SPI plus a nonzero first row forces "
             'a2, b2, c2 nonzero. It does not -- 0x + y = 1, 0x + 2y = 2 is SPI with '
             'a2 = 0, and x + y = 0, 2x + 2y = 0 is SPI with c1 = c2 = 0 -- so every '
             'homogeneous SPI system, a standard ITA/IME case, sat outside the entry.')
    th['linear_system_spi_proportionality'] = {
        'domain': 'algebra',
        'conditions': (
            "The six coefficients 'a1','b1','c1','a2','b2','c2' of the 2x2 linear system "
            'a1*x + b1*y = c1, a2*x + b2*y = c2, with both rows nonzero '
            "(a1^2 + b1^2 != 0 and a2^2 + b2^2 != 0), together with the boolean flag "
            "'spi' recording that the system is compatible indeterminate (has infinitely "
            'many solutions). The SPI flag is the hypothesis that can fail: for a '
            'determined or impossible system the relations below are false. Note what '
            'SPI does NOT give: the ratio denominators may vanish (0x + y = 1 with '
            '0x + 2y = 2 is SPI with a2 = 0; x + y = 0 with 2x + 2y = 0 is SPI with '
            'c1 = c2 = 0), so the ratio chain is available only where they are nonzero.'),
        'conclusion': (
            'SPI makes the augmented matrix have rank 1, i.e. its rows are proportional. '
            'The division-free form of that, valid in every case including the '
            'homogeneous one, is a1*b2 = a2*b1, a1*c2 = a2*c1 and b1*c2 = b2*c1 (the '
            'three 2x2 minors vanish). Where a2, b2 and c2 are all nonzero it is the '
            'familiar chain '
            'a1/a2 = b1/b2 = c1/c2, and a claimed chain must have exactly these three '
            'ratios, each used once. Either form is exactly the condition for the two '
            'equations to define the same line.'),
        'verification': LINEAR_SYSTEM_SPI,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2015_matematica_0033',
        'approved_by': APPROVER,
        'consolidation_note': (
            'repaired by the 2026-09-19 brazil audit. The entry now states the '
            'division-free rank-one relations as the general fact and keeps the ratio '
            'chain as the reading available when the denominators do not vanish, so both '
            'saved steps keep verifying while homogeneous SPI systems become expressible.'),
    }

    # ── REPAIR 2 ─────────────────────────────────────────────────────
    survivor('power_of_a_point',
             'repaired: the conditions defined the power as the unsigned product PA*PB, '
             'which is r^2 - d^2 for a point INSIDE the circle, not d^2 - r^2; and the '
             'body declared every symbol positive, so the interior case could not be '
             'written. The body also compared differences with an `or diff + target == 0` '
             'escape, which passed `1 = 1` on d = 5, r = 3, p = 16 and passed '
             '`99 = 5**2 - 3**2` on power = 99.')
    th['power_of_a_point'] = {
        'domain': 'coordinate_geometry',
        'conditions': (
            "A point P at distance 'distance' d >= 0 from the centre of a circle of "
            "radius 'radius' r > 0, and the value 'power' p of the power of P with "
            'respect to that circle. The power is SIGNED: it is the product of the '
            'SIGNED lengths PA*PB along any line through P meeting the circle at A and '
            'B, so it is positive outside the circle (where it equals the square of the '
            'tangent length), zero on it, and negative inside -- for an interior point '
            'the unsigned product of the two chord pieces is r^2 - d^2 = -p. Reading the '
            'unsigned product as the power is the error this hypothesis exists to '
            'prevent.'),
        'conclusion': (
            'p = d^2 - r^2. A claimed conclusion must state that equation, with the '
            'declared power on one side (or an opaque label for it) and d^2 - r^2 on the '
            'other. Where d, r and p are all numeric the relation is decidable and a '
            'contradictory triple is refused rather than certified.'),
        'verification': POWER_OF_A_POINT,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2015_matematica_0019',
        'approved_by': APPROVER,
        'consolidation_note': (
            'repaired and re-verified by the 2026-09-19 brazil audit; see the stash for '
            'the body that accepted `1 = 1` and `99 = 5**2 - 3**2`.'),
    }

    # ── REPAIR 3 ─────────────────────────────────────────────────────
    survivor('triangle_area_base_height',
             'repaired: the hypothesis that makes this a theorem -- that the height is '
             'the perpendicular distance from the opposite vertex to the LINE containing '
             'the base -- was unstated and unchecked, so the entry accepted any two '
             'labelled numbers. The saved brazil step already supplies A, B, C and '
             'base_side; that data was there and ignored.')
    th['triangle_area_base_height'] = {
        'domain': 'geometry',
        'conditions': (
            "The 'base' of a triangle and the corresponding 'height', which must be the "
            'PERPENDICULAR distance from the vertex opposite the base to the LINE '
            'containing the base. That correspondence is the hypothesis that can fail: '
            'two unrelated lengths called base and height say nothing about the area. '
            "Supply the configuration when you have it -- vertices 'A', 'B', 'C' as "
            "coordinate pairs and 'base_side' naming the two endpoints of the base (e.g. "
            "'AB') -- and it is checked; for numeric data the lengths must also be "
            'nonnegative.'),
        'conclusion': (
            'The area of the triangle is (1/2)*base*height. A claimed equation may carry '
            'an opaque label (area, S, ...) on one side; the other side must equal the '
            'computed area.'),
        'verification': TRIANGLE_AREA_BASE_HEIGHT,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ita_2017_matematica_0021',
        'approved_by': APPROVER,
        'consolidation_note': (
            'repaired by the 2026-09-19 brazil audit. registries/oxford_tmua.json holds '
            'its own copy of this entry, which still lacks the perpendicularity '
            'hypothesis and should get the same treatment when that file is audited.'),
    }

    # ── REPAIR 4 ─────────────────────────────────────────────────────
    survivor('euclidean_division_of_polynomials',
             'repaired (statement only, body unchanged): existence AND UNIQUENESS of '
             '(Q, R) needs the coefficients in a field, or a divisor with invertible '
             'leading coefficient. Over Z[x] there is no Q, R with x^2 = 2*x*Q + R and '
             'deg R < 1, so the conclusion as written was false in a ring the annotator '
             'could plausibly have in mind.')
    th['euclidean_division_of_polynomials']['conditions'] = (
        "Polynomials 'dividend' P and 'divisor' D in the variable 'var' (default x) with "
        'coefficients in a FIELD (the rationals, reals or complexes; SymPy works over the '
        'rationals by default). Two hypotheses can fail: D must be nonzero, since '
        'division by the zero polynomial is undefined; and the coefficients must lie in '
        'a field, since over a ring the division algorithm needs the leading coefficient '
        'of D to be invertible -- over Z[x] there is no Q, R with x^2 = 2*x*Q + R and '
        'deg(R) < 1. Optionally '
        "'quotient_symbol' naming the symbol standing for the unknown quotient "
        '(default q).')
    th['euclidean_division_of_polynomials']['approved_by'] = APPROVER
    th['euclidean_division_of_polynomials']['consolidation_note'] = (
        'hypothesis repaired by the 2026-09-19 brazil audit: the coefficient field was '
        'left implicit while the conclusion claimed uniqueness. The verification body is '
        'unchanged.')

    # ── REPAIR 5 ─────────────────────────────────────────────────────
    stash('tangent_point_is_perpendicular_foot', 'REPAIR',
          'The id promised a fact the conclusion never stated -- "the tangent point is '
          'the foot of the perpendicular from the centre" -- while the entry actually '
          'computed centre = T + side*r*n. A name that promises what the body refuses is '
          'the defect test 6 of annotate_fused.md names. Renamed, and the perpendicularity '
          'written into the conclusion where it belongs; the verification body is '
          'unchanged.',
          'circle_centre_from_tangency_point', th['tangent_point_is_perpendicular_foot'])
    _tp = copy.deepcopy(th['tangent_point_is_perpendicular_foot'])
    _tp['conclusion'] = (
        'The radius to the point of tangency is PERPENDICULAR to the tangent line, so '
        'the centre of a circle tangent to the line at T lies on the normal through T, '
        'at distance r: (xc, yc) = (tx, ty) + side*r*(A, B)/sqrt(A^2 + B^2). A claimed '
        'conclusion must give both component equations (joined by "and" or a comma), '
        'each equating an opaque centre-coordinate label to the corresponding computed '
        'component.')
    _tp['approved_by'] = APPROVER
    _tp['absorbed'] = [{
        'theorem_id': 'tangent_point_is_perpendicular_foot',
        'why': 'renamed: the old id named the perpendicularity, the entry computes the '
               'centre from it',
    }]
    _tp['consolidation_note'] = (
        'renamed by the 2026-09-19 brazil audit, with the perpendicularity moved into '
        'the conclusion. The old id still resolves through `absorbed`, so the saved step '
        'is unaffected. The verification body is unchanged.')
    th['circle_centre_from_tangency_point'] = _tp
    del th['tangent_point_is_perpendicular_foot']

    # ── REPAIR 6 ─────────────────────────────────────────────────────
    survivor('section_formula_2d',
             'repaired and re-verified: a saved step at train_ime_2012_13_objetiva_0012 '
             'cites section_formula_internal_division, which existed in no registry and '
             'had no alias -- the single ERROR in the brazil corpus. The m != n '
             'hypothesis for external division was asserted by the body but absent from '
             'the conditions, and the body was vacuous for numeric P: it compared '
             "the claim's own difference against a target difference that is 0 when the "
             'data are consistent, so `1 = 1, 2 = 2` verified.')
    th['section_formula_2d'] = {
        'domain': 'geometry',
        'conditions': (
            'Endpoints A = (Ax, Ay) and B = (Bx, By) of a segment (A != B), a point '
            "P = (Px, Py), and the division ratio given either as 'm' and 'n' (for "
            "AP:PB = m:n) or as 'ratio' (for AP/PB), together with a flag "
            "'division_type' of 'internal' or 'external'. Two hypotheses can fail: the "
            'division type (the internal formula at an external division point gives the '
            'wrong coordinates) and, for external division, m != n -- for equal '
            'distances the external division point is at infinity and the formula has a '
            'zero denominator.'),
        'conclusion': (
            'The coordinates of P satisfy the section formula: P - A = '
            '(m/(m + n))*(B - A) for internal division and P - A = (m/(m - n))*(B - A) '
            'for external. The conclusion must state the two component equations, '
            "separated by a comma or 'and', in either of two readings: solved, each "
            "equating a coordinate label to the computed component ('Px = ..., "
            "Py = ...'), or displaced, stating the same thing as a vector "
            "('Px - Ax = t*(Bx - Ax), Py - Ay = t*(By - Ay)'), which is the usual form "
            'while the coordinate is still unknown.'),
        'verification': SECTION_FORMULA,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_ime_2012_13_objetiva_0012',
        'approved_by': APPROVER,
        'absorbed': [{
            'theorem_id': 'section_formula_internal_division',
            'why': 'the id a saved annotation cites for the internal-division reading of '
                   'this entry; it existed in no registry, so the step was landing as '
                   'ERROR rather than getting a verdict',
        }],
        'consolidation_note': (
            'repaired and re-verified by the 2026-09-19 brazil audit; the alias closes '
            'the one dangling reference in the brazil corpus.'),
    }

    # ── REPAIR 7 ─────────────────────────────────────────────────────
    survivor('theoretical_probability_formula',
             'repaired: the whole body was `assert sympy.Rational(favorable, total) == '
             'claimed_result`, which raises TypeError on symbolic counts -- so a '
             'symbolic use landed as ERROR rather than FAIL -- and rejected the decimal '
             'form 0.6 for 3/5. It now divides symbolically and applies the one-side '
             'rule, so the opaque-label claims the corpus actually uses (P_W1 = 3/5) '
             'remain exactly as valid.')
    th['theoretical_probability_formula']['verification'] = THEORETICAL_PROBABILITY
    th['theoretical_probability_formula']['approved_by'] = APPROVER
    th['theoretical_probability_formula']['consolidation_note'] = (
        'The equally-likely hypothesis was left unstated by the original entry and is '
        'now in the conditions; the 2026-09-19 brazil audit additionally replaced the '
        'body, which could not handle symbolic counts.')

    # ── REVERIFY: am_gm_inequality ───────────────────────────────────
    survivor('am_gm_inequality',
             're-verified: the body parsed its conditions through a helper that '
             'substitutes every free symbol for Symbol(name, real=True) and its claim '
             'without it, so the two `x`s were different objects. Executed: '
             'simplify(L - (a + b)) returned '
             '`-tan(x)**2 + tan(x)**2 + cot(x)**2 - cot(x)**2` and the body raised on the '
             'TRUE claim tan(x)**2 + cot(x)**2 >= 2 -- its only saved use FAILED. The '
             'statement is unchanged; both sides now go through one parser.')
    th['am_gm_inequality']['verification'] = AM_GM_INEQUALITY
    th['am_gm_inequality']['approved_by'] = APPROVER
    th['am_gm_inequality']['consolidation_note'] = (
        're-verified by the 2026-09-19 brazil audit. The defect was not in the '
        'mathematics but in the parsing: conditions and claim must go through ONE parse '
        'with ONE assumption set, or nothing ever cancels.')

    return stashed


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

    stashed = apply_audit(reg)

    reg['registry_generation'] = before[2] + 1
    reg['last_updated'] = DATE
    prior = reg.get('theorem_consolidation')
    reg['theorem_consolidation'] = {
        'date': DATE,
        'audit': AUDIT,
        'registry_generation_before': before[2],
        'removed': {r['id']: '%s into %s: %s' % (r['action'].lower(), r['replaced_by'], r['reason'])
                    for r in stashed
                    if r['action'] in ('MERGE', 'GENERALISE', 'REPAIR')
                    and r['id'] not in reg['known_theorems']},
        'modified': {r['id']: r['reason'] for r in stashed
                     if r['id'] in reg['known_theorems']},
        'stash': '%s holds every touched entry verbatim, including those that survive '
                 'in modified form' % STASH_REL,
        'previous': prior,
    }
    after = (len(reg['known_theorems']), len(reg['types']), reg['registry_generation'])

    print('\nknown_theorems %d -> %d | types %d -> %d | generation %s -> %s'
          % (before[0], after[0], before[1], after[1], before[2], after[2]))
    print('stashed %d entries' % len(stashed))
    for r in stashed:
        print('  %-11s %-46s -> %s' % (r['action'], r['id'], r['replaced_by']))

    if dry_run:
        print('\n--dry-run: nothing written')
        return 0

    backup = REGISTRY + '.bak.%d' % int(time.time())
    shutil.copy2(REGISTRY, backup)
    with open(STASH, 'w', encoding='utf-8') as fh:
        json.dump(stashed, fh, indent=2, ensure_ascii=False)
        fh.write('\n')
    with open(REGISTRY, 'w', encoding='utf-8') as fh:
        json.dump(reg, fh, indent=2, ensure_ascii=False)
        fh.write('\n')
    print('\nbacked up to %s' % os.path.basename(backup))
    print('wrote %s and %s' % (REGISTRY_REL, STASH_REL))
    return 0


if __name__ == '__main__':
    sys.exit(main(dry_run='--dry-run' in sys.argv))
