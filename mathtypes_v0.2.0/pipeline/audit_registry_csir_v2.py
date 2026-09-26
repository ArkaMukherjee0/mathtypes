# -*- coding: utf-8 -*-
"""Registry-level audit of `registries/csir_net.json` (2026-09-19).

Run: python pipeline/audit_registry_csir_v2.py [--dry-run]

The v1 audit (2026-09-17) left this file at generation 37 with 73 theorems. It
closed the claim-blindness and prose-gating classes almost completely -- this
pass re-ran both checks mechanically and found nothing new. What it did not
reach is the defect class that only shows up when the file is read as one
document, and one exam's document at that.

Every defect cited in a `reason` below was reproduced by EXECUTING
`verifier.verify_theorem_lookup` against the real registry, not by reading:

  * `infinite_scalar_multiples_of_nonzero_vector` and
    `infinite_distinct_scalar_multiples_of_nonzero_vector` are the SAME theorem
    from the SAME problem on the SAME day, differing only in the key name
    (`vector_nonzero` vs `base_nonzero`). Executed: both verify
    `Eq(cardinality(family_kb), oo)` from their respective flags. Worse, the
    second PASSED `Eq(cardinality(totally_unrelated_set), oo)` -- it never
    checks WHICH family is claimed infinite, so it certifies a statement about
    a set it was never given. The first rejects that.

  * `homogeneous_system_always_consistent` and
    `rhs_scaling_preserves_inconsistency` are one theorem split across two
    entries because one MCQ offered both as options. Both say that consistency
    of Ax = b is a property of the column space: 0 lies in every column space
    (so only an INCONSISTENT system forces b != 0), and a column space is
    closed under nonzero scaling (so Ax = K*b has the same verdict as Ax = b).
    The second registered only the inconsistency direction, because that is the
    only direction the question needed.

  * `affine_transform_of_convergence_in_distribution` is the affine case of
    `delta_method`. v1 absorbed `asymptotic_normality_linear_transformation`
    into `delta_method` with the reason "a*T + b is g(T) for g(t) = a*t + b";
    this entry is that same content under a different vocabulary, and survived
    only because it arrived from a different problem (_0050 vs _0119). The
    per-problem gate cannot see that; a registry-level pass can.

  * `square_singular_system_solution_count` is WRONG as written. "singular A
    gives either no solution or infinitely many, and hence NEVER exactly one"
    is false over a finite field: a consistent singular system over F_q has
    q**(n - rank) solutions, finitely many. Executed: with singular=True and
    consistent=True the entry REJECTS the true weaker claim
    `Ne(num_solutions(A, c), 1)` and demands "infinitely many". The sibling
    entry from the SAME problem, `infinite_scalar_multiples_of_nonzero_vector`,
    does state "over an infinite field" -- the file contradicts itself.

  * A saved step at `train_csir_net_26nov2020_0061` cites `continuum_cardinality`,
    which is in NO registry and has no alias: the single theorem-side ERROR in
    the CSIR corpus. |R| = 2**aleph0 is canonical, in scope, and checkable, so
    the entry is WRITTEN here rather than the step left broken.

  * Nine entries are inherited from the pre-split parent (`split_from: 3`) and
    six of those are outside this file's declared `scope`. Across 57 annotated
    CSIR problems, ZERO cite any of them; every real use lives in the brazil,
    tmua, cmi and jee corpora, and every one of them is still present verbatim
    in 2-4 sibling registries. They are pasted into every prompt this registry
    feeds and have never once been reachable.

Patterns worth carrying to the next audit (prompts/*.md are deliberately NOT
edited -- the annotation run has concluded, so a prompt fix would compound
nothing):

  1. A theorem family manufactured one-per-option out of a single MCQ. The tell
     is several entries sharing a `source_problem` whose conclusions partition
     one classification. `..._0073` produced eight entries; three of them are
     folded back into two here.
  2. A merge missed because the twin arrived from a DIFFERENT problem. Both the
     delta-method pair and the scalar-multiple pair are of this kind. Lexical
     overlap on `conditions` + `conclusion` finds them; the per-problem gate
     structurally cannot.
  3. Missing field hypotheses in linear algebra. "Infinitely many solutions"
     and "infinitely many scalar multiples" both need an infinite field, and
     the registry stated it in one place and not the other.

Nothing is deleted. Every entry touched -- including those that survive in
modified form -- is copied verbatim and complete into
`registries/csir_net.stash.audit-csir-v2.json`, so any decision here is
reversible by pasting its `definition` back. The v1 stash is not touched.

Companion test: `pipeline/test_registry_audit_csir_v2.py`.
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
REGISTRY = os.path.join(ROOT, 'registries', 'csir_net.json')
STASH = os.path.join(ROOT, 'registries', 'csir_net.stash.audit-csir-v2.json')
DB = os.path.join(ROOT, 'pipeline_state.sqlite3')

DATE = '2026-09-19'
AUDIT = 'pipeline/audit_registry_csir_v2.py'
REGISTRY_REL = 'registries/csir_net.json'
STASH_REL = 'registries/csir_net.stash.audit-csir-v2.json'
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
        con = sqlite3.connect('file:%s?mode=ro' % DB.replace(os.sep, '/'), uri=True)
        row = con.execute(
            'select ts, stage, problem_id from llm_calls order by ts desc limit 1').fetchone()
        con.close()
        if row:
            age = time.time() - row[0]
            if age < IDLE_SECONDS:
                problems.append('llm_calls has activity %.1f min ago (%s / %s)'
                                % (age / 60, row[1], row[2]))
            else:
                print('  gate: newest llm_call %.1f min ago (%s / %s) -- idle'
                      % (age / 60, row[1], row[2]))
    except Exception as exc:
        problems.append('could not read llm_calls: %s' % exc)
    return problems


# ═══════════════════════════════════════════════════════════════════
# THE AUTHORED VERIFICATION BODIES
#
# Every one of these was executed through verifier.verify_theorem_lookup
# against a TRUE instance (must verify) and a FALSE one (must fail) before it
# landed here; test_registry_audit_csir_v2.py holds those cases. Two traps cost
# real time and are worth naming for whoever edits next:
#
#   * do NOT sympify 'a == b'. Python's == is evaluated structurally and hands
#     back a bool, not Eq, so the relational check silently never fires. Split
#     on the single '=' and build the relation.
#   * build every symbol you compare against with the SAME assumptions the
#     expressions carry. A bare Symbol('n') is a different object from the
#     Symbol('n', real=True) inside a parsed expression, and .has() says no.
# ═══════════════════════════════════════════════════════════════════

INFINITE_SCALAR_MULTIPLES = r'''import sympy
nz = None
for k in ('vector_nonzero', 'base_nonzero'):
    if k in conditions:
        nz = str(conditions[k]).strip().lower()
        break
assert nz is not None, "the nonvanishing hypothesis must be declared ('vector_nonzero')"
assert nz in ('true', '1', 'yes'), 'infinitely many distinct multiples require v != 0'
card = sympy.Function('cardinality')
loc = {'cardinality': card, 'oo': sympy.oo}

# The family arrives either as a bare name ('family_kb') or as the set-builder
# gloss a saved step actually writes ('family_kb = {K*b : K != 0}'). Take the
# name off the front of the gloss; never fall through to accepting any family,
# which is precisely the hole the absorbed entry had.
raw = str(conditions.get('family', 'family_kb')).strip()
name = None
try:
    fam = sympy.sympify(raw, locals=loc)
    name = str(fam)
except Exception:
    head = raw.split('=', 1)[0].strip()
    if head.isidentifier():
        name = head
assert name, 'could not read a family name out of %r' % raw

t = str(conclusion_claimed).replace('^', '**')
if '==' not in t and '!=' not in t and '=' in t:
    t = t.replace('=', '==')
rel = sympy.sympify(t, locals=loc)
assert isinstance(rel, sympy.core.relational.Relational) and rel.rel_op == '==', \
    'conclusion must equate the family cardinality to oo'
if rel.rhs == sympy.oo:
    card_expr, val = rel.lhs, rel.rhs
elif rel.lhs == sympy.oo:
    card_expr, val = rel.rhs, rel.lhs
else:
    raise AssertionError('conclusion must state that the cardinality is oo')
assert isinstance(card_expr, sympy.core.function.AppliedUndef) and \
    str(card_expr.func) == 'cardinality', 'conclusion must state cardinality(...) = oo'
claimed = str(card_expr.args[0]) if card_expr.args else ''
assert claimed == name, \
    ('the conclusion must be about the family named in the conditions (%s), not %s'
     % (name, claimed))
'''


CONSISTENCY_FROM_COLUMN_SPACE = r'''import sympy
def _S(t):
    return sympy.sympify(str(t).replace('^', '**'))

verdict = str(conditions['consistent']).strip().lower()
assert verdict in ('true', 'false'), \
    "the consistency verdict of Ax = b must be declared as 'True' or 'False'"
solvable = (verdict == 'true')
b = sympy.Symbol(str(conditions.get('rhs_symbol', 'b')).strip())
cons = sympy.Function('consistent')
loc = {'consistent': cons, 'b': b}

t = str(conclusion_claimed).replace('^', '**')
if '==' not in t and '!=' not in t and '=' in t:
    t = t.replace('=', '==')
rel = sympy.sympify(t, locals=loc)
assert isinstance(rel, sympy.core.relational.Relational), \
    'conclusion must be a relation (Ne(b, 0) or Eq(consistent(A, K*b), 0/1))'

side = None
for cand in (rel.lhs, rel.rhs):
    if isinstance(cand, sympy.core.function.AppliedUndef) and str(cand.func) == 'consistent':
        side = cand
        break

if side is None:
    # Reading (i): 0 is in every column space, so only an INCONSISTENT system
    # forces the right-hand side to be nonzero.
    assert rel.rel_op == '!=', \
        ('a claim that does not name consistent(...) is read as the nonvanishing of the '
         'right-hand side and must be written b != 0, got %s' % rel)
    zero_side = rel.rhs if sympy.simplify(rel.rhs) == 0 else rel.lhs
    other = rel.lhs if zero_side is rel.rhs else rel.rhs
    assert sympy.simplify(zero_side) == 0, 'the claim must compare against 0, got %s' % rel
    assert sympy.simplify(other - b) == 0, \
        'the claim must be about the right-hand side %s, got %s' % (b, other)
    assert not solvable, \
        ('b != 0 follows only from INCONSISTENCY: Ax = 0 is solved by x = 0, so a '
         'consistent system may perfectly well have b = 0')
else:
    # Reading (ii): the column space is closed under nonzero scaling, so
    # consistency is a property of the ray through b.
    assert rel.rel_op == '==', \
        'the scaled-system claim must state consistent(...) = 0 or = 1, got %s' % rel
    val = rel.rhs if side is rel.lhs else rel.lhs
    assert len(side.args) >= 2, \
        'the claim must name the matrix and the scaled right-hand side, consistent(A, K*b)'
    scaled = side.args[-1]
    ratio = sympy.simplify(scaled / b)
    assert ratio.free_symbols.isdisjoint({b}), \
        ('the scaled right-hand side must be a scalar multiple of %s, got %s'
         % (b, scaled))
    assert sympy.simplify(ratio) != 0, \
        'at K = 0 the right-hand side is 0, which x = 0 solves; the conclusion is false'
    if not ratio.is_number:
        knz = str(conditions.get('K_nonzero', '')).strip().lower()
        assert knz in ('true', '1', 'yes'), \
            ('K != 0 is essential and cannot be decided for the symbolic multiplier %s; '
             'declare it with K_nonzero=True' % ratio)
    claimed_solvable = str(val) in ('True', '1')
    assert str(val) in ('True', 'False', '0', '1'), \
        'the consistency verdict must be claimed as True/False or 1/0, got %s' % val
    assert claimed_solvable == solvable, \
        ('scaling the right-hand side by a nonzero K preserves the verdict: Ax = b is %s, '
         'so Ax = K*b is %s, not %s'
         % ('consistent' if solvable else 'inconsistent',
            'consistent' if solvable else 'inconsistent',
            'consistent' if claimed_solvable else 'inconsistent'))
'''


CONTINUUM_CARDINALITY = r'''import sympy
aleph0 = sympy.Symbol('aleph0')
label = sympy.Symbol(str(conditions.get('real_cardinality_label', 'card_R')).strip())
loc = {'aleph0': aleph0, str(label): label}

t = str(conclusion_claimed).replace('^', '**').strip()
# NB do NOT sympify 'a == b': Python's == is evaluated structurally and returns
# a bool, not Eq. Build the relation from the two sides.
if t.startswith('Eq(') or t.startswith('Ne('):
    rel = sympy.sympify(t, locals=loc)
else:
    t = t.replace('==', '=')
    assert t.count('=') == 1 and '!=' not in t, \
        'conclusion must be a single equation, got %r' % conclusion_claimed
    l, r = t.split('=', 1)
    rel = sympy.Eq(sympy.sympify(l.strip(), locals=loc),
                   sympy.sympify(r.strip(), locals=loc), evaluate=False)
assert isinstance(rel, sympy.core.relational.Relational) and rel.rel_op == '==', \
    'conclusion must equate the cardinality of the reals to 2**aleph0'
target = sympy.Integer(2)**aleph0
sides = (rel.lhs, rel.rhs)
assert any(s == target for s in sides), \
    'one side must be 2**aleph0, got %s' % rel
other = sides[1] if sides[0] == target else sides[0]
assert other == label, \
    ('the other side must be the declared label for the cardinality of the reals (%s), '
     'got %s -- 2**aleph0 = aleph0 is false by Cantor' % (label, other))
'''


DELTA_METHOD = r'''import sympy
import re
def _real(e):
    try:
        return e.subs({s: sympy.Symbol(s.name, real=True) for s in e.free_symbols})
    except Exception:
        return e
_RESERVED = ('S', 'E', 'I', 'N', 'O', 'Q', 'C', 'beta', 'gamma', 'zeta', 'lowergamma')
def _S(t):
    # S, E, I, N, O and Q resolve to SymPy singletons and functions, so a
    # statistic innocently named S parses to the SingletonRegistry and
    # 'S/sqrt(n)' raises inside sympify itself -- an ERROR where the entry owes
    # a verdict. Shadow the reserved names that actually occur, as
    # cayley_hamilton_theorem does, so a statistic is a statistic.
    txt = str(t).replace('^', '**')
    present = set(re.findall(r'[A-Za-z_]\w*', txt))
    loc = {n: sympy.Symbol(n, real=True) for n in _RESERVED if n in present}
    return _real(sympy.sympify(txt, locals=loc))
def _get(*names):
    for n in names:
        if n in conditions and str(conditions[n]).strip() not in ('', 'None'):
            return conditions[n]
    return None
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

# Two input spellings, one theorem. The estimator/asymptotic_* spelling came
# from the delta-method problem; the statistic/limit_* spelling from the affine
# one. They name the same objects.
mu = _S(_get('asymptotic_mean', 'limit_mean', 'mean', 'center'))
vv = _S(_get('asymptotic_variance', 'limit_variance', 'variance'))
est = _S(_get('estimator', 'statistic'))
te = _S(_get('transformed_estimator', 'transformed'))
tvar = sympy.Symbol(str(_get('transform_var') or 't'), real=True)
if _get('transform', 'g') is not None:
    g = _S(_get('transform', 'g'))
else:
    a = _S(_get('a', 'c')) if _get('a', 'c') is not None else sympy.Integer(1)
    b = _S(_get('b', 'd')) if _get('b', 'd') is not None else sympy.Integer(0)
    g = a*tvar + b
assert g.has(tvar), \
    ("the transform must be an expression in %r (or give the affine case as 'a'/'b', "
     "equivalently 'c'/'d'); a constant transform is degenerate" % tvar.name)

# The transform's coefficients must not move with the sample size: an
# index-dependent multiplier changes the limit law, and the estimator itself is
# allowed to depend on the index while g is not.
# real=True, to match the symbol table _real builds: a bare Symbol('n') is a
# DIFFERENT object from the Symbol('n', real=True) inside g, and has() silently
# says no.
idx = sympy.Symbol(str(_get('index') or 'n'), real=True)
assert not g.has(idx), \
    'the transform must be free of the index %s; an index-dependent map changes the limit law' % idx

assert _z(te - g.subs(tvar, est)), \
    'the transformed estimator must equal g(estimator) = %s' % g.subs(tvar, est)
gp = sympy.simplify(sympy.diff(g, tvar).subs(tvar, mu))
if gp.is_number:
    assert gp != 0, \
        ("g'(mu) = 0 (for an affine g, the multiplier is 0): the scaled deviation of g(T) "
         "degenerates to a point mass at g(mu) and the limit is not this normal law")
else:
    assert gp.is_zero is not True, "g'(mu) = 0: the delta method does not apply"

mean_target = sympy.simplify(g.subs(tvar, mu))
var_target = sympy.simplify(gp**2 * vv)

s = str(conclusion_claimed).replace('^', '**')
eq = None
try:
    cand = _real(sympy.sympify(s))
    if isinstance(cand, sympy.Equality):
        eq = cand
except Exception:
    eq = None

if eq is not None:
    # Reading (a): an equation naming an asymptotic functional of g(T).
    lhs, rhs = eq.lhs, eq.rhs
    if isinstance(rhs, sympy.core.function.AppliedUndef) and \
            str(rhs.func) in ('asymptotic_variance', 'center', 'asymptotic_mean', 'mean'):
        lhs, rhs = rhs, lhs
    assert isinstance(lhs, sympy.core.function.AppliedUndef), \
        ('the conclusion must claim center(...), asymptotic_mean(...) or '
         'asymptotic_variance(...) of the transformed estimator, or name the limit law '
         'as N(mean, variance)')
    fn = str(lhs.func)
    assert fn in ('asymptotic_variance', 'center', 'asymptotic_mean', 'mean'), \
        'unknown asymptotic functional %r' % fn
    assert _z(lhs.args[0] - te), \
        'the functional must be applied to the transformed estimator %s' % te
    if fn == 'asymptotic_variance':
        target, what = var_target, "g'(mu)**2 * v"
    else:
        target, what = mean_target, 'g(mu)'
    assert _z(rhs - target), \
        'the asymptotic %s of g(T) is %s = %s, not the claimed %s' % (
            'variance' if fn == 'asymptotic_variance' else 'centre', what, target, rhs)
else:
    # Reading (b): the limit law named as N(mean, variance).
    low = s.lower()
    for neg in ('does not converge', 'do not converge', 'fails to converge',
                'fail to converge', 'not convergent', 'non-convergent', 'nonconvergent',
                'diverges', 'does not tend', 'no limit'):
        assert neg not in low, 'claim negates convergence'
    assert ('converge' in low) or ('tends' in low) or ('limit' in low), \
        'claim must assert convergence in distribution'
    m = re.search(r'(?:N|Normal)\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)', s, re.IGNORECASE)
    assert m, 'claim must name the limiting normal law as N(mean, variance)'
    cm = _S(m.group(1).strip())
    cv = _S(m.group(2).strip())
    assert _z(cm - mean_target), 'the limit mean is g(mu) = %s, not %s' % (mean_target, cm)
    assert _z(cv - var_target), \
        "the limit variance is g'(mu)**2 * v = %s, not %s" % (var_target, cv)
'''


TAYLOR_PEANO = r'''import sympy
fname = str(conditions.get('function', 'f')).strip()
hname = str(conditions.get('variable', 'h')).strip()
f = sympy.Function(fname)
h = sympy.Symbol(hname)
loc = {fname: f, hname: h}
a = sympy.sympify(str(conditions['point']).replace('^', '**'), locals=loc)
assert not a.has(h), 'the point of expansion must be independent of the increment variable'

n = sympy.sympify(str(conditions.get('order', '1')).strip())
assert n.is_Integer and n >= 1, 'the order must be a positive integer, got %s' % n
n = int(n)

# n-fold differentiability at the point is what buys the o(h**n) remainder and
# is the hypothesis that can fail: for f = Abs at 0 no linear approximation with
# o(h) error exists at all. It is discharged by the problem statement.
disc = str(conditions.get('differentiable', '')).strip().lower()
assert disc in ('true', '1', 'yes'), \
    ('%d-fold differentiability of %s at the point must be discharged; provide '
     'differentiable=True' % (n, fname))

s = str(conclusion_claimed).replace('^', '**')
for tok in ('\u2248', '~=', '~= '):
    s = s.replace(tok, '=')
assert '=' in s, 'the conclusion must state the approximation as an equation lhs = rhs'
l, r = s.split('=', 1)
lhs = sympy.sympify(l.strip(), locals=loc)
rhs = sympy.sympify(r.strip(), locals=loc)
assert lhs.has(f(a + h)) or sympy.simplify(lhs - f(a + h)) == 0, \
    'left-hand side must be f(a + h), got %s' % lhs

# The Taylor coefficients are written against f at the point however the claim
# spells the derivative -- Derivative(f(a), a), Subs(Derivative(f(x), x), x, a)
# and f'(a) all denote the same object -- so compare the SERIES, not the text.
err = (lhs - rhs).series(h, 0, n + 1).removeO().doit()
assert sympy.simplify(err) == 0, \
    ('the error f(a+h) - rhs must be o(h**%d); its terms up to order %d are %s, and a '
     'nonzero one means the expansion is wrong' % (n, n, err))
'''


# ═══════════════════════════════════════════════════════════════════
# THE AUDIT
# ═══════════════════════════════════════════════════════════════════

# Inherited from the pre-split parent and outside this file's declared scope.
# The defect is NOT "unused" -- single use is a smell, not a verdict, and zero
# use is not a verdict either. It is that CSIR-NET Mathematical Sciences is a
# postgraduate paper (analysis, algebra, complex analysis, topology, ODE/PDE,
# numerical analysis, calculus of variations, LPP, statistics) on which none of
# these is examinable, that 57 annotated CSIR problems cite none of them, and
# that each survives verbatim in the sibling registries where it IS used, so no
# mathematics is lost anywhere by removing it from THIS file.
#
# Deliberately NOT pruned: arithmetic_series_sum, discriminant_sign_rule and
# theoretical_probability_formula. Sequences, quadratics and elementary
# counting can plausibly surface in a CSIR problem.
OUT_OF_SCOPE = {
    'law_of_sines':
        'triangle trigonometry. Used by the oxford_tmua corpus, where the entry '
        'still lives; no CSIR problem has ever cited it.',
    'pythagorean_theorem':
        'school geometry. Six saved uses, ALL in brazil_ime and brazil_ita, where '
        'the entry still lives; no CSIR problem has ever cited it.',
    'parabola_focal_distance_parametric':
        'the focal distance of a point on y**2 = 4*a*x in parametric form. Conics '
        'in this form are not on the CSIR syllabus; zero saved uses in ANY corpus, '
        'and the entry survives in registries/cmi.json and registry.json.',
    'common_tangent_count_by_centre_distance':
        'counting common tangents to two circles. Not on the CSIR syllabus; zero '
        'saved uses in ANY corpus, and the entry survives in all four sibling '
        'registries.',
    'two_line_system_solution_count':
        'two lines in slope-intercept form. The CSIR linear-algebra content is '
        'rank and column space, and this file already holds '
        'rouche_capelli_consistency_criterion and square_singular_system_solution_count '
        'for it; zero saved uses in ANY corpus.',
    'translation_invariance_of_statistics':
        'how descriptive statistics move under a shift of the data. CSIR statistics '
        'is inferential -- this file holds the CLT, the WLLN, Karlin-Rubin, '
        'Wilcoxon and the Bayes rules; zero saved uses in ANY corpus.',
}


def apply_audit(reg):
    """Mutate `reg` in place; return the list of stash records."""
    th = reg['known_theorems']
    ty = reg['types']
    stashed = []

    def stash(entry_id, action, reason, replaced_by, definition, namespace='known_theorems'):
        stashed.append({
            'id': entry_id,
            'namespace': namespace,
            'action': action,
            'reason': reason,
            'replaced_by': replaced_by,
            'source_problem': (definition or {}).get('source_problem'),
            'approved_by': (definition or {}).get('approved_by'),
            'definition': copy.deepcopy(definition),
        })

    def survivor(entry_id, reason):
        stash(entry_id, 'SURVIVOR', reason, entry_id, th[entry_id])

    # ── MERGE 1: the scalar-multiple twins ───────────────────────────
    stash('infinite_distinct_scalar_multiples_of_nonzero_vector', 'MERGE',
          'The same theorem as infinite_scalar_multiples_of_nonzero_vector, from the '
          'same problem, approved by the same model on the same day. The only '
          'difference is the key name: base_nonzero against vector_nonzero. Executed: '
          'both verify Eq(cardinality(family_kb), oo) from their own flag. This one is '
          'also the weaker body -- it PASSED Eq(cardinality(totally_unrelated_set), oo), '
          'because it never checks which family is claimed infinite, while the survivor '
          'rejects exactly that. The survivor takes both key spellings.',
          'infinite_scalar_multiples_of_nonzero_vector',
          th['infinite_distinct_scalar_multiples_of_nonzero_vector'])
    survivor('infinite_scalar_multiples_of_nonzero_vector',
             'survives in modified form: accepts base_nonzero as well as vector_nonzero, '
             'and reads the family name out of the set-builder gloss a saved step '
             "actually passes ('family_kb = {K*b : K != 0}') instead of only a bare name.")

    th['infinite_scalar_multiples_of_nonzero_vector'] = {
        'domain': 'linear_algebra',
        'conditions': (
            "A vector v declared nonzero by key 'vector_nonzero' = 'True' (the spelling "
            "'base_nonzero' is accepted too), over an INFINITE field such as R or C. Both "
            'hypotheses can fail and both matter: for v = 0 every multiple is 0, and over a '
            'finite field F_q the family of multiples has exactly q elements, not '
            'infinitely many. The family of scalar multiples can be named via key '
            "'family', either as a bare name or as a set-builder gloss whose name comes "
            "first ('family_kb = {K*b : K != 0}')."),
        'conclusion': (
            'The family of scalar multiples {k*v : k in F} (or {k*v : k != 0}) is '
            'infinite: for v != 0 the map k -> k*v is injective and the scalar field is '
            'infinite. The claim is written Eq(cardinality(family), oo) and must name the '
            'family given in the conditions.'),
        'verification': INFINITE_SCALAR_MULTIPLES,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_csir_net_26nov2020_0073',
        'approved_by': APPROVER,
        'absorbed': [{
            'theorem_id': 'infinite_distinct_scalar_multiples_of_nonzero_vector',
            'why': 'Identical hypothesis, identical conclusion, identical source problem; '
                   'the two differed only in whether the nonvanishing flag was spelled '
                   'base_nonzero or vector_nonzero.',
        }],
        'consolidation_note': (
            'merged by the 2026-09-19 csir_net audit. The infinite-field hypothesis was '
            'already stated here and is kept; its absence from '
            'square_singular_system_solution_count, from the same problem, is repaired in '
            'the same pass.'),
    }
    del th['infinite_distinct_scalar_multiples_of_nonzero_vector']

    # ── MERGE 2: one theorem about the column space ──────────────────
    for absorbed_id, why in (
        ('homogeneous_system_always_consistent',
         'Ax = 0 is solved by x = 0 because 0 lies in every column space; the entry then '
         'used the contrapositive, that an inconsistent Ax = b forces b != 0. That is one '
         'half of the subspace property.'),
        ('rhs_scaling_preserves_inconsistency',
         'the other half: a column space is closed under nonzero scaling, so Ax = K*b has '
         'the same verdict as Ax = b for every K != 0. The entry registered only the '
         'INCONSISTENCY direction, because that is the only direction the MCQ needed, and '
         'its body never checked that the claimed right-hand side was a multiple of b at '
         'all. Same problem, same day: one hypothesis, one conclusion split across two '
         'entries, which is the one-per-option fingerprint.'),
    ):
        stash(absorbed_id, 'MERGE',
              'Merged into consistency_from_column_space: ' + why,
              'consistency_from_column_space', th[absorbed_id])

    th['consistency_from_column_space'] = {
        'domain': 'linear_algebra',
        'conditions': (
            "A linear system Ax = b over a field, with the consistency verdict of Ax = b "
            "declared by key 'consistent' ('True' or 'False') and discharged by a prior "
            "step; the right-hand side is named by key 'rhs_symbol' (default b). For the "
            'scaled reading, the multiplier must be nonzero: it is checked when the claim '
            "makes it numeric, and otherwise declared by key 'K_nonzero' = 'True'. The "
            'hypotheses can fail and each is checked: a CONSISTENT system may perfectly '
            'well have b = 0, so consistency forces nothing about b; and at K = 0 the '
            'scaled right-hand side is 0, which x = 0 solves, so the scaled system is '
            'consistent no matter what Ax = b does.'),
        'conclusion': (
            'Ax = b is solvable exactly when b lies in the column space of A, and the '
            'column space is a SUBSPACE. Two consequences follow and either may be '
            'claimed. (i) 0 lies in every column space, so Ax = 0 is always consistent; '
            'contrapositively, if Ax = b has no solution then b != 0, claimed as '
            'Ne(b, 0). (ii) A subspace is closed under nonzero scaling, so for every '
            'K != 0 the system Ax = K*b has the SAME verdict as Ax = b -- inconsistency '
            'is preserved, and so is consistency. The claim is written '
            'Eq(consistent(A, K*b), 0) for inconsistent and Eq(consistent(A, K*b), 1) '
            'for consistent, and the scaled right-hand side must really be a multiple '
            'of b.'),
        'verification': CONSISTENCY_FROM_COLUMN_SPACE,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_csir_net_26nov2020_0073',
        'approved_by': APPROVER,
        'absorbed': [
            {'theorem_id': 'homogeneous_system_always_consistent',
             'why': 'the K = 0 end of the same subspace property, used contrapositively.'},
            {'theorem_id': 'rhs_scaling_preserves_inconsistency',
             'why': 'the K != 0 end, registered in one direction only.'},
        ],
        'consolidation_note': (
            'created by the 2026-09-19 csir_net audit to hold what its absorbed entries '
            'each stated in part. The survivor is strictly stronger than both: it states '
            'the scaling equivalence in BOTH directions, and it checks that the claimed '
            'scaled right-hand side is a nonzero multiple of b, which neither absorbed '
            'body did.'),
    }
    del th['homogeneous_system_always_consistent']
    del th['rhs_scaling_preserves_inconsistency']

    # ── MERGE 3: the affine case of the delta method ─────────────────
    stash('affine_transform_of_convergence_in_distribution', 'MERGE',
          "c*S + d is g(S) for g(t) = c*t + d, and the entry's own conclusion says so: "
          '"this is the continuous mapping theorem for affine maps combined with the '
          'stability of the normal family". v1 already absorbed '
          'asymptotic_normality_linear_transformation into delta_method on exactly that '
          'reasoning; this entry is the same content under a different vocabulary and '
          'survived only because it arrived from a different problem (_0050 vs _0119). '
          'The survivor takes both input spellings and both claim forms, and keeps this '
          "entry's index-independence check, which delta_method did not have.",
          'delta_method', th['affine_transform_of_convergence_in_distribution'])
    survivor('delta_method',
             'survives in modified form: absorbed the affine entry, so it now reads the '
             'statistic/limit_mean/limit_variance/c/d spelling as well as its own, accepts '
             'a claim that names the limit law as N(mean, variance) as well as an equation '
             'in center(...)/asymptotic_variance(...), refuses an index-dependent '
             'transform, and shadows the SymPy singletons (S, E, I, N, O, Q) at parse time '
             "so a statistic named S does not blow the body up into an ERROR.")

    dm = th['delta_method']
    dm['conditions'] = (
        "An estimator or statistic T, established by a prior step to be consistent and "
        "asymptotically normal: key 'estimator' (the spelling 'statistic' is accepted), "
        "with asymptotic mean mu under key 'asymptotic_mean' ('limit_mean' accepted) and "
        "asymptotic variance v under key 'asymptotic_variance' ('limit_variance' "
        "accepted). The scaling rate need not be sqrt(n): the theorem holds for any a_n "
        "with a_n*(T - mu) converging in distribution to N(0, v), and sqrt(n) is only its "
        "commonest instance. A transformation g, given either as an expression in a "
        "placeholder (key 'transform', in the variable named by key 'transform_var', "
        "default t) or, for the AFFINE case, as scalars a and b (keys 'a' and 'b', "
        "equivalently 'c' and 'd') meaning g(t) = a*t + b. The transformed estimator (key "
        "'transformed_estimator', or 'transformed') must equal g(T). Three hypotheses can "
        "fail. The prior asymptotic normality is discharged by the prior step and taken on "
        "trust from it (as cauchy_residue_theorem trusts meromorphicity). g'(mu) != 0 is "
        "essential and CHECKED: where the derivative vanishes -- for an affine g, where "
        "the multiplier is 0 -- the scaled deviation degenerates to a point mass at g(mu) "
        "and the limit is not this normal law, so the entry refuses rather than reporting "
        "a normal law with variance 0. And g must be free of the index (key 'index', "
        "default n), which IS checked: an index-dependent multiplier changes the limit "
        "law. The estimator itself may of course depend on the index.")
    dm['conclusion'] = (
        "g(T) is consistent and asymptotically normal at the same rate, with asymptotic "
        "mean g(mu) and asymptotic variance g'(mu)**2 * v. The claim may be written "
        "either as an equation -- center(transformed) or asymptotic_mean(transformed) "
        "equal to g(mu), or asymptotic_variance(transformed) equal to g'(mu)**2*v -- or "
        "by naming the limit law as N(mean, variance), in which case the mean must be "
        "g(mu) and the variance g'(mu)**2*v. The affine case g(t) = a*t + b gives "
        "a*mu + b and a**2*v; standardising a central-limit limit (a = 1/sigma, "
        "b = -mu/sigma) is its commonest use.")
    dm['verification'] = DELTA_METHOD
    dm['approved_by'] = APPROVER
    dm.setdefault('absorbed', []).append({
        'theorem_id': 'affine_transform_of_convergence_in_distribution',
        'why': 'c*S + d is g(S) at g(t) = c*t + d, which is the same reading under which '
               'v1 absorbed asymptotic_normality_linear_transformation into this entry. '
               'The affine entry also admitted the degenerate c = 0, reporting a limit '
               '"N(d, 0)"; the survivor refuses it and says why, because a point mass is '
               'not the normal law the conclusion names.',
    })
    dm['consolidation_note'] = (
        'merged by the 2026-09-19 csir_net audit; previously generalised from '
        'asymptotic_normality_linear_transformation by the v1 audit. Both absorbed '
        'entries were the affine case, arriving from two different problems.')
    del th['affine_transform_of_convergence_in_distribution']

    # ── GENERALISE: Taylor to order n ────────────────────────────────
    stash('first_order_taylor_approximation', 'GENERALISE',
          'The first-order expansion is Taylor\'s theorem with Peano remainder at n = 1. '
          'The parent statement is f(a+h) = sum_{k<=n} f^(k)(a)*h**k/k! + o(h**n), it is '
          'what a reader expects to find under this hypothesis, and it is symbolically '
          'checkable by the same series comparison the entry already used -- so this '
          'generalises without over-generalising into something that cannot be verified. '
          "The order defaults to 1, so the entry's saved use is unaffected.",
          'taylor_theorem_peano_remainder', th['first_order_taylor_approximation'])

    th['taylor_theorem_peano_remainder'] = {
        'domain': 'calculus',
        'conditions': (
            "A function f (key 'function') and a point a (key 'point') at which f is n "
            "times differentiable (key 'differentiable' = 'True'); the order n (key "
            "'order', default 1, a positive integer); the increment variable (key "
            "'variable', default h). The n-fold differentiability of f at a is the "
            "hypothesis that can fail and is what buys the o(h**n) remainder: for f not "
            "differentiable at a (e.g. f = Abs at 0) no linear approximation with o(h) "
            "error exists at all, and for f differentiable once but not twice the "
            "quadratic term is not available. For a C-infinity f, as in problems stating "
            "infinite differentiability, the hypothesis is discharged by the problem "
            "statement and must be explicitly declared."),
        'conclusion': (
            "f(a + h) = sum_{k = 0}^{n} f^(k)(a)*h**k/k! + o(h**n) as h -> 0: the claimed "
            "equation's left-hand side is f(a + h) and its right-hand side the Taylor "
            "polynomial of degree n at a, the equality being understood up to an error of "
            "order o(h**n). Extra terms of order o(h**n) on the right-hand side are "
            "admitted; a wrong, missing or misnormalised Taylor coefficient is not. The "
            "case n = 1, f(a + h) = f(a) + h*f'(a) + o(h), is the former "
            "first_order_taylor_approximation and remains the default."),
        'verification': TAYLOR_PEANO,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_csir_net_26nov2020_0045',
        'approved_by': APPROVER,
        'absorbed': [{
            'theorem_id': 'first_order_taylor_approximation',
            'why': "the n = 1 case. The order is now an input instead of being baked into "
                   "the statement, which is the same move p_series_dichotomy made for the "
                   "sign of p - 1 in the v1 audit.",
        }],
        'generalised_from': 'first_order_taylor_approximation',
        'consolidation_note': (
            'generalised 2026-09-19 by the csir_net audit from '
            'first_order_taylor_approximation. NOTE: the one saved use, at '
            'train_csir_net_26nov2020_0045 step 2, FAILED before this pass and still '
            "FAILS -- it never discharges differentiability. That is the annotator's "
            'omission and the entry is right to demand it; the generalisation '
            'deliberately does not weaken the hypothesis to make a broken step pass.'),
    }
    del th['first_order_taylor_approximation']

    # ── DEMOTE_DEFINITION: absolute_value_rule is a definition ───────
    stash('absolute_value_rule', 'DEMOTE_DEFINITION',
          '"expr is positive, therefore Abs(expr) = expr" assumes precisely what it '
          'concludes -- the rubric\'s definition-asserting-itself. Resolving an absolute '
          'value against a declared sign is an operation, not an implication whose '
          'hypotheses can fail. The covering type is WRITTEN in this pass rather than '
          'assumed, because no existing type accepts the {expr, sign} shape: '
          'rewrite_expression verifies simplify(expr - claimed) == 0, which cannot '
          'discharge a DECLARED sign on a symbolic expression, and demoting into a hole '
          'is a removal with extra steps. Zero saved uses in any corpus.',
          'resolve_absolute_value', th['absolute_value_rule'])

    ty['resolve_absolute_value'] = {
        'name': 'ResolveAbsoluteValue',
        'category': 'algebra',
        'description': (
            'Resolve an absolute value against a declared sign of its argument: '
            'Abs(expr) = expr when expr is positive, -expr when negative, 0 when zero. '
            'Replaces the absolute_value_rule theorem, which was the definition of Abs '
            'by cases restated as an implication. The sign is an input taken on trust '
            'where SymPy cannot decide it and CHECKED where it can, so a declared sign '
            'that contradicts the expression is refused rather than believed.'),
        'signature': {
            'inputs': {'expr': 'Expression', 'sign': 'String'},
            'output': 'Expression',
        },
        'preconditions': [
            "sign is one of 'positive', 'negative', 'zero'",
            'the declared sign is the actual sign of expr',
        ],
        'verify': {
            'method': 'verify_resolve_absolute_value',
            'code': 'Abs(expr) resolved by the declared sign == claimed',
        },
        'depends_on': [],
        'tags': ['absolute value', 'modulus', 'sign', 'cases'],
        'added_in': '0.2.0-alpha',
        'source_problem': 'registry-audit-2026-09-19',
        'approved_by': APPROVER,
    }
    demotions = reg.setdefault('theorem_demotions', {})
    demotions['absolute_value_rule'] = {
        'type_id': 'resolve_absolute_value',
        'why': 'a definition asserting itself: the sign is supplied as a hypothesis and the '
               'conclusion is the corresponding case of the definition of Abs, so no '
               'hypothesis can fail in the sense a theorem needs. The covering type is '
               'written in this pass, as chain_equations was in v1, because no existing '
               'type can discharge a declared sign.',
        'date': DATE,
    }
    # An id that aliased THROUGH absolute_value_rule loses its route the moment
    # that entry leaves known_theorems: resolve_theorem_alias walks the
    # `absorbed` lists of surviving entries, and a demoted entry is not one.
    # `absolute_value_of_negative_real` is cited by a saved step at
    # train_csir_net_26nov2020_0082 and would have become an ERROR. Every id v1
    # folded into this entry is redirected to the same type.
    for absorbed in th['absolute_value_rule'].get('absorbed', []) or []:
        absorbed_id = absorbed.get('theorem_id') if isinstance(absorbed, dict) else absorbed
        if absorbed_id:
            demotions[str(absorbed_id)] = {
                'type_id': 'resolve_absolute_value',
                'why': 'absorbed into absolute_value_rule by the v1 audit, which this pass '
                       'demoted to a type; redirected here so the alias chain does not '
                       'dead-end in the namespace the survivor left.',
                'date': DATE,
            }
    del th['absolute_value_rule']

    # ── NEW: the missing entry behind the corpus's one theorem ERROR ─
    th['continuum_cardinality'] = {
        'domain': 'set_theory',
        'conditions': (
            "A label for the cardinality of the real numbers (key "
            "'real_cardinality_label', default card_R). No side hypothesis can fail: the "
            'identity holds outright. It is a theorem and not a definition -- the content '
            'is the bijection between R and the set of binary sequences, via binary '
            'expansions with the countable set of dyadic ambiguities removed -- and the '
            'claim CAN be false, since 2**aleph0 = aleph0 is exactly what Cantor refutes.'),
        'conclusion': (
            'The cardinality of the reals is the cardinality of the continuum: '
            '|R| = 2**aleph0. Together with power_set_cardinality this identifies |R| '
            'with |P(N)|, and with function_set_cardinality at b = 2 with the set of maps '
            'N -> {0, 1}. The claim must equate the declared label to 2**aleph0; a claim '
            'equating it to aleph0 fails.'),
        'verification': CONTINUUM_CARDINALITY,
        'added_in': '0.2.0-alpha',
        'source_problem': 'train_csir_net_26nov2020_0061',
        'approved_by': APPROVER,
        'consolidation_note': (
            'ADDED by the 2026-09-19 csir_net audit. A saved step at '
            'train_csir_net_26nov2020_0061 cites this id, which was in no registry and '
            'had no alias: the single theorem-side ERROR in the CSIR corpus. The '
            'mathematics is canonical and in scope, so the entry is written rather than '
            'the step left broken -- the same call the brazil v2 audit faced with '
            'section_formula_internal_division.'),
    }

    # ── REPAIR 1: the missing infinite-field hypothesis ──────────────
    survivor('square_singular_system_solution_count',
             'repaired: the statement was WRONG as written. "singular A gives either no '
             'solution or infinitely many, and hence NEVER exactly one" is false over a '
             'finite field -- a consistent singular system over F_q has q**(n - rank) '
             'solutions, finitely many. Executed: with singular=True and consistent=True '
             'the entry REJECTS the true weaker claim Ne(num_solutions(A, c), 1) and '
             'demands "infinitely many". The sibling entry from the same problem, '
             'infinite_scalar_multiples_of_nonzero_vector, does state the infinite-field '
             'hypothesis. The conditions now state it here too; the body is unchanged, '
             'since over an infinite field its verdicts are correct.')
    ssc = th['square_singular_system_solution_count']
    ssc['conditions'] = (
        "A square matrix A of order n OVER AN INFINITE FIELD (R or C, say). The "
        "infinite-field hypothesis is essential to the 'infinitely many' branch and can "
        "fail: over F_q a consistent singular system has exactly q**(n - rank(A)) "
        "solutions, which is finite, so only the weaker 'not exactly one' survives there. "
        "Singularity is declared by key 'singular' ('True' for det(A) = 0 / rank < n, "
        "'False' otherwise); optionally the consistency verdict for the right-hand side "
        "named by key 'rhs_symbol' (default c) via key 'consistent', discharged by a "
        "prior step or by an exhibited witness (key 'witness' with key "
        "'witness_relation', e.g. y = A*e_1 when y is the first column of A, taken on "
        "trust from the definition). Singularity and consistency are the hypotheses that "
        "select the branch and are refused when undeclared where needed.")
    ssc['approved_by'] = APPROVER
    ssc['consolidation_note'] = (
        'repaired 2026-09-19 by the csir_net audit: the infinite-field hypothesis was '
        'missing, and without it the "infinitely many" branch is false.')

    # ── REPAIR 2: eigenvalues need the algebraic closure ─────────────
    survivor('spectral_mapping_theorem',
             'repaired: the conditions asked for "a square matrix A over a field together '
             'with its COMPLETE list of eigenvalues with multiplicity", but over a '
             'non-algebraically-closed field that list need not exist at all -- a real '
             'rotation matrix has no eigenvalue in R, so the completeness hypothesis is '
             'unsatisfiable rather than merely unmet, and the entry would be applied '
             'where it has no content. The conditions now say the eigenvalues are taken '
             'in the algebraic closure, with algebraic multiplicity. The body is '
             'unchanged: it checks the image list, which is what the theorem asserts.')
    smt = th['spectral_mapping_theorem']
    smt['conditions'] = (
        "A square matrix A over a field, together with its COMPLETE list of eigenvalues "
        "with ALGEBRAIC multiplicity taken IN THE ALGEBRAIC CLOSURE of that field (key "
        "'eigenvalues'), and a polynomial p (key 'polynomial'). Both hypotheses can fail. "
        "Completeness is essential: an incomplete list yields an incomplete spectrum for "
        "p(A). And the list must be taken in the algebraic closure, not in the base "
        "field: a real rotation matrix has no real eigenvalue, so over R there is no "
        "complete list to supply and the entry does not apply. A must be square so that "
        "p(A) is defined.")
    smt['approved_by'] = APPROVER
    smt['consolidation_note'] = (
        'repaired 2026-09-19 by the csir_net audit: the eigenvalue list has to be taken '
        'in the algebraic closure for the completeness hypothesis to be satisfiable.')

    # ── REPAIR 3: h(a) = 0 is a removable singularity, not a pole ────
    survivor('simple_pole_residue',
             "repaired: the conditions claimed 'h analytic and finite at a (equivalently a "
             "is a simple pole of f, not a higher-order or essential singularity)'. That "
             'equivalence is false in one direction: with h(a) = 0 the factor cancels and '
             'f has a REMOVABLE singularity at a, not a simple pole. The conclusion '
             'Res = h(a) = 0 is still correct, so only the parenthetical is wrong -- but '
             'a reader who trusts it will cite this entry to certify that a point is a '
             'pole, which it does not establish.')
    spr = th['simple_pole_residue']
    spr['conditions'] = (
        "A function f of z, a point a, and an expression h(z) (key 'h') such that "
        "f(z) = h(z)/(z - a) identically and h is analytic and finite at a. Optionally "
        "the value h(a) given by key 'h_at_a'. Note that this does NOT by itself make a a "
        "simple pole: when h(a) = 0 the factor cancels and the singularity at a is "
        "REMOVABLE. The residue formula below is correct either way (it returns 0 in the "
        "removable case), but this entry establishes the RESIDUE and not the order of the "
        "singularity -- a is a simple pole exactly when in addition h(a) != 0.")
    spr['approved_by'] = APPROVER
    spr['consolidation_note'] = (
        'repaired 2026-09-19 by the csir_net audit: the claimed equivalence between '
        '"h analytic and finite at a" and "a is a simple pole" fails when h(a) = 0.')

    # ── KEEP, with the relationship recorded ─────────────────────────
    # |P(A)| = 2**|A| is the b = 2 case of |B**A| via indicator functions, so the
    # corollary rule is in play. They are kept separate deliberately: the power-set
    # statement is canonical, carries its own proof content (the indicator bijection),
    # is the id an annotator will reach for, and is the more used of the two. What was
    # missing was any record that they are related at all.
    survivor('power_set_cardinality',
             'KEEP, cross-referenced: |P(A)| = 2**|A| is the b = 2 case of '
             'function_set_cardinality via indicator functions, so the corollary rule was '
             'in play and a merge was considered. Kept separate because the statement is '
             'canonical, carries its own proof content (the indicator bijection), is the '
             'id an annotator will reach for, and is the more used of the two (2 saved '
             'uses against 1). Only the cross-reference is added.')
    survivor('function_set_cardinality',
             'KEEP, cross-referenced: the b = 2 case is power_set_cardinality, kept '
             'separately under its canonical name. Only the cross-reference is added.')
    th['power_set_cardinality']['conclusion'] += (
        ' Registry note: this is the b = 2 case of function_set_cardinality, via the '
        'bijection between subsets of A and indicator functions A -> {0, 1}. It is kept '
        'as its own entry under its canonical name; at a = aleph0 it meets '
        'continuum_cardinality.')
    th['function_set_cardinality']['conclusion'] += (
        ' Registry note: the case b = 2 is power_set_cardinality, which is kept '
        'separately under its canonical name; prefer that entry when the claim is about '
        'a power set.')

    # ── STASH: inherited, out of scope, cited by no CSIR problem ─────
    for entry_id, why in sorted(OUT_OF_SCOPE.items()):
        stash(entry_id, 'STASH',
              'Out of scope for csir_net: ' + why + ' Merge and demote were considered '
              'first and neither applies: there is nothing in THIS registry to merge it '
              'with (each registry is loaded alone, so merging across exams is not '
              'available), and it is a genuine implication with failable hypotheses, not '
              'an operation, so `types` is the wrong namespace. The entry is copied here '
              'verbatim and is unchanged in the sibling registries.',
              None, th[entry_id])
        del th[entry_id]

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
        'removed': {r['id']: '%s into %s: %s'
                             % (r['action'].lower(), r['replaced_by'] or '(stash)', r['reason'])
                    for r in stashed
                    if r['action'] in ('MERGE', 'GENERALISE', 'STASH', 'DEMOTE_DEFINITION')
                    and r['id'] not in reg['known_theorems']},
        'modified': {r['id']: r['reason'] for r in stashed
                     if r['id'] in reg['known_theorems']},
        'added': {'continuum_cardinality':
                  'a saved step cited it and no registry held it -- the corpus\'s one '
                  'theorem-side ERROR'},
        'stash': '%s holds every touched entry verbatim, including those that survive '
                 'in modified form' % STASH_REL,
        'previous': prior,
    }
    after = (len(reg['known_theorems']), len(reg['types']), reg['registry_generation'])

    print('\nknown_theorems %d -> %d | types %d -> %d | generation %s -> %s'
          % (before[0], after[0], before[1], after[1], before[2], after[2]))
    print('stashed %d entries' % len(stashed))
    for r in stashed:
        print('  %-18s %-52s -> %s' % (r['action'], r['id'], r['replaced_by'] or '(stash)'))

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
