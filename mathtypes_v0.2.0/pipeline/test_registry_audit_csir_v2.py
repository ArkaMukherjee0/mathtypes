# -*- coding: utf-8 -*-
"""Tests for `pipeline/audit_registry_csir_v2.py`.

registry_audit.md, hard constraint 3: *any verification body you author is
unverified until tested* -- against a TRUE instance (must verify) and a FALSE
one (must fail). Every body the audit writes gets both here, plus a regression
for each defect the audit was executed to demonstrate, plus the two bridges
(`absorbed` aliasing and `theorem_demotions`) that are what make a merge and a
demotion safe for already-saved annotations.

The audit is applied to an in-memory copy of the registry, so these tests are
safe to run before the real write and are the gate on doing it.
"""
import glob
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pipeline import audit_registry_csir_v2 as audit  # noqa: E402
from pipeline import verifier  # noqa: E402

REGISTRY = os.path.join(ROOT, 'registries', 'csir_net.json')
ANNOTATIONS = os.path.join(ROOT, 'type_annotations', 'csir_net')
STASH_FILE = os.path.join(ROOT, 'registries', 'csir_net.stash.audit-csir-v2.json')

# Entries this audit CREATES. Reconstructing the pre-audit registry means
# putting the stashed definitions back and taking these away again.
ADDED_THEOREMS = ('consistency_from_column_space', 'taylor_theorem_peano_remainder',
                  'continuum_cardinality')
ADDED_TYPES = ('resolve_absolute_value',)
ADDED_DEMOTIONS = ('absolute_value_rule', 'absolute_value_sign_rule',
                   'absolute_value_of_negative_real')


def pre_audit_registry():
    """The registry as it stood before this audit.

    Once the audit has been written, loading `csir_net.json` and applying
    `apply_audit` to it again raises -- which is why the brazil v2 suite errors
    out wholesale the moment its audit lands. Rather than let this suite rot
    the same way, rebuild the pre-audit state from the stash. That is not a
    workaround: the stash's whole promise is that pasting each `definition`
    back undoes the pass, so exercising it here is the reversibility test.
    """
    reg = json.load(open(REGISTRY, encoding='utf-8'))
    if not os.path.exists(STASH_FILE):
        return reg  # audit not yet applied
    if 'consistency_from_column_space' not in reg.get('known_theorems', {}):
        return reg  # audit not yet applied
    for rec in json.load(open(STASH_FILE, encoding='utf-8')):
        reg[rec['namespace']][rec['id']] = rec['definition']
    for tid in ADDED_THEOREMS:
        reg['known_theorems'].pop(tid, None)
    for tid in ADDED_TYPES:
        reg['types'].pop(tid, None)
    for tid in ADDED_DEMOTIONS:
        reg.get('theorem_demotions', {}).pop(tid, None)
    reg['registry_generation'] = 37
    return reg


@pytest.fixture(scope='module')
def raw():
    return pre_audit_registry()


@pytest.fixture(scope='module')
def reg():
    r = pre_audit_registry()
    audit.apply_audit(r)
    return r


@pytest.fixture(scope='module')
def stash():
    r = pre_audit_registry()
    return audit.apply_audit(r)


def test_reconstruction_matches_the_written_registry():
    """The stash really does undo the pass: re-applying the audit to the
    reconstructed pre-audit state reproduces what was written to disk."""
    live = json.load(open(REGISTRY, encoding='utf-8'))
    if 'consistency_from_column_space' not in live['known_theorems']:
        pytest.skip('audit not yet applied to the registry on disk')
    rebuilt = pre_audit_registry()
    audit.apply_audit(rebuilt)
    assert rebuilt['known_theorems'] == live['known_theorems']
    assert rebuilt['types'] == live['types']
    assert rebuilt['theorem_demotions'] == live['theorem_demotions']


def check(reg, theorem, conditions, claim):
    """(ok, message) from the real verifier, exactly as the pipeline calls it."""
    inputs = {'theorem': theorem, 'conditions': conditions, 'conclusion_claimed': claim}
    return verifier.verify_theorem_lookup(inputs, claim, reg)


def ok(reg, theorem, conditions, claim):
    v, msg = check(reg, theorem, conditions, claim)
    assert v is True, '%s should VERIFY %r but got %s: %s' % (theorem, claim, v, msg)


def no(reg, theorem, conditions, claim):
    v, msg = check(reg, theorem, conditions, claim)
    assert v is False, '%s should REJECT %r but got %s: %s' % (theorem, claim, v, msg)


# ═══════════════════════════════════════════════════════════════════
# M1  infinite_scalar_multiples_of_nonzero_vector
# ═══════════════════════════════════════════════════════════════════

T1 = 'infinite_scalar_multiples_of_nonzero_vector'


def test_m1_true_instance(reg):
    ok(reg, T1, {'vector_nonzero': 'True', 'family': 'family_kb'},
       'Eq(cardinality(family_kb), oo)')


def test_m1_accepts_the_absorbed_spelling_and_the_saved_gloss(reg):
    """The saved step passes base_nonzero AND a set-builder gloss for the family."""
    ok(reg, T1, {'base_nonzero': 'True', 'each_inconsistent': 'True',
                 'family': 'family_kb = {K*b : K != 0}'},
       'Eq(cardinality(family_kb), oo)')


def test_m1_refuses_a_family_it_was_never_given(reg):
    """The v1 hole: the absorbed body PASSED this, certifying a claim about a
    set nothing in the conditions mentions."""
    no(reg, T1, {'base_nonzero': 'True'}, 'Eq(cardinality(totally_unrelated_set), oo)')


def test_m1_hypothesis_can_fail(reg):
    no(reg, T1, {'vector_nonzero': 'False', 'family': 'family_kb'},
       'Eq(cardinality(family_kb), oo)')


def test_m1_refuses_a_finite_cardinality(reg):
    no(reg, T1, {'vector_nonzero': 'True', 'family': 'family_kb'},
       'Eq(cardinality(family_kb), 5)')


# ═══════════════════════════════════════════════════════════════════
# M2  consistency_from_column_space
# ═══════════════════════════════════════════════════════════════════

T2 = 'consistency_from_column_space'


def test_m2_inconsistency_forces_nonzero_rhs(reg):
    ok(reg, T2, {'consistent': 'False'}, 'Ne(b, 0)')


def test_m2_consistency_forces_nothing_about_the_rhs(reg):
    """Ax = 0 is solved by x = 0, so a consistent system may have b = 0."""
    no(reg, T2, {'consistent': 'True'}, 'Ne(b, 0)')


def test_m2_scaling_preserves_inconsistency(reg):
    ok(reg, T2, {'consistent': 'False', 'K_nonzero': 'True'}, 'Eq(consistent(A, K*b), 0)')


def test_m2_scaling_preserves_consistency_too(reg):
    """The direction the absorbed entry never registered, because the MCQ did
    not offer it."""
    ok(reg, T2, {'consistent': 'True', 'K_nonzero': 'True'}, 'Eq(consistent(A, K*b), 1)')


def test_m2_refuses_a_flipped_verdict(reg):
    no(reg, T2, {'consistent': 'False', 'K_nonzero': 'True'}, 'Eq(consistent(A, K*b), 1)')


def test_m2_requires_k_nonzero_to_be_discharged(reg):
    no(reg, T2, {'consistent': 'False'}, 'Eq(consistent(A, K*b), 0)')


def test_m2_refuses_k_equal_zero(reg):
    """At K = 0 the right-hand side is 0, which x = 0 solves."""
    no(reg, T2, {'consistent': 'False', 'K_nonzero': 'True'}, 'Eq(consistent(A, 0), 0)')


def test_m2_refuses_an_unrelated_rhs(reg):
    """Neither absorbed body checked that the claimed rhs was a multiple of b."""
    no(reg, T2, {'consistent': 'False', 'K_nonzero': 'True'}, 'Eq(consistent(A, c), 0)')


# ═══════════════════════════════════════════════════════════════════
# M3  delta_method  (absorbed the affine entry)
# ═══════════════════════════════════════════════════════════════════

T3 = 'delta_method'
SAVED_0119 = {'estimator': 'T2', 'asymptotic_mean': 'theta + 1/sqrt(2)',
              'asymptotic_variance': '3/(8*n)', 'a': '1', 'b': '-1/sqrt(2)',
              'transformed_estimator': 'T2 - 1/sqrt(2)'}
SAVED_0050 = {'statistic': 'sqrt(n)*(Xbar - 5)', 'transformed': 'sqrt(n)*(Xbar - 5)/sqrt(10)',
              'c': '1/sqrt(10)', 'd': '0', 'limit_mean': '0', 'limit_variance': '10',
              'index': 'n'}


def test_m3_keeps_the_delta_spelling(reg):
    ok(reg, T3, SAVED_0119, 'Eq(center(T2 - 1/sqrt(2)), theta)')


def test_m3_accepts_the_absorbed_spelling_and_claim_form(reg):
    ok(reg, T3, SAVED_0050, 'T_n converges in distribution to N(0, 1)')


def test_m3_refuses_a_wrong_limit_variance(reg):
    no(reg, T3, SAVED_0050, 'T_n converges in distribution to N(0, 10)')


def test_m3_refuses_the_claims_own_negation(reg):
    no(reg, T3, SAVED_0050, 'T_n does not converge in distribution to N(0, 1)')


def test_m3_nonlinear_transform(reg):
    """g(t) = t**2 at mu = 2: variance g'(mu)**2 * v = 16*v."""
    cond = {'estimator': 'T', 'asymptotic_mean': '2', 'asymptotic_variance': 'v',
            'transform': 't**2', 'transformed_estimator': 'T**2'}
    ok(reg, T3, cond, 'Eq(asymptotic_variance(T**2), 16*v)')
    no(reg, T3, cond, 'Eq(asymptotic_variance(T**2), 4*v)')


def test_m3_refuses_degenerate_derivative(reg):
    """g'(mu) = 0: the limit is a point mass, not this normal law. The absorbed
    affine entry admitted it and reported 'N(d, 0)'."""
    no(reg, T3, {'estimator': 'T', 'asymptotic_mean': '0', 'asymptotic_variance': 'v',
                 'transform': 't**2', 'transformed_estimator': 'T**2'},
       'Eq(asymptotic_variance(T**2), 0)')


def test_m3_refuses_an_index_dependent_transform(reg):
    """Carried over from the absorbed entry; delta_method did not have it."""
    no(reg, T3, {'statistic': 'W', 'transformed': 'W/sqrt(n)', 'c': '1/sqrt(n)', 'd': '0',
                 'limit_mean': '0', 'limit_variance': '1', 'index': 'n'},
       'converges in distribution to N(0, 1/n)')


def test_m3_survives_a_statistic_named_after_a_sympy_singleton(reg):
    """S, E, I, N, O and Q resolve to SymPy singletons; 'S/sqrt(n)' raises
    inside sympify itself, which is an ERROR where the entry owes a verdict."""
    v, msg = check(reg, T3,
                   {'statistic': 'S', 'transformed': 'S/sqrt(2)', 'c': '1/sqrt(2)', 'd': '0',
                    'limit_mean': '0', 'limit_variance': '4', 'index': 'n'},
                   'converges in distribution to N(0, 2)')
    assert v is True, 'expected a verdict, got %s: %s' % (v, msg)


# ═══════════════════════════════════════════════════════════════════
# G1  taylor_theorem_peano_remainder
# ═══════════════════════════════════════════════════════════════════

T4 = 'taylor_theorem_peano_remainder'
PT = {'function': 'f', 'point': 'a', 'variable': 'h', 'differentiable': 'True'}


def test_g1_order_one_is_the_default(reg):
    ok(reg, T4, PT, 'f(a + h) = f(a) + h*Derivative(f(a), a)')
    no(reg, T4, PT, 'f(a + h) = f(a) + 2*h*Derivative(f(a), a)')


def test_g1_order_two(reg):
    cond = dict(PT, order='2')
    ok(reg, T4, cond,
       'f(a + h) = f(a) + h*Derivative(f(a), a) + h**2*Derivative(f(a), a, 2)/2')
    no(reg, T4, cond, 'f(a + h) = f(a) + h*Derivative(f(a), a)')


def test_g1_refuses_a_misnormalised_coefficient(reg):
    """The 1/2! is the content of the second-order term."""
    no(reg, T4, dict(PT, order='2'),
       'f(a + h) = f(a) + h*Derivative(f(a), a) + h**2*Derivative(f(a), a, 2)')


def test_g1_still_demands_the_differentiability_discharge(reg):
    """The saved use at _0045 FAILED before this pass for exactly this reason
    and must still FAIL: the generalisation does not weaken a hypothesis to
    make a broken step pass."""
    no(reg, T4, {'function': 'f', 'point': 'x_j', 'variable': 'epsilon'},
       'f(x_j + epsilon) = f(x_j) + epsilon*Derivative(f(x_j), x_j)')


# ═══════════════════════════════════════════════════════════════════
# NEW  continuum_cardinality  (closes the corpus's one theorem ERROR)
# ═══════════════════════════════════════════════════════════════════

T5 = 'continuum_cardinality'


def test_continuum_true_instance_either_way_round(reg):
    ok(reg, T5, {'real_cardinality_label': 'card_R'}, '2**aleph0 = card_R')
    ok(reg, T5, {'real_cardinality_label': 'card_R'}, 'card_R = 2**aleph0')


def test_continuum_refuses_cantors_negation(reg):
    no(reg, T5, {'real_cardinality_label': 'card_R'}, '2**aleph0 = aleph0')
    no(reg, T5, {'real_cardinality_label': 'card_R'}, 'aleph0 = card_R')


# ═══════════════════════════════════════════════════════════════════
# D1  resolve_absolute_value  (the type the demotion lands in)
# ═══════════════════════════════════════════════════════════════════

def test_d1_type_exists_and_dispatches(reg):
    assert 'resolve_absolute_value' in reg['types']
    method = reg['types']['resolve_absolute_value']['verify']['method']
    assert method in verifier.STRATEGY_TABLE, 'demoting into a hole: %r is not implemented' % method


def test_d1_resolves_by_the_declared_sign(reg):
    v = verifier.verify_resolve_absolute_value
    assert v({'expr': 'x', 'sign': 'positive'}, 'Abs(x) = x', reg)[0] is True
    assert v({'expr': 'x', 'sign': 'negative'}, 'Abs(x) = -x', reg)[0] is True
    assert v({'expr': 'x', 'sign': 'zero'}, 'Abs(x) = 0', reg)[0] is True
    assert v({'expr': 'x', 'sign': 'positive'}, 'Abs(x) = -x', reg)[0] is False


def test_d1_refuses_a_declared_sign_sympy_can_see_is_wrong(reg):
    v = verifier.verify_resolve_absolute_value
    assert v({'expr': '-5', 'sign': 'negative'}, 'Abs(-5) = 5', reg)[0] is True
    assert v({'expr': '-5', 'sign': 'positive'}, 'Abs(-5) = -5', reg)[0] is False


def test_d1_keeps_the_witness_spelling(reg):
    v = verifier.verify_resolve_absolute_value
    assert v({'expr': 'x-1', 'witness': '1-x'}, 'Abs(x - 1) = 1 - x', reg)[0] is True


# ═══════════════════════════════════════════════════════════════════
# The two bridges: a merge and a demotion must not orphan saved steps
# ═══════════════════════════════════════════════════════════════════

MERGED = [
    ('infinite_distinct_scalar_multiples_of_nonzero_vector', T1),
    ('homogeneous_system_always_consistent', T2),
    ('rhs_scaling_preserves_inconsistency', T2),
    ('affine_transform_of_convergence_in_distribution', T3),
    ('first_order_taylor_approximation', T4),
]


@pytest.mark.parametrize('old,survivor', MERGED)
def test_absorbed_ids_still_resolve(reg, old, survivor):
    assert old not in reg['known_theorems']
    got, _note = verifier.resolve_theorem_alias(old, reg['known_theorems'])
    assert got == survivor, '%s should alias to %s, got %s' % (old, survivor, got)


def test_saved_steps_citing_merged_ids_still_verify(reg):
    """The whole point of the alias bridge: these two steps cite ids this audit
    removed and must keep their verdict rather than becoming ERROR."""
    ok(reg, 'infinite_distinct_scalar_multiples_of_nonzero_vector',
       {'base_nonzero': 'True', 'each_inconsistent': 'True',
        'family': 'family_kb = {K*b : K != 0}'},
       'Eq(cardinality(family_kb), oo)')
    ok(reg, 'homogeneous_system_always_consistent', {'consistent': 'False'}, 'Ne(b, 0)')
    ok(reg, 'rhs_scaling_preserves_inconsistency',
       {'consistent': 'False', 'K_nonzero': 'True'}, 'Eq(consistent(A, K*b), 0)')
    ok(reg, 'affine_transform_of_convergence_in_distribution', SAVED_0050,
       'T_n converges in distribution to N(0, 1)')


def test_demoted_id_bridges_to_its_type(reg):
    """`absolute_value_rule` has no theorem survivor; it must reach the type."""
    assert 'absolute_value_rule' not in reg['known_theorems']
    assert reg['theorem_demotions']['absolute_value_rule']['type_id'] == 'resolve_absolute_value'
    v, msg = check(reg, 'absolute_value_rule', {'expr': 'x', 'sign': 'negative'},
                   'Abs(x) = -x')
    assert v is True, 'demoted entry should verify through its type, got %s: %s' % (v, msg)


# ═══════════════════════════════════════════════════════════════════
# Blast radius and stash integrity
# ═══════════════════════════════════════════════════════════════════

def _cited_ids():
    cited = set()
    for path in glob.glob(os.path.join(ANNOTATIONS, '*.json')):
        ann = json.load(open(path, encoding='utf-8'))
        for step in ann.get('solution_steps', []):
            inp = step.get('inputs')
            if isinstance(inp, dict) and inp.get('theorem'):
                cited.add(str(inp['theorem']))
    return cited


def test_stashed_entries_are_cited_by_no_csir_annotation():
    """A STASH has no survivor and no covering type, so a citation would be a
    real ERROR. None of the six is reachable from the CSIR corpus."""
    cited = _cited_ids()
    for entry_id in audit.OUT_OF_SCOPE:
        assert entry_id not in cited, '%s is cited by a saved CSIR step' % entry_id


def test_every_cited_id_still_resolves(reg):
    """No saved CSIR step may be orphaned by this audit."""
    orphans = []
    for tid in sorted(_cited_ids()):
        if tid in reg['known_theorems']:
            continue
        survivor, _ = verifier.resolve_theorem_alias(tid, reg['known_theorems'])
        if survivor is None and tid not in reg.get('theorem_demotions', {}):
            orphans.append(tid)
    assert orphans == [], 'orphaned theorem ids: %s' % orphans


def test_stash_round_trips(raw, stash):
    """Every record must restore the pre-audit entry verbatim."""
    assert stash, 'nothing stashed'
    for rec in stash:
        ns = rec['namespace']
        before = raw[ns].get(rec['id'])
        assert before is not None, '%s was not in the pre-audit registry' % rec['id']
        assert rec['definition'] == before, '%s did not round-trip' % rec['id']


def test_every_touched_entry_is_stashed(raw, reg, stash):
    """Nothing may change or vanish without a record."""
    recorded = {r['id'] for r in stash}
    for tid, before in raw['known_theorems'].items():
        after = reg['known_theorems'].get(tid)
        if after != before:
            assert tid in recorded, '%s changed with no stash record' % tid


def test_counts(reg):
    assert len(reg['known_theorems']) == 64
    assert len(reg['types']) == 23
    assert reg['registry_generation'] == 37, 'apply_audit must not bump; main() does'
