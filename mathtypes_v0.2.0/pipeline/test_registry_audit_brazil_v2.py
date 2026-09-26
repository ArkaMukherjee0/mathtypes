# -*- coding: utf-8 -*-
"""Tests for `pipeline/audit_registry_brazil_v2.py`.

registry_audit.md, hard constraint 3: *any verification body you author is
unverified until tested* -- against a TRUE instance (must verify) and a FALSE
one (must fail). Every body the audit writes gets both here, plus a regression
for each defect the audit was executed to demonstrate, plus a re-verification of
the saved brazil annotations that must keep (or start) passing.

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

from pipeline import audit_registry_brazil_v2 as audit  # noqa: E402
from pipeline import verifier  # noqa: E402

REGISTRY = os.path.join(ROOT, 'registries', 'brazil_ita_ime.json')


@pytest.fixture(scope='module')
def reg():
    r = json.load(open(REGISTRY, encoding='utf-8'))
    audit.apply_audit(r)
    return r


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
# M1  zero_product_property  (absorbed nonzero_product_implies_nonzero_factors)
# ═══════════════════════════════════════════════════════════════════

def test_zero_product_forward(reg):
    c = {'factor1': 'z - I', 'factor2': 'z + I', 'equation': '(z - I)*(z + I) = 0'}
    ok(reg, 'zero_product_property', c, 'z - I = 0 or z + I = 0')
    no(reg, 'zero_product_property', c, 'z - I = 0 or z + 2*I = 0')


def test_zero_product_backward(reg):
    c = {'factor1': '4*x + 28*y - 13', 'factor2': '28*x - 4*y - 3',
         'disjunction': '4*x + 28*y - 13 = 0 or 28*x - 4*y - 3 = 0'}
    ok(reg, 'zero_product_property', c, '(4*x + 28*y - 13)*(28*x - 4*y - 3) = 0')
    no(reg, 'zero_product_property', c, '(4*x + 28*y - 13)*(28*x - 4*y - 4) = 0')


def test_zero_product_contrapositive(reg):
    """The absorbed entry's contract and its only saved use."""
    c = {'equation': 'Eq(dA*dB, 1)'}
    ok(reg, 'nonzero_product_implies_nonzero_factors', c, 'dA != 0 and dB != 0')
    ok(reg, 'zero_product_property', c, 'dA != 0 and dB != 0')
    no(reg, 'zero_product_property', c, 'dA != 0 and dC != 0')


def test_zero_product_contrapositive_needs_nonzero_product(reg):
    """A zero product proves nothing about its factors."""
    no(reg, 'zero_product_property', {'equation': 'Eq(dA*dB, 0)'}, 'dA != 0 and dB != 0')


# ═══════════════════════════════════════════════════════════════════
# M2  progression_middle_term
# ═══════════════════════════════════════════════════════════════════

def test_progression_ap(reg):
    c = {'term1': 'a', 'term2': 'b', 'term3': 'c', 'is_ap': 'true'}
    ok(reg, 'arithmetic_progression_middle_term', c, '2*b = a + c')   # saved step, via alias
    ok(reg, 'progression_middle_term', c, '2*b = a + c')
    no(reg, 'progression_middle_term', c, '3*b = a + c')


def test_progression_gp(reg):
    c = {'term1': 'log(d, a)', 'term2': 'log(d, b)', 'term3': 'log(d, c)', 'is_gp': 'true'}
    ok(reg, 'geometric_progression_middle_term', c,
       'log(d, b)**2 = log(d, a)*log(d, c)')                          # saved step, via alias
    no(reg, 'progression_middle_term', c, 'log(d, b)**2 = log(d, a) + log(d, c)')


def test_progression_rejects_the_vacuous_claims(reg):
    """REGRESSION. Both old bodies compared the claim's own difference against
    t2**2 - t1*t3 (or 2*t2 - t1 - t3), which is identically 0 for a genuine
    progression -- so any true identity passed."""
    no(reg, 'progression_middle_term',
       {'term1': '2', 'term2': '4', 'term3': '8', 'is_gp': 'true'}, '5 = 5')
    no(reg, 'progression_middle_term',
       {'term1': '1', 'term2': '5', 'term3': '9', 'is_ap': 'true'}, '7 = 7')
    ok(reg, 'progression_middle_term',
       {'term1': '2', 'term2': '4', 'term3': '8', 'is_gp': 'true'}, '4**2 = 2*8')


def test_progression_needs_a_kind(reg):
    no(reg, 'progression_middle_term',
       {'term1': 'a', 'term2': 'b', 'term3': 'c'}, '2*b = a + c')


# ═══════════════════════════════════════════════════════════════════
# M4  complex_modulus_laws
# ═══════════════════════════════════════════════════════════════════

def test_complex_modulus_cartesian_now_verifies(reg):
    """REGRESSION. SymPy evaluates Abs(a + b*I) to sqrt(a**2 + b**2) for real
    a, b, so the old `L.has(Abs)` guard could never fire: BOTH saved uses
    FAILED and the entry had never verified anything."""
    c = {'real_symbols': 'a,b'}
    ok(reg, 'complex_modulus_cartesian', c, 'Abs(a + b*I) = sqrt(a**2 + b**2)')
    ok(reg, 'complex_modulus_cartesian', c, 'Abs(a - b*I) = sqrt(a**2 + b**2)')
    no(reg, 'complex_modulus_laws', c, 'Abs(a + b*I) = sqrt(a**2 - b**2)')
    no(reg, 'complex_modulus_laws', c, 'Abs(a + b*I) = sqrt(a**2 + b**2 + 1)')


def test_complex_modulus_conjugate_reading(reg):
    c = {'real_symbols': 'a,b'}
    ok(reg, 'complex_modulus_laws', c, 'Abs(a + b*I) = Abs(a - b*I)')
    no(reg, 'complex_modulus_laws', c, 'Abs(a + b*I) = Abs(a - 2*b*I)')


def test_complex_modulus_power_and_quotient(reg):
    """Both saved uses of the absorbed multiplicative entry."""
    ok(reg, 'complex_modulus_multiplicative',
       {'real_symbols': 'a,b', 'form': 'power', 'z': 'a - b*I', 'n': '501'},
       'Abs((a - b*I)**501) = Abs(a - b*I)**501')
    ok(reg, 'complex_modulus_multiplicative',
       {'real_symbols': 'a,b', 'form': 'quotient', 'z': '2*(a + b*I)',
        'w': '(a**2 + b**2)**250 + 1'},
       'Abs(2*(a + b*I)/((a**2 + b**2)**250 + 1)) = 2*Abs(a + b*I)/((a**2 + b**2)**250 + 1)')
    no(reg, 'complex_modulus_laws',
       {'real_symbols': 'a,b', 'form': 'power', 'z': 'a - b*I', 'n': '501'},
       'Abs((a - b*I)**501) = Abs(a - b*I)**500')


def test_complex_modulus_power_needs_integer_exponent(reg):
    no(reg, 'complex_modulus_laws',
       {'real_symbols': 'a,b', 'form': 'power', 'z': 'a + b*I', 'n': '1/2'},
       'Abs((a + b*I)**(1/2)) = Abs(a + b*I)**(1/2)')


# ═══════════════════════════════════════════════════════════════════
# G1  circle_tangent_to_two_lines_center_on_bisector
# ═══════════════════════════════════════════════════════════════════

def test_bisector_angle_reading(reg):
    """The saved step."""
    c = {'slope1': '0', 'slope2': '1', 'internal': 'true'}
    ok(reg, 'circle_tangent_to_two_lines_center_on_bisector', c, 'theta = pi/8')
    no(reg, 'circle_tangent_to_two_lines_center_on_bisector', c, 'theta = pi/5')


def test_bisector_equidistance_reading_handles_vertical_lines(reg):
    """The generalisation: general form, so a vertical line is expressible."""
    c = {'A1': '1', 'B1': '0', 'C1': '0',          # x = 0 (vertical)
         'A2': '0', 'B2': '1', 'C2': '0',          # y = 0
         'cx': '3', 'cy': '3', 'radius': '3'}
    ok(reg, 'circle_tangent_to_two_lines_center_on_bisector', c, 'centre = (3, 3)')
    bad = dict(c, cx='3', cy='5')
    no(reg, 'circle_tangent_to_two_lines_center_on_bisector', bad, 'centre = (3, 5)')


def test_bisector_refuses_parallel_lines(reg):
    no(reg, 'circle_tangent_to_two_lines_center_on_bisector',
       {'slope1': '2', 'slope2': '2'}, 'theta = pi/4')


# ═══════════════════════════════════════════════════════════════════
# G2  real_nth_root_count
# ═══════════════════════════════════════════════════════════════════

def test_real_nth_root_even_bare_variable(reg):
    """The saved step, via the alias."""
    ok(reg, 'even_power_real_solution_count',
       {'equation': 'v**500 = -2', 'reals': 'v'}, 'number_of_real_solutions = 0')
    ok(reg, 'real_nth_root_count',
       {'equation': 'v**500 = 2', 'reals': 'v'}, 'number_of_real_solutions = 2')
    ok(reg, 'real_nth_root_count',
       {'equation': 'v**500 = 0', 'reals': 'v'}, 'number_of_real_solutions = 1')
    no(reg, 'real_nth_root_count',
       {'equation': 'v**500 = 2', 'reals': 'v'}, 'number_of_real_solutions = 1')


def test_real_nth_root_odd_branch(reg):
    """The branch the old entry documented and refused."""
    ok(reg, 'real_nth_root_count',
       {'equation': 'v**3 = -8', 'reals': 'v'}, 'number_of_real_solutions = 1')
    no(reg, 'real_nth_root_count',
       {'equation': 'v**3 = -8', 'reals': 'v'}, 'number_of_real_solutions = 0')


def test_real_nth_root_refuses_the_false_count(reg):
    """REGRESSION, the worst defect in the file. (x**3 - 3*x)**2 = 4 has FOUR
    real solutions (-2, -1, 1, 2); the old entry PASSED the claim `2` and
    REJECTED the truth, because it counts values of the BASE."""
    c = {'equation': '(x**3 - 3*x)**2 = 4', 'reals': 'x'}
    no(reg, 'real_nth_root_count', c, 'number_of_real_solutions = 2')
    no(reg, 'real_nth_root_count', c, 'number_of_real_solutions = 4')
    ok(reg, 'real_nth_root_count', c, 'number_of_real_base_values = 2')
    no(reg, 'real_nth_root_count', c, 'number_of_real_base_values = 4')

    c0 = {'equation': '(x**3 - x)**2 = 0', 'reals': 'x'}
    no(reg, 'real_nth_root_count', c0, 'number_of_real_solutions = 1')
    ok(reg, 'real_nth_root_count', c0, 'number_of_real_base_values = 1')


def test_real_nth_root_undecidable_sign_is_refused(reg):
    no(reg, 'real_nth_root_count', {'equation': 'v**2 = k', 'reals': 'v'},
       'number_of_real_solutions = 2')


# ═══════════════════════════════════════════════════════════════════
# G3  parabola_focal_distance
# ═══════════════════════════════════════════════════════════════════

def test_parabola_focal_distance_parametric(reg):
    c = {'a': '3', 't': 't'}
    ok(reg, 'parabola_focal_distance_parametric', c, 'd = 3*(1 + t**2)')   # alias
    no(reg, 'parabola_focal_distance', c, 'd = 3*(1 + t)')


def test_parabola_focal_distance_cartesian(reg):
    """The generality the parametric entry did not have."""
    ok(reg, 'parabola_focal_distance', {'a': '2', 'x0': '5'}, 'd = 7')
    no(reg, 'parabola_focal_distance', {'a': '2', 'x0': '5'}, 'd = 5')


def test_parabola_focal_distance_point_must_be_on_the_curve(reg):
    no(reg, 'parabola_focal_distance', {'a': '2', 'x0': '5', 'y0': '1'}, 'd = 7')
    ok(reg, 'parabola_focal_distance', {'a': '2', 'x0': '2', 'y0': '4'}, 'd = 4')


def test_parabola_refuses_degenerate_a(reg):
    no(reg, 'parabola_focal_distance', {'a': '0', 'x0': '5'}, 'd = 5')


# ═══════════════════════════════════════════════════════════════════
# G4  similar_figures_measure_ratio
# ═══════════════════════════════════════════════════════════════════

def test_similar_figures_saved_steps(reg):
    ok(reg, 'similar_solids_volume_ratio',
       {'similar': 'true', 'linear1': 'x', 'linear2': 'd*sqrt(6)/3', 'volume_ratio': '1/3'},
       'V/(3*V) = (x/(d*sqrt(6)/3))**3')
    ok(reg, 'similar_solids_volume_ratio',
       {'similar': 'true', 'linear1': 'y', 'linear2': 'd*sqrt(6)/3', 'volume_ratio': '2/3'},
       '2*V/(3*V) = (y/(d*sqrt(6)/3))**3')


def test_similar_figures_area_case(reg):
    """The generality the volume-only entry did not have."""
    c = {'similar': 'true', 'linear1': '3', 'linear2': '1', 'area_ratio': '9'}
    ok(reg, 'similar_figures_measure_ratio', c, '9 = (3/1)**2')
    no(reg, 'similar_figures_measure_ratio', c, '9 = (3/1)**3')


def test_similar_figures_rejects_the_vacuous_claim(reg):
    """REGRESSION: the old body passed `1 = 1` on consistent numeric data."""
    c = {'similar': 'true', 'linear1': '2', 'linear2': '1', 'volume_ratio': '8'}
    no(reg, 'similar_figures_measure_ratio', c, '1 = 1')
    ok(reg, 'similar_figures_measure_ratio', c, '8 = (2/1)**3')


def test_similar_figures_needs_the_similarity_flag(reg):
    no(reg, 'similar_figures_measure_ratio',
       {'linear1': '2', 'linear2': '1', 'volume_ratio': '8'}, '8 = (2/1)**3')


# ═══════════════════════════════════════════════════════════════════
# G5  equality_case_of_sum_of_upper_bounds
# ═══════════════════════════════════════════════════════════════════

SUM_BOUNDS_SAVED = {
    'expr1': 'cos(8*x)', 'bound1': '1',
    'expr2': '-sin(2*x)', 'bound2': '1',
    'cert1': '2*sin(4*x)**2', 'cert2': '(sin(x) + cos(x))**2',
    'sum_ge': 'cos(8*x) - sin(2*x) >= 2', 'real_symbols': 'x',
}


def test_sum_of_bounds_saved_step_now_passes(reg):
    """REGRESSION: the only saved use FAILED, because the conditions were parsed
    with real symbols and the claim was not."""
    ok(reg, 'equality_case_of_sum_of_upper_bounds', SUM_BOUNDS_SAVED,
       'cos(8*x) = 1 and sin(2*x) = -1')
    no(reg, 'equality_case_of_sum_of_upper_bounds', SUM_BOUNDS_SAVED,
       'cos(8*x) = 1 and sin(2*x) = 1')


def test_sum_of_bounds_three_summands(reg):
    """The generality: n summands, not exactly two."""
    c = {'expr1': 'cos(a)', 'bound1': '1', 'cert1': '2*sin(a/2)**2',
         'expr2': 'cos(b)', 'bound2': '1', 'cert2': '2*sin(b/2)**2',
         'expr3': 'cos(c)', 'bound3': '1', 'cert3': '2*sin(c/2)**2',
         'sum_ge': 'cos(a) + cos(b) + cos(c) >= 3'}
    ok(reg, 'equality_case_of_sum_of_upper_bounds', c,
       'cos(a) = 1 and cos(b) = 1 and cos(c) = 1')
    no(reg, 'equality_case_of_sum_of_upper_bounds', c,
       'cos(a) = 1 and cos(b) = 1 and cos(c) = 0')


def test_sum_of_bounds_rejects_a_bad_certificate(reg):
    bad = dict(SUM_BOUNDS_SAVED, cert1='sin(4*x)')
    no(reg, 'equality_case_of_sum_of_upper_bounds', bad,
       'cos(8*x) = 1 and sin(2*x) = -1')


# ═══════════════════════════════════════════════════════════════════
# G7  nth_roots_of_complex_number_count
# ═══════════════════════════════════════════════════════════════════

def test_nth_roots_saved_step(reg):
    ok(reg, 'roots_of_unity_count', {'n': '502', 'count': '502'}, '502')
    no(reg, 'nth_roots_of_complex_number_count', {'n': '502'}, '501')


def test_nth_roots_general_w(reg):
    """The generality the roots-of-unity entry did not have."""
    ok(reg, 'nth_roots_of_complex_number_count', {'n': '4', 'w': '-1'}, '4')
    no(reg, 'nth_roots_of_complex_number_count', {'n': '4', 'w': '-1'}, '2')


def test_nth_roots_refuses_zero_and_n_zero(reg):
    no(reg, 'nth_roots_of_complex_number_count', {'n': '4', 'w': '0'}, '4')
    no(reg, 'nth_roots_of_complex_number_count', {'n': '0'}, '0')


# ═══════════════════════════════════════════════════════════════════
# R1  linear_system_spi_proportionality
# ═══════════════════════════════════════════════════════════════════

def test_spi_saved_steps(reg):
    ok(reg, 'linear_system_spi_proportionality',
       {'a1': '2', 'b1': 'b', 'c1': 'alpha', 'a2': 'c', 'b2': '1', 'c2': 'B', 'spi': 'True'},
       '2/c = b/1 = alpha/B')
    ok(reg, 'linear_system_spi_proportionality',
       {'a1': 'c', 'b1': '3', 'c1': 'alpha', 'a2': '4', 'b2': 'd', 'c2': 'B', 'spi': 'True'},
       'c/4 = 3/d = alpha/B')


def test_spi_rejects_a_wrong_chain(reg):
    no(reg, 'linear_system_spi_proportionality',
       {'a1': '1', 'b1': '2', 'c1': '3', 'a2': '2', 'b2': '4', 'c2': '6', 'spi': 'True'},
       '1/2 = 2/4 = 3/7')
    ok(reg, 'linear_system_spi_proportionality',
       {'a1': '1', 'b1': '2', 'c1': '3', 'a2': '2', 'b2': '4', 'c2': '6', 'spi': 'True'},
       '1/2 = 2/4 = 3/6')


def test_spi_homogeneous_system_is_now_expressible(reg):
    """REPAIR. x + y = 0, 2x + 2y = 0 is SPI with c1 = c2 = 0, which the ratio
    chain cannot express -- the old conditions claimed SPI forced the
    denominators nonzero, which is false."""
    c = {'a1': '1', 'b1': '1', 'c1': '0', 'a2': '2', 'b2': '2', 'c2': '0', 'spi': 'True'}
    ok(reg, 'linear_system_spi_proportionality', c, '1*2 = 2*1')
    no(reg, 'linear_system_spi_proportionality', c, '1*2 = 2*3')


def test_spi_zero_leading_column(reg):
    """0x + y = 1, 0x + 2y = 2 is SPI with a2 = 0."""
    c = {'a1': '0', 'b1': '1', 'c1': '1', 'a2': '0', 'b2': '2', 'c2': '2', 'spi': 'True'}
    ok(reg, 'linear_system_spi_proportionality', c, '1*2 = 2*1')


def test_spi_needs_the_flag(reg):
    no(reg, 'linear_system_spi_proportionality',
       {'a1': '1', 'b1': '2', 'c1': '3', 'a2': '2', 'b2': '4', 'c2': '6'},
       '1/2 = 2/4 = 3/6')


# ═══════════════════════════════════════════════════════════════════
# R2  power_of_a_point
# ═══════════════════════════════════════════════════════════════════

def test_power_of_a_point_saved_step(reg):
    ok(reg, 'power_of_a_point', {'distance': 'd', 'radius': 'r', 'power': '4'},
       'd**2 - r**2 = 4')


def test_power_of_a_point_rejects_the_vacuous_claim(reg):
    """REGRESSION: `1 = 1` passed on d = 5, r = 3, p = 16."""
    no(reg, 'power_of_a_point', {'distance': '5', 'radius': '3', 'power': '16'}, '1 = 1')
    ok(reg, 'power_of_a_point', {'distance': '5', 'radius': '3', 'power': '16'},
       '16 = 5**2 - 3**2')


def test_power_of_a_point_rejects_the_sign_escape(reg):
    """REGRESSION: `99 = 5**2 - 3**2` passed with power = 99, because the body
    accepted `diff + target == 0` as well as `diff - target == 0`."""
    no(reg, 'power_of_a_point', {'distance': '5', 'radius': '3', 'power': '99'},
       '99 = 5**2 - 3**2')


def test_power_of_a_point_interior_point_is_negative(reg):
    """The signed convention the conditions now state."""
    ok(reg, 'power_of_a_point', {'distance': '2', 'radius': '3', 'power': '-5'},
       'p = 2**2 - 3**2')
    no(reg, 'power_of_a_point', {'distance': '2', 'radius': '3', 'power': '5'},
       'p = 2**2 - 3**2')


# ═══════════════════════════════════════════════════════════════════
# R3  triangle_area_base_height
# ═══════════════════════════════════════════════════════════════════

TRIANGLE_SAVED = {
    'A': '(-sqrt(2)/2, 0)', 'B': '(5*sqrt(2), 0)', 'C': '(4*sqrt(2)/3, 11/3)',
    'base_side': 'AB', 'base': '11*sqrt(2)/2', 'height': '11/3',
}


def test_triangle_area_saved_step(reg):
    ok(reg, 'triangle_area_base_height', TRIANGLE_SAVED, 'area = 121*sqrt(2)/12')
    no(reg, 'triangle_area_base_height', TRIANGLE_SAVED, 'area = 121*sqrt(2)/6')


def test_triangle_area_checks_perpendicularity_when_it_can(reg):
    """REPAIR: the height must be the distance from the opposite vertex to the
    LINE containing the base. With the configuration supplied, a height that is
    merely some other length is now refused."""
    bad = dict(TRIANGLE_SAVED, height='5')
    no(reg, 'triangle_area_base_height', bad, 'area = 55*sqrt(2)/4')


def test_triangle_area_without_coordinates(reg):
    """The TMUA-shaped use, where no configuration is supplied."""
    ok(reg, 'triangle_area_base_height', {'base': 'AC1', 'height': 'h'}, 'area1 = AC1*h/2')
    no(reg, 'triangle_area_base_height', {'base': 'AC1', 'height': 'h'}, 'area1 = AC1*h')


# ═══════════════════════════════════════════════════════════════════
# R5 / R6  renames and aliases
# ═══════════════════════════════════════════════════════════════════

def test_tangency_rename_keeps_the_old_id_resolving(reg):
    assert 'circle_centre_from_tangency_point' in reg['known_theorems']
    assert 'tangent_point_is_perpendicular_foot' not in reg['known_theorems']
    survivor, note = verifier.resolve_theorem_alias(
        'tangent_point_is_perpendicular_foot', reg['known_theorems'])
    assert survivor == 'circle_centre_from_tangency_point', note


def test_section_formula_dangling_id_now_resolves(reg):
    """The single ERROR in the brazil corpus."""
    survivor, note = verifier.resolve_theorem_alias(
        'section_formula_internal_division', reg['known_theorems'])
    assert survivor == 'section_formula_2d', note


def test_section_formula_true_and_false(reg):
    c = {'Ax': '0', 'Ay': '0', 'Bx': '4', 'By': '0', 'Px': 'Px', 'Py': 'Py',
         'm': '1', 'n': '3', 'division_type': 'internal'}
    ok(reg, 'section_formula_2d', c, 'Px = 1 , Py = 0')
    no(reg, 'section_formula_2d', c, 'Px = 2 , Py = 0')


def test_section_formula_rejects_the_vacuous_claim(reg):
    """REGRESSION: `1 = 1, 2 = 2` passed when P was numeric and consistent."""
    c = {'Ax': '0', 'Ay': '0', 'Bx': '4', 'By': '0', 'Px': '1', 'Py': '0',
         'm': '1', 'n': '3', 'division_type': 'internal'}
    no(reg, 'section_formula_2d', c, '1 = 1, 2 = 2')


SECTION_SAVED = {
    'Ax': '0', 'Ay': 'y_A', 'Bx': 'x_B', 'By': '0', 'Px': 'x', 'Py': 'y',
    'm': '7', 'n': '3', 'internal': 'True',
}


def test_section_formula_displaced_form(reg):
    """The saved step writes the vector reading P - A = t*(B - A), which is what
    the conclusion states; before this audit it landed as ERROR."""
    ok(reg, 'section_formula_internal_division', SECTION_SAVED,
       'x - 0 = (7/10)*(x_B - 0), y - y_A = (7/10)*(0 - y_A)')
    no(reg, 'section_formula_2d', SECTION_SAVED,
       'x - 0 = (8/10)*(x_B - 0), y - y_A = (7/10)*(0 - y_A)')


def test_section_formula_external_needs_m_ne_n(reg):
    no(reg, 'section_formula_2d',
       {'Ax': '0', 'Ay': '0', 'Bx': '4', 'By': '0', 'Px': 'Px', 'Py': 'Py',
        'm': '1', 'n': '1', 'division_type': 'external'},
       'Px = 1 , Py = 0')


# ═══════════════════════════════════════════════════════════════════
# R7  theoretical_probability_formula
# ═══════════════════════════════════════════════════════════════════

def test_theoretical_probability_saved_shape(reg):
    ok(reg, 'theoretical_probability_formula', {'favorable': '3', 'total': '5'}, 'P_W1 = 3/5')
    no(reg, 'theoretical_probability_formula', {'favorable': '3', 'total': '5'}, 'P_W1 = 4/5')


def test_theoretical_probability_handles_symbolic_counts(reg):
    """REPAIR: sympy.Rational raised on these, so the step landed as ERROR."""
    ok(reg, 'theoretical_probability_formula', {'favorable': 'k', 'total': 'n'}, 'P = k/n')
    no(reg, 'theoretical_probability_formula', {'favorable': 'k', 'total': 'n'}, 'P = n/k')


def test_theoretical_probability_rejects_impossible_counts(reg):
    no(reg, 'theoretical_probability_formula', {'favorable': '7', 'total': '5'}, 'P = 7/5')


# ═══════════════════════════════════════════════════════════════════
# V3  am_gm_inequality
# ═══════════════════════════════════════════════════════════════════

def test_am_gm_saved_step_now_passes(reg):
    """REGRESSION: the only saved use FAILED with `left side must be a + b`,
    because conditions and claim were parsed with different assumptions."""
    c = {'a': 'tan(x)**2', 'b': 'cot(x)**2', 'real_symbols': 'x'}
    ok(reg, 'am_gm_inequality', c, 'tan(x)**2 + cot(x)**2 >= 2')
    no(reg, 'am_gm_inequality', c, 'tan(x)**2 + cot(x)**2 >= 3')


def test_am_gm_requires_nonnegativity(reg):
    no(reg, 'am_gm_inequality', {'a': 'u', 'b': 'v'}, 'u + v >= 2*sqrt(u*v)')
    ok(reg, 'am_gm_inequality', {'a': 'u**2', 'b': 'v**2'}, 'u**2 + v**2 >= 2*sqrt(u**2*v**2)')


# ═══════════════════════════════════════════════════════════════════
# Whole-registry invariants
# ═══════════════════════════════════════════════════════════════════

def test_counts_and_no_orphans(reg):
    th = reg['known_theorems']
    assert len(th) == 59, 'expected 62 -> 59, got %d' % len(th)
    assert len(reg['types']) == 22
    for tid, entry in th.items():
        for rec in entry.get('absorbed', []) or []:
            assert rec['theorem_id'] not in th, \
                '%s claims to absorb %s, which still exists' % (tid, rec['theorem_id'])


def test_every_body_reads_the_claim(reg):
    """Claim-blindness is a substring check, not a judgement call."""
    for tid, entry in reg['known_theorems'].items():
        body = entry.get('verification') or ''
        assert 'conclusion_claimed' in body or 'claimed_result' in body, \
            '%s never references the claim' % tid
        assert 'NEEDS_NEW_VERIFICATION' not in body, '%s ships a sentinel body' % tid


# Bodies that still compare a claim's difference against a target difference.
# Both were EXECUTED during the audit and are falsifiable, because their target
# is never identically zero: equal_tangent_segments rejected `1 = 1`, and
# integer_factor_pair_exhaustion rejected an incomplete case list. They are
# named here so the next auditor knows they were looked at, not missed.
ZERO_TARGET_ALLOWED = {'integer_factor_pair_exhaustion', 'equal_tangent_segments'}


def test_no_new_body_compares_differences_against_a_target_difference(reg):
    """The zero-target trap, as a mechanical check so it cannot come back."""
    import re
    pat = re.compile(r'(diff\s*[-+]\s*target|target\s*-\s*diff)')
    offenders = []
    for tid, entry in reg['known_theorems'].items():
        code = '\n'.join(ln for ln in (entry.get('verification') or '').splitlines()
                         if not ln.strip().startswith('#'))
        if pat.search(code):
            offenders.append(tid)
    assert set(offenders) <= ZERO_TARGET_ALLOWED, \
        'unexpected zero-target bodies: %s' % sorted(set(offenders) - ZERO_TARGET_ALLOWED)


def test_the_allowed_zero_target_bodies_are_still_falsifiable(reg):
    """The allowlist above is a claim about behaviour; check it."""
    no(reg, 'equal_tangent_segments',
       {'external': 'true', 'segment1': 'PA', 'segment2': 'PB'}, '1 = 1')
    ok(reg, 'equal_tangent_segments',
       {'external': 'true', 'segment1': 'PA', 'segment2': 'PB'}, 'PA = PB')
    c = {'N': '6', 'a': 'a', 'b': 'b', 'integral': 'true'}
    no(reg, 'integer_factor_pair_exhaustion', c, '[(1,6),(2,3)]')
    ok(reg, 'integer_factor_pair_exhaustion', c,
       '[(1,6),(2,3),(3,2),(6,1),(-1,-6),(-2,-3),(-3,-2),(-6,-1)]')


def _saved_steps():
    rows = []
    for root in ('type_annotations', 'annotations', 'annotations_training'):
        for sub in ('brazil_ita', 'brazil_ime'):
            for path in glob.glob(os.path.join(ROOT, root, sub, '*.json')):
                try:
                    doc = json.load(open(path, encoding='utf-8'))
                except Exception:
                    continue

                def walk(node):
                    if isinstance(node, dict):
                        inp = node.get('inputs') or {}
                        if isinstance(inp, dict) and inp.get('theorem'):
                            rows.append((path, inp))
                        for v in node.values():
                            walk(v)
                    elif isinstance(node, list):
                        for v in node:
                            walk(v)
                walk(doc)
    return rows


def test_saved_brazil_corpus(reg):
    """Blast radius. Before this audit: 126 PASS, 4 FAIL, 1 ERROR of 131.
    Nothing may land as ERROR -- that is a step that lost its verdict."""
    rows = _saved_steps()
    assert len(rows) == 131, 'expected 131 saved steps, found %d' % len(rows)
    errors, fails = [], []
    for path, inp in rows:
        claim = inp.get('conclusion_claimed', '')
        try:
            verdict, msg = verifier.verify_theorem_lookup(inp, claim, reg)
        except Exception as exc:                      # pragma: no cover
            verdict, msg = None, repr(exc)
        if verdict is None:
            errors.append((os.path.basename(path), inp['theorem'], str(msg)[:120]))
        elif verdict is False:
            fails.append((os.path.basename(path), inp['theorem'], str(msg)[:120]))
    assert not errors, 'saved steps lost their verdict:\n' + '\n'.join(map(str, errors))
    assert not fails, 'saved steps FAIL:\n' + '\n'.join(map(str, fails))
