# -*- coding: utf-8 -*-
"""Tests for the 2026-09-17 brazil_ita_ime registry audit.

Run: python pipeline/test_registry_audit_brazil.py

Two halves, and both must be green.

1. A TRUE and a FALSE instance for every verification body the audit authored.
   `registry_audit.md` makes this non-optional: "the model in this seat is
   measurably the worst in the fleet at writing falsifiable verification, so
   authoring is the one thing here you should trust least about your own
   output." Each case marked THE EXPLOIT / THE BUG reproduces a claim the
   pre-audit registry actually accepted.

2. Every `apply_theorem` step saved under `type_annotations/brazil_*`, replayed
   against the edited registry. The audit renamed or merged entries that 19 of
   those 63 steps cite; none of them was edited, so all of them have to keep
   verifying through `absorbed` aliasing. Baseline before the audit was
   61 PASS / 2 ERROR.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import verifier  # noqa: E402

REGISTRY = os.path.join(ROOT, 'registries', 'brazil_ita_ime.json')


CASES = [
    # ── geometric_series_sum ────────────────────────────────────────────
    ('geometric_series_sum', 'infinite, r=1/2 a=1 -> 2',
     {'ratio': '1/2', 'first_term': '1'}, 'Sum((1/2)**k, (k, 0, oo)) = 2', 'PASS'),
    ('geometric_series_sum', 'infinite, wrong sum',
     {'ratio': '1/2', 'first_term': '1'}, 'Sum((1/2)**k, (k, 0, oo)) = 3', 'FAIL'),
    ('geometric_series_sum', 'THE EXPLOIT: wrong series on the left',
     {'ratio': '4/36', 'first_term': '1'},
     'Sum((5/36)**k, (k, 0, oo)) = 1/(1 - 4/36)', 'FAIL'),
    ('geometric_series_sum', 'saved annotation (ime_2015_16_discursiva_0007)',
     {'ratio': '4/36', 'first_term': '1'},
     'Sum((4/36)**k, (k, 0, oo)) = 1/(1 - 4/36)', 'PASS'),
    ('geometric_series_sum', 'divergent |r| >= 1 rejected',
     {'ratio': '2', 'first_term': '1'}, 'the series sums to -1', 'FAIL'),
    ('geometric_series_sum', 'finite: saved annotation a=2 r=2',
     {'first_term': '2', 'ratio': '2', 'num_terms': 'n'},
     'Sum(2**k, (k, 1, n)) = 2*(2**n - 1)/(2 - 1)', 'PASS'),
    ('geometric_series_sum', 'finite: saved annotation a=1 r=2',
     {'first_term': '1', 'ratio': '2', 'num_terms': 'n'},
     'Sum(2**(k-1), (k, 1, n)) = (1*(1 - 2**n))/(1 - 2)', 'PASS'),
    ('geometric_series_sum', 'THE EXPLOIT: zoo right-hand side',
     {'first_term': '2', 'ratio': '2', 'num_terms': 'n'},
     'Sum(2**k, (k, 1, n)) = 2*(2**n - 1)/(2 - 2)', 'FAIL'),
    ('geometric_series_sum', 'THE EXPLOIT: wrong series, right value',
     {'first_term': '2', 'ratio': '2', 'num_terms': 'n'},
     'Sum(3**k, (k, 1, n)) = 2*(2**n - 1)/(2 - 1)', 'FAIL'),
    ('geometric_series_sum', 'NEW BRANCH r = 1: sum is n*a',
     {'first_term': '7', 'ratio': '1', 'num_terms': '5'}, 'S = 35', 'PASS'),
    ('geometric_series_sum', 'r = 1 with the r != 1 closed form',
     {'first_term': '7', 'ratio': '1', 'num_terms': '5'}, 'S = 0', 'FAIL'),

    # ── probability_additivity ──────────────────────────────────────────
    ('probability_additivity', 'brazil complement (saved)',
     {'p': '2/3'}, 'P_miss1 = 1/3', 'PASS'),
    ('probability_additivity', 'brazil complement, wrong value',
     {'p': '2/3'}, 'P_miss1 = 2/3', 'FAIL'),
    ('probability_additivity', 'brazil complement, unevaluated (saved)',
     {'p': '2/5'}, 'P1 = 1 - 2/5', 'PASS'),
    ('probability_additivity', 'brazil disjoint list (saved, was ERROR)',
     {'probabilities': ['2/15', '2/5']}, 'P2 = 2/15 + 2/5', 'PASS'),
    ('probability_additivity', 'brazil disjoint list, wrong sum',
     {'probabilities': ['2/15', '2/5']}, 'P2 = 1/2', 'FAIL'),
    ('probability_additivity', 'disjoint probabilities summing past 1',
     {'probabilities': ['3/4', '3/4']}, 'P = 3/2', 'FAIL'),
    ('probability_additivity', 'JEE two-event form',
     {'prob_x': '1/2', 'prob_y': '1/3', 'prob_xy': '1/6'}, 'P(X or Y) = 2/3', 'PASS'),
    ('probability_additivity', 'JEE two-event form, wrong value',
     {'prob_x': '1/2', 'prob_y': '1/3', 'prob_xy': '1/6'}, 'P(X or Y) = 5/6', 'FAIL'),
    ('probability_additivity', 'JEE disjoint flag form',
     {'mutually_exclusive': 'True', 'event1_prob': '1/4', 'event2_prob': '1/4'},
     'P = 1/2', 'PASS'),
    ('probability_additivity', 'no disjointness assertion',
     {'event1_prob': '1/4', 'event2_prob': '1/4'}, 'P = 1/2', 'FAIL'),
    ('probability_additivity', 'one-side rule: false equation, correct right side',
     {'p': '2/5'}, '1/4 = 3/5', 'FAIL'),

    # ── common_tangent_count_by_centre_distance ─────────────────────────
    ('common_tangent_count_by_centre_distance', 'saved: external, r1=r2=5 -> d=10',
     {'r1': '5', 'r2': '5', 'tangency': 'external'}, 'side = 10', 'PASS'),
    ('common_tangent_count_by_centre_distance', 'external, wrong distance',
     {'r1': '5', 'r2': '5', 'tangency': 'external'}, 'side = 5', 'FAIL'),
    ('common_tangent_count_by_centre_distance', 'THE BUG: internal with equal radii',
     {'r1': '3', 'r2': '3', 'tangency': 'internal'}, 'd = 0', 'FAIL'),
    ('common_tangent_count_by_centre_distance', 'internal, distinct radii',
     {'r1': '5', 'r2': '3', 'tangency': 'internal'}, 'd = 2', 'PASS'),
    ('common_tangent_count_by_centre_distance', 'tangency contradicted by a supplied d',
     {'r1': '5', 'r2': '3', 'tangency': 'external', 'd': '2'}, 'd = 8', 'FAIL'),
    ('common_tangent_count_by_centre_distance', 'classification: separate -> 4',
     {'r1': '1', 'r2': '1', 'd': '5'}, 'there are four common tangents', 'PASS'),
    ('common_tangent_count_by_centre_distance', 'classification: separate, claims 2',
     {'r1': '1', 'r2': '1', 'd': '5'}, 'there are two common tangents', 'FAIL'),
    ('common_tangent_count_by_centre_distance', 'classification: intersecting -> 2',
     {'r1': '3', 'r2': '4', 'd': '5'}, '2 common tangents', 'PASS'),
    ('common_tangent_count_by_centre_distance', 'identical circles rejected',
     {'r1': '2', 'r2': '2', 'd': '0'}, '4 common tangents', 'FAIL'),

    # ── triangle_congruence_criteria ────────────────────────────────────
    ('triangle_congruence_criteria', 'saved HL contract (no criterion named)',
     {'hypotenuse1': 'sqrt(10)', 'hypotenuse2': 'sqrt(10)', 'leg1': '2', 'leg2': '2',
      'right_angle1': 'True', 'right_angle2': 'True'},
     'triangle PTO is congruent to triangle PSO', 'PASS'),
    ('triangle_congruence_criteria', 'HL with unequal legs',
     {'hypotenuse1': 'sqrt(10)', 'hypotenuse2': 'sqrt(10)', 'leg1': '2', 'leg2': '3',
      'right_angle1': 'True', 'right_angle2': 'True'},
     'the triangles are congruent', 'FAIL'),
    ('triangle_congruence_criteria', 'HL without the right angles',
     {'hypotenuse1': '5', 'hypotenuse2': '5', 'leg1': '3', 'leg2': '3',
      'criterion': 'HL'}, 'the triangles are congruent', 'FAIL'),
    ('triangle_congruence_criteria', 'SSS',
     {'criterion': 'SSS', 'side1': '3', 'side2': '3', 'sideb1': '4', 'sideb2': '4',
      'sidec1': '5', 'sidec2': '5'}, 'the triangles are congruent', 'PASS'),
    ('triangle_congruence_criteria', 'SSS with a mismatched side',
     {'criterion': 'SSS', 'side1': '3', 'side2': '3', 'sideb1': '4', 'sideb2': '9',
      'sidec1': '5', 'sidec2': '5'}, 'the triangles are congruent', 'FAIL'),
    ('triangle_congruence_criteria', 'SSA is refused',
     {'criterion': 'SSA', 'side1': '3', 'side2': '3', 'sideb1': '4', 'sideb2': '4',
      'anglea1': 'pi/6', 'anglea2': 'pi/6'}, 'the triangles are congruent', 'FAIL'),
    ('triangle_congruence_criteria', 'AAA is refused',
     {'criterion': 'AAA', 'anglea1': 'pi/6', 'anglea2': 'pi/6', 'angleb1': 'pi/3',
      'angleb2': 'pi/3', 'anglec1': 'pi/2', 'anglec2': 'pi/2'},
     'the triangles are congruent', 'FAIL'),
    ('triangle_congruence_criteria', 'SAS with too few parts',
     {'criterion': 'SAS', 'side1': '3', 'side2': '3'},
     'the triangles are congruent', 'FAIL'),

    # ── regular_polygon_metrics ─────────────────────────────────────────
    ('regular_polygon_metrics', 'saved: n=8 symbol mode, a/(l/2) = tan(3pi/8)',
     {'n': '8', 'apothem': 'a_8', 'side': 'l_8'}, 'a_8/(l_8/2) = tan(3*pi/8)', 'PASS'),
    ('regular_polygon_metrics', 'n=8 symbol mode, wrong ratio',
     {'n': '8', 'apothem': 'a_8', 'side': 'l_8'}, 'a_8/(l_8/2) = tan(pi/8)', 'FAIL'),
    ('regular_polygon_metrics', 'THE NESTED-RADICAL TRAP: n=5 symbol mode',
     {'n': '5', 'apothem': 'ap', 'side': 'sd'}, 'ap = (sd/2)/tan(pi/5)', 'PASS'),
    ('regular_polygon_metrics', 'n=5 symbol mode, wrong',
     {'n': '5', 'apothem': 'ap', 'side': 'sd'}, 'ap = (sd/2)*tan(pi/5)', 'FAIL'),
    ('regular_polygon_metrics', 'n=6 circumradius -> side (value mode)',
     {'n': '6', 'circumradius': '10', 'quantity': 'side'}, 'side = 10', 'PASS'),
    ('regular_polygon_metrics', 'n=6 circumradius -> side, wrong',
     {'n': '6', 'circumradius': '10', 'quantity': 'side'}, 'side = 5', 'FAIL'),
    ('regular_polygon_metrics', 'n=4 side -> area (value mode)',
     {'n': '4', 'side': '3', 'quantity': 'area'}, 'area = 9', 'PASS'),
    ('regular_polygon_metrics', 'n=4 side -> area, wrong',
     {'n': '4', 'side': '3', 'quantity': 'area'}, 'area = 12', 'FAIL'),
    ('regular_polygon_metrics', 'n=6 side -> perimeter',
     {'n': '6', 'side': '2', 'quantity': 'perimeter'}, 'perimeter = 12', 'PASS'),
    ('regular_polygon_metrics', 'n = 2 refused',
     {'n': '2', 'side': '2', 'quantity': 'perimeter'}, 'perimeter = 4', 'FAIL'),

    # ── regular_tetrahedron_metrics ─────────────────────────────────────
    ('regular_tetrahedron_metrics', 'saved: height (quantity from the claim)',
     {'edge': 'x'}, 'height = x*sqrt(6)/3', 'PASS'),
    ('regular_tetrahedron_metrics', 'height, wrong',
     {'edge': 'x'}, 'height = x*sqrt(6)/4', 'FAIL'),
    ('regular_tetrahedron_metrics', 'volume',
     {'edge': 'a', 'quantity': 'volume'}, 'V = a**3*sqrt(2)/12', 'PASS'),
    ('regular_tetrahedron_metrics', 'volume, wrong',
     {'edge': 'a', 'quantity': 'volume'}, 'V = a**3*sqrt(2)/6', 'FAIL'),
    ('regular_tetrahedron_metrics', 'circumradius',
     {'edge': 'a', 'quantity': 'circumradius'}, 'R = a*sqrt(6)/4', 'PASS'),
    ('regular_tetrahedron_metrics', 'circumradius, wrong',
     {'edge': 'a', 'quantity': 'circumradius'}, 'R = a*sqrt(6)/3', 'FAIL'),
    ('regular_tetrahedron_metrics', 'inradius',
     {'edge': 'a', 'quantity': 'inradius'}, 'r = a*sqrt(6)/12', 'PASS'),
    ('regular_tetrahedron_metrics', 'inradius, wrong',
     {'edge': 'a', 'quantity': 'inradius'}, 'r = a*sqrt(6)/4', 'FAIL'),
    ('regular_tetrahedron_metrics', 'face area',
     {'edge': 'a', 'quantity': 'face_area'}, 'A = a**2*sqrt(3)/4', 'PASS'),
    ('regular_tetrahedron_metrics', 'face area, wrong',
     {'edge': 'a', 'quantity': 'face_area'}, 'A = a**2*sqrt(3)', 'FAIL'),
    ('regular_tetrahedron_metrics', 'negative edge refused',
     {'edge': '-2', 'quantity': 'volume'}, 'V = -2*sqrt(2)/3', 'FAIL'),

    # ── law_of_sines ────────────────────────────────────────────────────
    ('law_of_sines', 'THE CLAIM-BLINDNESS: nonsense claim on valid data',
     {'side1': '1', 'angle1': 'pi/6', 'side2': '2', 'angle2': 'pi/2'}, '1 = 99', 'FAIL'),
    ('law_of_sines', 'true ratio relation',
     {'side1': '1', 'angle1': 'pi/6', 'side2': '2', 'angle2': 'pi/2'},
     '1/sin(pi/6) = 2/sin(pi/2)', 'PASS'),
    ('law_of_sines', 'true cross-multiplied relation',
     {'side1': '1', 'angle1': 'pi/6', 'side2': '2', 'angle2': 'pi/2'},
     '1*sin(pi/2) = 2*sin(pi/6)', 'PASS'),
    ('law_of_sines', 'data not from one triangle',
     {'side1': '1', 'angle1': 'pi/6', 'side2': '5', 'angle2': 'pi/2'},
     '1/sin(pi/6) = 5/sin(pi/2)', 'FAIL'),
    ('law_of_sines', 'tmua saved contract (claimed_relation, symbolic side)',
     {'side1': 'p', 'angle1': 'pi/6', 'side2': '2', 'angle2': 'pi/2',
      'claimed_relation': 'p/sin(pi/6) = 2/sin(pi/2)'},
     'p/sin(pi/6) = 2/sin(pi/2)', 'PASS'),
    ('law_of_sines', 'circumdiameter form',
     {'side1': '1', 'angle1': 'pi/6', 'side2': '2', 'angle2': 'pi/2', 'circumradius': '1'},
     '1/sin(pi/6) = 2*1', 'PASS'),
    ('law_of_sines', 'wrong circumradius',
     {'side1': '1', 'angle1': 'pi/6', 'side2': '2', 'angle2': 'pi/2', 'circumradius': '3'},
     '1/sin(pi/6) = 2', 'FAIL'),
    ('law_of_sines', 'solving for an unknown side',
     {'side1': '1', 'angle1': 'pi/6', 'side2': '2', 'angle2': 'pi/2',
      'unknown_angle': 'pi/3'}, 'b = sqrt(3)', 'PASS'),
    ('law_of_sines', 'solving for an unknown side, wrong',
     {'side1': '1', 'angle1': 'pi/6', 'side2': '2', 'angle2': 'pi/2',
      'unknown_angle': 'pi/3'}, 'b = 2', 'FAIL'),

    # ── cyclic_quadrilateral_opposite_angles_supplementary ──────────────
    ('cyclic_quadrilateral_opposite_angles_supplementary', 'saved: pi/2 + pi/2 -> cyclic',
     {'angle1': 'pi/2', 'angle2': 'pi/2'},
     'quadrilateral ABCD is cyclic (inscribable in a circle)', 'PASS'),
    ('cyclic_quadrilateral_opposite_angles_supplementary', 'CONCLUDING FROM IGNORANCE',
     {'angle1': 'A', 'angle2': 'B'}, 'the quadrilateral is not cyclic', 'FAIL'),
    ('cyclic_quadrilateral_opposite_angles_supplementary', 'symbolic but supplementary',
     {'angle1': 'theta', 'angle2': 'pi - theta'}, 'the quadrilateral is cyclic', 'PASS'),
    ('cyclic_quadrilateral_opposite_angles_supplementary', 'numeric, not supplementary',
     {'angle1': 'pi/3', 'angle2': 'pi/3'}, 'the quadrilateral is cyclic', 'FAIL'),
    ('cyclic_quadrilateral_opposite_angles_supplementary', 'numeric, correctly denied',
     {'angle1': 'pi/3', 'angle2': 'pi/3'}, 'the quadrilateral is not cyclic', 'PASS'),
    ('cyclic_quadrilateral_opposite_angles_supplementary', 'reverse: cyclic -> sum',
     {'angle1': 'alpha', 'angle2': 'beta', 'is_cyclic': 'True'},
     'alpha + beta = pi', 'PASS'),

    # ── angles_in_same_segment_equal ────────────────────────────────────
    ('angles_in_same_segment_equal', 'saved annotation',
     {'chord': 'BC', 'same_segment': 'True', 'angle_BDC': 'bet', 'angle_BAC': 'bet'},
     'angle_BDC = angle_BAC', 'PASS'),
    ('angles_in_same_segment_equal', 'CONTRADICTORY DATA',
     {'chord': 'BC', 'same_segment': 'True', 'angle1': '40', 'angle2': '55'},
     'angle1 = angle2', 'FAIL'),
    ('angles_in_same_segment_equal', 'consistent numeric data',
     {'chord': 'BC', 'same_segment': 'True', 'angle1': '40', 'angle2': '40'},
     'angle1 = angle2', 'PASS'),
    ('angles_in_same_segment_equal', 'same-segment hypothesis withheld',
     {'chord': 'BC', 'same_segment': 'False', 'angle1': '40', 'angle2': '40'},
     'angle1 = angle2', 'FAIL'),

    # ── triangle_side_angle_inequality ──────────────────────────────────
    ('triangle_side_angle_inequality', 'saved (via the absorbed alias)',
     {'sides': 'sqrt(5), 2*sqrt(5), 5'},
     'the smallest angle theta is opposite sqrt(5)', 'PASS'),
    ('triangle_side_angle_inequality', 'smallest claimed of the largest side',
     {'sides': 'sqrt(5), 2*sqrt(5), 5'}, 'the smallest angle is opposite 5', 'FAIL'),
    ('triangle_side_angle_inequality', 'largest',
     {'sides': '3, 4, 5'}, 'the largest angle is opposite 5', 'PASS'),
    ('triangle_side_angle_inequality', 'NEW: the general ordering',
     {'sides': '3, 4, 5'},
     'the angle opposite 4 is greater than the angle opposite 3', 'PASS'),
    ('triangle_side_angle_inequality', 'general ordering, reversed',
     {'sides': '3, 4, 5'},
     'the angle opposite 3 is greater than the angle opposite 4', 'FAIL'),
    ('triangle_side_angle_inequality', 'degenerate triangle',
     {'sides': '1, 2, 3'}, 'the largest angle is opposite 3', 'FAIL'),

    # ── quadratic_extremum ──────────────────────────────────────────────
    ('quadratic_extremum', 'saved annotation',
     {'expr': 'a - 4*x**2/a', 'var': 'x', 'a': '-4/a', 'b': '0', 'c': 'a',
      'positive_symbols': 'a'}, 'max = a at x = 0', 'PASS'),
    ('quadratic_extremum', 'UNDECIDABLE SIGN, claims max',
     {'expr': 'k*x**2', 'var': 'x', 'a': 'k', 'b': '0', 'c': '0'},
     'max = 0 at x = 0', 'FAIL'),
    ('quadratic_extremum', 'UNDECIDABLE SIGN, claims min',
     {'expr': 'k*x**2', 'var': 'x', 'a': 'k', 'b': '0', 'c': '0'},
     'min = 0 at x = 0', 'FAIL'),
    ('quadratic_extremum', 'a > 0 -> minimum',
     {'expr': '2*x**2 - 4*x + 5', 'var': 'x', 'a': '2', 'b': '-4', 'c': '5'},
     'min = 3 at x = 1', 'PASS'),
    ('quadratic_extremum', 'a > 0 claimed as a maximum',
     {'expr': '2*x**2 - 4*x + 5', 'var': 'x', 'a': '2', 'b': '-4', 'c': '5'},
     'max = 3 at x = 1', 'FAIL'),
    ('quadratic_extremum', 'right kind, wrong value',
     {'expr': '2*x**2 - 4*x + 5', 'var': 'x', 'a': '2', 'b': '-4', 'c': '5'},
     'min = 4 at x = 1', 'FAIL'),
    ('quadratic_extremum', 'right kind and value, wrong location',
     {'expr': '2*x**2 - 4*x + 5', 'var': 'x', 'a': '2', 'b': '-4', 'c': '5'},
     'min = 3 at x = 2', 'FAIL'),
]


def run_cases(registry, verbose=False):
    """(failures, total) over the authored true/false pairs."""
    failures = 0
    for tid, label, conditions, claim, expect in CASES:
        inputs = {'theorem': tid, 'conditions': conditions, 'conclusion_claimed': claim}
        ok, msg = verifier.verify_theorem_lookup(inputs, claim, registry)
        got = {True: 'PASS', False: 'FAIL', None: 'ERROR'}[ok]
        if got != expect:
            failures += 1
            print('  XX [%-5s] want %-5s | %s :: %s' % (got, expect, tid, label))
            print('       claim: %s' % (claim,))
            print('       msg  : %s' % (str(msg)[:300],))
        elif verbose:
            print('  ok [%-5s] %s :: %s' % (got, tid, label))
    return failures, len(CASES)


def run_corpus(registry, verbose=False):
    """(non_pass, total, redirects) over every saved brazil apply_theorem step."""
    non_pass, total, redirects = 0, 0, 0
    for path in sorted(glob.glob(os.path.join(ROOT, 'type_annotations', 'brazil_*', '*.json'))):
        ann = json.load(open(path, encoding='utf-8'))
        pid = ann.get('problem_id', os.path.basename(path))
        for step in ann.get('solution_steps', []) or []:
            if step.get('type_id') != 'apply_theorem':
                continue
            total += 1
            inputs = step.get('inputs') or {}
            ok, msg = verifier.verify_theorem_lookup(inputs, step.get('claimed_result'), registry)
            if ok is not True:
                non_pass += 1
                got = {False: 'FAIL', None: 'ERROR'}.get(ok, str(ok))
                print('  XX [%-5s] %s (%s)' % (got, inputs.get('theorem'), pid))
                print('       msg: %s' % (str(msg)[:300],))
            else:
                if msg:
                    redirects += 1
                    if verbose:
                        print('  ok (aliased) %s (%s): %s' % (inputs.get('theorem'), pid, msg))
                elif verbose:
                    print('  ok %s (%s)' % (inputs.get('theorem'), pid))
    return non_pass, total, redirects


def main(registry=None, verbose=False):
    registry = registry or json.load(open(REGISTRY, encoding='utf-8'))

    print('1. authored verification bodies (true/false pairs)')
    case_failures, case_total = run_cases(registry, verbose)
    print('   %d/%d as expected' % (case_total - case_failures, case_total))

    print('2. saved brazil annotations replayed')
    non_pass, total, redirects = run_corpus(registry, verbose)
    print('   %d/%d PASS (%d verified through an absorbed alias)'
          % (total - non_pass, total, redirects))

    ok = case_failures == 0 and non_pass == 0
    print('\n%s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(verbose='-v' in sys.argv))
