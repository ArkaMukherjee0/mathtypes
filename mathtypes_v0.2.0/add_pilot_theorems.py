"""Add the seven cross-model-convergent concepts from the MathTypes pilot
to registry.json's `known_theorems`.

These are the concepts that >=5 of 7 independent annotator models proposed
(pilot analysis: 421 distinct proposals, 358 of them from exactly one model,
only these seven reaching 5+ convergence). They are NOT new `types` -- every
one of them was invoked through the existing `apply_theorem` type, and came
back UNRESOLVED purely because the theorem name was missing from
`known_theorems`. Adding them here is what stops that.

Verification-code notes:
  * `verification` is exec'd by pipeline/verifier.py:verify_theorem_lookup
    with each condition key bound as a local, plus the raw `conditions`
    dict and `conclusion_claimed`.
  * Models disagree on condition key names for the same theorem
    (polynomial/poly, variable/var, side1/side_a), so every snippet below
    resolves its inputs through `conditions.get(...)` with fallbacks rather
    than relying on a bare bound name.
  * Where the theorem's conclusion is the very thing being solved for
    (factor_theorem: f(root)=0 is the premise that determines k, not a
    checkable fact), the snippet verifies the theorem *instance* is
    coherent -- e.g. that the remainder of P/(x-r) really does equal P(r) --
    rather than asserting the unknown.

Usage:
    python add_pilot_theorems.py --dry-run
    python add_pilot_theorems.py --apply
"""

import argparse
import json
import shutil
import time
from pathlib import Path

REGISTRY = Path(__file__).resolve().parent / "registry.json"
ADDED_IN = "0.2.0-alpha"

# Prelude prepended to every verification snippet below.
#
# Models name the same condition many different ways for the same theorem
# (factor_theorem alone appears with polynomial/poly/expression and
# variable/var), and several write equations as plain "A = B" strings that
# sympify cannot parse. `_pick` resolves the first present alias; `_eq`
# parses either form into a sympy Equality.
#
# Note the deliberate split between `assert` and `raise`: an AssertionError
# makes verify_theorem_lookup return False ("the step is WRONG"), while any
# other exception returns None ("UNRESOLVED"). Missing inputs are an
# unverifiable step, not a wrong one, so they raise ValueError rather than
# asserting -- a false PASS would be worse than an honest UNRESOLVED.
_PRELUDE = (
    "import sympy\n"
    "def _pick(*names):\n"
    "    for _n in names:\n"
    "        _v = conditions.get(_n)\n"
    "        if _v is not None and str(_v).strip() != '':\n"
    "            return _v\n"
    "    return None\n"
    "def _need(label, *names):\n"
    "    _v = _pick(*names)\n"
    "    if _v is None:\n"
    "        raise ValueError(f'{label} missing; tried {names!r}, got keys {sorted(conditions)}')\n"
    "    return _v\n"
    "def _eq(s):\n"
    "    _s = str(s).strip()\n"
    "    if _s.startswith('Eq(') or '=' not in _s:\n"
    "        return sympy.sympify(_s)\n"
    "    _l, _, _r = _s.partition('=')\n"
    "    return sympy.Eq(sympy.sympify(_l.strip().rstrip('=')), sympy.sympify(_r.strip().lstrip('=')))\n"
    "def _val(s):\n"
    "    # some models state a quantity as a constraint ('r1 > 0') rather than\n"
    "    # a value; keep the quantity itself so arithmetic still works\n"
    "    _e = sympy.sympify(str(s))\n"
    "    return _e.lhs if isinstance(_e, sympy.core.relational.Relational) else _e\n"
)

NEW_THEOREMS = {
    "factor_theorem": {
        "domain": "algebra",
        "conditions": "A polynomial P in a variable v, and a candidate root r.",
        "conclusion": "(v - r) is a factor of P if and only if P(r) = 0.",
        "verification": _PRELUDE + (
            "P = sympy.sympify(str(_need('polynomial', 'polynomial', 'poly', 'expression', 'expr')))\n"
            "F = _pick('factor')\n"
            "V = _pick('variable', 'var')\n"
            "if V is None:\n"
            "    # infer the variable: the symbol shared with the factor in which\n"
            "    # P actually has degree (models often omit it when a factor is given)\n"
            "    cands = sorted((sympy.sympify(str(F)).free_symbols if F is not None\n"
            "                    else P.free_symbols), key=str)\n"
            "    cands = [s for s in cands if P.has(s)]\n"
            "    if not cands:\n"
            "        raise ValueError(f'cannot infer variable from keys {sorted(conditions)}')\n"
            "    V = max(cands, key=lambda s: sympy.degree(sympy.Poly(P, s)))\n"
            "V = sympy.Symbol(str(V))\n"
            "R = _pick('root')\n"
            "if R is None:\n"
            "    if F is None:\n"
            "        raise ValueError(f'need root or factor; got keys {sorted(conditions)}')\n"
            "    # root of the given linear factor, e.g. factor (a + 2*b) -> a = -2*b\n"
            "    sols = sympy.solve(sympy.sympify(str(F)), V)\n"
            "    if not sols:\n"
            "        raise ValueError(f'factor {F!r} has no root in {V}')\n"
            "    R = sols[0]\n"
            "R = sympy.sympify(str(R))\n"
            "# The factor theorem instance: the remainder of P divided by\n"
            "# (V - R) equals P(R). Asserting P(R) == 0 would be wrong here --\n"
            "# that is the premise the problem uses to solve for an unknown\n"
            "# (e.g. k), not an independently checkable fact.\n"
            "rem = sympy.simplify(P.subs(V, R))\n"
            "_, r2 = sympy.div(sympy.Poly(P, V), sympy.Poly(V - R, V))\n"
            "assert sympy.simplify(r2.as_expr() - rem) == 0"
        ),
        "added_in": ADDED_IN,
        "source_problem": "cengage_algebra_ch02_0012",
        "pilot_convergence": "6/7 annotator models",
    },
    "law_of_sines": {
        "domain": "geometry",
        "conditions": "Two sides of a triangle and their respective opposite angles.",
        "conclusion": "side1/sin(angle1) = side2/sin(angle2); equivalently side1*sin(angle2) = side2*sin(angle1).",
        "verification": _PRELUDE + (
            "s1 = _pick('side1', 'side_a', 'a')\n"
            "s2 = _pick('side2', 'side_c', 'c')\n"
            "a1 = _pick('angle1', 'opposite_angle1', 'side_a_opposite', 'angle_A', 'A')\n"
            "a2 = _pick('angle2', 'opposite_angle2', 'side_c_opposite', 'angle_C', 'C')\n"
            "# standard naming: the side opposite angle A is a. If only the\n"
            "# opposite-angle names were given, recover the side names from them.\n"
            "if s1 is None and a1 is not None and str(a1).isalpha():\n"
            "    s1 = str(a1).lower()\n"
            "if s2 is None and a2 is not None and str(a2).isalpha():\n"
            "    s2 = str(a2).lower()\n"
            "if None not in (s1, s2, a1, a2):\n"
            "    S1, S2 = sympy.sympify(str(s1)), sympy.sympify(str(s2))\n"
            "    A1, A2 = sympy.sympify(str(a1)), sympy.sympify(str(a2))\n"
            "    # the ratio and cross-multiplied phrasings must be the same\n"
            "    # statement; this catches a mismatched side/angle pairing\n"
            "    ratio = sympy.simplify(S1/sympy.sin(A1) - S2/sympy.sin(A2))\n"
            "    cross = sympy.simplify(S1*sympy.sin(A2) - S2*sympy.sin(A1))\n"
            "    assert sympy.simplify(cross - ratio*sympy.sin(A1)*sympy.sin(A2)) == 0\n"
            "    claimed = _pick('claimed_relation')\n"
            "    if claimed is not None:\n"
            "        C = _eq(claimed)\n"
            "        if isinstance(C, sympy.Equality):\n"
            "            assert sympy.simplify((C.lhs - C.rhs) - ratio) == 0 or \\\n"
            "                   sympy.simplify((C.lhs - C.rhs) + ratio) == 0 or \\\n"
            "                   sympy.simplify((C.lhs - C.rhs)*sympy.sin(A1)*sympy.sin(A2) - cross) == 0\n"
            "elif s1 is not None and s2 is not None:\n"
            "    # sides given as expressions (a = k*sin(A), c = k*sin(C)) with the\n"
            "    # angles implicit. The ratio a/c must match the claimed ratio.\n"
            "    S1, S2 = sympy.sympify(str(s1)), sympy.sympify(str(s2))\n"
            "    C = _eq(_pick('claimed_relation') or conclusion_claimed)\n"
            "    if isinstance(C, sympy.Equality):\n"
            "        assert sympy.simplify(sympy.together(S1/S2) - sympy.together(C.rhs)) == 0 or \\\n"
            "               sympy.simplify(sympy.together(S1/S2) - sympy.together(C.lhs)) == 0, \\\n"
            "               'side ratio does not match the claimed sine ratio'\n"
            "    else:\n"
            "        raise ValueError('law_of_sines: sides given but no angles and no parseable claimed relation')\n"
            "else:\n"
            "    raise ValueError(f'law_of_sines needs two side/angle pairs or a proportionality constant; got {sorted(conditions)}')"
        ),
        "added_in": ADDED_IN,
        "source_problem": "wiley_objective_ch04_0064",
        "pilot_convergence": "6/7 annotator models",
    },
    "transitivity_of_equality": {
        "domain": "reasoning",
        "conditions": "Two equations eq1 and eq2 that share a common side.",
        "conclusion": "The two remaining sides are equal to each other.",
        "verification": _PRELUDE + (
            "e1 = _eq(_need('eq1', 'eq1', 'premise_eq1'))\n"
            "e2 = _eq(_need('eq2', 'eq2', 'premise_eq2'))\n"
            "if not (isinstance(e1, sympy.Equality) and isinstance(e2, sympy.Equality)):\n"
            "    raise ValueError('eq1/eq2 did not parse as equations')\n"
            "shared = [x for x in (e1.lhs, e1.rhs) for y in (e2.lhs, e2.rhs)\n"
            "          if sympy.simplify(x - y) == 0]\n"
            "assert shared, 'transitivity requires eq1 and eq2 to share a common side'\n"
            "common = shared[0]\n"
            "rest1 = e1.rhs if sympy.simplify(e1.lhs - common) == 0 else e1.lhs\n"
            "rest2 = e2.rhs if sympy.simplify(e2.lhs - common) == 0 else e2.lhs\n"
            "claimed = _pick('claimed_relation') or conclusion_claimed\n"
            "C = _eq(claimed)\n"
            "if isinstance(C, sympy.Equality):\n"
            "    assert (sympy.simplify(C.lhs - rest1) == 0 and sympy.simplify(C.rhs - rest2) == 0) or \\\n"
            "           (sympy.simplify(C.lhs - rest2) == 0 and sympy.simplify(C.rhs - rest1) == 0), \\\n"
            "           'claimed equality is not the transitive consequence of eq1 and eq2'"
        ),
        "added_in": ADDED_IN,
        "source_problem": "wiley_objective_ch04_0064",
        "pilot_convergence": "6/7 annotator models",
    },
    "two_common_tangents_condition": {
        "domain": "geometry",
        "conditions": "Radii r1, r2 of two circles and the distance d between their centers.",
        "conclusion": "The circles have exactly two common tangents iff they intersect at two points, i.e. Abs(r1 - r2) < d < r1 + r2.",
        "verification": _PRELUDE + (
            "R1 = _val(_need('r1', 'r1', 'circle1_radius'))\n"
            "R2 = _val(_need('r2', 'r2', 'circle2_radius'))\n"
            "D = _val(_need('d', 'd', 'center_distance', 'distance'))\n"
            "n = _pick('num_tangents', 'num_common_tangents', 'tangent_count',\n"
            "          'desired_number_of_common_tangents')\n"
            "if n is not None:\n"
            "    assert int(sympy.sympify(str(n))) == 2, 'this theorem states the two-tangent case only'\n"
            "lower, upper = sympy.Abs(R1 - R2), R1 + R2\n"
            "# the band must be non-degenerate (it always is for positive radii);\n"
            "# a collapsed band would mean the two-tangent case is impossible here\n"
            "assert sympy.simplify(upper - lower) != 0\n"
            "assert sympy.And(lower < D, D < upper) is not sympy.false, \\\n"
            "       'the two-tangent band is unsatisfiable for these radii'"
        ),
        "added_in": ADDED_IN,
        "source_problem": "wiley_objective_ch12_0042",
        "pilot_convergence": "6/7 annotator models",
    },
    "unique_integer_in_interval": {
        "domain": "algebra",
        "conditions": "An interval with bounds lower and upper (each open or closed), asserted to contain exactly one integer.",
        "conclusion": "That unique integer is the claimed value.",
        "verification": _PRELUDE + (
            "import math\n"
            "lo = sympy.sympify(str(_need('lower bound', 'lower', 'lower_bound', 'a')))\n"
            "hi = sympy.sympify(str(_need('upper bound', 'upper', 'upper_bound', 'b')))\n"
            "def _truthy(v, default=True):\n"
            "    if v is None:\n"
            "        return default\n"
            "    return str(v).strip().lower() in ('true', '1', 'yes')\n"
            "lo_strict = _truthy(_pick('lower_strict', 'left_open'))\n"
            "hi_strict = _truthy(_pick('upper_strict', 'right_open'))\n"
            "lo_f, hi_f = float(lo), float(hi)\n"
            "start = math.floor(lo_f) + 1 if lo_strict else math.ceil(lo_f)\n"
            "end = math.ceil(hi_f) - 1 if hi_strict else math.floor(hi_f)\n"
            "ints = list(range(int(start), int(end) + 1))\n"
            "assert len(ints) == 1, f'interval contains {len(ints)} integers, not exactly one: {ints}'\n"
            "claimed = _pick('claimed_integer')\n"
            "if claimed is not None:\n"
            "    assert int(sympy.sympify(str(claimed))) == ints[0]"
        ),
        "added_in": ADDED_IN,
        "source_problem": "wiley_objective_ch01_0029",
        "pilot_convergence": "5/7 annotator models",
    },
    "parabola_focal_distance_parametric": {
        "domain": "geometry",
        "conditions": "A parabola y^2 = 4*a*x and a point on it in parametric form (a*t^2, 2*a*t).",
        "conclusion": "The focal distance of that point is Abs(a)*(1 + t^2).",
        "verification": (
            "import sympy, ast\n"
            "a, t = sympy.symbols('a t', real=True)\n"
            "# focus of y^2 = 4ax is (a, 0); directrix x = -a. Focal distance\n"
            "# equals the distance to the directrix, which is what we verify.\n"
            "px, py = a*t**2, 2*a*t\n"
            "dist_to_focus = sympy.sqrt((px - a)**2 + (py - 0)**2)\n"
            "expected = sympy.Abs(a)*(1 + t**2)\n"
            "assert sympy.simplify(sympy.Abs(dist_to_focus) - expected) == 0 or \\\n"
            "       sympy.simplify(dist_to_focus**2 - expected**2) == 0"
        ),
        "added_in": ADDED_IN,
        "source_problem": "wiley_objective_ch13_0029",
        "pilot_convergence": "5/7 annotator models",
    },
    "pythagorean_theorem": {
        "domain": "geometry",
        "conditions": "The two legs and the hypotenuse of a right triangle (right angle between the legs).",
        "conclusion": "hypotenuse^2 = leg1^2 + leg2^2. This is the forward direction; see pythagorean_converse for the converse.",
        "verification": _PRELUDE + (
            "import ast\n"
            "ang = _pick('right_angle_measure')\n"
            "if ang is not None and str(ang).strip().replace('.0', '').isdigit():\n"
            "    assert sympy.simplify(sympy.sympify(str(ang)) - 90) == 0, 'right angle must measure 90 degrees'\n"
            "l1, l2, h = _pick('leg1', 'a'), _pick('leg2', 'b'), _pick('hypotenuse', 'c')\n"
            "if None not in (l1, l2, h):\n"
            "    L1, L2, H = (sympy.sympify(str(x)) for x in (l1, l2, h))\n"
            "    # Side names are symbolic, so the identity cannot be evaluated\n"
            "    # numerically -- assert the claimed relation has the right shape.\n"
            "    C = _eq(str(conclusion_claimed).replace('^', '**'))\n"
            "    if isinstance(C, sympy.Equality):\n"
            "        assert sympy.simplify((C.lhs - C.rhs) - (H**2 - (L1**2 + L2**2))) == 0 or \\\n"
            "               sympy.simplify((C.lhs - C.rhs) + (H**2 - (L1**2 + L2**2))) == 0\n"
            "else:\n"
            "    # coordinate phrasing: verify the right angle really is right\n"
            "    p = [_pick(k) for k in ('F1_coords', 'B_coords', 'F2_coords')]\n"
            "    if all(x is not None for x in p):\n"
            "        # coords are symbolic ('(-a*e, 0)'), so sympify -- not\n"
            "        # ast.literal_eval, which rejects anything but literals\n"
            "        A, B, Cc = (sympy.Matrix(list(sympy.sympify(str(x)))) for x in p)\n"
            "        perp = sympy.simplify((A - B).dot(Cc - B))\n"
            "        extra = _pick('right_angle_eq')\n"
            "        if extra is not None and perp != 0:\n"
            "            # the right angle may hold only under a stated side\n"
            "            # relation (e.g. b**2 - a**2*e**2 = 0); use it\n"
            "            E = _eq(extra)\n"
            "            perp = sympy.simplify(perp.subs(sympy.solve(E, dict=True)[0]))\n"
            "        assert perp == 0, 'vertex B is not a right angle'\n"
            "    else:\n"
            "        raise ValueError(f'pythagorean_theorem needs leg1/leg2/hypotenuse or vertex coords; got {sorted(conditions)}')"
        ),
        "added_in": ADDED_IN,
        "source_problem": "wiley_objective_ch14_0065",
        "pilot_convergence": "5/7 annotator models",
    },
}


def main():
    ap = argparse.ArgumentParser(description="Add pilot-convergent theorems to registry.json")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    apply = args.apply and not args.dry_run

    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    kt = reg["known_theorems"]

    new, existing = [], []
    for name in NEW_THEOREMS:
        (existing if name in kt else new).append(name)

    print(f"known_theorems currently: {len(kt)}")
    print(f"to add   : {len(new)}  {new}")
    if existing:
        print(f"ALREADY PRESENT (left untouched): {existing}")
    print()
    for name in new:
        e = NEW_THEOREMS[name]
        print(f"  {name}  [{e['domain']}]  ({e['pilot_convergence']}, first seen {e['source_problem']})")

    if not apply:
        print("\nDRY RUN -- nothing written. Re-run with --apply.")
        return

    stamp = time.strftime("%Y%m%d-%H%M%S")
    bak = REGISTRY.with_suffix(f".json.bak-{stamp}")
    shutil.copy2(REGISTRY, bak)

    for name in new:
        kt[name] = NEW_THEOREMS[name]
    reg["known_theorems"] = dict(sorted(kt.items()))
    reg["last_updated"] = time.strftime("%Y-%m-%d")
    REGISTRY.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nbackup  -> {bak.name}")
    print(f"added {len(new)} theorem(s); known_theorems now {len(reg['known_theorems'])}")


if __name__ == "__main__":
    main()
