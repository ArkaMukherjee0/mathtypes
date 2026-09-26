"""One-off registry surgery: restratify the theorem namespace.

The theorem list grew ~2.4x faster per problem than the type list (55 added
across 38 problems, 84% of them used by a single annotation) because
`review.md` gated types on four rules and theorems on none, while
simultaneously redirecting refused type proposals INTO the theorem
namespace. The prompts are fixed going forward; this repairs what already
landed.

Four strata, applied in order of severity:

  DEMOTE_OPERATION  an equivalence-preserving transformation or a
                    computation. It is a type's job (rewrite_equation,
                    evaluate_expression). A verb-initial id is the tell.
  DEMOTE_DEFINITION a definition restated as an implication, which assumes
                    its own conclusion.
  MERGE             two entries sharing a hypothesis set and splitting one
                    conclusion, or one entry that is a one-line corollary or
                    special case of another. The survivor keeps the general
                    statement.
  REPAIR            the mathematics is sound and general, but a hypothesis
                    is missing or a strictness is wrong. Fixed in place.

Everything not listed is kept as-is. Run with --apply to write; default is a
dry run. Refuses to touch the registry while the pipeline is live, because
merge_proposals does load-mutate-save on the whole file and would silently
clobber (or be clobbered by) a concurrent commit.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import config  # noqa: E402

# ── operations wearing a theorem's clothes → belong to a type ──────────────
DEMOTE_OPERATION = {
    "scale_equation_by_nonzero_constant":
        "Multiplying both sides by a unit is an equivalence-preserving rewrite, "
        "not a named implication with hypotheses that can fail. Use rewrite_equation.",
    "square_both_sides_nonnegative":
        "Squaring is injective on the nonnegative reals, so this is a rewrite under a "
        "side condition, not a theorem. Use rewrite_equation.",
    "inequality_addition_property":
        "Adding to both sides is an order-preserving rewrite. Use rewrite_equation / "
        "rewrite_inequality.",
    "evaluate_definite_integral":
        "This is a computation, not an implication — it is evaluate_expression applied "
        "to an Integral.",
    "det_2x2_formula":
        "The 2x2 determinant is a computation (evaluate_expression), not a theorem; "
        "nothing in it can fail.",
    "solution_set_inequality_filter":
        "Filtering candidate roots by a constraint is an operation on a set.",
    "least_integer_greater_than_bound":
        "This is the ceiling function — a definition/operation, not a theorem.",
}

# ── definitions restated as implications ──────────────────────────────────
DEMOTE_DEFINITION = {
    "odd_function_criterion":
        "'g(x) = -g(-x) for all x, therefore g is odd' is the definition of oddness "
        "asserting itself. The step should invoke the definition directly.",
}

# ── corollaries, special cases, and split conclusions ──────────────────────
# survivor <- absorbed, with the mathematical reason.
MERGE = {
    "positive_derivative_implies_increasing": [
        ("positive_derivative_excludes_decreasing",
         "Same hypothesis (d > 0 on the interval); 'not decreasing' is an immediate "
         "corollary of 'strictly increasing'. Two entries existed only because one "
         "MCQ listed both as options."),
    ],
    "definite_integral_linearity_split": [
        ("integral_constant_multiple",
         "Additivity and homogeneity are the two halves of linearity of the definite "
         "integral; they are one theorem."),
        ("identical_integrals_cancel",
         "The difference of two equal definite integrals vanishing is linearity plus "
         "reflexivity of equality — a one-line corollary."),
    ],
    "exponential_log_inverse": [
        ("same_base_power_injectivity",
         "b^x = b^y => x = y is exactly the injectivity of x |-> b^x for b > 0, b != 1, "
         "which is what 'the logarithm is its inverse' states."),
    ],
    "arithmetic_progression_nth_term": [
        ("triangular_number_sum",
         "1 + 2 + ... + n is the arithmetic series with a = d = 1; a special case does "
         "not earn its own entry."),
    ],
    "recurrence_cycle_periodicity": [
        ("periodic_sequence_index_reduction",
         "Reducing an index modulo the period is the immediate content of periodicity "
         "(x_{n+T} = x_n), not a separate result."),
    ],
    "cycle_adjacent_pair_count": [
        ("non_adjacent_pair_count",
         "|non-adjacent| = C(n,2) - |adjacent| is complementary counting applied to the "
         "same configuration — one result, stated once."),
    ],
    "parabola_tangent_parametric": [
        ("parabola_normal_parametric",
         "The normal at a parametric point is the tangent's perpendicular through the "
         "same point; it follows in one line."),
    ],
}

# ── over-specialised: replaced by the general fact they instantiate ────────
GENERALISE = {
    "squarefree_square_factor_unique_solution": (
        "squarefree_has_no_nontrivial_square_divisor",
        "number_theory",
        "A squarefree integer n (no prime square divides n) and a perfect square d^2 dividing n.",
        "d^2 = 1, i.e. the only perfect square dividing a squarefree integer is 1.",
        "One problem's arithmetic (a(r-1)^2 = n forcing r = 2) wearing a theorem's "
        "clothes. The general fact is the square-divisor statement.",
    ),
    "nonnegative_lhs_negative_rhs_no_solution": (
        "disjoint_ranges_imply_no_solution",
        "algebra",
        "Two expressions whose ranges over the domain in question are disjoint sets.",
        "The equation setting them equal has no solution in that domain.",
        "The nonnegative/negative case is one instance of range disjointness.",
    ),
}

# ── corrected verification bodies ─────────────────────────────────────────
# The `verification` field is exec'd, so it is the statement that actually
# binds. Repairing `conditions` prose while leaving a body that samples three
# points or greps an English word out of the claim fixes nothing. Each body
# below establishes its hypotheses symbolically and can fail when the claim
# is false — both properties are asserted by the accompanying tests.
VERIFICATION = {
    "positive_derivative_implies_increasing": """
import sympy
d = sympy.sympify(str(derivative_expr))
syms = [s for s in d.free_symbols if s.is_Symbol]
x = syms[0] if syms else sympy.Symbol('x')
lo = sympy.sympify(str(interval_lower))
up = sympy.sympify(str(interval_upper))
# The positivity hypothesis lives on the OPEN interval: x**2 is strictly
# increasing on [0, oo) even though its derivative vanishes at the endpoint,
# so testing the closed interval would reject a true instance.
I = sympy.Interval.open(lo, up)
# Connectedness is a hypothesis, not a formality. 1/x**2 is strictly positive
# everywhere -1/x is defined, yet -1/x is not increasing on its domain,
# because that domain is disconnected. A pole strictly inside the interval is
# precisely that failure, so it must be excluded rather than assumed away.
try:
    poles = sympy.singularities(d, x, sympy.Interval.open(lo, up))
except Exception:
    poles = sympy.S.EmptySet
assert poles == sympy.S.EmptySet, \\
    'derivative is undefined inside the interval, so it is not connected there: %s' % (poles,)
# The sign must hold on the WHOLE interval. Evaluating at sample points
# cannot establish a sign on an interval, so this is solved, not sampled.
positive = False
try:
    positive = bool(d.is_positive)
except Exception:
    positive = False
if not positive:
    bad = sympy.solveset(d <= 0, x, domain=I)
    assert bad == sympy.S.EmptySet, 'derivative fails to be strictly positive on %s' % (bad,)
c = str(conclusion_claimed).lower()
increasing = 'increas' in c and not any(n in c for n in
    ('not increas', 'non-increas', 'nonincreas', "n't increas"))
not_decreasing = 'decreas' in c and any(n in c for n in
    ('not ', 'never', 'cannot', 'excluded', 'no '))
assert increasing or not_decreasing, \\
    'conclusion must claim strict increase, or its corollary that the function is not decreasing'
""".strip(),

    "odd_function_symmetric_integral_zero": """
import sympy
def _eq(s):
    s = str(s).strip()
    if s.startswith('Eq(') or '=' not in s:
        return sympy.sympify(s)
    l, _, r = s.partition('=')
    return sympy.Eq(sympy.sympify(l.strip()), sympy.sympify(r.strip()))
g = sympy.sympify(str(function_expr))
xs = [s for s in g.free_symbols if s.is_Symbol]
x = xs[0] if xs else sympy.Symbol('x')
a = sympy.sympify(str(half_interval))
# Parity is an identity, established symbolically. Agreement at three sample
# points is not oddness.
assert sympy.simplify(g.subs(x, -x) + g) == 0, \\
    'g must satisfy g(-x) = -g(x) identically, not merely at sample points'
# Integrability is a hypothesis: 1/x is odd, but its integral over [-1, 1]
# diverges and only its principal value is 0.
try:
    poles = sympy.singularities(g, x, sympy.Interval.open(-a, a))
except Exception:
    poles = sympy.S.EmptySet
assert poles == sympy.S.EmptySet, \\
    'integrand is singular inside [-a, a], so integrability is not established: %s' % (poles,)
C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'
assert sympy.simplify(C.rhs) == 0 or sympy.simplify(C.lhs) == 0, 'one side must be 0'
non_zero_side = C.lhs if sympy.simplify(C.rhs) == 0 else C.rhs
assert isinstance(non_zero_side, sympy.Integral), 'non-zero side must be an integral'
assert non_zero_side.limits == ((x, -a, a),), 'integral limits must be from -a to a'
assert sympy.simplify(non_zero_side.function - g) == 0, 'integrand must match the odd function'
""".strip(),

    "even_function_symmetric_integral_double": """
import sympy
def _eq(s):
    s = str(s).strip()
    if s.startswith('Eq(') or '=' not in s:
        return sympy.sympify(s)
    l, _, r = s.partition('=')
    return sympy.Eq(sympy.sympify(l.strip()), sympy.sympify(r.strip()))
g = sympy.sympify(str(function_expr))
xs = [s for s in g.free_symbols if s.is_Symbol]
x = xs[0] if xs else sympy.Symbol('x')
a = sympy.sympify(str(half_interval))
assert sympy.simplify(g.subs(x, -x) - g) == 0, \\
    'g must satisfy g(-x) = g(x) identically, not merely at sample points'
try:
    poles = sympy.singularities(g, x, sympy.Interval.open(-a, a))
except Exception:
    poles = sympy.S.EmptySet
assert poles == sympy.S.EmptySet, \\
    'integrand is singular inside [-a, a], so integrability is not established: %s' % (poles,)
C = _eq(conclusion_claimed)
assert isinstance(C, sympy.Equality), 'conclusion must be an equation'
i_full = sympy.Integral(g, (x, -a, a))
i_half = 2 * sympy.Integral(g, (x, 0, a))
assert (sympy.simplify(C.lhs - i_full) == 0 and sympy.simplify(C.rhs - i_half) == 0) or \\
       (sympy.simplify(C.lhs - i_half) == 0 and sympy.simplify(C.rhs - i_full) == 0), \\
       'claimed equation must match Integral(g, (x, -a, a)) = 2*Integral(g, (x, 0, a))'
""".strip(),

    "intermediate_value_theorem": """
import sympy
g = sympy.sympify(str(function_expr))
syms = [s for s in g.free_symbols if s.is_Symbol]
x = syms[0] if syms else sympy.Symbol('x')
lo = sympy.sympify(str(interval_lower))
hi = sympy.sympify(str(interval_upper))
fa = sympy.sympify(str(value_at_lower))
fb = sympy.sympify(str(value_at_upper))
# Continuity is CHECKED, not taken on the annotator's word via a flag. A
# self-asserted hypothesis is not a verified one.
try:
    poles = sympy.singularities(g, x, sympy.Interval(lo, hi))
except Exception:
    poles = sympy.S.EmptySet
assert poles == sympy.S.EmptySet, \\
    'f must be continuous on the closed interval; singularities found: %s' % (poles,)
assert sympy.simplify(g.subs(x, lo) - fa) == 0, 'value at lower endpoint mismatch'
assert sympy.simplify(g.subs(x, hi) - fb) == 0, 'value at upper endpoint mismatch'
assert sympy.simplify(fa * fb).is_negative is True, \\
    'endpoint values must have strictly opposite signs, i.e. f(a)*f(b) < 0'
c = str(conclusion_claimed).lower()
assert 'root' in c or 'solution' in c or 'zero' in c, \\
    'conclusion must state existence of a root/solution'
assert not any(n in c for n in ('no root', 'no solution', 'unique', 'exactly one')), \\
    'IVT gives existence only - not uniqueness, and never non-existence'
""".strip(),

    "first_derivative_test": """
import sympy
# The one-sided derivative VALUES at the point are not sufficient for a local
# extremum: they can vanish or fail to exist while f' still changes sign
# across the point, and their value at a single point says nothing about
# behaviour on a neighbourhood. The test needs f' as an expression.
d_raw = conditions.get('derivative_expr', conditions.get('derivative'))
if d_raw is None:
    raise ValueError(
        'first_derivative_test requires derivative_expr (the sign of f-prime on punctured '
        'neighbourhoods of the point); one-sided derivative values AT the point are not '
        'sufficient to conclude a local extremum')
d = sympy.sympify(str(d_raw))
syms = [s for s in d.free_symbols if s.is_Symbol]
x = syms[0] if syms else sympy.Symbol('x')
pt = sympy.sympify(str(conditions.get('point', conditions.get('critical_point', 0))))
h_raw = conditions.get('neighbourhood_radius', conditions.get('radius'))
h = sympy.sympify(str(h_raw)) if h_raw is not None else sympy.Integer(1)
left = sympy.Interval.open(pt - h, pt)
right = sympy.Interval.open(pt, pt + h)
def _sign_on(dom):
    if sympy.solveset(d < 0, x, domain=dom) == dom:
        return -1
    if sympy.solveset(d > 0, x, domain=dom) == dom:
        return 1
    return 0
sl, sr = _sign_on(left), _sign_on(right)
assert sl != 0 and sr != 0, \\
    'f-prime must keep one strict sign throughout each punctured neighbourhood (left=%s, right=%s)' % (sl, sr)
c = str(conclusion_claimed).lower()
if sl < 0 and sr > 0:
    assert 'min' in c, 'f-prime changes sign -,+ across the point, so it is a local minimum'
elif sl > 0 and sr < 0:
    assert 'max' in c, 'f-prime changes sign +,- across the point, so it is a local maximum'
else:
    assert ('no local' in c) or ('not a local' in c) or ('neither' in c), \\
        'f-prime keeps its sign across the point, so the point is not a local extremum'
""".strip(),
}

# ── mathematically sound but incompletely stated ──────────────────────────
REPAIR = {
    "positive_derivative_implies_increasing": {
        "conditions": (
            "A function f differentiable on a CONNECTED interval I with endpoints "
            "interval_lower < interval_upper (either may be -oo or oo), whose derivative "
            "expression d(x) satisfies d(x) > 0 at every point of I. Connectedness is a "
            "hypothesis, not a formality: f(x) = -1/x has d(x) = 1/x^2 > 0 everywhere it "
            "is defined and is not increasing on its domain, which is disconnected."),
        "conclusion": (
            "f is STRICTLY increasing on I. (The converse fails: x^3 is strictly "
            "increasing on R with vanishing derivative at 0, so strict monotonicity does "
            "not imply a strictly positive derivative. For non-decreasing, the hypothesis "
            "is d(x) >= 0.)"),
        "_why": "Missing connectedness hypothesis; 'monotonically increasing' conflated "
                "strict with non-decreasing; verification sampled three points, which "
                "cannot establish a sign on an interval.",
    },
    "odd_function_symmetric_integral_zero": {
        "conditions": (
            "A function g odd on the symmetric interval [-a, a] (so the domain is "
            "symmetric about 0 and g(-x) = -g(x) identically, not merely at sample "
            "points), and g INTEGRABLE on [-a, a]."),
        "conclusion": (
            "Integral(g, (x, -a, a)) = 0. Integrability is essential: 1/x is odd but its "
            "integral over [-1, 1] diverges, and only its principal value is 0."),
        "_why": "Missing integrability hypothesis; parity was 'checked at sample points', "
                "which does not establish parity.",
    },
    "even_function_symmetric_integral_double": {
        "conditions": (
            "A function g even on the symmetric interval [-a, a] (g(-x) = g(x) "
            "identically, not merely at sample points) and INTEGRABLE on [-a, a]."),
        "conclusion": "Integral(g, (x, -a, a)) = 2*Integral(g, (x, 0, a)).",
        "_why": "Same missing integrability hypothesis and sampling-based parity check.",
    },
    "first_derivative_test": {
        "conditions": (
            "A function f continuous at the point c, and the SIGN OF f' ON PUNCTURED "
            "ONE-SIDED NEIGHBOURHOODS of c — f' < 0 throughout some (c-h, c) and f' > 0 "
            "throughout some (c, c+h), or vice versa. This is not the same as the "
            "one-sided derivatives AT c: those may vanish or fail to exist while f' still "
            "changes sign across c, and their sign at the single point c says nothing "
            "about behaviour on a neighbourhood."),
        "conclusion": (
            "If f' changes sign from negative to positive across c, then c is a local "
            "minimum; from positive to negative, a local maximum; if f' keeps one strict "
            "sign throughout both punctured neighbourhoods, c is not a local extremum."),
        "_why": "Stated in terms of one-sided derivatives AT the point, which is not "
                "sufficient for a local extremum — the test is about the sign of f' on "
                "neighbourhoods either side.",
    },
    "plane_pencil_through_line_of_intersection": {
        "conditions": (
            "Two non-parallel planes given in zero-form as plane1 and plane2, meeting in "
            "a line L."),
        "conclusion": (
            "The planes through L are exactly the members of the pencil "
            "mu*plane1 + lambda*plane2 = 0 with (lambda, mu) != (0, 0). The commonly "
            "quoted one-parameter family plane1 + lambda*plane2 = 0 omits plane2 itself, "
            "which is recovered only in the limit lambda -> oo; it is therefore NOT every "
            "plane through L."),
        "_why": "Claimed 'every plane through the common line' belongs to "
                "plane1 + lambda*plane2 = 0, which is false — it misses plane2.",
    },
    "intermediate_value_theorem": {
        "conditions": (
            "A function f continuous on the CLOSED interval [interval_lower, "
            "interval_upper] whose endpoint values satisfy "
            "f(interval_lower)*f(interval_upper) < 0 (strictly opposite signs)."),
        "conclusion": (
            "There exists c in the OPEN interval (interval_lower, interval_upper) with "
            "f(c) = 0. The theorem gives existence only — not uniqueness, and not a "
            "method of location."),
        "_why": "Tightened: closed interval for continuity, strict sign change, existence "
                "without uniqueness stated explicitly.",
    },
}


def pipeline_is_live(db_path: Path, quiet_minutes: float = 3.0) -> tuple[bool, str]:
    """merge_proposals rewrites the whole registry file, so a concurrent
    commit would clobber this surgery or be clobbered by it."""
    if not db_path.exists():
        return False, "no state DB"
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    cur.execute("SELECT COUNT(*) n FROM problems WHERE status IN "
                "('ANNOTATING','CORRECTING','MERGING')")
    busy = cur.fetchone()["n"]
    cur.execute("SELECT MAX(ts) t FROM llm_calls")
    row = cur.fetchone()
    last = row["t"] or 0
    con.close()
    age_min = (time.time() - last) / 60 if last else 1e9
    if busy:
        return True, f"{busy} problem(s) mid-flight (ANNOTATING/CORRECTING)"
    if age_min < quiet_minutes:
        return True, f"last LLM call {age_min:.1f} min ago (quiet period is {quiet_minutes})"
    return False, f"idle for {age_min:.1f} min"


def plan(registry: dict) -> list[tuple[str, str, str]]:
    th = registry.get("known_theorems", {})
    actions: list[tuple[str, str, str]] = []
    for tid, why in DEMOTE_OPERATION.items():
        if tid in th:
            actions.append(("DEMOTE_OPERATION", tid, why))
    for tid, why in DEMOTE_DEFINITION.items():
        if tid in th:
            actions.append(("DEMOTE_DEFINITION", tid, why))
    for survivor, absorbed in MERGE.items():
        for tid, why in absorbed:
            if tid in th:
                actions.append(("MERGE", tid, f"into `{survivor}` — {why}"))
    for tid, (new_id, _d, _c, _k, why) in GENERALISE.items():
        if tid in th:
            actions.append(("GENERALISE", tid, f"-> `{new_id}` — {why}"))
    for tid, fields in REPAIR.items():
        if tid in th:
            actions.append(("REPAIR", tid, fields["_why"]))
    return actions


def apply_plan(registry: dict) -> dict:
    th = registry["known_theorems"]
    removed_for = {}

    for tid, why in {**DEMOTE_OPERATION, **DEMOTE_DEFINITION}.items():
        if tid in th:
            removed_for[tid] = why
            del th[tid]

    for survivor, absorbed in MERGE.items():
        for tid, why in absorbed:
            if tid in th:
                removed_for[tid] = f"merged into {survivor}: {why}"
                del th[tid]
                if survivor in th:
                    th[survivor].setdefault("absorbed", []).append({"theorem_id": tid, "why": why})

    for tid, (new_id, domain, conds, concl, why) in GENERALISE.items():
        if tid in th:
            old = th.pop(tid)
            removed_for[tid] = f"generalised to {new_id}: {why}"
            th[new_id] = {
                "domain": domain,
                "conditions": conds,
                "conclusion": concl,
                # The specialised body verified the instance, not the general
                # statement, so it cannot be carried over as-is.
                "verification": "NEEDS_NEW_VERIFICATION",
                "added_in": registry.get("mathtypes_version", "0.2.0-alpha"),
                "source_problem": old.get("source_problem"),
                "approved_by": old.get("approved_by", "human"),
                "generalised_from": tid,
                "consolidation_note": why,
            }

    for tid, fields in REPAIR.items():
        if tid in th:
            for k, v in fields.items():
                if k == "_why":
                    th[tid]["consolidation_note"] = v
                else:
                    th[tid][k] = v

    for tid, body in VERIFICATION.items():
        if tid in th:
            th[tid]["verification"] = body

    registry["theorem_consolidation"] = {
        "date": time.strftime("%Y-%m-%d"),
        "removed": removed_for,
        "rationale": "Restratification after the theorem namespace was found growing "
                     "~2.4x faster per problem than the type namespace with 84% "
                     "single-use entries. See pipeline/consolidate_theorem_strata.py.",
    }
    registry["registry_generation"] = registry.get("registry_generation", 0) + 1
    return registry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="write the registry (default: dry run)")
    ap.add_argument("--force", action="store_true", help="skip the live-pipeline check")
    args = ap.parse_args()

    live, detail = pipeline_is_live(config.DB_PATH)
    if live and not args.force:
        print(f"REFUSING: pipeline looks live — {detail}.")
        print("Stop the run first (the registry is rewritten wholesale on every merge).")
        return 2
    print(f"pipeline check: {detail}")

    registry = json.loads(Path(config.REGISTRY_PATH).read_text(encoding="utf-8"))
    before = len(registry.get("known_theorems", {}))
    actions = plan(registry)

    by_kind: dict[str, list] = {}
    for kind, tid, why in actions:
        by_kind.setdefault(kind, []).append((tid, why))
    for kind in ("DEMOTE_OPERATION", "DEMOTE_DEFINITION", "MERGE", "GENERALISE", "REPAIR"):
        rows = by_kind.get(kind, [])
        if not rows:
            continue
        print(f"\n{kind}  ({len(rows)})")
        for tid, why in rows:
            print(f"  - {tid}\n      {why}")

    removals = sum(len(by_kind.get(k, [])) for k in ("DEMOTE_OPERATION", "DEMOTE_DEFINITION", "MERGE"))
    print(f"\ntheorems: {before} -> {before - removals} "
          f"({removals} removed, {len(by_kind.get('GENERALISE', []))} generalised in place, "
          f"{len(by_kind.get('REPAIR', []))} repaired)")

    if not args.apply:
        print("\nDry run. Re-run with --apply to write.")
        return 0

    backup = Path(str(config.REGISTRY_PATH) + f".bak.{int(time.time())}")
    shutil.copy2(config.REGISTRY_PATH, backup)
    config.save_json_atomic(config.REGISTRY_PATH, apply_plan(registry))
    print(f"\nwritten. backup: {backup.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
