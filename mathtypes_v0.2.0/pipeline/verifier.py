"""
MathTypes Verifier (Registry-Driven)

Reads type definitions and theorem definitions from registry.json
and builds verification functions dynamically.

Verification strategies (verify.method field in registry):
  - sympy_solve, sympy_subs, sympy_subs_eval, check_equivalence,
    sympy_factor, sympy_poly_coeffs, sympy_coeff, sympy_equivalence,
    dict_match, verify_equation_substitution, verify_slope_and_intercept,
    verify_multiple_choice, theorem_lookup, none

Usage:
    python verifier.py <annotation.json> --verbose
    python verifier.py --batch <dir>
"""

import json
import sys
import re
import random
import math
import argparse
from pathlib import Path

import sympy
from sympy import (symbols, sympify, Eq, solve, Poly, Rational, Abs,
                   simplify, expand, factor, powsimp, Symbol, pi,
                   cos, sin, tan, sqrt, Integral, Function, oo)
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                         implicit_multiplication_application)

REGISTRY_PATH = str(Path(__file__).resolve().parent.parent / "registry.json")
TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)


# ═══════════════════════════════════════════════════════════════════
# EXPRESSION PARSING
# ═══════════════════════════════════════════════════════════════════

# symbols/functions that should be available during parsing
PARSE_LOCALS = {
    'pi': pi, 'oo': oo, 'inf': oo,
    'Eq': Eq, 'Integral': Integral,
    'cos': cos, 'sin': sin, 'tan': tan, 'sqrt': sqrt,
    'I': symbols('I'),  # common variable name in integrals
}


def safe_parse(expr_str):
    """Parse a string into a SymPy expression.
    
    Handles:
      - Eq(...) expressions (returns SymPy Equality)
      - Integral(...) expressions
      - Standard algebraic expressions
      - Rational numbers like "1/7"
      - "x = 5" assignment format (returns the value)
      - Dict strings (returned as-is)
    """
    if expr_str is None:
        return None
    expr_str = str(expr_str).strip()

    if not expr_str:
        return None

    # dict strings — return as-is for separate handling
    if expr_str.startswith('{') and expr_str.endswith('}'):
        return expr_str

    # natural-language conclusions (e.g. "parallel to x-axis", "no real
    # roots") — multi-word, no digits, every token alphabetic. Left to the
    # general parser below, sympify's implicit multiplication turns each
    # word into its own symbol and multiplies them together, producing
    # meaningless algebra that can never string-compare equal to the
    # original phrase. Theorem verification code that does
    # `assert claimed_result == "parallel to x-axis"` needs the raw string.
    if (not expr_str.startswith('Eq(') and 'Integral(' not in expr_str):
        tokens = expr_str.split()
        if (len(tokens) >= 2 and not any(ch.isdigit() for ch in expr_str)
                and all(t.replace('-', '').replace('_', '').isalpha() for t in tokens)):
            return expr_str

    # Eq(...) or Integral(...) — parse via sympify with local namespace
    # DO NOT split on '=' for these
    if expr_str.startswith('Eq(') or 'Integral(' in expr_str:
        try:
            return sympify(expr_str, locals=PARSE_LOCALS)
        except Exception:
            try:
                return parse_expr(expr_str, local_dict=PARSE_LOCALS,
                                  transformations=TRANSFORMATIONS)
            except Exception:
                return expr_str

    # "x = 5" assignment format — return just the value
    # but NOT for complex expressions with multiple = signs or Eq
    if '=' in expr_str and '==' not in expr_str and '>=' not in expr_str and '<=' not in expr_str:
        parts = expr_str.split('=', 1)
        if len(parts) == 2:
            lhs = parts[0].strip()
            rhs = parts[1].strip()
            # only use this shortcut for simple "var = value" patterns
            # not for things like "2*x + 3 = 7"
            if lhs.isidentifier() or (len(lhs) <= 3 and lhs.replace('_', '').isalnum()):
                try:
                    return sympify(rhs, locals=PARSE_LOCALS)
                except Exception:
                    pass

    # pure fraction like "1/7", "-3/4"
    if '/' in expr_str and all(c.isdigit() or c in '/-. ' for c in expr_str):
        try:
            return Rational(expr_str.strip())
        except Exception:
            pass

    # general parsing
    try:
        return parse_expr(expr_str, local_dict=PARSE_LOCALS,
                          transformations=TRANSFORMATIONS)
    except Exception:
        try:
            return sympify(expr_str, locals=PARSE_LOCALS)
        except Exception:
            return expr_str


def find_input_expr(inputs, *field_names):
    """Find the main expression/equation from inputs, trying multiple field names.
    
    Returns the raw string value from the first matching field.
    Falls back to the first non-dict, non-trivial input value.
    """
    # try explicit field names first
    for name in field_names:
        val = inputs.get(name)
        if val is not None and str(val).strip():
            return str(val)

    # fallback: try common field names
    for name in ('expr', 'expression', 'equation', 'eq', 'eq1',
                 'lhs', 'formula', 'input'):
        val = inputs.get(name)
        if val is not None and str(val).strip():
            return str(val)

    # last resort: first non-trivial string value
    for key, val in inputs.items():
        val_str = str(val).strip()
        if val_str and not val_str.startswith('{') and key not in ('target_form', 'var', 'solve_for'):
            return val_str

    return ''


def parse_assignments(assignments_input):
    """Parse assignment dict from various formats."""
    if isinstance(assignments_input, dict):
        result = {}
        for k, v in assignments_input.items():
            sym = symbols(str(k))
            val = safe_parse(str(v))
            result[sym] = val
        return result
    elif isinstance(assignments_input, str):
        try:
            d = json.loads(assignments_input.replace("'", '"'))
            return parse_assignments(d)
        except Exception:
            return {}
    return {}


def parse_choices(choices_input):
    """Parse MCQ choices from various formats."""
    if isinstance(choices_input, dict):
        return choices_input
    elif isinstance(choices_input, str):
        try:
            return json.loads(choices_input.replace("'", '"'))
        except Exception:
            return {}
    return {}


def parse_conditions(conditions_input):
    """Parse theorem conditions from various formats."""
    if isinstance(conditions_input, dict):
        return conditions_input
    elif isinstance(conditions_input, str):
        try:
            return json.loads(conditions_input.replace("'", '"'))
        except Exception:
            return {}
    return {}


# ═══════════════════════════════════════════════════════════════════
# EQUIVALENCE CHECKING (shared utility)
# ═══════════════════════════════════════════════════════════════════

def check_symbolic_equivalence(expr_a, expr_b):
    """Check if two SymPy objects are equivalent using multiple strategies.
    
    Handles: expressions, Eq objects, and mixed types.
    Returns (True/False, detail_or_None)
    """
    if expr_a is None or expr_b is None:
        return False, "One or both expressions could not be parsed"

    # if both are strings that failed to parse, do string comparison
    if isinstance(expr_a, str) and isinstance(expr_b, str):
        if expr_a.strip() == expr_b.strip():
            return True, None
        return False, f"String comparison failed: '{expr_a}' vs '{expr_b}'"

    # if one is string and other is SymPy, parsing failed
    if isinstance(expr_a, str) or isinstance(expr_b, str):
        # try numerical sampling as last resort
        return _numerical_check_mixed(expr_a, expr_b)

    # both are Eq objects — compare lhs and rhs separately
    if isinstance(expr_a, Eq) and isinstance(expr_b, Eq):
        # Strategy 1: direct lhs==lhs, rhs==rhs
        lhs_ok, _ = check_symbolic_equivalence(expr_a.lhs, expr_b.lhs)
        rhs_ok, _ = check_symbolic_equivalence(expr_a.rhs, expr_b.rhs)
        if lhs_ok and rhs_ok:
            return True, None

        # Strategy 2: swapped sides (commutativity of Eq)
        lhs_ok2, _ = check_symbolic_equivalence(expr_a.lhs, expr_b.rhs)
        rhs_ok2, _ = check_symbolic_equivalence(expr_a.rhs, expr_b.lhs)
        if lhs_ok2 and rhs_ok2:
            return True, None

        # Strategy 3: scalar multiple (e.g., 2*I=6 ↔ I=3)
        # Convert to lhs-rhs form and check if one is a constant multiple of the other
        try:
            diff_a = expr_a.lhs - expr_a.rhs
            diff_b = expr_b.lhs - expr_b.rhs
            ratio = simplify(diff_a / diff_b)
            # ratio must be a pure number (no free symbols) and nonzero
            if ratio.is_number and ratio != 0 and not ratio.free_symbols:
                return True, None
            # also check the reverse ratio
            ratio_rev = simplify(diff_b / diff_a)
            if ratio_rev.is_number and ratio_rev != 0 and not ratio_rev.free_symbols:
                return True, None
        except (TypeError, ZeroDivisionError):
            pass

        # Strategy 4: non-constant factor (e.g. cross-multiplying or dividing
        # both sides by a variable expression, like sin(x)) — same zero set,
        # not a constant ratio, so Strategy 3 can't see it. Bounded numeric
        # check: solve one side's diff = 0 for a symbol at a few fixed values
        # of the others, confirm the other side's diff also vanishes there.
        try:
            d_a = expr_a.lhs - expr_a.rhs
            d_b = expr_b.lhs - expr_b.rhs
            if _numerical_check_equation_zero_sets(d_a, d_b):
                return True, None
        except Exception:
            pass

        return False, f"Equations differ: {expr_a} vs {expr_b}"

    # one is Eq, other is expression — can't compare directly
    if isinstance(expr_a, Eq) != isinstance(expr_b, Eq):
        return False, f"Type mismatch: {type(expr_a).__name__} vs {type(expr_b).__name__}"

    # direct structural equality first — the only strategy that works for
    # non-arithmetic containers (Tuple, FiniteSet, ...): the arithmetic
    # strategies below all raise TypeError/AttributeError on them, which get
    # silently swallowed, so without this a byte-identical Tuple(12, 8, 6)
    # vs Tuple(12, 8, 6) previously fell through to a false "not equal".
    try:
        if expr_a == expr_b:
            return True, None
    except Exception:
        pass

    # both are expressions — standard equivalence checking
    try:
        if simplify(expr_a - expr_b) == 0:
            return True, None
    except (TypeError, AttributeError):
        pass

    try:
        if expand(expr_a) == expand(expr_b):
            return True, None
    except (TypeError, AttributeError):
        pass

    try:
        if simplify(powsimp(expr_a) - powsimp(expr_b)) == 0:
            return True, None
    except (TypeError, AttributeError):
        pass

    # numerical sampling
    result, detail = _numerical_check(expr_a, expr_b)
    if result:
        return True, None

    return False, f"{expr_a} ≠ {expr_b}"


def _numerical_check(expr_a, expr_b):
    """Check equivalence by substituting numerical values.
    
    Uses multiple value ranges. Requires majority agreement — a single
    mismatch does NOT immediately reject (handles branch cut differences
    in complex-valued expressions like sqrt(cos(theta)) at theta > pi/2).
    """
    try:
        free_a = expr_a.free_symbols if hasattr(expr_a, 'free_symbols') else set()
        free_b = expr_b.free_symbols if hasattr(expr_b, 'free_symbols') else set()
        free_syms = free_a | free_b
    except Exception:
        return False, "Cannot extract free symbols"

    if not free_syms:
        # no free symbols — direct numerical comparison
        try:
            va = complex(expr_a.evalf())
            vb = complex(expr_b.evalf())
            if abs(va - vb) < 1e-8:
                return True, None
        except Exception:
            pass
        return False, "Constant expressions differ"

    random.seed(42)

    # trig-safe values FIRST (stays in first quadrant where all trig is real positive)
    # then algebraic values, then rationals
    value_sets = [
        {s: Rational(3, 10) for s in free_syms},
        {s: Rational(7, 10) for s in free_syms},
        {s: Rational(11, 10) for s in free_syms},
        {s: Rational(1, 4) for s in free_syms},
        {s: 2 for s in free_syms},
        {s: 3 for s in free_syms},
        {s: 5 for s in free_syms},
        {s: Rational(2, 3) for s in free_syms},
    ]

    matches = 0
    mismatches = 0
    errors = 0

    for test_vals in value_sets:
        try:
            va = complex(expr_a.subs(test_vals).evalf())
            vb = complex(expr_b.subs(test_vals).evalf())

            if math.isnan(va.real) or math.isnan(vb.real):
                errors += 1
                continue
            if math.isinf(va.real) or math.isinf(vb.real):
                errors += 1
                continue

            if abs(va - vb) < 1e-8:
                matches += 1
            elif (abs(va.real - vb.real) < 1e-8 and
                  abs(abs(va.imag) - abs(vb.imag)) < 1e-8 and
                  abs(va.imag) > 1e-10):
                # complex conjugates — branch cut difference, not a real mismatch
                matches += 1
            else:
                mismatches += 1
        except (ValueError, TypeError, ZeroDivisionError, OverflowError):
            errors += 1
            continue

    # decision logic: require clear majority
    if matches >= 3 and mismatches == 0:
        return True, None
    if matches >= 4 and mismatches <= 1:
        # one mismatch is likely a branch cut issue
        return True, None
    if matches >= 2 and mismatches == 0 and errors <= 2:
        return True, None
    if mismatches >= 2:
        return False, f"Numerical mismatch ({matches} match, {mismatches} mismatch, {errors} error)"

    if matches > mismatches and matches >= 2:
        return True, None

    return False, f"Numerical sampling inconclusive ({matches} match, {mismatches} mismatch, {errors} error)"


def _numerical_check_mixed(expr_a, expr_b):
    """Handle case where one side is a string (parsing failed)."""
    # if both are strings, already handled above
    # try to evaluate the sympy side and compare
    sympy_expr = expr_a if not isinstance(expr_a, str) else expr_b
    str_expr = expr_a if isinstance(expr_a, str) else expr_b

    if hasattr(sympy_expr, 'free_symbols') and not sympy_expr.free_symbols:
        try:
            val = complex(sympy_expr.evalf())
            # try parsing the string as a number
            try:
                str_val = complex(str_expr)
                if abs(val - str_val) < 1e-8:
                    return True, None
            except (ValueError, TypeError):
                pass
        except Exception:
            pass

    return False, f"Cannot compare: one side failed to parse"


def _numerical_check_equation_zero_sets(diff_a, diff_b):
    """Last-resort check for two equations related by a non-constant factor
    (cross-multiplication, dividing both sides by a variable expression) —
    the case Strategy 3's constant-ratio test in check_symbolic_equivalence
    can't see, since the ratio between the two sides is a genuine function
    of the symbols, not a number.

    Solves diff_a = 0 for one free symbol at a few fixed values of the
    others, then checks diff_b also vanishes at that point (and vice versa).
    Bounded to <=3 free symbols and a handful of sympy.solve calls to stay
    cheap — verify_runner's per-step timeout is the backstop if a
    pathological equation still slips through.
    """
    try:
        free = sorted((diff_a.free_symbols | diff_b.free_symbols), key=str)
    except Exception:
        return False
    if not free or len(free) > 3:
        return False

    test_points = [Rational(3, 10), Rational(7, 10), Rational(11, 10)]

    def _check_direction(zero_expr, other_expr, solve_sym):
        others = [s for s in free if s != solve_sym]
        matches = mismatches = 0
        for tv in test_points:
            subs_map = {s: tv for s in others}
            try:
                sols = solve(Eq(zero_expr.subs(subs_map), 0), solve_sym)
            except Exception:
                continue
            for sol in sols[:2]:
                try:
                    full_map = dict(subs_map)
                    full_map[solve_sym] = sol
                    val = complex(other_expr.subs(full_map).evalf())
                    if math.isnan(val.real) or math.isinf(val.real):
                        continue
                    if abs(val) < 1e-6:
                        matches += 1
                    else:
                        mismatches += 1
                except Exception:
                    continue
        return matches, mismatches

    solve_sym = free[0]
    m1, x1 = _check_direction(diff_a, diff_b, solve_sym)
    m2, x2 = _check_direction(diff_b, diff_a, solve_sym)
    matches, mismatches = m1 + m2, x1 + x2
    return matches >= 2 and mismatches == 0


# ═══════════════════════════════════════════════════════════════════
# VERIFICATION STRATEGIES
# Each takes (inputs, claimed_result, registry) → (True/False/None, detail)
# ═══════════════════════════════════════════════════════════════════

def verify_sympy_solve(inputs, claimed_result, registry):
    try:
        equation_str = str(inputs.get('equation', ''))
        solve_for_str = str(inputs.get('solve_for', 'x'))
        var = symbols(solve_for_str)

        if '=' in equation_str and not equation_str.startswith('Eq('):
            parts = equation_str.split('=', 1)
            lhs = safe_parse(parts[0].strip())
            rhs = safe_parse(parts[1].strip())
            if isinstance(lhs, str) or isinstance(rhs, str):
                return None, f"Cannot parse equation: {equation_str}"
            solutions = solve(Eq(lhs, rhs), var)
        else:
            expr = safe_parse(equation_str)
            if isinstance(expr, str):
                return None, f"Cannot parse equation: {equation_str}"
            if isinstance(expr, Eq):
                solutions = solve(expr, var)
            else:
                solutions = solve(expr, var)

        claimed = safe_parse(claimed_result)
        if isinstance(claimed, str):
            return None, f"Cannot parse claimed result: {claimed_result}"

        if len(solutions) == 1 and simplify(solutions[0] - claimed) == 0:
            return True, None
        for sol in solutions:
            if simplify(sol - claimed) == 0:
                return True, None
        return False, f"Expected solution(s) {solutions}, got {claimed}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_sympy_subs(inputs, claimed_result, registry):
    try:
        expr_str = find_input_expr(inputs, 'expr', 'expression')
        expr = safe_parse(expr_str)
        var = symbols(str(inputs.get('var', 'x')))
        val = safe_parse(str(inputs.get('val', '')))
        claimed = safe_parse(claimed_result)

        if isinstance(expr, str) or isinstance(claimed, str):
            return None, f"Cannot parse expression"

        result = simplify(expr.subs(var, val))
        ok, detail = check_symbolic_equivalence(result, claimed)
        if ok:
            return True, None
        return False, f"Expected {result}, got {claimed}"
    except Exception as e:
        return None, f"Verification error: {e}"


# v0.2.0-only addition (not in the frozen v0.1.0 original): substitute_subexpression's
# registered signature is {equation, old_expr, new_expr}, but it shared 'sympy_subs'
# with substitute_value, whose {expr, var, val} reader silently misparsed it —
# find_input_expr's 'equation' fallback grabbed the equation string, safe_parse's
# "x = y" assignment-form special-case then stripped it down to just the RHS, and
# old_expr/new_expr were never read at all. Every use of substitute_subexpression
# errored deterministically as a result (confirmed on wiley_objective_ch05_0009,
# 7/7 uses). This implements what the type's own (previously dispatch-inert)
# verify.code already specified.
def _parse_as_equation(s):
    """safe_parse() deliberately collapses "X = Y" to just Y (its assignment-
    value special case — right for a claimed_result like "x = 5", wrong here,
    where both sides of the equation must survive). Mirrors the manual
    split-on-'=' pattern verify_sympy_solve already uses."""
    s = s.strip()
    if s.startswith('Eq('):
        parsed = safe_parse(s)
        return parsed if isinstance(parsed, Eq) else None
    sep = '==' if '==' in s else ('=' if '=' in s else None)
    if sep:
        lhs_str, rhs_str = s.split(sep, 1)
        lhs, rhs = safe_parse(lhs_str.strip()), safe_parse(rhs_str.strip())
        if isinstance(lhs, str) or isinstance(rhs, str):
            return None
        return Eq(lhs, rhs)
    return None


def verify_chain_equations(inputs, claimed_result, registry):
    """Chain two equations that share a side: from a = b and b = c, a = c.

    The covering type for the DEMOTED `transitivity_of_equality` theorem, whose
    own conditions conceded that no hypothesis it states can fail -- transitivity
    is a property of equality, not an implication with premises to discharge.
    It reads the same `eq1`/`eq2` keys the theorem did, because
    _verify_via_demoted_type hands the demoted step's own conditions straight to
    the covering type: a type the saved steps cannot address is a hole, not a
    demotion.

    What CAN fail, and is checked: the two equations may not share a side at
    all, and the claim may relate something other than the two endpoints.
    """
    def _sides(s):
        # NOT _parse_as_equation: it builds Eq(...), which EVALUATES, so a
        # chain link whose two sides are equal as written -- '(7 + 3*sqrt(5))/2
        # + (7 - 3*sqrt(5))/2 = 7', a real saved step -- comes back as
        # BooleanTrue with no sides left to chain.
        s = str(s).replace('^', '**').strip()
        if s.startswith('Eq(') and s.endswith(')'):
            inner, depth, cut = s[3:-1], 0, None
            for i, ch in enumerate(inner):
                if ch in '([':
                    depth += 1
                elif ch in ')]':
                    depth -= 1
                elif ch == ',' and depth == 0:
                    cut = i
                    break
            if cut is None:
                return None
            l, r = inner[:cut], inner[cut + 1:]
        elif '==' in s:
            l, _sep, r = s.partition('==')
        elif '=' in s:
            l, _sep, r = s.partition('=')
        else:
            return None
        l, r = safe_parse(l.strip()), safe_parse(r.strip())
        return None if isinstance(l, str) or isinstance(r, str) else (l, r)

    def _same(a, b):
        # check_symbolic_equivalence answers True for two unrelated symbols
        # (undecidable reads as equivalent), which would make every chain
        # "close" no matter what it linked. Here the whole content of the step
        # is that the two sides really are the same expression.
        try:
            return simplify(a - b) == 0
        except Exception:
            return a == b

    try:
        e1 = _sides(inputs.get('eq1', inputs.get('equation1', '')))
        e2 = _sides(inputs.get('eq2', inputs.get('equation2', '')))
        claimed = _sides(claimed_result)
        if e1 is None or e2 is None:
            return None, "Expected an equation (\"lhs = rhs\" or Eq(...)) for both 'eq1' and 'eq2'"
        if claimed is None:
            return None, 'Expected the claimed result to be an equation'

        # All four pairings, so the two equations may be written either way round.
        for a, b, c, d in ((e1[0], e1[1], e2[0], e2[1]),
                           (e1[0], e1[1], e2[1], e2[0]),
                           (e1[1], e1[0], e2[0], e2[1]),
                           (e1[1], e1[0], e2[1], e2[0])):
            if _same(b, c):
                start, end = a, d
                break
        else:
            return False, (f'{e1[0]} = {e1[1]} and {e2[0]} = {e2[1]} share no side, '
                           f'so there is no chain to close')

        for left, right in ((start, end), (end, start)):
            if _same(claimed[0], left) and _same(claimed[1], right):
                return True, None
        return False, (f'the chain closes to {start} = {end}, not the claimed '
                       f'{claimed[0]} = {claimed[1]}')
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_sympy_subs_equation(inputs, claimed_result, registry):
    try:
        equation = _parse_as_equation(find_input_expr(inputs, 'equation'))
        old_expr = safe_parse(str(inputs.get('old_expr', '')))
        new_expr = safe_parse(str(inputs.get('new_expr', '')))
        claimed = _parse_as_equation(str(claimed_result))

        if equation is None or claimed is None:
            return None, "Expected an equation (\"lhs = rhs\") for both 'equation' and claimed_result"
        if isinstance(old_expr, str) or isinstance(new_expr, str):
            return None, "Cannot parse old_expr/new_expr"

        new_lhs = simplify(equation.lhs.subs(old_expr, new_expr))
        new_rhs = simplify(equation.rhs.subs(old_expr, new_expr))
        lhs_ok, lhs_detail = check_symbolic_equivalence(new_lhs, claimed.lhs)
        rhs_ok, rhs_detail = check_symbolic_equivalence(new_rhs, claimed.rhs)
        if lhs_ok and rhs_ok:
            return True, None
        return False, f"Expected {new_lhs} = {new_rhs}, got {claimed.lhs} = {claimed.rhs}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_sympy_subs_eval(inputs, claimed_result, registry):
    try:
        expr_str = find_input_expr(inputs, 'expr', 'expression', 'equation', 'formula')
        expr = safe_parse(expr_str)
        claimed = safe_parse(claimed_result)

        if isinstance(expr, str):
            return None, f"Cannot parse expression: {expr_str}"
        if isinstance(claimed, str):
            # try as number
            try:
                claimed = Rational(claimed)
            except Exception:
                return None, f"Cannot parse claimed result: {claimed_result}"

        assignments = parse_assignments(inputs.get('assignments', {}))

        result = expr.subs(list(assignments.items()))
        result = simplify(result)

        ok, detail = check_symbolic_equivalence(result, claimed)
        if ok:
            return True, None
        return False, f"Expected {result}, got {claimed}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_check_equivalence(inputs, claimed_result, registry):
    """The most general equivalence check. Handles expressions AND equations."""
    try:
        # find input from various field names
        expr_str = find_input_expr(inputs, 'expr', 'expression', 'equation',
                                   'eq1', 'eq2')
        expr = safe_parse(expr_str)
        claimed = safe_parse(claimed_result)

        if expr is None and claimed is None:
            return None, "Both sides failed to parse"

        ok, detail = check_symbolic_equivalence(expr, claimed)
        if ok:
            return True, None
        return False, detail
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_sympy_factor(inputs, claimed_result, registry):
    try:
        expr_str = find_input_expr(inputs, 'expr', 'expression')
        expr = safe_parse(expr_str)
        claimed = safe_parse(claimed_result)

        if isinstance(expr, str) or isinstance(claimed, str):
            return None, "Cannot parse expressions"

        if expand(claimed) == expand(expr):
            return True, None
        if factor(expr) == claimed:
            return True, None

        ok, _ = _numerical_check(expr, claimed)
        if ok:
            return True, None

        return False, f"expand({claimed}) = {expand(claimed)}, expected {expand(expr)}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_sympy_poly_coeffs(inputs, claimed_result, registry):
    try:
        equation_str = str(inputs.get('equation', ''))
        var = symbols(str(inputs.get('var', 'x')))

        if '=' in equation_str and not equation_str.startswith('Eq('):
            parts = equation_str.split('=', 1)
            lhs = safe_parse(parts[0].strip())
        else:
            lhs = safe_parse(equation_str)
            if isinstance(lhs, Eq):
                lhs = lhs.lhs

        if isinstance(lhs, str):
            return None, f"Cannot parse equation: {equation_str}"

        poly = Poly(lhs, var)
        coeffs = poly.all_coeffs()

        if isinstance(claimed_result, dict):
            claimed_values = [sympify(str(v)) for v in claimed_result.values()]
            if coeffs == claimed_values:
                return True, None
            return False, f"Expected coefficients {coeffs}, got {claimed_values}"
        return None, f"Cannot parse claimed_result as coefficient dict"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_sympy_coeff(inputs, claimed_result, registry):
    try:
        equation_str = str(inputs.get('equation', ''))
        var = symbols(str(inputs.get('var', 'x')))
        claimed = safe_parse(claimed_result)

        if isinstance(claimed, str):
            return None, f"Cannot parse claimed result"

        parsed = safe_parse(equation_str)
        if isinstance(parsed, Eq):
            coeff_lhs = parsed.lhs.coeff(var)
            coeff_rhs = parsed.rhs.coeff(var)
            if simplify(coeff_lhs - claimed) == 0 or simplify(coeff_rhs - claimed) == 0:
                return True, None
            return False, f"Coefficient of {var}: lhs={coeff_lhs}, rhs={coeff_rhs}, claimed={claimed}"
        elif isinstance(parsed, str):
            return None, f"Cannot parse equation: {equation_str}"
        else:
            coeff = parsed.coeff(var)
            if simplify(coeff - claimed) == 0:
                return True, None
            return False, f"Coefficient of {var} is {coeff}, not {claimed}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_sympy_equivalence(inputs, claimed_result, registry):
    """Check equation equivalence using lhs-rhs differencing."""
    try:
        equation_str = find_input_expr(inputs, 'equation', 'expr')
        claimed_str = str(claimed_result)

        eq_parsed = safe_parse(equation_str)
        cl_parsed = safe_parse(claimed_str)

        # if both are Eq objects, use the shared equivalence checker
        if isinstance(eq_parsed, Eq) and isinstance(cl_parsed, Eq):
            ok, detail = check_symbolic_equivalence(eq_parsed, cl_parsed)
            if ok:
                return True, None
            return False, detail

        # fallback: lhs-rhs differencing
        if isinstance(eq_parsed, Eq):
            orig_diff = eq_parsed.lhs - eq_parsed.rhs
        elif '=' in equation_str and not equation_str.startswith('Eq('):
            parts = equation_str.split('=', 1)
            orig_diff = safe_parse(parts[0].strip()) - safe_parse(parts[1].strip())
        else:
            orig_diff = eq_parsed

        if isinstance(cl_parsed, Eq):
            claimed_diff = cl_parsed.lhs - cl_parsed.rhs
        elif '=' in claimed_str and not claimed_str.startswith('Eq('):
            parts = claimed_str.split('=', 1)
            claimed_diff = safe_parse(parts[0].strip()) - safe_parse(parts[1].strip())
        else:
            claimed_diff = cl_parsed

        if simplify(orig_diff - claimed_diff) == 0 or simplify(orig_diff + claimed_diff) == 0:
            return True, None

        # Scaling both sides by a nonzero constant preserves the solution set,
        # so it is a rearrangement too -- normalising a conic by dividing
        # 12*(...) = 12 through by 12 was being rejected, which is what the
        # staged `rewrite_equation` proposal existed to work around.
        if orig_diff != 0:
            ratio = simplify(claimed_diff / orig_diff)
            if ratio.is_number and ratio != 0 and not ratio.free_symbols:
                return True, None
        return False, f"Equations not algebraically equivalent"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_dict_match(inputs, claimed_result, registry):
    try:
        result_str = str(inputs.get('result', ''))
        result = safe_parse(result_str)
        choices = parse_choices(inputs.get('choices', {}))

        for label, value in choices.items():
            parsed_value = safe_parse(str(value))
            try:
                if not isinstance(result, str) and not isinstance(parsed_value, str):
                    if simplify(result - parsed_value) == 0:
                        if str(label) == str(claimed_result):
                            return True, None
                        else:
                            return False, f"Result {result} matches {label}, not {claimed_result}"
                else:
                    if str(result).strip() == str(value).strip():
                        if str(label) == str(claimed_result):
                            return True, None
            except (TypeError, AttributeError):
                if str(result).strip() == str(value).strip():
                    if str(label) == str(claimed_result):
                        return True, None

        # string fallback on result_str
        for label, value in choices.items():
            if str(value).strip() == result_str.strip():
                if str(label) == str(claimed_result):
                    return True, None

        return False, f"Result {result} does not match any choice"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_equation_substitution(inputs, claimed_result, registry):
    try:
        equation_str = find_input_expr(inputs, 'equation')
        assignments = parse_assignments(inputs.get('assignments', {}))
        claimed_str = str(claimed_result)

        eq_parsed = safe_parse(equation_str)
        cl_parsed = safe_parse(claimed_str)

        # handle Eq objects
        if isinstance(eq_parsed, Eq):
            sub_lhs = eq_parsed.lhs.subs(list(assignments.items()))
            sub_rhs = eq_parsed.rhs.subs(list(assignments.items()))
            substituted = Eq(simplify(sub_lhs), simplify(sub_rhs))

            if isinstance(cl_parsed, Eq):
                ok, detail = check_symbolic_equivalence(substituted, cl_parsed)
                if ok:
                    return True, None
                return False, detail
            else:
                return False, f"Expected Eq result, got {type(cl_parsed).__name__}"

        # fallback: string-based = splitting
        if '=' in equation_str and not equation_str.startswith('Eq('):
            parts = equation_str.split('=', 1)
            lhs = safe_parse(parts[0].strip())
            rhs = safe_parse(parts[1].strip())
            if isinstance(lhs, str) or isinstance(rhs, str):
                return None, f"Cannot parse equation: {equation_str}"

            sub_lhs = lhs.subs(list(assignments.items()))
            sub_rhs = rhs.subs(list(assignments.items()))

            if '=' in claimed_str:
                c_parts = claimed_str.split('=', 1)
                c_lhs = safe_parse(c_parts[0].strip())
                c_rhs = safe_parse(c_parts[1].strip())
                if (simplify(sub_lhs - c_lhs) == 0 and simplify(sub_rhs - c_rhs) == 0):
                    return True, None
                return False, f"Expected {sub_lhs} = {sub_rhs}, got {c_lhs} = {c_rhs}"

        return None, f"Cannot parse equation format"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_slope_and_intercept(inputs, claimed_result, registry):
    try:
        equation_str = str(inputs.get('equation', ''))
        var = symbols(str(inputs.get('var', 'x')))

        parsed = safe_parse(equation_str)
        if isinstance(parsed, Eq):
            rhs = parsed.rhs
        elif '=' in equation_str:
            parts = equation_str.split('=', 1)
            rhs = safe_parse(parts[1].strip())
        else:
            return None, f"Cannot parse line equation"

        if isinstance(rhs, str):
            return None, f"Cannot parse right-hand side"

        slope = rhs.coeff(var)
        intercept = rhs.subs(var, 0)

        if isinstance(claimed_result, dict):
            c_slope = safe_parse(str(claimed_result.get('slope', '')))
            c_int = safe_parse(str(claimed_result.get('intercept', '')))
            if simplify(slope - c_slope) == 0 and simplify(intercept - c_int) == 0:
                return True, None
            return False, f"slope={slope}, intercept={intercept} vs claimed slope={c_slope}, intercept={c_int}"

        return None, f"Cannot parse line features"
    except Exception as e:
        return None, f"Verification error: {e}"


def resolve_theorem_alias(theorem_name, known_theorems):
    """Follow a consolidated entry's `absorbed` list to the survivor that now
    holds its mathematics. Returns (survivor_id_or_None, redirect_note).

    Registry audits MERGE entries, recording `absorbed: [{theorem_id, why}]` on
    the survivor. Saved annotations keep citing the absorbed id forever, and
    until this existed nothing read those lists: `split_registries.py` asserted
    they were what "let a stale annotation's old theorem name still resolve",
    but the lookup below was a plain dict miss. Measured on the JEE corpus at
    the time this landed, 52 saved steps cited ids that no longer existed, and
    re-verifying them returned ERROR rather than their real verdict.

    That silence also drove a treadmill: `transitivity_of_equality` was demoted
    out of the registry by the 2026-09-15 audit, kept being cited by the 31
    steps that already used it, and was re-proposed and re-merged back in.

    Chains are followed (a survivor later absorbed into another survivor), with
    the visited set guarding against a cycle in hand-edited metadata.
    """
    seen = {theorem_name}
    alias = {}
    for survivor, entry in known_theorems.items():
        for rec in entry.get('absorbed', []) or []:
            absorbed_id = rec.get('theorem_id') if isinstance(rec, dict) else rec
            if absorbed_id:
                alias[str(absorbed_id)] = survivor

    hops = []
    current = theorem_name
    while current in alias:
        current = alias[current]
        if current in seen:
            return None, (f"alias cycle following '{theorem_name}': "
                          f"{' -> '.join(hops + [current])}")
        seen.add(current)
        hops.append(current)
        if current in known_theorems:
            return current, (f"'{theorem_name}' was absorbed into "
                             f"'{current}'; verified against the survivor")
    return None, ''


def _links(rel):
    """A relational as a flat list of two-term links: `a < x < b` -> [a<x, x<b]."""
    if isinstance(rel, sympy.And):
        out = []
        for a in rel.args:
            out.extend(_links(a))
        return out
    return [rel]


_FLIP = {'<': '>', '>': '<', '<=': '>=', '>=': '<=', '==': '==', '!=': '!='}


def verify_relational_rewrite(inputs, claimed_result, registry):
    """An inequality rewritten by an order-preserving or order-reversing move.

    Covers adding the same expression to both sides and multiplying both sides
    by a nonzero constant, which is the whole content of `rewrite_inequality`
    and `scale_inequality`. The direction is the mathematics here: the relation
    survives a positive factor and must flip for a negative one, so a rewrite
    that keeps `<` after multiplying by -2 FAILS.

    `factor` / `factor_negative` are optional. When given, the factor must be
    the one actually used; when omitted the factor is recovered from the two
    relations, which is what lets one method serve both proposals.
    """
    try:
        src = _relational(inputs.get('inequality', inputs.get('relation',
                          inputs.get('equation', ''))))
        tgt = _relational(claimed_result)
        a, b = _links(src), _links(tgt)
        if len(a) != len(b):
            return False, (f"the input has {len(a)} link(s) and the claim {len(b)}; a "
                           f"rewrite does not add or drop links of a chain")

        declared = inputs.get('factor', None)
        want_neg = str(inputs.get('factor_negative', '')).strip().lower() in ('true', '1', 'yes')

        for i, (s, t) in enumerate(zip(a, b)):
            if not (isinstance(s, sympy.core.relational.Relational)
                    and isinstance(t, sympy.core.relational.Relational)):
                return None, "both the inequality and the claimed result must be relational"
            d1 = simplify(expand(s.lhs - s.rhs))
            d2 = simplify(expand(t.lhs - t.rhs))
            if d1 == 0:
                if d2 != 0:
                    return False, "the input link is trivial but the claimed one is not"
                continue
            ratio = simplify(d2 / d1)
            if ratio.free_symbols or not ratio.is_number:
                return False, (f"link {i + 1}: {t} is not {s} scaled by a constant "
                               f"(difference ratio {ratio} is not a nonzero number)")
            if ratio == 0:
                return False, f"link {i + 1}: multiplying an inequality by 0 destroys it"
            if declared is not None and str(declared).strip():
                f = safe_parse(str(declared))
                if not isinstance(f, str) and f is not None and f.is_number:
                    if simplify(ratio - f) != 0:
                        return False, (f"link {i + 1}: the stated factor is {f}, but the "
                                       f"claim scales by {ratio}")
            neg = ratio.is_negative
            if neg is None:
                return None, f"link {i + 1}: cannot decide the sign of the factor {ratio}"
            if declared is not None and str(declared).strip() and bool(neg) != want_neg:
                return False, (f"link {i + 1}: factor_negative={want_neg} but the factor "
                               f"{ratio} is {'negative' if neg else 'positive'}")
            want_op = _FLIP[s.rel_op] if neg else s.rel_op
            if t.rel_op != want_op:
                return False, (
                    f"link {i + 1}: scaling {s} by {ratio} "
                    f"{'reverses' if neg else 'preserves'} the relation, so the result "
                    f"must read '{want_op}', not '{t.rel_op}'")
        return True, None
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_relational_substitution(inputs, claimed_result, registry):
    """Replace a subexpression inside an inequality with an equal expression.

    The equation-shaped strategies cannot do this: they take an Equality as the
    substitution target and compare Equalities afterwards. Here the target is a
    Relational, the relation symbol must survive untouched, and the justifying
    equality — when the step supplies one — is checked to actually assert
    old = new rather than being taken on trust.

    An optional `solution_set` is carried through the same replacement, which
    is what `substitute_into_inequality` contributed.
    """
    try:
        src = _relational(inputs.get('inequality', inputs.get('relation', '')))
        old = safe_parse(str(inputs.get('old_expr', '')))
        new = safe_parse(str(inputs.get('new_expr', '')))
        if isinstance(old, str) or isinstance(new, str) or old is None or new is None:
            return None, "old_expr and new_expr must both parse"

        just = inputs.get('equality', inputs.get('known_equality', ''))
        if str(just).strip():
            # safe_parse reads "y = x**2" as the assignment form and hands back
            # the VALUE, so the equation parser is the one to use here
            eq = _parse_as_equation(str(just))
            if eq is None:
                return None, f"the justifying hypothesis {just!r} must be an equation"
            fwd = simplify(eq.lhs - old) == 0 and simplify(eq.rhs - new) == 0
            rev = simplify(eq.rhs - old) == 0 and simplify(eq.lhs - new) == 0
            if not (fwd or rev):
                return False, (f"the supplied equality asserts {eq.lhs} = {eq.rhs}, not "
                               f"{old} = {new}, so it does not justify this replacement")
        if not src.has(old):
            return False, f"{old} does not occur in {src}, so there is nothing to replace"

        tgt = _relational(claimed_result)
        want, got = _links(src), _links(tgt)
        if len(want) != len(got):
            return False, "substitution does not change the number of links in a chain"
        for s, t in zip(want, got):
            if s.rel_op != t.rel_op:
                return False, (f"substituting equals for equals leaves the relation "
                               f"unchanged, but '{s.rel_op}' became '{t.rel_op}'")
            for side, (a, b) in enumerate(((s.lhs, t.lhs), (s.rhs, t.rhs))):
                if simplify(a.subs(old, new) - b) != 0:
                    return False, (f"the {'left' if side == 0 else 'right'} side should "
                                   f"be {a.subs(old, new)}, got {b}")

        # the solution set, when the step carries one through the same move
        sol = inputs.get('solution_set', '')
        claimed_sol = inputs.get('transformed_solution_set',
                                 inputs.get('transformed_inequality', ''))
        if str(sol).strip() and str(claimed_sol).strip():
            s0, s1 = _relational(sol), _relational(claimed_sol)
            l0, l1 = _links(s0), _links(s1)
            if len(l0) != len(l1):
                return False, "the transformed solution set has a different number of links"
            for u, v in zip(l0, l1):
                if u.rel_op != v.rel_op or simplify(u.lhs.subs(old, new) - v.lhs) != 0 \
                        or simplify(u.rhs.subs(old, new) - v.rhs) != 0:
                    return False, (f"the solution set must undergo the SAME replacement: "
                                   f"expected {u.subs(old, new)}, got {v}")
        return True, None
    except Exception as e:
        return None, f"Verification error: {e}"


def _nonnegative_on_its_real_domain(e):
    """Is `e` nonnegative wherever it is real?

    SymPy's assumption system answers None for `sqrt(x)` with x merely real,
    because x < 0 takes it out of the reals — but on the domain where the
    expression means anything, a principal square root is nonnegative, and an
    equation containing one presupposes that domain. So fall back to a
    structural reading for the forms that are nonnegative by construction.
    Anything else stays uncertified, which is the safe direction: an
    uncertified equivalence is refused, not waved through.
    """
    if e.is_nonnegative is True:
        return True
    if e.is_number:
        return bool(e >= 0)
    if isinstance(e, (sympy.Abs, sympy.exp)):
        return True
    if isinstance(e, sympy.Pow):
        base, exp_ = e.as_base_exp()
        if exp_.is_Rational and exp_.q % 2 == 0 and exp_.p > 0:
            return True            # sqrt and other even roots: principal value
        if exp_.is_Integer and exp_.p % 2 == 0:
            return _is_real_expr(base)
    if isinstance(e, sympy.Add):
        return all(_nonnegative_on_its_real_domain(a) for a in e.args)
    if isinstance(e, sympy.Mul):
        return all(_nonnegative_on_its_real_domain(a) for a in e.args)
    return False


def _is_real_expr(e):
    return e.subs({s: Symbol(s.name, real=True) for s in e.free_symbols}).is_real is True


def _apply_f(inputs, side):
    """f applied to one side, or the side squared when no function is named."""
    f_txt = str(inputs.get('function_expr', inputs.get('function', ''))).strip()
    if not f_txt:
        return simplify(side ** 2), None
    f = safe_parse(f_txt)
    if isinstance(f, str) or f is None:
        return None, f"cannot parse function_expr {f_txt!r}"
    var_txt = str(inputs.get('var', inputs.get('variable', ''))).strip()
    if var_txt:
        v = symbols(var_txt)
    else:
        free = sorted(f.free_symbols, key=lambda s: s.name)
        if len(free) == 1:
            v = free[0]
        else:
            # The function's variable is a PLACEHOLDER, so it is the symbol that
            # does not also occur in the equation being transformed: in
            # `w**2/exp(2*x)` applied to an equation in x, that is w. Parameters
            # carried along (here x) are not the argument.
            outside = [s for s in free if not side.has(s)]
            if len(outside) != 1:
                return None, ("name the function's variable with `var`: "
                              f"{f} has free symbols {[s.name for s in free]} and more "
                              f"than one of them could be the argument")
            v = outside[0]
    return simplify(f.subs(v, side)), None


def _verify_apply_residual(inputs, residual_txt, eq):
    """The residual encoding — (f(lhs) - L)**2 + (f(rhs) - R)**2 claimed to be 0 —
    which steps written BEFORE this type existed used, because every input had
    to be a plain parseable expression.

    It cannot be verified, and saying so is the only honest answer. The
    vanishing of a sum of real squares does force each to vanish, but a
    CORRECT residual collapses to literal 0 at parse time -- SymPy evaluates
    `(x**2 - x**2)**2` to 0 before the verifier sees it -- so a right residual
    and a vacuous `0**2 + 0**2` are the same object by then. Accepting it
    would be a check that cannot fail; the type now exists, so the step can
    state the resulting equation instead.
    """
    want_l, err = _apply_f(inputs, eq.lhs)
    want_r = None
    if not err:
        want_r, err = _apply_f(inputs, eq.rhs)
    target = (f"Applying the operation to {eq.lhs} = {eq.rhs} gives {want_l} = {want_r}"
              if not err else "the resulting equation")
    return None, (
        "this step encodes its check as a vanishing residual, which predates the "
        "apply_function_to_both_sides type and cannot be verified: a correct residual "
        "collapses to literal 0 at parse time, so it is indistinguishable from a vacuous "
        f"one. Re-state the step with the resulting equation as claimed_result. {target}")


def verify_apply_to_both_sides(inputs, claimed_result, registry):
    """Apply a function to both sides of an equation: a = b  ->  f(a) = f(b).

    Needed because `rearrange_equation` checks additive equivalence, which
    squaring, exponentiating and taking reciprocals do not preserve.

    Applying f is always a valid FORWARD implication, but it is an EQUIVALENCE
    only when f is injective on the values involved. A step that claims the
    equivalence (`equivalence=true`, which is what `square_equation` was for)
    must certify it: for squaring, both sides provably nonnegative once the
    free symbols are real. Claiming equivalence without that certificate FAILS
    rather than passing quietly, because the next step will use it backwards.
    """
    try:
        eq = _parse_as_equation(find_input_expr(inputs, 'equation', 'prior_equation'))
        if eq is None:
            return None, "'equation' must be an equation of the form lhs = rhs"

        # Steps written before this type existed encode the check as a vanishing
        # residual -- (f(lhs) - new_lhs)**2 + (f(rhs) - new_rhs)**2 = 0 -- because
        # every input had to be a plain parseable expression. That is a real
        # check (a sum of real squares vanishes iff each does), but only once
        # the two squares are confirmed to be about f(lhs) and f(rhs); a residual
        # of 0**2 + 0**2 vanishes while saying nothing. So decode it rather than
        # trusting it, and refuse when the decode fails.
        residual_txt = str(inputs.get('residual', '')).strip()
        if not residual_txt and str(claimed_result).strip() in ('0', '0.0'):
            residual_txt = str(inputs.get('expr', '')).strip()
        if residual_txt:
            return _verify_apply_residual(inputs, residual_txt, eq)

        claimed = _parse_as_equation(str(claimed_result))
        if claimed is None:
            return None, "the claimed result must be an equation of the form lhs = rhs"

        # These are equations in real unknowns, and the assumption is what lets
        # Abs(x)**2 and x**2 be recognised as the same thing. Without it the
        # comparison below rejects a correct squaring.
        def _real(e):
            return e.subs({s: Symbol(s.name, real=True) for s in e.free_symbols})
        eq = Eq(_real(eq.lhs), _real(eq.rhs), evaluate=False)
        claimed = Eq(_real(claimed.lhs), _real(claimed.rhs), evaluate=False)

        f_txt = str(inputs.get('function_expr', inputs.get('function', ''))).strip()
        want_l, err = _apply_f(inputs, eq.lhs)
        if err:
            return None, err
        want_r, err = _apply_f(inputs, eq.rhs)
        if err:
            return None, err
        if simplify(want_l - claimed.lhs) != 0 or simplify(want_r - claimed.rhs) != 0:
            return False, (f"applying the operation to both sides of {eq.lhs} = {eq.rhs} "
                           f"gives {want_l} = {want_r}, not {claimed.lhs} = {claimed.rhs}")

        if str(inputs.get('equivalence', '')).strip().lower() in ('true', '1', 'yes'):
            real = lambda e: e.subs({s: Symbol(s.name, real=True) for s in e.free_symbols})
            L, R = real(eq.lhs), real(eq.rhs)
            f = safe_parse(f_txt) if f_txt else None
            v = None
            if f is not None:
                free = sorted(f.free_symbols, key=lambda s: s.name)
                var_txt = str(inputs.get('var', inputs.get('variable', ''))).strip()
                v = symbols(var_txt) if var_txt else (free[0] if len(free) == 1 else None)
            if f is None or (v is not None and simplify(f - v ** 2) == 0):
                if not (_nonnegative_on_its_real_domain(L)
                        and _nonnegative_on_its_real_domain(R)):
                    return False, (
                        "squaring is an equivalence only when both sides are provably "
                        f"nonnegative; {eq.lhs} and {eq.rhs} are not. Drop the "
                        "equivalence claim — the step still holds as an implication")
            else:
                return None, (f"this method certifies the equivalence only for squaring; "
                              f"for {f} state the step as a forward implication")
        return True, None
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_series_coefficient(inputs, claimed_result, registry):
    """The coefficient of var**degree in the expansion about 0.

    Handles what `sympy_poly_coeffs` and `sympy_coeff` cannot: unexpanded
    products, quotients and negative powers, where the coefficient is only
    defined through a truncated Laurent expansion.

    Two modes. With one expression the claimed coefficient is checked. With a
    second (`expr2`/`var2`/`degree2`) the two coefficients are compared and the
    claim is an assertion of their equality — the mode that exists because a
    congruence step states neither coefficient's value.
    """
    try:
        def coeff(e_key, v_key, d_key, default_var='x'):
            e = safe_parse(str(inputs.get(e_key, '')).replace('^', '**'))
            if isinstance(e, str) or e is None:
                return None, f"cannot parse {e_key}"
            v = symbols(str(inputs.get(v_key, default_var)))
            n_raw = safe_parse(str(inputs.get(d_key, '')))
            if n_raw is None or not getattr(n_raw, 'is_Integer', False):
                return None, f"{d_key} must be an integer"
            n = int(n_raw)
            # expand far enough past the target that the O() term cannot hide it
            s = sympy.series(e, v, 0, n + 2).removeO()
            return simplify(sympy.expand(s).coeff(v, n)), None

        c1, err = coeff('expr1' if 'expr1' in inputs else 'expr',
                        'var1' if 'var1' in inputs else 'var',
                        'degree1' if 'degree1' in inputs else 'degree')
        if err:
            return None, err

        if str(inputs.get('expr2', '')).strip():
            c2, err = coeff('expr2', 'var2', 'degree2')
            if err:
                return None, err
            if simplify(c1 - c2) != 0:
                return False, (f"the two coefficients differ: {c1} and {c2}, so the "
                               f"claimed congruence does not hold")
            low = str(claimed_result).lower()
            if any(w in low for w in ('not equal', 'differ', 'unequal', '!=')):
                return False, "the coefficients are equal; the claim says they are not"
            return True, None

        claimed = safe_parse(str(claimed_result))
        if isinstance(claimed, str) or claimed is None:
            return None, f"cannot parse the claimed coefficient {claimed_result!r}"
        if simplify(c1 - claimed) != 0:
            return False, f"the coefficient is {c1}, claimed {claimed}"
        return True, None
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_contour_integral(inputs, claimed_result, registry):
    """A contour integral over an explicitly given closed contour.

    No existing strategy performs a path integral. This one parametrises and
    integrates rather than invoking the residue theorem, so it checks the
    arithmetic the step actually claims instead of re-deriving it: the residue
    theorem itself stays in `known_theorems`, where its hypotheses can fail.

    Accepts a circle (`|z - c| = R`, `circle centre c radius R`) or an explicit
    parametrisation (`z = ...` in a parameter, with optional `t_start`/`t_end`,
    defaulting to a full turn).
    """
    try:
        z = symbols('z')
        t = symbols('t', real=True)

        # NOT safe_parse: it reads 'I' as a plain Symbol, so `1/z` around
        # |z| = 1 came out as 2*I*pi against a claimed 2*pi*I that was a
        # different expression entirely. Complex work needs the real sympify.
        def _c(txt):
            return sympify(str(txt).replace('^', '**').strip())

        expr = _c(inputs.get('expr', inputs.get('integrand', '')))

        desc = str(inputs.get('contour', inputs.get('curve', ''))).strip()
        if not desc:
            return None, "name the contour, e.g. '|z| = 2' or 'z = 1 + exp(I*t)'"

        s = desc.replace('^', '**').replace(' ', '')
        param, lo, hi = None, sympy.Integer(0), 2 * pi
        m = re.match(r'^\|z-?\(?([^|)]*)\)?\|=(.+)$', s)
        if s.startswith('|z|='):
            centre, radius = sympy.Integer(0), _c(s[4:])
            param = centre + radius * sympy.exp(sympy.I * t)
        elif m:
            centre = _c(m.group(1) or '0')
            if '|z-' in s and centre is not None:
                pass
            radius = _c(m.group(2))
            if isinstance(centre, str) or isinstance(radius, str):
                return None, f"cannot read a centre and radius from {desc!r}"
            param = centre + radius * sympy.exp(sympy.I * t)
        elif '=' in s and s.split('=', 1)[0].strip('z ') == '':
            param = _c(s.split('=', 1)[1])
            for key, default in (('t_start', lo), ('t_end', hi)):
                v = str(inputs.get(key, '')).strip()
                if v:
                    parsed = _c(v)
                    if key == 't_start':
                        lo = parsed
                    else:
                        hi = parsed
        if param is None or isinstance(param, str):
            return None, (f"unsupported contour {desc!r}; give a circle '|z - c| = R' or "
                          f"an explicit parametrisation 'z = f(t)'")

        # sympify's `t` carries no assumptions, so it is a DIFFERENT symbol from
        # the real `t` we differentiate and integrate against; without this
        # rename diff(param, t) is 0 and every explicit parametrisation
        # integrates to nothing.
        pname = str(inputs.get('parameter', 't')).strip() or 't'
        p = param.subs({x: t for x in param.free_symbols if x.name == pname})
        integrand = expr.subs(z, p) * sympy.diff(p, t)
        value = simplify(sympy.integrate(integrand, (t, lo, hi)))
        if value.has(sympy.Integral):
            return None, f"the parametrised integral did not evaluate in closed form: {value}"

        claim_txt = str(claimed_result).strip().rstrip('.')
        claimed = _c(claim_txt.rsplit('=', 1)[-1] if '=' in claim_txt else claim_txt)
        if isinstance(claimed, str) or claimed is None:
            return None, (f"cannot read a value from {claimed_result!r}; state the "
                          f"integral's value, or an equation ending in it")
        if simplify(value - claimed) != 0:
            return False, f"the contour integral is {value}, claimed {claimed}"
        return True, None
    except Exception as e:
        return None, f"Verification error: {e}"


def resolve_type_alias(type_id, types):
    """The `types` analogue of resolve_theorem_alias. Returns (survivor, note).

    The theorem side got aliasing on 2026-09-16; the type side did not, so
    `build_verifier_dispatch` kept doing a plain dict miss on type ids and
    `verify_step` reported ERROR. That made MERGE unusable in the `types`
    namespace even though prompts/registry_audit.md asks for it there too --
    merging `solve_linear` into `solve_polynomial` would have killed the 14
    saved CMI steps citing it. Added by the 2026-09-17 CMI audit, which is the
    first pass to merge a type.
    """
    seen = {type_id}
    alias = {}
    for survivor, entry in types.items():
        for rec in entry.get('absorbed', []) or []:
            absorbed_id = rec.get('type_id') if isinstance(rec, dict) else rec
            if absorbed_id:
                alias[str(absorbed_id)] = survivor

    hops = []
    current = type_id
    while current in alias:
        current = alias[current]
        if current in seen:
            return None, (f"alias cycle following '{type_id}': "
                          f"{' -> '.join(hops + [current])}")
        seen.add(current)
        hops.append(current)
        if current in types:
            return current, (f"'{type_id}' was absorbed into '{current}'; "
                             f"verified against the survivor")
    return None, ''


def verify_extremum_from_bound(inputs, claimed_result, registry):
    """Establish max/min from a universal bound plus a witness attaining it.

    Demoted out of `known_theorems` by the 2026-09-17 CMI audit: "B bounds f
    and B is attained, so max f = B" is the definition of a maximum, not a
    theorem. The theorem's body scraped values out of prose, with a
    `re.findall(r'\\b\\d+\\b')[-1]` fallback that took the last integer
    anywhere in the string. Here the quantities are parsed out of DECLARED
    relationals, never hunted for in free text, and the bound direction has to
    agree with the kind of extremum claimed -- so citing an upper bound and
    claiming a minimum fails.

    Two input shapes, so the steps written against the demoted theorem still
    verify unchanged: bound/attained_value/kind directly, or the theorem's
    upper_bound/lower_bound + attained relationals.
    """
    try:
        kind = str(inputs.get('kind', '')).strip().lower()
        direction = str(inputs.get('bound_direction', '')).strip()
        bound_raw = str(inputs.get('bound', '')).strip()
        attained_raw = str(inputs.get('attained_value', '')).strip()

        if not bound_raw:
            # the demoted theorem's shape: a relational states the bound. Which
            # side holds B depends on the orientation as written, not on the
            # key: `rank(A) <= 2` and `2 >= rank(A)` are the same upper bound.
            rel_txt = str(inputs.get('upper_bound', '')).strip()
            is_upper = bool(rel_txt)
            if not rel_txt:
                rel_txt = str(inputs.get('lower_bound', '')).strip()
            if not rel_txt:
                return None, ("state the bound as `bound` (+ bound_direction) or as an "
                              "`upper_bound` / `lower_bound` relational")
            kind = kind or ('maximum' if is_upper else 'minimum')
            rel = safe_parse(rel_txt.replace('=<', '<=').replace('=>', '>='))
            if not isinstance(rel, sympy.core.relational.Relational):
                return None, f"the bound {rel_txt!r} must be a relational such as 'f <= B'"
            strict = rel.rel_op in ('<', '>')
            # put the bounded QUANTITY on the left, so the bound is always rhs
            lhs_is_quantity = (rel.rel_op in ('<', '<=')) == is_upper
            bound_raw = str(rel.rhs if lhs_is_quantity else rel.lhs)
            direction = direction or (('<' if strict else '<=') if is_upper
                                      else ('>' if strict else '>='))
        if not attained_raw:
            at_txt = str(inputs.get('attained', '')).strip()
            if not at_txt:
                return None, "state the witness value as `attained_value` or `attained`"
            attained_raw = at_txt.split('=')[-1] if '=' in at_txt else at_txt

        kind = kind or 'maximum'
        direction = direction or ('<=' if kind.startswith('max') else '>=')
        bound = safe_parse(bound_raw)
        attained = safe_parse(attained_raw)
        # "maximum possible rank = 2" states the value on the right of its own
        # equals sign. Reading that is parsing a declared equation, not hunting
        # for a number in prose the way the demoted theorem's body did.
        claim_txt = str(claimed_result).strip().rstrip('.')
        claimed = safe_parse(claim_txt.rsplit('=', 1)[-1] if '=' in claim_txt else claim_txt)

        if isinstance(claimed, str) or claimed is None:
            return None, (f"could not read a value from the claimed result {claim_txt!r}; "
                          f"state the extremum as an equation ('max f = 2') or as a bare "
                          f"value, not as prose")
        if isinstance(bound, str) or isinstance(attained, str):
            return None, "the bound and the attained value must both parse as expressions"
        if bound is None or attained is None:
            return None, "the bound and the attained value must both be present"
        if kind not in ('maximum', 'max', 'minimum', 'min'):
            return None, f"kind must be maximum or minimum, got {kind!r}"
        if direction in ('<',):
            return False, ("a strict bound f < B is never attained, so it establishes no "
                           "maximum; state the non-strict bound the witness meets")
        if direction in ('>',):
            return False, ("a strict bound f > B is never attained, so it establishes no "
                           "minimum; state the non-strict bound the witness meets")

        want = '<=' if kind.startswith('max') else '>='
        if direction != want:
            return False, (f"a {kind} needs a universal {want} bound, "
                           f"but bound_direction is {direction!r}")
        if simplify(attained - bound) != 0:
            return False, (f"the witness attains {attained}, which is not the bound "
                           f"{bound}; without attainment B is only a supremum")
        if simplify(claimed - bound) != 0:
            return False, f"claimed {kind} {claimed} does not equal the attained bound {bound}"
        return True, None
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_counterexample(inputs, claimed_result, registry):
    """Refute a universal claim 'for all x, P(x) => Q(x)' with one witness.

    Demoted out of `known_theorems` by the 2026-09-17 CMI audit: this is what
    a universal claim means, not an implication with hypotheses that can fail.
    The check itself is real and is kept intact -- P must hold at the witness
    and Q must fail there, so a witness that satisfies both, or neither,
    refutes nothing and this returns False.
    """
    try:
        hyp_str = str(inputs.get('hypothesis', inputs.get('hypothesis_expr', ''))).strip()
        con_str = str(inputs.get('conclusion', inputs.get('conclusion_expr', ''))).strip()
        witness_str = str(inputs.get('witness', '')).strip()
        if not hyp_str or not con_str:
            return None, "need both `hypothesis` and `conclusion` of the universal claim"

        subs = {}
        for piece in witness_str.replace(';', ',').split(','):
            if '=' not in piece:
                continue
            name, _, val = piece.partition('=')
            parsed = safe_parse(val.strip())
            if isinstance(parsed, str):
                return None, f"cannot parse witness value {val.strip()!r}"
            subs[symbols(name.strip())] = parsed
        if not subs:
            return None, f"cannot parse witness assignment {witness_str!r}"

        def _truth(text, label):
            """A relational evaluates as itself; a bare expression is read under
            the nonzero convention, matching the demoted theorem's body."""
            e = safe_parse(text)
            if isinstance(e, str):
                return None, f"cannot parse the {label} {text!r}"
            if e in (sympy.true, sympy.false, True, False):
                return bool(e), None
            v = simplify(e.subs(subs))
            if isinstance(v, sympy.core.relational.Relational) or v in (sympy.true, sympy.false):
                r = simplify(v)
                if r in (sympy.true, True):
                    return True, None
                if r in (sympy.false, False):
                    return False, None
                return None, f"the {label} does not decide at the witness: {r}"
            if not v.is_number:
                return None, f"the witness does not ground every free symbol of the {label}"
            return bool(v != 0), None

        p_holds, err = _truth(hyp_str, 'hypothesis')
        if err:
            return None, err
        q_holds, err = _truth(con_str, 'conclusion')
        if err:
            return None, err

        if not p_holds:
            return False, ("the witness does not satisfy the hypothesis, so it is not a "
                           "counterexample to 'hypothesis => conclusion'")
        if q_holds:
            return False, ("the witness satisfies the conclusion too, so the universal "
                           "implication is not refuted by it")

        low = str(claimed_result).lower()
        if any(w in low for w in ('holds', 'is true', 'always true', 'is valid')) and \
                not any(w in low for w in ('not', 'fails', 'false', 'refut')):
            return False, ("the witness refutes the universal claim; the claimed result "
                           "asserts that it holds")
        return True, None
    except Exception as e:
        return None, f"Verification error: {e}"


def _verify_via_demoted_type(theorem_name, demoted, conditions, claimed_result, registry):
    """An `apply_theorem` step citing an entry a later audit moved to `types`.

    Merges alias through `absorbed`; demotions cannot, because the survivor is
    in the other namespace. Without this the step lands as ERROR and loses its
    verdict -- the failure mode prompts/registry_audit.md calls "demoting into
    a hole". The covering type's verifier is given the step's own conditions as
    its inputs, so the new type has to accept the shape the demoted theorem
    used; both types this bridge serves do.

    `claimed_result` here is the CONCLUSION (see the call site), not the step's
    `claimed_result` field. An apply_theorem step's `claimed_result` is written
    for a human and often carries a gloss -- 'Eq((G + I)**5, G + I), i.e.
    g**5 = g for g = G + I' is a real saved step -- while `conclusion_claimed`
    is the machine-readable one the theorem path has always used. Handing the
    type the gloss made a correctly demoted step land as ERROR.
    """
    type_id = demoted.get('type_id') if isinstance(demoted, dict) else str(demoted)
    typedef = (registry.get('types', {}) or {}).get(type_id)
    if not typedef:
        return None, (f"'{theorem_name}' was demoted to the type '{type_id}', which is "
                      f"not in this registry")
    method = (typedef.get('verify') or {}).get('method', 'none')
    strategy = STRATEGY_TABLE.get(method)
    if strategy is None:
        return None, (f"'{theorem_name}' was demoted to the type '{type_id}', whose "
                      f"verification method '{method}' is not implemented")
    note = (f"'{theorem_name}' was demoted to the type '{type_id}'; verified against it. "
            f"Re-annotate this step as a '{type_id}' step")
    result, detail = strategy(dict(conditions), claimed_result, registry)
    return result, (f"{note}. {detail}" if detail else note)


def verify_theorem_lookup(inputs, claimed_result, registry):
    """Verify apply_theorem by looking up theorem in known_theorems."""
    try:
        theorem_name = str(inputs.get('theorem', ''))
        conditions = parse_conditions(inputs.get('conditions', {}))
        conclusion = str(inputs.get('conclusion_claimed', claimed_result))

        known_theorems = registry.get('known_theorems', {})

        redirect = ''
        if theorem_name not in known_theorems:
            # A consolidated entry still resolves through the survivor that
            # absorbed it, so a merge never invalidates finished annotations.
            survivor, redirect = resolve_theorem_alias(theorem_name, known_theorems)
            if survivor is None:
                # An entry DEMOTED to `types` has no theorem survivor to alias
                # to, but its mathematics did not disappear -- it moved. The
                # registry records where, and the step is verified against the
                # covering type rather than landing as ERROR.
                demoted = (registry.get('theorem_demotions', {}) or {}).get(theorem_name)
                if demoted:
                    return _verify_via_demoted_type(
                        theorem_name, demoted, conditions, conclusion, registry)
                return None, (f"Theorem '{theorem_name}' not in known_theorems registry"
                              + (f" ({redirect})" if redirect else ""))
            theorem_name = survivor

        theorem_def = known_theorems[theorem_name]
        verification_code = theorem_def.get('verification', '')

        if not verification_code:
            return None, f"Theorem '{theorem_name}' has no verification code"

        namespace = {
            'sympy': sympy, 'math': math,
            'Rational': Rational, 'sqrt': sqrt, 'pi': pi,
            'claimed_result': safe_parse(str(claimed_result)),
            'conclusion': conclusion,
            # 'conclusion_claimed' is the literal field name apply_theorem
            # steps use in the schema — bind it too, since verification code
            # written against 'conclusion' vs 'conclusion_claimed' is an
            # easy, easily-mismatched naming choice for whoever wrote it.
            'conclusion_claimed': conclusion,
            # Raw (pre-sympify) condition dict, so verification code that
            # parses a condition itself — e.g. ast.literal_eval(conditions['point'])
            # or eval(conditions['available_digits']) — sees the original
            # string rather than an already-sympified SymPy object. Also
            # fixes theorems (x_intercept_definition, limit_finiteness_condition,
            # ...) that index conditions[...] directly: previously 'conditions'
            # itself was never bound, only its keys flattened, so any such
            # reference raised NameError.
            'conditions': dict(conditions),
        }

        for k, v in conditions.items():
            try:
                sym_val = sympify(str(v))
            except Exception:
                namespace[k] = v
                continue
            # Tuple-shaped conditions (coordinates, point pairs, ...) are
            # always unpacked via ast.literal_eval in this registry's
            # theorems, never used in direct arithmetic — keep the bare
            # name as the raw string too, so literal_eval(axis_point1) sees
            # an actual string instead of an already-parsed SymPy Tuple.
            namespace[k] = str(v) if isinstance(sym_val, (tuple, sympy.Tuple)) else sym_val

        try:
            exec(verification_code, namespace)
            # A redirect is reported even on success: the step verified, but
            # against a different entry than it names, and that should be
            # visible rather than silent.
            return True, (redirect or None)
        except AssertionError as e:
            # The message the body raised is the only part of a FAIL that says
            # WHY. Dropping it left every failure reading "assertion failed
            # with conditions {...}", which is the same text whether the
            # hypothesis was violated, the claim was wrong, or the step cited a
            # merged entry and needs re-stating against its survivor.
            why = str(e).strip()
            return False, (f"Theorem '{theorem_name}' assertion failed"
                           + (f": {why}" if why else "")
                           + f" — conditions {conditions}"
                           + (f" [{redirect}]" if redirect else ""))
        except Exception as e:
            return None, (f"Theorem verification error: {e}"
                          + (f" [{redirect}]" if redirect else ""))

    except Exception as e:
        return None, f"Verification error: {e}"


def verify_none(inputs, claimed_result, registry):
    """Unverifiable types."""
    return 'UNVERIFIED', None


# Closed vocabulary for a verdict answer, and the spelling each token
# normalises to. A paper's key is written one way ("Yes") and a model may write
# another ("yes.", "TRUE"), but Yes/No and True/False are NOT interchangeable:
# they answer different questions ("is S a PID?" vs "is this statement true?"),
# and the answer key distinguishes them, so neither does this.
_VERDICT_VOCABULARY = {
    'yes': 'Yes', 'no': 'No',
    'true': 'True', 'false': 'False',
}


def verify_verdict(inputs, claimed_result, registry):
    """Verify StateVerdict: a terminal that carries a yes/no determination.

    WHAT THIS CHECKS, AND WHAT IT DOES NOT
    --------------------------------------
    It checks that the step is a well-formed verdict: the token is in the
    closed vocabulary above, the claimed_result agrees with the `verdict`
    input, and the step names both the proposition it is deciding and the
    basis on which it decided. It does NOT prove the verdict -- nothing here
    decides whether S really is a PID.

    That is the same contract `select_answer` already has: dict_match confirms
    the claimed label really is the option the computed result matches, and
    does not prove the result. A terminal's job in this type system is to put
    the answer in a typed slot where it can be extracted and graded, not to
    discharge the whole problem.

    WHY IT EXISTS
    -------------
    5 of CMI's 17 hard-subset questions are keyed `Yes`, `No`, `True` or
    `False`, all filed as answer_format Expression, and the registry had no
    terminal that could express any of them. So the model answered the
    mathematics and never stated the verdict: on cmi_2023_0017 (key `Yes`) it
    produced `I is a prime ideal`, and on cmi_2023_0018 (key `No`) it produced
    `S \\not\\simeq \\text{PID}` -- correct reasoning, scored wrong, because the
    pipeline had nowhere to put the conclusion. Every baseline scores 100% on
    both.

    HONEST LIMIT worth keeping in view: because a well-formed verdict PASSes,
    a model could close any question with a guessed verdict and have it counted
    as a *formal* claim rather than an informal one. It cannot steal accuracy
    -- the claim is still graded against the official key, and "Yes" against an
    Expression key scores wrong -- but it can inflate the `formal` share of the
    failure-mode table. Watch that column on exams where verdict keys are rare.
    """
    try:
        raw = str(inputs.get('verdict', '')).strip()
        proposition = str(inputs.get('proposition', '')).strip()
        basis = str(inputs.get('basis', '')).strip()

        key = raw.lower().strip().rstrip('.').strip('"\'')
        if key not in _VERDICT_VOCABULARY:
            return False, (f"verdict must be one of Yes/No/True/False, got {raw!r}")
        normalized = _VERDICT_VOCABULARY[key]

        if not proposition:
            return False, "verdict states no proposition: what is being decided?"
        if not basis:
            return False, ("verdict states no basis: name the step or argument it "
                           "rests on")

        claimed = str(claimed_result or '').strip().rstrip('.').strip('"\'')
        if not claimed:
            return False, "no claimed_result on the verdict step"
        claimed_key = claimed.lower()
        if claimed_key not in _VERDICT_VOCABULARY:
            return False, (f"claimed_result {claimed!r} is not a verdict token")
        if _VERDICT_VOCABULARY[claimed_key] != normalized:
            return False, (f"claimed_result {claimed!r} contradicts the step's own "
                           f"verdict {raw!r}")
        return True, None
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_multiple_choice(inputs, claimed_result, registry):
    """Verify SelectAnswerMultiple."""
    try:
        results_input = inputs.get('results', {})

        if isinstance(results_input, str):
            try:
                results_dict = json.loads(
                    results_input.replace("'", '"')
                    .replace('True', 'true')
                    .replace('False', 'false')
                )
            except json.JSONDecodeError:
                return None, f"Cannot parse results dict: {results_input}"
        elif isinstance(results_input, dict):
            results_dict = results_input
        else:
            return None, f"Unexpected results format: {type(results_input)}"

        correct_labels = set()
        for k, v in results_dict.items():
            if isinstance(v, bool):
                if v:
                    correct_labels.add(str(k))
            elif str(v).lower() in ('true', '1', 'yes'):
                correct_labels.add(str(k))

        claimed = str(claimed_result).strip()
        if claimed.startswith('[') and claimed.endswith(']'):
            try:
                claimed_list = json.loads(claimed.replace("'", '"'))
                claimed_set = set(str(x) for x in claimed_list)
            except json.JSONDecodeError:
                inner = claimed[1:-1]
                claimed_set = set(
                    x.strip().strip("'\"") for x in inner.split(',') if x.strip()
                )
        else:
            claimed_set = set(
                x.strip().strip("'\"") for x in claimed.split(',') if x.strip()
            )

        if correct_labels == claimed_set:
            return True, None
        return False, f"Expected labels {sorted(correct_labels)}, got {sorted(claimed_set)}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_add_equations(inputs, claimed_result, registry):
    """Verify addition of two equations: Eq(a,b) + Eq(c,d) → Eq(a+c, b+d)."""
    try:
        eq1_str = str(inputs.get('eq1', ''))
        eq2_str = str(inputs.get('eq2', ''))

        eq1 = safe_parse(eq1_str)
        eq2 = safe_parse(eq2_str)
        claimed = safe_parse(str(claimed_result))

        if not isinstance(eq1, Eq):
            return None, f"eq1 is not an equation: {type(eq1).__name__}"
        if not isinstance(eq2, Eq):
            return None, f"eq2 is not an equation: {type(eq2).__name__}"
        if not isinstance(claimed, Eq):
            return None, f"claimed_result is not an equation: {type(claimed).__name__}"

        # add the equations: lhs1 + lhs2 = rhs1 + rhs2
        expected = Eq(
            simplify(eq1.lhs + eq2.lhs),
            simplify(eq1.rhs + eq2.rhs)
        )

        ok, detail = check_symbolic_equivalence(expected, claimed)
        if ok:
            return True, None
        return False, detail
    except Exception as e:
        return None, f"Verification error: {e}"


# ═══════════════════════════════════════════════════════════════════
# STRATEGY DISPATCH TABLE
# ═══════════════════════════════════════════════════════════════════

def _relational(text):
    """Parse a relational, tolerating `a < x < b` chains and `^` for powers.

    `sympify` cannot build a chained comparison (Python evaluates it to a
    bool), and a two-sided answer is the natural way to state the solution of
    a quadratic inequality, so the chain is split into its links and re-joined
    with And.
    """
    s = str(text).strip().replace('^', '**')
    toks = []
    i = 0
    while i < len(s):
        if s[i:i + 2] in ('<=', '>=', '==', '!='):
            toks.append(s[i:i + 2])
            i += 2
        elif s[i] in '<>=':
            toks.append(s[i])
            i += 1
        else:
            if not toks or toks[-1] in ('<', '>', '<=', '>=', '==', '!='):
                toks.append('')
            toks[-1] = toks[-1] + s[i]
            i += 1
    operands = [t for j, t in enumerate(toks) if j % 2 == 0]
    ops = [t for j, t in enumerate(toks) if j % 2 == 1]
    if not ops:
        raise ValueError('not a relation: %r' % (text,))
    parts = []
    for k, op in enumerate(ops):
        lhs = sympify(operands[k].strip())
        rhs = sympify(operands[k + 1].strip())
        parts.append({'<': lhs < rhs, '<=': lhs <= rhs, '>': lhs > rhs,
                      '>=': lhs >= rhs, '==': Eq(lhs, rhs, evaluate=False),
                      '!=': sympy.Ne(lhs, rhs)}[op])
    out = parts[0]
    for p in parts[1:]:
        out = sympy.And(out, p)
    return out


def verify_solve_inequality(inputs, claimed_result, registry):
    """Solve a single inequality in one variable and compare solution SETS.

    Comparing sets rather than syntax is what lets this replace the
    `linear_inequality_solution_rule` theorem: `2*x > 8`, `x > 4` and `4 < x`
    are one answer, while a wrong boundary or a flipped direction is a
    different set. Solving an inequality is a computation, not an implication
    with hypotheses that can fail, which is why it is a type and not a
    theorem.
    """
    try:
        var = symbols(str(inputs.get('variable', inputs.get('solve_for', 'x'))))
        raw = inputs.get('inequality', inputs.get('equation', ''))
        if not str(raw).strip():
            raw = inputs.get('inequalities', inputs.get('constraints', ''))
        # A SYSTEM is the conjunction of its constraints, so it is the same
        # computation as a chained inequality -- `_solset` already intersects
        # the links of an And. Accepting a list here is what lets
        # `solve_inequality_system` share this strategy instead of needing one
        # of its own.
        if isinstance(raw, (list, tuple)):
            parts = [_relational(r) for r in raw]
        else:
            txt = str(raw).strip()
            if txt.startswith('[') and txt.endswith(']'):
                import ast as _ast
                try:
                    parts = [_relational(r) for r in _ast.literal_eval(txt)]
                except Exception:
                    parts = [_relational(r) for r in txt[1:-1].split(',')]
            else:
                parts = [_relational(txt)]
        ineq = parts[0] if len(parts) == 1 else sympy.And(*parts)

        def _solset(rel):
            # solveset rejects an And, but `a < x < b` is exactly the
            # intersection of its links.
            if isinstance(rel, sympy.And):
                out = sympy.S.Reals
                for link in rel.args:
                    out = out.intersect(sympy.solveset(link, var, domain=sympy.S.Reals))
                return out
            return sympy.solveset(rel, var, domain=sympy.S.Reals)

        truth = _solset(ineq)
        got = _solset(_relational(claimed_result))
        if truth == got or simplify(truth) == simplify(got):
            return True, None
        return False, f"solution set is {truth}, claimed {got}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_filter_set(inputs, claimed_result, registry):
    """Select the members of a finite set satisfying a predicate.

    Closes the hole left when `solution_set_inequality_filter` and
    `select_positive_value` were judged not to be theorems: filtering a set is
    an operation, and nothing had been written to carry it.
    """
    try:
        raw = inputs.get('values', inputs.get('set', inputs.get('candidates')))
        if raw is None:
            return None, "missing 'values'"

        def _items(v):
            if isinstance(v, (list, tuple)):
                return list(v)
            try:
                parsed = json.loads(str(v).replace("'", '"'))
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                pass
            return [t.strip() for t in str(v).strip('[]() ').split(',') if t.strip()]

        vals = [sympify(str(v)) for v in _items(raw)]
        var = symbols(str(inputs.get('variable', '_v')))
        pred = str(inputs.get('predicate', '> 0')).strip().replace('^', '**')
        # A bare predicate ('> 0') names only the comparison; give it the
        # variable it is implicitly about.
        if pred[:1] in '<>=!' or not any(c in pred for c in '<>='):
            pred = f'{var} {pred}'
        expr = _relational(pred)

        keep = []
        for v in vals:
            r = simplify(expr.subs(var, v))
            if r is sympy.S.true or r is True:
                keep.append(v)
            elif r is sympy.S.false or r is False:
                continue
            else:
                return None, f"predicate {pred!r} is not decidable at {v}"
        claimed = [sympify(str(v)) for v in _items(claimed_result)]
        if sorted(map(str, keep)) == sorted(map(str, claimed)):
            return True, None
        return False, f"members satisfying {pred!r} are {keep}, claimed {claimed}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_integers_in_interval(inputs, claimed_result, registry):
    """Enumerate the integers in an interval.

    Closes the hole left when `least_integer_greater_than_bound` and
    `unique_integer_in_interval` were judged not to be theorems. Uniqueness is
    not a hypothesis here: the count is whatever the interval contains, and
    the claim is checked against it.
    """
    try:
        lo = sympify(str(inputs.get('lower', inputs.get('lower_bound'))))
        hi = sympify(str(inputs.get('upper', inputs.get('upper_bound'))))
        if not (lo.is_number and hi.is_number):
            return None, "interval bounds must be numeric to enumerate the integers inside"
        lopen = str(inputs.get('lower_open', inputs.get('left_open', False))).strip().lower() in ('true', '1', 'yes')
        hopen = str(inputs.get('upper_open', inputs.get('right_open', False))).strip().lower() in ('true', '1', 'yes')
        start = math.floor(float(lo)) + 1 if lopen else math.ceil(float(lo))
        end = math.ceil(float(hi)) - 1 if hopen else math.floor(float(hi))
        truth = list(range(int(start), int(end) + 1))
        s = str(claimed_result).strip()
        try:
            claimed_items = json.loads(s.replace("'", '"'))
            if not isinstance(claimed_items, list):
                claimed_items = [claimed_items]
        except Exception:
            claimed_items = [t.strip() for t in s.strip('[]() ').split(',') if t.strip()]
        claimed = [int(sympify(str(v))) for v in claimed_items]
        if sorted(truth) == sorted(claimed):
            return True, None
        return False, f"integers in the interval are {truth}, claimed {claimed}"
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_resolve_absolute_value(inputs, claimed_result, registry):
    """Resolve Abs(expr) against a declared sign of expr.

    Closes the hole left when `absolute_value_rule` was judged a definition
    asserting itself rather than a theorem: "expr is positive, therefore
    Abs(expr) = expr" assumes precisely what it concludes. Resolving an
    absolute value by cases is an operation, and no existing type carried it --
    `rewrite_expression` verifies simplify(expr - claimed) == 0, which cannot
    discharge a DECLARED sign on a symbolic expression.

    The sign is an input taken on trust where SymPy cannot decide it, and
    CHECKED where it can: a declared sign that contradicts the expression is
    refused rather than believed.
    """
    try:
        raw = inputs.get('expr', inputs.get('expression'))
        if raw is None:
            return None, "missing 'expr'"
        expr = sympify(str(raw).replace('^', '**'))

        sign = inputs.get('sign')
        if sign is None:
            # The absorbed entry allowed a negative expression to be given as
            # expr = -witness; keep that spelling readable.
            witness = inputs.get('witness')
            if witness is None:
                return None, "missing 'sign' (positive / negative / zero)"
            w = sympify(str(witness).replace('^', '**'))
            if simplify(expr + w) != 0:
                return False, f"expr must be identically the negative of the witness {w}"
            sign = 'negative'
        sign = str(sign).strip().lower()
        if sign in ('non-negative', 'nonnegative', 'non negative'):
            sign = 'positive' if simplify(expr) != 0 else 'zero'
        if sign not in ('positive', 'negative', 'zero'):
            return None, f"sign must be positive, negative or zero, got {sign!r}"

        # Refuse a declared sign SymPy can see is wrong.
        decided = {'positive': expr.is_positive,
                   'negative': expr.is_negative,
                   'zero': expr.is_zero}[sign]
        if decided is False:
            return False, f"the declared sign {sign!r} is false for {expr}"

        target = {'positive': expr, 'negative': -expr, 'zero': sympy.Integer(0)}[sign]

        claimed = str(claimed_result).replace('^', '**').strip()
        if claimed.startswith('Eq('):
            eq = sympify(claimed)
            lhs, rhs = eq.lhs, eq.rhs
        elif '=' in claimed and '==' not in claimed:
            left, right = claimed.split('=', 1)
            lhs, rhs = sympify(left.strip()), sympify(right.strip())
        else:
            # A bare value: the resolved expression itself.
            lhs, rhs = sympy.Abs(expr), sympify(claimed)

        abs_expr = sympy.Abs(expr)
        if simplify(lhs - abs_expr) == 0:
            value = rhs
        elif simplify(rhs - abs_expr) == 0:
            value = lhs
        else:
            return False, f"the claim must equate Abs({expr}) to its resolved form"

        if simplify(value - target) == 0:
            return True, None
        return False, (f"for a {sign} expression the absolute value is {target}, "
                       f"not the claimed {value}")
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_curve_features(inputs, claimed_result, registry):
    """Read named features off a curve given in standard form.

    Absorbs verify_slope_and_intercept: a line's slope and intercept are the
    line case of reading features off a standard form, and a circle's centre
    and radius are the circle case. These arrived as the theorems
    `point_slope_form`, `circle_standard_form_radius` and
    `x_/y_intercept_definition` — a definition restated as an implication,
    four times over.
    """
    try:
        x, y = symbols('x y')
        s = str(inputs.get('equation', '')).replace('^', '**')
        if '=' in s and not s.strip().startswith('Eq('):
            l, _, r = s.partition('=')
            expr = sympify(l.strip()) - sympify(r.strip())
        else:
            e = sympify(s)
            expr = (e.lhs - e.rhs) if isinstance(e, Eq) else e
        expr = expand(expr)

        feats = {}
        deg = Poly(expr, x, y).total_degree() if (expr.free_symbols & {x, y}) else 0
        if deg == 2 and expr.coeff(x, 2) != 0 and simplify(expr.coeff(x, 2) - expr.coeff(y, 2)) == 0:
            a2 = expr.coeff(x, 2)
            cx = simplify(-expr.coeff(x, 1).subs(y, 0)/(2*a2))
            cy = simplify(-expand(expr.coeff(y, 1)).subs(x, 0)/(2*a2))
            const = simplify(expr.subs({x: 0, y: 0})/a2)
            r2 = simplify(cx**2 + cy**2 - const)
            feats['centre'] = feats['center'] = (cx, cy)
            feats['radius_squared'] = r2
            feats['radius'] = sqrt(r2)
        elif deg == 1:
            a, b = expr.coeff(x, 1), expr.coeff(y, 1)
            if b != 0:
                rhs = simplify(-(a*x + expr.subs({x: 0, y: 0}))/b)
                feats['slope'] = simplify(rhs.coeff(x, 1))
                feats['intercept'] = feats['y_intercept'] = simplify(rhs.subs(x, 0))
            if a != 0:
                feats['x_intercept'] = simplify(solve(expr.subs(y, 0), x)[0])
        if not feats:
            return None, "could not read features off the equation"

        def _cmp(key, value):
            fv = feats[key]
            cs = str(value)
            cv = sympify(cs.split('=')[-1].strip()) if '=' in cs else sympify(cs.strip())
            if isinstance(fv, tuple):
                if all(simplify(fv[i] - cv[i]) == 0 for i in range(2)):
                    return None
                return f"{key} is {fv}, claimed {cv}"
            return None if simplify(fv - cv) == 0 else f"{key} is {fv}, claimed {cv}"

        if isinstance(claimed_result, dict):
            for k, v in claimed_result.items():
                key = str(k).strip().lower()
                if key not in feats:
                    return False, f"unknown feature {key!r}; available: {sorted(feats)}"
                bad = _cmp(key, v)
                if bad:
                    return False, bad
            return True, None

        want = str(inputs.get('feature', '')).strip().lower()
        if not want:
            return None, "specify which feature is claimed (feature=...) or pass a dict"
        if want not in feats:
            return False, f"unknown feature {want!r}; available: {sorted(feats)}"
        bad = _cmp(want, claimed_result)
        return (True, None) if bad is None else (False, bad)
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_condition_implication(inputs, claimed_result, registry):
    """Decide whether one condition on a real variable implies another.

    Demoted out of `known_theorems` by the 2026-09-17 TMUA audit. The entry
    `real_inequality_implication` built its "conclusion",
    sympy.Implies(antecedent, consequent), out of the antecedent and consequent
    taken verbatim from its own conditions -- a definition asserting itself.
    What it actually did is what this does: compare real SOLUTION SETS, which
    is a decision procedure, not an implication with hypotheses that can fail.

    The check is real and is kept intact: containment can fail, and then this
    returns False.
    """
    try:
        ant_raw = inputs.get('antecedent', inputs.get('condition'))
        cons_raw = inputs.get('consequent', inputs.get('sufficient_condition'))
        if ant_raw is None or cons_raw is None:
            return None, "need both `antecedent` and `consequent`"

        def _as_expr(t):
            return t if isinstance(t, sympy.Basic) else sympify(str(t))

        var_src = inputs.get('variable', 'x')
        v = var_src if isinstance(var_src, Symbol) else symbols(str(var_src))
        ant, cons = _as_expr(ant_raw), _as_expr(cons_raw)

        def _set(b):
            if isinstance(b, sympy.Or):
                return sympy.Union(*[_set(a) for a in b.args])
            if isinstance(b, sympy.And):
                s = _set(b.args[0])
                for a in b.args[1:]:
                    s = s.intersect(_set(a))
                return s
            return sympy.solveset(b, v, sympy.S.Reals)

        ant_set, cons_set = _set(ant), _set(cons)
        if ant_set == sympy.S.EmptySet:
            return None, ("the antecedent has no real solution, so it implies anything "
                          "vacuously; in problem solving that is almost always a mistake")

        # Where a claim is supplied as an implication, it must be THIS one --
        # otherwise a true containment would license an unrelated claim.
        if claimed_result is not None and str(claimed_result).strip():
            cl = _as_expr(claimed_result)
            if isinstance(cl, sympy.Implies):
                if cl.args[0] != ant or cl.args[1] != cons:
                    return False, ("the claimed implication is not between the supplied "
                                   "antecedent and consequent")

        if ant_set.intersect(cons_set) == ant_set:
            return True, None
        return False, (f"the antecedent does not imply the consequent: its solution set "
                       f"{ant_set} is not contained in {cons_set}")
    except Exception as e:
        return None, f"Verification error: {e}"


def verify_graph_transformation(inputs, claimed_result, registry):
    """Apply a standard transformation to y = g(x) and check the claimed equation.

    Demoted out of `known_theorems` by the 2026-09-17 TMUA audit:
    `reflection_in_horizontal_line` stated y = 2*c - g(x) for any g and any c,
    and no hypothesis of it can fail -- it is a computation, not a theorem. The
    covering type holds the whole family so the demotion lands somewhere real:
    translation, scaling, and reflection in the axes, in y = c and in x = c.

    Accepts the demoted theorem's own keys (`graph_expr`, `line_y`), because
    `_verify_via_demoted_type` hands this the citing step's conditions unchanged.
    """
    try:
        g_raw = inputs.get('graph_expr', inputs.get('expression', inputs.get('function_expr')))
        if g_raw is None:
            return None, "need the graph expression (`graph_expr`)"
        g = sympify(str(g_raw).replace('^', '**'))
        xs = sorted([s for s in g.free_symbols if s.is_Symbol], key=str)
        x = xs[0] if xs else symbols('x')

        def _n(key, default=None):
            v = inputs.get(key)
            return sympify(str(v).replace('^', '**')) if v is not None and str(v).strip() else default

        reflect = str(inputs.get('reflect', '')).strip().lower()
        line_y, line_x = _n('line_y'), _n('line_x')
        h, k = _n('translate_h', sympy.Integer(0)), _n('translate_k', sympy.Integer(0))
        sa, sb = _n('scale_a'), _n('scale_b')

        if line_y is not None:
            target, why = 2 * line_y - g, f"reflection in y = {line_y}"
        elif line_x is not None:
            target, why = g.subs(x, 2 * line_x - x), f"reflection in x = {line_x}"
        elif reflect in ('x_axis', 'x-axis', 'xaxis'):
            target, why = -g, "reflection in the x-axis"
        elif reflect in ('y_axis', 'y-axis', 'yaxis'):
            target, why = g.subs(x, -x), "reflection in the y-axis"
        elif sa is not None or sb is not None:
            A, B = (sa if sa is not None else sympy.Integer(1)), (sb if sb is not None else sympy.Integer(1))
            if B == 0:
                return False, "a horizontal scale factor of 0 is not a transformation"
            target, why = A * g.subs(x, B * x), f"scaling by ({A}, {B})"
        elif h != 0 or k != 0:
            target, why = g.subs(x, x - h) + k, f"translation by ({h}, {k})"
        else:
            return None, ("name the transformation: line_y, line_x, reflect, "
                          "scale_a/scale_b or translate_h/translate_k")

        s = str(claimed_result).replace('^', '**').strip()
        if '=' in s and not s.startswith('Eq('):
            l, _sep, r = s.partition('=')
            L, R = sympify(l.strip()), sympify(r.strip())
        else:
            parsed = sympify(s)
            if isinstance(parsed, sympy.Equality):
                L, R = parsed.lhs, parsed.rhs
            else:
                L, R = symbols('y'), parsed
        y = symbols('y')
        if simplify(L - y) == 0:
            got = R
        elif simplify(R - y) == 0:
            got = L
        else:
            got = R if simplify(L - target) != 0 else L
        if simplify(got - target) == 0:
            return True, None
        return False, f"{why} of the graph gives y = {simplify(target)}, not y = {simplify(got)}"
    except Exception as e:
        return None, f"Verification error: {e}"


STRATEGY_TABLE = {
    'sympy_solve': verify_sympy_solve,
    'sympy_solve_inequality': verify_solve_inequality,
    'verify_filter_set': verify_filter_set,
    'verify_integers_in_interval': verify_integers_in_interval,
    'verify_curve_features': verify_curve_features,
    'verify_resolve_absolute_value': verify_resolve_absolute_value,
    'sympy_subs': verify_sympy_subs,
    'sympy_subs_equation': verify_sympy_subs_equation,
    'verify_chain_equations': verify_chain_equations,
    'sympy_subs_eval': verify_sympy_subs_eval,
    'check_equivalence': verify_check_equivalence,
    'sympy_factor': verify_sympy_factor,
    'sympy_poly_coeffs': verify_sympy_poly_coeffs,
    'sympy_coeff': verify_sympy_coeff,
    'sympy_equivalence': verify_sympy_equivalence,
    'dict_match': verify_dict_match,
    'verify_equation_substitution': verify_equation_substitution,
    'verify_slope_and_intercept': verify_slope_and_intercept,
    'verify_multiple_choice': verify_multiple_choice,
    'verify_add_equations': verify_add_equations,
    'verify_extremum_from_bound': verify_extremum_from_bound,
    'verify_counterexample': verify_counterexample,
    'verify_condition_implication': verify_condition_implication,
    'verify_graph_transformation': verify_graph_transformation,
    'verify_relational_rewrite': verify_relational_rewrite,
    'verify_relational_substitution': verify_relational_substitution,
    'verify_apply_to_both_sides': verify_apply_to_both_sides,
    'verify_series_coefficient': verify_series_coefficient,
    'verify_contour_integral': verify_contour_integral,
    'theorem_lookup': verify_theorem_lookup,
    'verify_verdict': verify_verdict,
    'none': verify_none,
}


# ═══════════════════════════════════════════════════════════════════
# REGISTRY-DRIVEN VERIFIER
# ═══════════════════════════════════════════════════════════════════

def build_verifier_dispatch(registry):
    """Build type_id → verifier mapping from registry.

    Absorbed ids are mapped to their survivor's strategy, so a saved step that
    cites a type a later audit merged away still verifies -- the `types`
    counterpart of the `absorbed` aliasing verify_theorem_lookup does.
    """
    dispatch = {}
    types = registry.get('types', {})

    for type_id, typedef in types.items():
        method = typedef.get('verify', {}).get('method', 'none')

        if method in STRATEGY_TABLE:
            dispatch[type_id] = STRATEGY_TABLE[method]
        else:
            dispatch[type_id] = lambda inputs, claimed, reg, m=method: (
                None, f"Unknown verification method '{m}'"
            )

    for survivor, typedef in types.items():
        for rec in typedef.get('absorbed', []) or []:
            absorbed_id = rec.get('type_id') if isinstance(rec, dict) else rec
            if not absorbed_id or absorbed_id in dispatch:
                continue
            resolved, _note = resolve_type_alias(str(absorbed_id), types)
            if resolved and resolved in dispatch:
                dispatch[str(absorbed_id)] = dispatch[resolved]

    return dispatch


# ═══════════════════════════════════════════════════════════════════
# MAIN VERIFICATION LOGIC
# ═══════════════════════════════════════════════════════════════════

def verify_step(step, registry, dispatch):
    """Verify a single step. Returns (status, detail)."""
    type_id = step.get('type_id', '')
    inputs = step.get('inputs', {})
    claimed_result = step.get('claimed_result', '')

    if type_id not in dispatch:
        return 'ERROR', f"Type '{type_id}' not found in registry"

    # A merged type id verifies against its survivor's strategy, but should say
    # so rather than pass silently -- same rule as the theorem-side alias.
    type_note = ''
    if type_id not in registry.get('types', {}):
        _survivor, type_note = resolve_type_alias(type_id, registry.get('types', {}))

    verifier = dispatch[type_id]
    result, detail = verifier(inputs, claimed_result, registry)
    if type_note:
        detail = f"{type_note}. {detail}" if detail else type_note

    if result == 'UNVERIFIED':
        return 'UNVERIFIED', f"Type '{type_id}' is not deterministically verifiable"
    elif result is True:
        # Every strategy but the theorem lookup returns None here; the lookup
        # uses it to report that the step's theorem id was resolved through an
        # `absorbed` alias, which should not pass silently.
        return 'PASS', detail
    elif result is False:
        return 'FAIL', detail
    else:
        return 'ERROR', detail


def verify_annotation(annotation, registry, verbose=False):
    """Verify all steps in an annotation."""
    dispatch = build_verifier_dispatch(registry)
    problem_id = annotation.get('problem_id', 'unknown')
    steps = annotation.get('solution_steps', [])

    report = {
        'problem_id': problem_id,
        'total_steps': len(steps),
        'passed': 0,
        'failed': 0,
        'unverified': 0,
        'errors': 0,
        'first_failure': None,
        'step_results': [],
    }

    for step in steps:
        step_num = step.get('step_number', '?')
        type_id = step.get('type_id', '?')
        thought = step.get('thought', '')

        status, detail = verify_step(step, registry, dispatch)

        report['step_results'].append({
            'step': step_num,
            'type': type_id,
            'status': status,
            'detail': detail,
            # Every downstream consumer that reads a step's claimed_result off
            # a verification report -- jee_eval_runner.py's
            # _extract_numeric_result / _extract_select_answer_multiple_result
            # (via check_final_answer) and hardset_mathtypes_runner.py's
            # ground-truth grading (extract_claimed_answer_text) -- gets ""
            # back from .get('claimed_result', '') if this key is absent, and
            # scores the question as `no_answer` no matter what the step
            # actually claimed or whether it passed. mathtypes-v0.1.0/
            # verifier.py carries this same line and the same warning; this
            # file did not, so when the eval's compile_mt was pointed here it
            # silently reintroduced the bug and an entire TMUA run graded
            # 0/18 while 11 of those 18 cells were CORRECT on the MathTypes
            # verdict. The value is always available on `step` -- it is the
            # IR's own field, populated by generate_ir.
            'claimed_result': step.get('claimed_result'),
        })

        if status == 'PASS':
            report['passed'] += 1
        elif status == 'FAIL':
            report['failed'] += 1
            if report['first_failure'] is None:
                report['first_failure'] = step_num
        elif status == 'UNVERIFIED':
            report['unverified'] += 1
        elif status == 'ERROR':
            report['errors'] += 1

        if verbose:
            icon = {'PASS': '✓', 'FAIL': '✗', 'UNVERIFIED': '○', 'ERROR': '⚠'}[status]
            print(f"  S{step_num} [{icon} {status}] {type_id}")
            if thought:
                print(f"       {thought[:80]}")
            if detail:
                print(f"       → {detail}")

    verifiable = report['total_steps'] - report['unverified']
    report['coverage'] = verifiable / report['total_steps'] if report['total_steps'] else 0
    report['accuracy'] = report['passed'] / verifiable if verifiable else None

    return report


def print_report(report):
    """Print formatted verification report."""
    pid = report['problem_id']
    total = report['total_steps']
    passed = report['passed']
    failed = report['failed']
    unverified = report['unverified']
    errors = report['errors']
    verifiable = total - unverified

    print(f"\n{'═'*60}")
    print(f"  Verification Report: {pid}")
    print(f"{'═'*60}")
    print(f"  Total steps:    {total}")
    print(f"  Verifiable:     {verifiable} ({report['coverage']*100:.0f}% coverage)")
    print(f"  ✓ Passed:       {passed}")
    print(f"  ✗ Failed:       {failed}")
    print(f"  ○ Unverified:   {unverified}")
    print(f"  ⚠ Errors:       {errors}")

    if report['accuracy'] is not None:
        print(f"  Accuracy:       {report['accuracy']*100:.0f}% (of verifiable steps)")

    if report['first_failure']:
        print(f"  First failure:  Step {report['first_failure']}")

    verdict = 'CORRECT' if failed == 0 and errors == 0 else 'INCORRECT'
    if unverified == total:
        verdict = 'UNVERIFIABLE'
    print(f"\n  VERDICT: {verdict}")
    print(f"{'═'*60}\n")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="MathTypes Verifier (Registry-Driven)")
    parser.add_argument('annotation', nargs='?', help="Path to annotation JSON")
    parser.add_argument('--verbose', '-v', action='store_true')
    parser.add_argument('--batch', help="Verify all JSONs in directory")
    parser.add_argument('--registry', default=REGISTRY_PATH)

    args = parser.parse_args()
    registry = json.load(open(args.registry))

    dispatch = build_verifier_dispatch(registry)
    if args.verbose:
        print(f"Registry: {len(registry['types'])} types, "
              f"{len(registry.get('known_theorems', {}))} theorems")
        print(f"Dispatch: {len(dispatch)} verifiers loaded\n")

    if args.batch:
        batch_dir = Path(args.batch)
        reports = []
        for f in sorted(batch_dir.glob('**/*.json')):
            if '_flow' in f.name:
                continue
            try:
                annotation = json.load(open(f))
                if 'solution_steps' not in annotation:
                    continue
                print(f"\n─── {f.name} ───")
                report = verify_annotation(annotation, registry, verbose=args.verbose)
                print_report(report)
                reports.append(report)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"  Skip {f.name}: {e}")

        if reports:
            total_steps = sum(r['total_steps'] for r in reports)
            total_passed = sum(r['passed'] for r in reports)
            total_failed = sum(r['failed'] for r in reports)
            total_unverified = sum(r['unverified'] for r in reports)
            total_errors = sum(r['errors'] for r in reports)
            print(f"\n{'═'*60}")
            print(f"  BATCH: {len(reports)} problems, {total_steps} steps")
            print(f"  {total_passed}✓  {total_failed}✗  {total_unverified}○  {total_errors}⚠")
            print(f"{'═'*60}")

    elif args.annotation:
        annotation = json.load(open(args.annotation))
        report = verify_annotation(annotation, registry, verbose=args.verbose)
        print_report(report)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()