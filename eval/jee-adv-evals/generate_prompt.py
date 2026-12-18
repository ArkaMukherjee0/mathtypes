"""
MathTypes Prompt Generator (JEE Advanced)

Auto-generates a condensed system prompt from registry.json for use
in LLM evaluation. The prompt includes:
  - Language syntax rules
  - Type signatures with descriptions
  - Known theorems
  - Few-shot examples (JEE Advanced math)
  - Output format instructions

Usage:
    python generate_prompt.py                          # print to stdout
    python generate_prompt.py --out prompt.txt         # save to file
    python generate_prompt.py --stats                  # show token estimate
"""

import json
import argparse
import re
from pathlib import Path

# Points at the LIVE registry (mathtypes_v0.2.0/, currently 37 types / 48
# known theorems). Historically hardcoded to an absolute mathtypes/ path, which
# stopped existing once that directory was renamed to mathtypes-v0.1.0 (see
# git history) -- this broke every script importing REGISTRY_PATH with a
# FileNotFoundError. mathtypes-v0.1.0/registry.json is now a frozen,
# strictly older snapshot (same 37 types, only 41 of the 48 theorems) kept
# around only because its sibling compiler.py/verifier.py implement the .mt
# DSL this prompt generates for -- that engine is schema-compatible with
# the current registry (confirmed: identical type-id set, identical
# theorem-entry schema), so it's safe to point it at the live file instead.
REGISTRY_PATH = str(Path(__file__).resolve().parent.parent.parent / "mathtypes_v0.2.0" / "registry.json")

# Comment budget: comment_lines <= BASE + PER_STEP * n_steps.
#
# MEASUREMENT ONLY -- this is no longer stated in the prompt. It was, as the
# upstream half of the anti-collapse work, and mechanically it succeeded:
# qwen-3-8-27b's collapse rate fell from 8.8-14.7% to 1.6%. It bought nothing,
# because the model simply moved the same unverified reasoning into <thought>.
# On ITA its comment share fell 18.5% -> 8.2% while its thought share rose
# 31.1% -> 42.2%; the total unverified text was conserved to within a point,
# and accuracy did not move (3.2% -> 3.1%). Constraining one informal channel
# relocates unverified reasoning rather than eliminating it, which is the case
# for making values unusable by provenance instead of policing prose.
#
# Retained because over_budget_rate is a cheap diagnostic and is what surfaced
# the displacement. Calibrated on the audited runs: median usage is 2-3 comment
# lines against 4-6 steps, and at 5 + 2*steps this fires on 0.0% of
# JEE/qwen-3-6-27b (the control where MathTypes works) against 16.9-20.0% of
# qwen-3-8-27b. Tighter settings (2..4 + 1*steps) fire on 3.8-5.7% of control
# cells that are 50-60% correct.
COMMENT_BUDGET_BASE = 5
COMMENT_BUDGET_PER_STEP = 2


def comment_budget(n_steps: int) -> int:
    """Comment lines allowed for a derivation with this many typed steps."""
    return COMMENT_BUDGET_BASE + COMMENT_BUDGET_PER_STEP * n_steps

# ─── Few-shot examples (JEE Advanced) ───────────────────────────────

EXAMPLE_1 = '''@problem_id "2019_P2_Hindi_Mathematics_Numerical_q1"
@source "JEE Advanced"
@correct_answer "6.2"

# Problem: Evaluate a determinant with entries derived from binomial sums.
# Find n from the determinant condition, then compute a related sum.

<thought>Evaluate four summation expressions that appear as matrix entries using binomial series identities.</thought>
apply_theorem(theorem: "binomial_sum_identities", conditions: "{'sum_1': 'Sum(k, (k, 0, n))', 'sum_2': 'Sum(nCk * k, (k, 0, n))', 'sum_3': 'Sum(nCk * k**2, (k, 0, n))', 'sum_4': 'Sum(nCk * 3**k, (k, 0, n))'}", conclusion_claimed: "sum_1 = n*(n+1)/2, sum_2 = n*2**(n-1), sum_3 = n*(n+1)*2**(n-2), sum_4 = 4**n", claimed_result: "sum_1 = n*(n+1)/2, sum_2 = n*2**(n-1), sum_3 = n*(n+1)*2**(n-2), sum_4 = 4**n")

<thought>Substitute the evaluated sums into the 2×2 determinant and expand.</thought>
substitute_into_equation(equation: "det(Matrix([[S1, S2], [S3, S4]])) = 0", assignments: "{'S1': 'n*(n+1)/2', 'S2': 'n*(n+1)*2**(n-2)', 'S3': 'n*2**(n-1)', 'S4': '4**n'}", claimed_result: "n*(n+1)/2 * 4**n - n*(n+1)*2**(n-2) * n*2**(n-1) = 0")

<thought>Rewrite the determinant expansion to consolidate powers of 2.</thought>
rewrite_equation(equation: "n*(n+1)/2 * 4**n - n*(n+1)*2**(n-2) * n*2**(n-1) = 0", target_form: "simplified_powers", claimed_result: "n*(n+1)*2**(2*n-1) - n**2*(n+1)*2**(2*n-3) = 0")

<thought>Factor out n*(n+1)*2**(2n-3) from both terms.</thought>
factor_polynomial(expr: "n*(n+1)*2**(2*n-1) - n**2*(n+1)*2**(2*n-3)", var: "n", claimed_result: "n*(n+1)*2**(2*n-3) * (4 - n)")

<thought>Solve for n. Since n must be a positive integer, n = 4.</thought>
solve_polynomial(equation: "n*(n+1)*2**(2*n-3) * (4 - n) = 0", solve_for: "n", claimed_result: "{4}")

<thought>Apply the binomial reciprocal sum identity to find Sum(nCk/(k+1), k=0..n).</thought>
apply_theorem(theorem: "binomial_reciprocal_sum", conditions: "{'expression': 'Sum(nCk / (k+1), (k, 0, n))'}", conclusion_claimed: "(2**(n+1) - 1) / (n+1)", claimed_result: "(2**(n+1) - 1) / (n+1)")

<thought>Substitute n = 4 to get the final numerical answer.</thought>
evaluate_expression(expr: "(2**(n+1) - 1) / (n+1)", assignments: "{'n': 4}", claimed_result: "6.2")'''


EXAMPLE_2 = '''@problem_id "2022_P1_English_Mathematics_MCQ-Multiple_q3"
@source "JEE Advanced"
@correct_answer "ABD"

# Problem: Determine which of the given lines can be an edge of a tetrahedron
# formed by planes P1: 10x+15y+12z=60 and P2: -2x+5y+4z=20.

<thought>Evaluate option (A): parameterize the line as (1, 1, 1+5t) and substitute into P1.</thought>
solve_linear(equation: "Eq(10*(1) + 15*(1) + 12*(1+5*t) - 60, 0)", solve_for: "t", claimed_result: "23/60")

<thought>Substitute option (A) line into P2 to get the second intersection parameter.</thought>
solve_linear(equation: "Eq(-2*(1) + 5*(1) + 4*(1+5*t) - 20, 0)", solve_for: "t", claimed_result: "13/20")

<thought>Distinct t values for P1 and P2 mean the line meets the planes at distinct points — a valid edge.</thought>
apply_theorem(theorem: "line_plane_intersection_distinct", conditions: "{'t1': '23/60', 't2': '13/20'}", conclusion_claimed: "True", claimed_result: "True")

<thought>Evaluate option (B): parameterize as (6-5t, 2t, 3t) and substitute into P1.</thought>
solve_linear(equation: "Eq(10*(6-5*t) + 15*(2*t) + 12*(3*t) - 60, 0)", solve_for: "t", claimed_result: "0")

<thought>Substitute option (B) line into P2.</thought>
solve_linear(equation: "Eq(-2*(6-5*t) + 5*(2*t) + 4*(3*t) - 20, 0)", solve_for: "t", claimed_result: "1")

<thought>t=0 for P1 and t=1 for P2 — distinct points, so B is a valid edge.</thought>
apply_theorem(theorem: "line_plane_intersection_distinct", conditions: "{'t1': '0', 't2': '1'}", conclusion_claimed: "True", claimed_result: "True")

<thought>Evaluate option (C): parameterize as (-2t, 5t+4, 4t) and substitute into P1.</thought>
solve_linear(equation: "Eq(10*(-2*t) + 15*(5*t+4) + 12*(4*t) - 60, 0)", solve_for: "t", claimed_result: "0")

<thought>Substitute option (C) line into P2.</thought>
solve_linear(equation: "Eq(-2*(-2*t) + 5*(5*t+4) + 4*(4*t) - 20, 0)", solve_for: "t", claimed_result: "0")

<thought>Same t=0 for both planes — the line meets both planes at the same vertex. Not a valid edge.</thought>
informal_step(claim: "Option (C) is invalid", justification: "Intersection occurs at a single common point for both planes.", claimed_result: "False")

<thought>Evaluate option (D): rewrite substitution into P2 to check if the line lies entirely on P2.</thought>
rewrite_expression(expr: "-2*(t) + 5*(-2*t+4) + 4*(3*t) - 20", target_form: "0", claimed_result: "0")

<thought>Identically zero for all t means the line lies completely on P2 — a valid edge.</thought>
apply_theorem(theorem: "line_contained_in_plane", conditions: "{'result': '0'}", conclusion_claimed: "True", claimed_result: "True")

<thought>Aggregate: A valid, B valid, C invalid, D valid.</thought>
select_multiple_answers(results: "{'A': 'True', 'B': 'True', 'C': 'False', 'D': 'True'}", claimed_result: "['A', 'B', 'D']")'''


EXAMPLE_3 = '''@problem_id "2023_P1_English_Mathematics_MCQ-Multiple_q3"
@source "JEE Advanced"
@correct_answer "BCD"

# Problem: f(x) = x^3/3 - x^2 + 5x/9 + 17/36 divides the unit square S into
# a red region R (y <= f(x)) and green region G (y > f(x)).
# A horizontal line L_h is at height h. Determine which statements hold.

<thought>Define f(x) for this problem.</thought>
assign_variable(var: "f", expr: "x**3/3 - x**2 + (5/9)*x + 17/36", claimed_result: "f = x**3/3 - x**2 + 5*x/9 + 17/36")

<thought>Compute the red area by integrating f from 0 to 1.</thought>
evaluate_integral_equation(equation: "Eq(Area_red, Integral(x**3/3 - x**2 + 5*x/9 + 17/36, (x, 0, 1)))", claimed_result: "Eq(Area_red, 1/2)")

<thought>Green area = 1 - Area_red since S is a unit square.</thought>
evaluate_expression(expr: "1 - Area_red", assignments: "{'Area_red': '1/2'}", claimed_result: "1/2")

<thought>Option (A): geometric analysis shows the green region is not bisected by any h in [1/4, 2/3]. False.</thought>
informal_step(claim: "Option (A) is false", justification: "Geometric analysis shows the green region above L_h is not bisected for h in [1/4, 2/3].", claimed_result: "False")

<thought>Option (B): apply IVT to red_below(h) - red_above(h) on [1/4, 2/3]. True.</thought>
apply_theorem(theorem: "intermediate_value_theorem", conditions: "{'expression': 'red_below(h) - red_above(h)', 'interval': '[1/4, 2/3]', 'target_value': '0'}", conclusion_claimed: "True", claimed_result: "True")

<thought>Option (C): apply IVT to green_above(h) - red_below(h) on [1/4, 2/3]. True.</thought>
apply_theorem(theorem: "intermediate_value_theorem", conditions: "{'expression': 'green_above(h) - red_below(h)', 'interval': '[1/4, 2/3]', 'target_value': '0'}", conclusion_claimed: "True", claimed_result: "True")

<thought>Option (D): apply IVT to red_above(h) - green_below(h) on [1/4, 2/3]. True.</thought>
apply_theorem(theorem: "intermediate_value_theorem", conditions: "{'expression': 'red_above(h) - green_below(h)', 'interval': '[1/4, 2/3]', 'target_value': '0'}", conclusion_claimed: "True", claimed_result: "True")

<thought>Aggregate: B, C, D are correct.</thought>
select_multiple_answers(results: "{'A': 'False', 'B': 'True', 'C': 'True', 'D': 'True'}", claimed_result: "['B', 'C', 'D']")'''


# ─── Registry-aware prompt adaptation ───────────────────────────────
#
# Everything below exists for the registry-size ablation
# (eval/jee-adv-evals/build_subset_registries.py), which runs this same prompt
# template against registries as small as 4 types. Two parts of the prompt were
# written against the shipped registry and name type ids directly:
#
#   1. the "When to Use Each Type" advice and the syntax rules' terminal-step
#      instructions, and
#   2. the three few-shot examples, which between them call eleven types and
#      four theorems.
#
# Left alone, a 4-type registry would be handed a prompt telling it to use
# `evaluate_expression`, plus three worked examples demonstrating vocabulary the
# compiler will reject as a semantic error -- so the small rungs would measure
# "we lied to the model" rather than "the registry is small".
#
# ADAPTATION IS OPT-IN, AND ONLY THE ABLATION OPTS IN.
# ----------------------------------------------------
# A registry is adapted only if it carries a `size_ablation` key, which
# build_subset_registries.py writes on every rung and nothing else writes at
# all. Consequence: on registry.json and on every per-exam registry, every
# function below is bypassed and the generated prompt is byte-identical to the
# pre-ablation one, so no published number moves. Checked by
# test_generate_prompt.py.
#
# Why a flag rather than diffing against the shipped registry: the examples
# already carry four theorem ids and two type ids that are in NO registry
# (`binomial_sum_identities`, `binomial_reciprocal_sum`,
# `line_plane_intersection_distinct`, `line_contained_in_plane`,
# `rewrite_equation`, `assign_variable`). A diff-based rule would leave those
# in place at every rung, which defeats the point at the small end; a rule that
# requires every call to resolve removes them everywhere in the ladder. The
# flag lets the ladder be internally uniform without touching the main arm.
#
# It also means the ladder's top rung is NOT prompt-identical to
# mt-audited-jee-22T75Th -- it has six fewer dangling references. That is why
# the top rung is re-run under the ablation tag instead of being read off the
# existing audited run; the two are a prompt-hygiene comparison, not the same
# cell. Those six dangling references are a real defect in the main-results
# prompt, and fixing them there is a separate decision to make once the results
# are frozen.


def is_ablation_registry(registry):
    return bool(registry.get("size_ablation"))


# One guidance line -> the type ids it names. Under adaptation a line survives
# only if this registry has all of them.
_GUIDANCE_LINES = [
    (("rewrite_expression",),
     "- For algebraic manipulation: use `rewrite_expression` (same value, different form)."),
    (("solve_linear", "rearrange_equation"),
     "- For equation solving: use `solve_linear`, or `rearrange_equation` + `solve_linear`."),
    (("substitute_value", "substitute_into_equation"),
     "- For substitution into expressions: use `substitute_value`. Into equations: use `substitute_into_equation`."),
    (("extract_coefficients", "extract_term_coefficient"),
     "- For extracting features: use `extract_coefficients`, `extract_term_coefficient`, or `extract_line_features`."),
    (("apply_theorem",),
     "- For applying named rules: use `apply_theorem` with a theorem from the list above."),
    (("evaluate_integral_equation",),
     "- For integration: use `evaluate_integral_equation`."),
    (("informal_step",),
     "- For steps you cannot express formally (geometric reasoning, visual reading): use `informal_step`."),
    (("select_answer",),
     "- ALWAYS end MCQ-Single / Matching problems with `select_answer`."),
    (("select_multiple_answers",),
     "- ALWAYS end MCQ-Multiple problems with `select_multiple_answers`."),
    (("evaluate_expression", "solve_linear"),
     "- For Numerical problems, end with `evaluate_expression` or `solve_linear` producing the numeric answer."),
]

# Fallbacks for the terminal-step rules, used once the ablation has removed the
# types those rules name. A Numerical question still needs the model told that
# the LAST step carries the answer, or the cell is unscoreable for a reason
# that has nothing to do with the model.
_NUMERICAL_TERMINALS = ["evaluate_expression", "solve_linear", "solve_polynomial",
                        "rewrite_expression", "substitute_value"]

_SYNTAX_SINGLE = "- For MCQ-Single and Matching problems, the last step MUST be `select_answer`."
_SYNTAX_MULTI = "- For MCQ-Multiple problems, the last step MUST be `select_multiple_answers`."
_SYNTAX_NUMERIC = ("- For Numerical problems, the last step MUST produce the final numeric value "
                   "via `evaluate_expression` or `solve_linear` — do NOT use `select_answer`.")

_FULL_SYNTAX_RULES = "\n".join([_SYNTAX_SINGLE, _SYNTAX_MULTI, _SYNTAX_NUMERIC])
_FULL_GUIDANCE = "\n".join(line for _needs, line in _GUIDANCE_LINES)


def _numerical_terminal_rule(registry):
    """The Numerical syntax rule, degraded to whatever terminals survive."""
    available = set(registry.get("types", {}))
    if "evaluate_expression" in available and "solve_linear" in available:
        return _SYNTAX_NUMERIC
    usable = [t for t in _NUMERICAL_TERMINALS if t in available]
    if usable:
        via = " or ".join("`%s`" % t for t in usable[:2])
        tail = "" if "select_answer" not in available else " — do NOT use `select_answer`"
        return ("- For Numerical problems, the last step MUST produce the final numeric "
                "value via %s%s." % (via, tail))
    return ("- For Numerical problems, the last step MUST produce the final numeric "
            "value as its `claimed_result`.")


def adapt_guidance(registry):
    """The "When to Use Each Type" block, filtered to this vocabulary."""
    if not is_ablation_registry(registry):
        return _FULL_GUIDANCE
    available = set(registry.get("types", {}))
    return "\n".join(line for needs, line in _GUIDANCE_LINES
                     if all(t in available for t in needs))


def adapt_syntax_rules(registry):
    """The three terminal-step bullets in the syntax block."""
    if not is_ablation_registry(registry):
        return _FULL_SYNTAX_RULES
    available = set(registry.get("types", {}))
    out = []
    if "select_answer" in available:
        out.append(_SYNTAX_SINGLE)
    if "select_multiple_answers" in available:
        out.append(_SYNTAX_MULTI)
    out.append(_numerical_terminal_rule(registry))
    return "\n".join(out)


_CALL_RE = re.compile(r"^([a-z_][a-z0-9_]*)\(")
_THEOREM_RE = re.compile(r'theorem:\s*"([^"]+)"')
_CLAIMED_RE = re.compile(r'claimed_result:\s*"((?:[^"\\]|\\.)*)"')

# An example rewritten past this share of its calls no longer demonstrates the
# type system; it reads as a licence to skip it. Dropped instead.
MAX_INFORMAL_SHARE_IN_EXAMPLE = 0.6


def _informal_fallback(type_id, call_text):
    """Rewrite one unavailable typed call as the escape hatch.

    The claimed value is carried over, so the example still reads as a complete
    derivation -- and it demonstrates the behaviour a small registry actually
    wants, which is that a step no type covers goes through `informal_step`
    rather than through an invented type id.
    """
    match = _CLAIMED_RE.search(call_text)
    return ('informal_step(claim: "step expressed informally", '
            'justification: "no registered type covers this operation (%s)", '
            'claimed_result: "%s")' % (type_id, match.group(1) if match else ""))


def adapt_example(example, registry):
    """Rewrite an example so every call resolves against this registry.

    Returns None when the example cannot be salvaged: either `informal_step`
    itself is absent, or too much of the example was rewritten.
    """
    if not is_ablation_registry(registry):
        return example
    available = set(registry.get("types", {}))
    theorems = set(registry.get("known_theorems", {}))
    if "informal_step" not in available:
        return None

    out, rewritten, calls = [], 0, 0
    for line in example.split("\n"):
        match = _CALL_RE.match(line)
        if not match:
            out.append(line)
            continue
        calls += 1
        type_id = match.group(1)
        theorem_match = _THEOREM_RE.search(line)
        bad_theorem = bool(theorem_match) and theorem_match.group(1) not in theorems
        if type_id in available and not bad_theorem:
            out.append(line)
            continue
        out.append(_informal_fallback(type_id, line))
        rewritten += 1

    if calls and rewritten / calls > MAX_INFORMAL_SHARE_IN_EXAMPLE:
        return None
    return "\n".join(out)


def adapt_examples(registry):
    """[(heading, example_text)] for the examples this registry can support."""
    headings = [
        "Numerical — binomial determinant",
        "MCQ-Multiple — 3D geometry (lines and planes)",
        "MCQ-Multiple — calculus / IVT",
    ]
    out = []
    for heading, example in zip(headings, (EXAMPLE_1, EXAMPLE_2, EXAMPLE_3)):
        adapted = adapt_example(example, registry)
        if adapted is not None:
            out.append((heading, adapted))
    return out


# A worked example written against the KERNEL types alone
# (build_subset_registries.KERNEL_TYPES), for the rung where none of the three
# real examples survives adaptation.
#
# It exists to remove a confound, not to help the model. r04 with no example at
# all would differ from every other rung on two variables -- vocabulary size and
# whether the prompt demonstrates the language -- and the second is not the one
# being measured. So r04 gets a demonstration of the same shape and length
# discipline as the others, using only what r04 has. It deliberately does NOT
# make the escape hatch look like the preferred move: the prose says the
# opposite, which is the honest framing of a registry that cannot express the
# mathematics.
KERNEL_EXAMPLE = '''@problem_id "example_minimal"
@source "JEE Advanced"
@correct_answer "C"

# Problem: an MCQ whose options are four candidate values of a definite integral.

<thought>Write the problem statement in formal notation before reasoning about it.</thought>
translate_to_formal(statement: "the area under y = x**2 between x = 0 and x = 1", formal: "Integral(x**2, (x, 0, 1))", claimed_result: "Integral(x**2, (x, 0, 1))")

<thought>No registered type evaluates a definite integral, so this step is recorded as informal and is NOT verified. State exactly what was done and what it produced.</thought>
informal_step(claim: "Integral(x**2, (x, 0, 1)) = 1/3", justification: "Antiderivative x**3/3 evaluated at the endpoints gives 1/3 - 0.", claimed_result: "1/3")

<thought>Option (C) is the one equal to 1/3.</thought>
select_answer(result: "1/3", choices: "{'A': '1', 'B': '1/2', 'C': '1/3', 'D': '2/3'}", claimed_result: "C")'''


def render_examples(registry):
    examples = adapt_examples(registry)
    if not examples:
        if is_ablation_registry(registry) and all(
                t in registry.get("types", {})
                for t in ("translate_to_formal", "informal_step", "select_answer")):
            examples = [("minimal — escape hatches only", KERNEL_EXAMPLE)]
        else:
            # Nothing survived and the kernel example does not fit either. Saying
            # so beats shipping a heading with no body, and a run that hits this
            # should be visible in the prompt it was run under.
            return ("## Examples\n\nNo worked example is available for a registry this "
                    "small. Follow the syntax rules above literally: one call per line, "
                    "every call carrying `claimed_result`, `<thought>` tags for the prose.")
    body = "\n\n".join("### Example %d: %s\n```\n%s\n```" % (i, heading, text)
                       for i, (heading, text) in enumerate(examples, 1))
    return "## Examples\n\n%s" % body


def generate_type_reference(registry):
    """Generate compact type reference from registry."""
    lines = []
    types = registry["types"]

    for type_id, typedef in types.items():
        sig = typedef.get("signature", {})
        inputs = sig.get("inputs", {})
        output = sig.get("output", "?")
        input_str = ", ".join(f'{k}: "{v}"' for k, v in inputs.items())
        desc = typedef["description"]
        category = typedef.get("category", "?")
        verify = typedef.get("verify", {})
        is_verified = verify.get("code") is not None

        lines.append(f"### {type_id}")
        lines.append(f"  {desc}")
        lines.append(f"  Signature: ({input_str}) -> {output}")
        lines.append(f"  Category: {category} | Verified: {'yes' if is_verified else 'no'}")

        preconds = typedef.get("preconditions", [])
        if preconds:
            lines.append(f"  Preconditions: {'; '.join(preconds)}")

        lines.append("")

    return "\n".join(lines)


def generate_theorem_reference(registry):
    """Generate compact theorem reference from registry."""
    theorems = registry.get("known_theorems", {})
    if not theorems:
        return "No theorems registered."

    lines = []
    for tid, theorem in theorems.items():
        lines.append(f"- `{tid}` ({theorem.get('domain', '?')}): "
                     f"{theorem.get('conclusion', '')}")

    return "\n".join(lines)


def generate_system_prompt(registry, answer_header=True):
    """Generate the full system prompt for LLM evaluation.

    `answer_header=False` drops the `@correct_answer` directive -- from the
    syntax rules and from every worked example -- and leaves everything else
    byte-identical. Opt-in (hardset_mathtypes_runner --no-answer-header); the
    default reproduces the prompt every published cell was produced under.

    Why it exists: the directive asks the model to state its answer BEFORE the
    derivation, under a name that reads like system-supplied metadata. Weaker
    models write a guess there and then argue with it as if it were the key
    ("the correct_answer is 2 ... usually that is what the system checks").
    Measured over the audited runs: 39% of Gemma 4 31B's cells and 16% of Qwen
    3.8 27B's reason about their own header in the program body, against 0-2%
    for every other solver. Nothing downstream reads the directive -- the
    answer is always extracted from the steps -- so dropping it removes the
    anchor and nothing else.
    """

    type_ref = generate_type_reference(registry)
    theorem_ref = generate_theorem_reference(registry)
    # Registry-aware on a small registry, a no-op on the full one -- see the
    # "Registry-aware prompt adaptation" block above.
    syntax_terminals = adapt_syntax_rules(registry)
    usage_guidance = adapt_guidance(registry)
    examples_block = render_examples(registry)
    informal_note = (
        "\n- Use `informal_step` ONLY for genuinely unverifiable reasoning "
        "(geometric intuition, visual extraction). Do NOT use it for arithmetic or algebra."
        if "informal_step" in registry.get("types", {}) else "")

    prompt = f"""You are a mathematical reasoning agent. You solve math problems by writing step-by-step solutions in MathTypes, a typed language for verifiable mathematical reasoning.

## MathTypes Syntax

Each line is a function call with named parameters:
```
type_name(param1: "value1", param2: "value2", claimed_result: "your_answer")
```

Rules:
- Every function call MUST include `claimed_result` — this is the answer you claim for that step.
- All values are strings in double quotes. Use SymPy syntax for math expressions:
  - Powers: `x**2` (not x^2)
  - Fractions: `Rational(1,7)` or `1/7` for numerical fractions
  - Functions: `sqrt(x)`, `sin(x)`, `Abs(x)`
  - Multiplication: `3*x` (explicit asterisk)
- Dict values use Python syntax inside quotes: `"{{'x': 5, 'y': 8}}"`
- Use `<thought>...</thought>` tags before each step to explain your reasoning in natural language. These are comments and do not affect compilation.
- Lines starting with `#` are comments.
- Start with `@problem_id`, `@source`, `@correct_answer` directives.
{syntax_terminals}

## Available Types

{type_ref}

## Known Theorems (for use with apply_theorem)

{theorem_ref}

## When to Use Each Type

{usage_guidance}

## Important

- Break your solution into atomic steps. One operation per line.
- Do NOT combine multiple operations. "Substitute and simplify" is TWO steps.
- Your `claimed_result` is verified by a symbolic math engine — but it can only check the steps you actually write. Reasoning you leave in comments or do in your head is never checked, so a wrong answer reached that way will pass silently. Put the work in the steps.{informal_note}

{examples_block}

## Your Task

Solve the given JEE Advanced problem by writing MathTypes code. Output ONLY the .mt code — no explanations before or after. Start with @directives, then solve step by step."""

    if not answer_header:
        prompt = prompt.replace(
            "- Start with `@problem_id`, `@source`, `@correct_answer` directives.",
            "- Start with `@problem_id` and `@source` directives.")
        prompt = re.sub(r"^@correct_answer .*\n", "", prompt, flags=re.MULTILINE)
    return prompt


def generate_user_prompt(problem):
    """Generate the user message for a specific JEE Advanced problem."""
    qid_slug = problem.get("_qid_slug", problem.get("question_id", "unknown"))
    qt = problem.get("question_type", "MCQ-Single")
    language = problem.get("language", "English")
    section_instructions = problem.get("section_instructions", "")
    correct = problem.get("answer", "")

    base = (
        f"Problem ID: {qid_slug}\n"
        f"Source: JEE Advanced\n"
        f"Language: {language}\n"
        f"Question Type: {qt}\n"
    )

    if section_instructions:
        base += f"\nSection Instructions:\n{section_instructions}\n"

    if qt == "MCQ-Multiple":
        task = (
            "\nThe question is shown in the image above.\n\n"
            "ONE OR MORE of the four options (A, B, C, D) may be correct.\n"
            "Evaluate each option, then end your solution with:\n"
            '  select_multiple_answers(results: "{\'A\': \'True/False\', \'B\': \'True/False\', '
            '\'C\': \'True/False\', \'D\': \'True/False\'}", claimed_result: "[\'X\', \'Y\', ...]")\n'
            "\nWrite your solution as MathTypes code. Output ONLY the .mt code."
        )
    elif qt == "Numerical":
        task = (
            "\nThe question is shown in the image above.\n\n"
            "This is a Numerical question. Your final step must produce the numerical answer.\n"
            "Use evaluate_expression or solve_linear for the final computation.\n"
            "Do NOT use select_answer — instead, end with the step that produces the final numerical value.\n"
            "\nWrite your solution as MathTypes code. Output ONLY the .mt code."
        )
    else:
        # MCQ-Single and Matching
        task = (
            "\nThe question is shown in the image above.\n\n"
            "ONLY ONE of the four options (A, B, C, D) is correct.\n"
            "End your solution with:\n"
            '  select_answer(result: "...", choices: "{\'A\': \'...\', \'B\': \'...\', '
            '\'C\': \'...\', \'D\': \'...\'}", claimed_result: "X")\n'
            "\nWrite your solution as MathTypes code. Output ONLY the .mt code."
        )

    return base + task


def generate_correction_prompt(mt_code, compiler_output):
    """Generate the correction prompt for the feedback loop."""
    return f"""Your MathTypes code had verification errors. Here is your code and the compiler output:

## Your Code
```
{mt_code}
```

## Compiler Output
```
{compiler_output}
```

Fix the errors in your MathTypes code. Output ONLY the corrected .mt code — no explanations."""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate MathTypes LLM prompt (JEE Advanced)")
    parser.add_argument("--out", help="Save prompt to file")
    parser.add_argument("--registry", default=REGISTRY_PATH)
    parser.add_argument("--stats", action="store_true", help="Show token estimate")

    args = parser.parse_args()
    registry = json.load(open(args.registry, encoding="utf-8"))
    prompt = generate_system_prompt(registry)

    if args.stats:
        tokens = len(prompt) // 4
        print(f"System prompt: ~{tokens} tokens ({len(prompt)} chars)")
        print(f"Types: {len(registry['types'])}")
        print(f"Theorems: {len(registry.get('known_theorems', {}))}")
        print(f"Examples: 3 (JEE Advanced)")
    elif args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(prompt)
        print(f"Prompt saved to: {args.out} ({len(prompt)} chars)")
    else:
        print(prompt)
