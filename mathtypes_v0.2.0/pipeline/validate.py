"""Structural validation of an LLM annotation against the registry.

Ported verbatim from tools/gemini_automation_tool/pipeline.py:155-216
(`validate_annotation`) — this logic doesn't need to change, per the plan;
it only needed to run without a human in the middle of every problem.
"""

from __future__ import annotations

NEEDS_NEW_METHOD_SENTINEL = "NEEDS_NEW_METHOD"


def is_needs_new_method(type_proposal: dict) -> bool:
    return type_proposal.get("verify", {}).get("method") == NEEDS_NEW_METHOD_SENTINEL


def validate_annotation(annotation: dict, registry: dict) -> list[str]:
    """Return a list of human-readable issue strings; empty means valid."""
    issues: list[str] = []
    known_types = set(registry["types"].keys())
    known_theorems = set(registry.get("known_theorems", {}).keys())

    new_type_ids = {nt["id"] for nt in annotation.get("new_types", []) if "id" in nt}
    new_theorem_ids = {nt.get("theorem_id", "") for nt in annotation.get("new_theorems", [])}

    steps = annotation.get("solution_steps", [])
    if not steps:
        issues.append("solution_steps is empty")

    for step in steps:
        tid = step.get("type_id")
        if not tid:
            issues.append(f"Step {step.get('step_number')}: missing type_id")
        elif tid not in known_types and tid not in new_type_ids:
            issues.append(
                f"Step {step.get('step_number')}: type '{tid}' not in registry "
                f"and not in new_types proposal"
            )

        if tid in known_types:
            expected_inputs = set(
                registry["types"][tid].get("signature", {}).get("inputs", {}).keys()
            )
            actual_inputs = set(step.get("inputs", {}).keys())
            if expected_inputs and actual_inputs != expected_inputs:
                missing = expected_inputs - actual_inputs
                extra = actual_inputs - expected_inputs
                if missing:
                    issues.append(
                        f"Step {step.get('step_number')}: missing inputs "
                        f"{missing} for type '{tid}'"
                    )
                if extra:
                    issues.append(
                        f"Step {step.get('step_number')}: unexpected inputs "
                        f"{extra} for type '{tid}'"
                    )

        if tid == "apply_theorem":
            inputs = step.get("inputs", {})
            theorem_name = inputs.get("theorem", "") if isinstance(inputs, dict) else ""
            if (theorem_name and theorem_name not in known_theorems
                    and theorem_name not in new_theorem_ids):
                issues.append(
                    f"Step {step.get('step_number')}: theorem '{theorem_name}' "
                    f"not in registry and not in new_theorems proposal"
                )

    # Structural checks on the proposals themselves — these weren't in the
    # original (proposals only had to pass a human's eyeball there); needed
    # now that acceptance can be gated by an LLM reviewer instead.
    for nt in annotation.get("new_types", []):
        for required in ("id", "name", "description", "signature"):
            if required not in nt:
                issues.append(f"new_types: proposal missing required field '{required}'")
        method = nt.get("verify", {}).get("method")
        # NEEDS_NEW_METHOD is a deliberate, sanctioned signal (annotate_fused.md
        # tells the model to use it when no fixed strategy fits) — NOT a
        # structural error. Bouncing it back through "fix these issues" was
        # the actual bug: the model can't satisfy that loop when it's right
        # that nothing fits, so it just burns the retry budget. It gets
        # routed to a human via the proposals path instead — see
        # orchestrator.py and registry_io.stage_needs_new_method_type.
        if method and method != NEEDS_NEW_METHOD_SENTINEL and method not in _KNOWN_VERIFY_METHODS:
            issues.append(
                f"new_types['{nt.get('id', '?')}']: verify.method '{method}' is not one "
                f"of the fixed dispatch strategies {sorted(_KNOWN_VERIFY_METHODS)} "
                f"(use '{NEEDS_NEW_METHOD_SENTINEL}' if genuinely none fit)"
            )

    for nt in annotation.get("new_theorems", []):
        for required in ("theorem_id", "conditions", "conclusion", "verification"):
            if required not in nt:
                issues.append(f"new_theorems: proposal missing required field '{required}'")

    return issues


# Kept in sync with pipeline/verifier.py:STRATEGY_TABLE. prompt.md's
# original list omitted `verify_add_equations`, which verifier.py *does*
# implement (verifier.py:822,870) — see prompts/annotate_fused.md.
_KNOWN_VERIFY_METHODS = {
    "sympy_solve", "sympy_subs", "sympy_subs_equation", "sympy_subs_eval", "check_equivalence",
    "sympy_factor", "sympy_poly_coeffs", "sympy_coeff", "sympy_equivalence",
    "dict_match", "verify_equation_substitution", "verify_slope_and_intercept",
    "verify_multiple_choice", "verify_add_equations", "theorem_lookup", "none",
    # 2026-09-17: the five strategies written to drain
    # staging/needs_new_verify_method/, plus the two the CMI audit added for
    # the definitions it demoted out of known_theorems.
    "sympy_solve_inequality", "verify_filter_set", "verify_integers_in_interval",
    "verify_curve_features", "verify_extremum_from_bound", "verify_counterexample",
    "verify_relational_rewrite", "verify_relational_substitution",
    "verify_apply_to_both_sides", "verify_series_coefficient", "verify_contour_integral",
    # 2026-09-17: the two the TMUA audit added for the operations it demoted
    # out of known_theorems -- real_inequality_implication (a conclusion built
    # verbatim from its own hypothesis) and reflection_in_horizontal_line
    # (y = 2*c - g(x), with no hypothesis that can fail).
    "verify_condition_implication", "verify_graph_transformation",
    # 2026-09-17: the one the CSIR-NET audit added for transitivity_of_equality,
    # whose own conditions conceded that no hypothesis it states can fail.
    "verify_chain_equations",
}

# Single source of truth for what each dispatch strategy does and expects,
# so both annotate_fused.md and review.md can inject the SAME up-to-date
# table via a placeholder instead of each hand-maintaining their own
# markdown copy. That drift already happened once for real: neither prompt
# knew about `sympy_subs_equation` until this table was added alongside it.
# `expected_fields` is verified against the live registry's actual
# signatures (registry.json, cross-checked per-method), not guessed.
VERIFY_METHOD_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "check_equivalence": (
        "ANY transform into an equivalent form: rewriting, simplifying, differentiating, "
        "integrating, substituting, vector operations, series expansion, powers, integral "
        "reflection, general algebraic manipulation. Default when unsure.",
        "expr / expression / equation / eq1 (first match wins)"),
    "sympy_subs_eval": (
        "Evaluating an expression to a concrete value given known assignments: distances, "
        "norms, counts, centroids, rounding, variable assignment, formula evaluation.",
        "expr, assignments"),
    "sympy_solve": ("Solving an equation yields the claimed root(s) (linear, polynomial, systems).",
                     "equation, solve_for"),
    "sympy_subs": ("Substituting a single variable into an expression and simplifying.",
                    "expr, var, val"),
    "sympy_subs_equation": (
        "Substituting a subexpression (old_expr -> new_expr) into BOTH sides of an equation. "
        "Use this, not sympy_subs, when what's being substituted into is itself an equation.",
        "equation, old_expr, new_expr"),
    "sympy_equivalence": ("Two equations are equivalent via lhs-rhs differencing.", "equation"),
    "sympy_factor": ("A factored form expands back to the original.", "expr"),
    "sympy_poly_coeffs": ("All polynomial coefficients match a claimed dict.", "equation, form, var"),
    "sympy_coeff": ("A single term's coefficient matches.", "equation, var"),
    "verify_equation_substitution": ("Substituting into an equation gives the claimed equation.",
                                      "equation, assignments"),
    "verify_slope_and_intercept": ("Slope and intercept extracted from a linear equation.",
                                    "equation, var"),
    "verify_add_equations": (
        "Adding two equations gives the claimed sum — needs two input fields read and summed; "
        "no single-input method can express this.", "eq1, eq2"),
    "verify_chain_equations": (
        "Chaining two equations that share a side: from a = b and b = c, conclude a = c. "
        "Use for transitivity steps rather than proposing a theorem for it — transitivity "
        "is a property of equality, not an implication with premises to discharge.",
        "eq1, eq2"),
    "dict_match": ("A computed value matches exactly one MCQ choice.", "result, choices"),
    "verify_multiple_choice": ("A boolean map over labels matches a claimed label set.", "results"),
    "verify_condition_implication": (
        "One condition on a real variable implies another, decided by comparing their real "
        "SOLUTION SETS. Use for 'this constraint is stronger than that one' steps rather "
        "than proposing a theorem whose conclusion restates its own hypothesis.",
        "antecedent, consequent, variable"),
    "verify_graph_transformation": (
        "A standard transformation of y = g(x) gives the claimed equation: translation, "
        "scaling, or reflection in the x-axis, the y-axis, y = c or x = c.",
        "graph_expr, plus one of line_y / line_x / reflect / scale_a / scale_b / "
        "translate_h / translate_k"),
    "theorem_lookup": ("A named theorem's conditions hold and its conclusion follows.",
                        "theorem, conditions, conclusion_claimed"),
    "none": ("Nothing — reserved for genuinely unverifiable reasoning (informal_step, "
             "translate_to_formal only).", "any"),
}
