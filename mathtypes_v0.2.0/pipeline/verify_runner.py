"""Runs an annotation through pipeline/verifier.py, extended with the one
behavior v0.1.0 never had: writing `verified`/`error_detail` back onto each
step (v0.1.0's ingestion "just recorded verified: null and stopped" —
presentation.md:430-431), and a fifth status, UNRESOLVED, for steps that
depend on a type/theorem the model just proposed in this same response.

Why UNRESOLVED has to exist: a step that uses a *proposed* type isn't wrong
just because the registry doesn't have that type yet — the registry is
what's incomplete, not necessarily the step. Scoring it as FAIL would burn
the 5-attempt self-correction budget rewriting a step that was fine all
along (see mathtypes_v0.2.0/example.md:106-111, the Illustration 1.1 /
boole_inequality_union_bound case this is modeled on). So we build an
"effective registry" — the frozen registry plus this annotation's own
new_types/new_theorems, kept in memory only, never persisted — and verify
against that. A step that passes there is UNRESOLVED (staging case, not a
failure); a step that fails there is a genuine FAIL regardless of registry
state, because even the model's own proposed definition rejects it.
"""

from __future__ import annotations

import copy
from typing import Any

from . import config, registry_io, validate, verify_pool
from . import verifier as v1_verifier

STATUSES_NEEDING_CORRECTION = {"FAIL", "ERROR"}


def _run_step(step: dict, effective_registry: dict, timeout_s: float):
    """Verifies one step in a child process that can be killed on overrun.

    This used to run fn(*args) on a daemon thread and abandon it on timeout,
    reasoning that "a timed-out call just keeps burning CPU in an abandoned
    thread until the process itself exits, which is the acceptable side of
    this tradeoff." It was not acceptable: the abandoned thread holds the
    GIL. On 2026-09-17 one abandoned sympy heuristic-GCD call pinned a core
    for 45+ minutes and took the entire console down with it — the timeout
    fired and returned ERROR exactly as designed, and the server died
    anyway. A thread cannot be killed, so the work has to live somewhere
    that can. See verify_worker.py and verify_pool.py.
    """
    worker = verify_pool.get_worker()
    worker.set_registry(effective_registry)
    status, detail = worker.verify_step(step, timeout_s)

    # Name the culprit on a timeout. The 2026-09-17 incident could only be
    # narrowed to "one of 30 theorems across the three live registries",
    # because the abandoned thread took its identity with it and nothing in
    # the recorded ERROR said which theorem body had been executing. For
    # apply_theorem the offender is inputs['theorem'] — a registry entry
    # someone has to go and fix — so it belongs in the detail rather than in
    # a stack trace nobody kept.
    if status == "ERROR" and detail and "timed out" in detail:
        tid = step.get("type_id", "?")
        inputs = step.get("inputs", {})
        theorem = inputs.get("theorem") if isinstance(inputs, dict) else None
        who = f"theorem '{theorem}'" if theorem else f"type '{tid}'"
        detail = f"{detail} [offending step: {who}, step {step.get('step_number', '?')}]"
    return status, detail


def build_effective_registry(registry: dict, annotation: dict) -> tuple[dict, set[str], set[str]]:
    canonical_type_ids = set(registry["types"].keys())
    canonical_theorem_ids = set(registry.get("known_theorems", {}).keys())

    effective = copy.deepcopy(registry)
    new_types = annotation.get("new_types", []) or []
    new_theorems = annotation.get("new_theorems", []) or []
    effective = registry_io.merge_types_into_registry(effective, new_types, annotation.get("problem_id", ""))
    effective = registry_io.merge_theorems_into_registry(effective, new_theorems, annotation.get("problem_id", ""))
    return effective, canonical_type_ids, canonical_theorem_ids


def _is_proposal_dependent(step: dict, canonical_type_ids: set[str], canonical_theorem_ids: set[str]) -> bool:
    tid = step.get("type_id")
    if tid not in canonical_type_ids:
        return True
    if tid == "apply_theorem":
        inputs = step.get("inputs", {})
        theorem = inputs.get("theorem", "") if isinstance(inputs, dict) else ""
        if theorem and theorem not in canonical_theorem_ids:
            return True
    return False


def verify_annotation(annotation: dict, registry: dict) -> dict:
    """Verifies every step, writes `verified`/`error_detail` back onto the
    step dicts in place, and returns an aggregate report including a
    `verify_status` per step (PASS/FAIL/UNVERIFIED/ERROR/UNRESOLVED)."""
    # The dispatch table is no longer built here: it holds function objects,
    # which cannot cross a process boundary, so the worker builds its own
    # from the registry it is sent once per annotation.
    effective_registry, canonical_types, canonical_theorems = build_effective_registry(registry, annotation)

    steps = annotation.get("solution_steps", [])
    report = {
        "problem_id": annotation.get("problem_id", "unknown"),
        "total_steps": len(steps),
        "passed": 0, "failed": 0, "unverified": 0, "errors": 0, "unresolved": 0,
        "first_failure": None,
        "step_results": [],
    }

    for step in steps:
        tid = step.get("type_id", "")
        type_def = effective_registry.get("types", {}).get(tid, {})

        if validate.is_needs_new_method(type_def):
            # This type's own proposal declares no fixed dispatch strategy
            # fits (annotate_fused.md's sanctioned escape valve). Calling
            # into verify_step would just hit STRATEGY_TABLE's "Unknown
            # verification method" fallback and come back ERROR — which
            # used to send this straight back through the self-correction
            # loop asking the model to "fix" a step that isn't wrong, just
            # unverifiable until someone implements the method it correctly
            # says is missing. UNRESOLVED here, same as any other
            # proposal-pending-merge case, stops that loop immediately.
            status = "UNRESOLVED"
            detail = ("This type's proposed verify.method is NEEDS_NEW_METHOD — no fixed "
                      "dispatch strategy fits. Staged separately for engineering review; "
                      "this step's correctness isn't assessed until a real method lands.")
        else:
            status, detail = _run_step(step, effective_registry, config.VERIFY_STEP_TIMEOUT_S)
            proposal_dependent = _is_proposal_dependent(step, canonical_types, canonical_theorems)

            if proposal_dependent and status == "PASS":
                status = "UNRESOLVED"
                detail = "Verifies against the proposed (not yet merged) type/theorem definition."
            elif proposal_dependent and status in ("ERROR", "UNVERIFIED"):
                detail = f"[proposal pending merge] {detail or ''}".strip()
            # FAIL stays FAIL even when proposal-dependent — the proposed
            # definition itself rejected the step, which is a real problem
            # whether or not the registry ever gains that definition.

        step["verify_status"] = status
        step["verified"] = True if status == "PASS" else (False if status == "FAIL" else None)
        step["error_detail"] = detail if status in ("FAIL", "ERROR") else None

        report["step_results"].append({
            "step": step.get("step_number", "?"),
            "type": step.get("type_id", "?"),
            "status": status,
            "detail": detail,
        })

        if status == "PASS":
            report["passed"] += 1
        elif status == "FAIL":
            report["failed"] += 1
            if report["first_failure"] is None:
                report["first_failure"] = step.get("step_number", "?")
        elif status == "UNVERIFIED":
            report["unverified"] += 1
        elif status == "UNRESOLVED":
            report["unresolved"] += 1
        else:
            report["errors"] += 1

    scoreable = report["total_steps"] - report["unverified"] - report["unresolved"]
    report["coverage"] = scoreable / report["total_steps"] if report["total_steps"] else 0.0
    report["accuracy"] = report["passed"] / scoreable if scoreable else None
    report["needs_correction"] = report["failed"] > 0 or report["errors"] > 0

    return report
