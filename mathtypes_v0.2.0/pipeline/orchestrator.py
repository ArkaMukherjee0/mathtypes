"""The per-problem state machine.

Two layers, deliberately split:

  - Free functions (`annotate_with_self_correction`, `resume_with_feedback`,
    `run_llm_review`, ...) implement ANNOTATING -> CORRECTING -> VERIFYING
    and the independent LLM-reviewer call. They take a registry dict and a
    ledger callback and know nothing about SQLite or the GUI. `pilot/run_pilot.py`
    calls these directly — the pilot has a frozen registry and no human gate,
    so it never needs the rest of this module.

  - `ProductionOrchestrator` is the Store-backed wrapper that adds the human
    gate, registry merging, and resumability the interactive console needs.
    This is where AWAITING_HUMAN / MERGING / FLAGGED live.

Conversation continuity is the "same chat window" semantic from the brief:
correction turns, human rejection feedback, and reviewer critiques are all
appended to one growing `messages` list per problem, persisted via
Store.save_conversation so a restart resumes the actual conversation, not
just the last annotation.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import config, llm, registry_io, store as store_mod, validate, verify_runner

MALFORMED_JSON_RETRY_MSG = (
    "Your last response was not valid JSON (or wasn't ONLY a JSON object — "
    "no markdown fences, no prose before/after). Output the complete, "
    "corrected JSON object now, and nothing else."
)


# ───────────────────────── prompt assembly ─────────────────────────

def _load_prompt(name: str) -> str:
    return (config.PROMPTS_DIR / name).read_text(encoding="utf-8")


def render_metadata_block(problem: config.Problem) -> str:
    block = (
        f"- Book: {problem.book}\n- Chapter: {problem.chapter}\n"
        f"- Topic: {problem.topic}\n- Problem label: {problem.problem_label}\n"
        f"- Question type: {problem.question_type}\n- Has figure: {problem.has_figure}"
    )
    if problem.solution_image_path is not None:
        block += ("\n- Images: the first is the question, the second is the official worked "
                  "solution. Annotate the official solution's reasoning — do not solve it "
                  "your own way.")
    return block


def _extra_images(problem: config.Problem) -> list:
    return [problem.solution_image_path] if problem.solution_image_path is not None else []


def build_annotate_messages(problem: config.Problem, registry: dict) -> list[dict]:
    template = _load_prompt("annotate_fused.md")
    text = (template
            .replace("{{PROBLEM_ID}}", problem.id)
            .replace("{{SOURCE}}", problem.book)
            .replace("{{PROBLEM_METADATA}}", render_metadata_block(problem))
            .replace("{{REGISTRY_BLOCK}}", registry_io.format_registry_for_prompt(registry))
            # The annotator invokes theorems; it never executes their
            # verification bodies, so it gets the input contract instead of
            # the code. That block is ~87% of the registry context and is
            # replayed on every correction/justification turn, so this is the
            # largest single term in the per-problem prompt bill.
            .replace("{{THEOREMS_BLOCK}}",
                     registry_io.format_theorems_for_prompt(registry, include_verification=False))
            .replace("{{VERIFY_METHODS_BLOCK}}", registry_io.format_verify_methods_for_prompt()))
    return [llm.build_user_message(text, image_path=problem.image_path,
                                    extra_image_paths=_extra_images(problem))]


def parse_llm_json(text: str) -> Optional[dict]:
    """Tolerant JSON extraction: the prompt demands raw JSON only, but
    models sometimes wrap it in ```json fences or add a stray preamble
    anyway — strip those before giving up."""
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        try:
            return json.loads(text[brace_start:brace_end + 1])
        except json.JSONDecodeError:
            pass
    return None


def render_structural_issues_block(issues: list[str]) -> str:
    bullets = "\n".join(f"- {i}" for i in issues)
    return (
        "## Structural Validation Failed\n\n"
        "Your annotation has structural issues (type/theorem references or "
        "input signatures don't match the registry):\n\n"
        f"{bullets}\n\n"
        "Output your complete, corrected annotation as a single JSON object "
        "— fix these specific issues, leave everything else as-is."
    )


def render_failing_steps_block(annotation: dict, report: dict) -> str:
    steps_by_num = {s.get("step_number"): s for s in annotation.get("solution_steps", [])}
    lines = []
    for sr in report["step_results"]:
        if sr["status"] not in ("FAIL", "ERROR"):
            continue
        step = steps_by_num.get(sr["step"], {})
        lines.append(
            f"### Step {sr['step']} — {sr['status']}\n"
            f"- type_id: `{sr['type']}`\n"
            f"- thought: {step.get('thought', '')}\n"
            f"- inputs: `{json.dumps(step.get('inputs', {}))}`\n"
            f"- claimed_result: `{step.get('claimed_result', '')}`\n"
            f"- verifier detail: {sr['detail']}\n"
        )
    template = _load_prompt("correct.md")
    return template.replace("{{FAILING_STEPS_BLOCK}}", "\n".join(lines))


def _informal_ratio(annotation: dict) -> float:
    steps = annotation.get("solution_steps", [])
    if not steps:
        return 0.0
    return sum(1 for s in steps if s.get("type_id") == "informal_step") / len(steps)


def render_lazy_informal_block(annotation: dict) -> str:
    ratio = _informal_ratio(annotation)
    return (
        f"## Informal-Step Overuse ({ratio:.0%} of steps, no proposals)\n\n"
        "Over half your steps used `informal_step` and you proposed no new "
        "types/theorems. `informal_step` is an escape hatch for genuinely "
        "unformalizable reasoning, not a default — nothing else in this pipeline "
        "catches quiet overuse of it, since it can never fail verification. "
        "For EACH informal step, do one of:\n"
        "- Reassign it to an existing type if one actually fits (recheck the registry closely — "
        "modulus/argument algebra, direct substitution, and equivalence rewrites usually do fit "
        "`evaluate_expression`, `substitute_value`, or `rewrite_expression`/`check_equivalence` "
        "even when the step reads like a geometric claim)\n"
        "- Decompose it into a chain of existing types\n"
        "- Propose a new type/theorem via `new_types`/`new_theorems` if the operation is genuinely "
        "novel (e.g. a named geometric theorem like triangle congruence)\n"
        "- Only leave it as `informal_step` if it is truly a non-formalizable conceptual leap\n\n"
        "Output your complete, corrected annotation."
    )


def render_proposals_block(new_types: list[dict], new_theorems: list[dict]) -> str:
    parts = []
    for nt in new_types:
        parts.append(f"### Type `{nt.get('id')}` ({nt.get('name')})\n```json\n{json.dumps(nt, indent=2)}\n```")
    for nt in new_theorems:
        parts.append(f"### Theorem `{nt.get('theorem_id')}`\n```json\n{json.dumps(nt, indent=2)}\n```")
    return "\n\n".join(parts) if parts else "(none)"


# ───────────────────────── core annotate/correct loop ─────────────────────────

@dataclass
class AnnotationOutcome:
    annotation: Optional[dict]
    verify_report: Optional[dict]
    messages: list[dict]
    attempts_used: int
    flagged: bool
    flag_reason: str = ""
    calls: list = field(default_factory=list)
    cost_usd: float = 0.0
    justification: Optional[dict] = None
    # Flagged because a call failed (the provider), not because of anything
    # the model produced. See ProductionOrchestrator.flag_provider_errors.
    provider_error: bool = False

    @property
    def new_types(self) -> list[dict]:
        return (self.annotation or {}).get("new_types", []) or []

    @property
    def new_theorems(self) -> list[dict]:
        return (self.annotation or {}).get("new_theorems", []) or []

    @property
    def has_proposals(self) -> bool:
        return bool(self.new_types or self.new_theorems)


def _one_llm_json_turn(messages: list[dict], model: config.ModelSpec, ledger_fn, stage: str,
                        problem_id: str, max_tokens: Optional[int] = None) -> tuple:
    # `max_tokens`, when given, is a caller-supplied override (the GUI's
    # live-adjustable dial — see ProductionOrchestrator) for the
    # annotate/correct/regenerate stages; None falls back to config.py's
    # static default, which is what pilot/run_pilot.py and justify/review
    # calls still use unchanged.
    effective_max_tokens = max_tokens if max_tokens is not None else \
        config.MAX_TOKENS_BY_STAGE.get(stage, config.DEFAULT_MAX_TOKENS)
    result = llm.call_llm(model, messages, stage=stage, problem_id=problem_id, ledger_fn=ledger_fn,
                           max_tokens=effective_max_tokens)
    if result.ok:
        messages.append({"role": "assistant", "content": result.content})
    annotation = parse_llm_json(result.content) if result.ok else None
    return result, annotation


def _truncation_retry_message(result: "llm.LLMCallResult") -> str:
    if result.raw_finish_reason == "length":
        return (
            "Your last response was cut off before it finished — it hit the output length limit "
            "mid-JSON, not a content problem. You now have substantially more room. Output the "
            "complete JSON object again from the start, in full."
        )
    return MALFORMED_JSON_RETRY_MSG


def _iterate_until_verified(messages: list[dict], model: config.ModelSpec, registry: dict,
                             ledger_fn, problem_id: str, retry_budget: int,
                             start_attempt: int = 1, max_tokens: Optional[int] = None) -> AnnotationOutcome:
    attempt = start_attempt
    calls, total_cost = [], 0.0
    annotation, report = None, None
    flagged = False
    flag_reason = ""
    provider_error = False

    while True:
        stage = "annotate" if attempt == 1 else "correct"
        result, ann = _one_llm_json_turn(messages, model, ledger_fn, stage, problem_id, max_tokens=max_tokens)
        calls.append(result)
        total_cost += result.cost_usd

        if not result.ok:
            flagged = provider_error = True
            flag_reason = f"LLM call failed: {result.error}"
            break

        if ann is None:
            truncated = result.raw_finish_reason == "length"
            if attempt >= retry_budget:
                flagged = True
                flag_reason = (
                    f"Response still not valid JSON after {attempt} attempts"
                    + (" — kept getting cut off at the token limit even after it was raised; "
                       "this problem's solution may need decomposing differently, or the cap "
                       "raised further (see config.MAX_TOKENS_BY_STAGE)." if truncated else ".")
                )
                break
            messages.append({"role": "user", "content": _truncation_retry_message(result)})
            attempt += 1
            continue

        issues = validate.validate_annotation(ann, registry)
        if issues:
            annotation = ann
            if attempt >= retry_budget:
                flagged = True
                flag_reason = f"Structural validation still failing after {attempt} attempts: {issues[:3]}"
                break
            messages.append({"role": "user", "content": render_structural_issues_block(issues)})
            attempt += 1
            continue

        report = verify_runner.verify_annotation(ann, registry)
        annotation = ann

        # informal_step's verify.method is 'none' — it can never fail the
        # deterministic verifier, which makes it a zero-risk move for the
        # model. Nothing above catches a wall of informal_step with no
        # proposals, since it's not a FAIL/ERROR. Confirmed in practice on
        # wiley_objective_ch05_0009: 12/12 steps informal, 0 proposals, sailed
        # through as DONE even though the reviewer later judged most of those
        # steps as plainly expressible with existing types. This heuristic
        # catches the blatant case cheaply (no extra LLM call, so it applies
        # identically — and without favoring any one reviewer model — to both
        # the production orchestrator and the pilot grid).
        lazy_informal = _informal_ratio(ann) >= config.INFORMAL_RATIO_GATE and not (
            ann.get("new_types") or ann.get("new_theorems"))

        if report["needs_correction"] or lazy_informal:
            if attempt >= retry_budget:
                flagged = True
                if report["needs_correction"]:
                    bad_steps = [sr["step"] for sr in report["step_results"] if sr["status"] in ("FAIL", "ERROR")]
                    flag_reason = (f"Verification still failing after {attempt} attempts: "
                                    f"step(s) {bad_steps} FAIL/ERROR.")
                else:
                    flag_reason = (f"Informal-step overuse persisted after {attempt} attempts "
                                    f"({_informal_ratio(ann):.0%} informal, no proposals).")
                break
            feedback = render_failing_steps_block(ann, report) if report["needs_correction"] \
                else render_lazy_informal_block(ann)
            messages.append({"role": "user", "content": feedback})
            attempt += 1
            continue

        break  # all steps PASS / UNVERIFIED / UNRESOLVED — done

    return AnnotationOutcome(annotation=annotation, verify_report=report, messages=messages,
                              attempts_used=attempt, flagged=flagged, flag_reason=flag_reason,
                              calls=calls, cost_usd=total_cost, provider_error=provider_error)


def annotate_with_self_correction(problem: config.Problem, model: config.ModelSpec, registry: dict,
                                   ledger_fn: Optional[Callable[[dict], None]] = None,
                                   retry_budget: int = config.RETRY_BUDGET,
                                   max_tokens: Optional[int] = None) -> AnnotationOutcome:
    messages = build_annotate_messages(problem, registry)
    return _iterate_until_verified(messages, model, registry, ledger_fn, problem.id, retry_budget, 1,
                                    max_tokens=max_tokens)


def resume_with_feedback(messages: list[dict], feedback_text: str, model: config.ModelSpec,
                          registry: dict, ledger_fn, problem_id: str, retry_budget: int,
                          start_attempt: int, max_tokens: Optional[int] = None) -> AnnotationOutcome:
    messages = list(messages)
    messages.append({"role": "user", "content": feedback_text})
    return _iterate_until_verified(messages, model, registry, ledger_fn, problem_id, retry_budget, start_attempt,
                                    max_tokens=max_tokens)


def run_justification(outcome: AnnotationOutcome, model: config.ModelSpec, ledger_fn, problem_id: str) -> dict:
    template = _load_prompt("justify.md")
    text = template.replace("{{PROPOSALS_BLOCK}}",
                             render_proposals_block(outcome.new_types, outcome.new_theorems))
    messages = list(outcome.messages)
    messages.append({"role": "user", "content": text})
    result, parsed = _one_llm_json_turn(messages, model, ledger_fn, "justify", problem_id)
    outcome.messages = messages
    outcome.calls.append(result)
    outcome.cost_usd += result.cost_usd
    outcome.justification = parsed or {"error": result.error, "raw": result.content}
    return outcome.justification


def render_duplicate_warnings_block(new_types: list[dict], registry: dict,
                                     new_theorems: list[dict] | None = None) -> str:
    """The same lexical near-duplicate heuristic the GUI prints on each
    proposal card. The reviewer used to be the only party that never saw it:
    a human got the flag for free while the model had to spot the overlap
    unaided against the full registry dump — and in auto mode, where the
    reviewer IS the only judge, the signal was computed and then dropped.
    Theorems were screened by nothing at all until duplicate_warning_for_theorem."""
    flagged = [(nt.get("id"), duplicate_warning_for_type(nt, registry)) for nt in new_types]
    flagged += [(nt.get("theorem_id"), duplicate_warning_for_theorem(nt, registry))
                for nt in (new_theorems or [])]
    flagged = [(tid, w) for tid, w in flagged if w]
    if not flagged:
        return ("No proposal crossed the lexical near-duplicate threshold.\n\n"
                "This is NOT a clearance. The check only compares surface wording, so it is "
                "blind to the failure mode that actually matters — the same mathematical "
                "content arriving under different vocabulary (additivity vs. homogeneity of "
                "one linear operator; a theorem and its own contrapositive; a special case of "
                "a registered general result). Do the semantic check yourself regardless.")
    return ("**These proposals are flagged as probable duplicates. Treat each flag as a "
            "presumption of REJECT that the proposal must overcome, not as a note.** For each "
            "one, state in your rationale what the proposal does that the named existing entry "
            "provably cannot — if you cannot name such a case, reject it as redundant and cite "
            "the named entry in `redundant_with`.\n\n"
            + "\n".join(f"- `{tid}`: {w}" for tid, w in flagged)
            + "\n\nLexical overlap is a floor, not a ceiling: an unflagged proposal can still be "
            "a semantic duplicate, and those are the expensive ones.")


class ProviderUnavailable(Exception):
    """A call could not be made (provider down, capacity, out of time), as
    opposed to the model producing something unusable. Raised instead of
    FLAGGING when ProductionOrchestrator.flag_provider_errors is False; the
    problem is left resumable."""


@dataclass
class ReviewerRouting:
    """Hybrid Vertex -> OpenRouter routing for the reviewer
    (paper/ablations/HYBRID_ROUTING.md §5.2). The reviewer waits `patience_s()`
    (P_seed, re-evaluated per call) on Vertex 429/5xx, then makes this one call
    on OpenRouter if exam_eval.router's reviewer budget covers it, and otherwise
    goes back to waiting on Vertex -- until `deadline_ts`."""
    patience_s: Callable[[], float]
    deadline_ts: float
    fallback_route: str = "openrouter"
    fallback_retry_deadline_s: float = 600.0
    est_fallback_cost_usd: float = 0.12


def _routed_review_call(reviewer: config.ModelSpec, messages: list[dict], routing: ReviewerRouting,
                        **kw) -> "llm.LLMCallResult":
    from exam_eval import router
    problem_id = kw.get("problem_id", "")
    told = False
    while True:
        left = routing.deadline_ts - time.time()
        patience = routing.patience_s()
        result = llm.call_llm(reviewer, messages, retry_deadline_s=max(0.0, min(patience, left)), **kw)
        if result.ok or not result.transient or time.time() >= routing.deadline_ts:
            return result
        if router.choose_route(router.SEED_REVIEWER, est_cost_usd=routing.est_fallback_cost_usd,
                               vertex_patience_expired=True) == router.OPENROUTER:
            router.record_event(router.SEED_REVIEWER, "fallback",
                                f"{problem_id} (P_seed {patience / 60:.0f}m expired)")
            print(f"  [router] reviewer fallback -> {routing.fallback_route} for {problem_id} "
                  f"(P_seed {patience / 60:.1f} min expired on Vertex)", flush=True)
            return llm.call_llm(reviewer, messages, route_override=routing.fallback_route,
                                retry_deadline_s=routing.fallback_retry_deadline_s, **kw)
        if not told:
            told = True
            router.record_event(router.SEED_REVIEWER, "budget-exhausted",
                                f"{problem_id} no fallback budget; waiting on Vertex")
            print(f"  [router] no reviewer fallback budget; still waiting on Vertex for {problem_id}",
                  flush=True)


def run_llm_review(problem: config.Problem, outcome: AnnotationOutcome, registry: dict,
                    reviewer: config.ModelSpec, ledger_fn=None,
                    routing: Optional[ReviewerRouting] = None) -> tuple:
    template = _load_prompt("review.md")
    text = (template
            .replace("{{VERIFY_METHODS_BLOCK}}", registry_io.format_verify_methods_for_prompt())
            .replace("{{REGISTRY_BLOCK}}", registry_io.format_registry_for_prompt(registry))
            .replace("{{THEOREMS_BLOCK}}", registry_io.format_theorems_for_prompt(registry))
            .replace("{{DUPLICATE_WARNINGS_BLOCK}}",
                     render_duplicate_warnings_block(outcome.new_types, registry,
                                                      outcome.new_theorems))
            .replace("{{ANNOTATION_BLOCK}}", f"```json\n{json.dumps(outcome.annotation, indent=2)}\n```")
            .replace("{{VERIFY_REPORT_BLOCK}}", f"```json\n{json.dumps(outcome.verify_report, indent=2)}\n```")
            .replace("{{JUSTIFICATION_BLOCK}}",
                     f"```json\n{json.dumps(outcome.justification, indent=2)}\n```" if outcome.justification else "(no proposals — none needed)"))
    messages = [llm.build_user_message(text, image_path=problem.image_path,
                                        extra_image_paths=_extra_images(problem))]
    kw = dict(stage="review", problem_id=problem.id, ledger_fn=ledger_fn,
              max_tokens=config.MAX_TOKENS_BY_STAGE.get("review", config.DEFAULT_MAX_TOKENS))
    if routing is None:
        result = llm.call_llm(reviewer, messages, **kw)
    else:
        result = _routed_review_call(reviewer, messages, routing, **kw)
    parsed = parse_llm_json(result.content) if result.ok else None
    return result, parsed


# ───────────────────────── near-duplicate proposal warning ─────────────────────────

def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def duplicate_warning_for_type(proposal: dict, registry: dict, threshold: float = 0.45) -> str:
    """Lightweight lexical-overlap heuristic (Jaccard over name+tags+description
    tokens), not embeddings — flags the single closest existing type when
    similarity crosses `threshold` so the reviewer can eyeball it. Cheap,
    dependency-free, and good enough to catch the common case (near-identical
    proposal under a new name); a real embedding-similarity pass is a
    reasonable upgrade if lexical overlap proves too noisy in practice."""
    prop_tokens = _tokenize(" ".join([proposal.get("name", ""), proposal.get("description", ""),
                                       " ".join(proposal.get("tags", []))]))
    best_id, best_score = None, 0.0
    for tid, existing in registry["types"].items():
        ex_tokens = _tokenize(" ".join([existing.get("name", ""), existing.get("description", ""),
                                          " ".join(existing.get("tags", []))]))
        if not prop_tokens or not ex_tokens:
            continue
        score = len(prop_tokens & ex_tokens) / len(prop_tokens | ex_tokens)
        if score > best_score:
            best_score, best_id = score, tid
    if best_id and best_score >= threshold:
        return f"Possibly duplicates existing type `{best_id}` (lexical overlap {best_score:.0%})"
    return ""


def duplicate_warning_for_theorem(proposal: dict, registry: dict, threshold: float = 0.40) -> str:
    """The theorem-side counterpart of duplicate_warning_for_type, which did
    not exist — theorem proposals reached the reviewer with no near-duplicate
    screening at all, while types got it. That asymmetry is the mechanical
    half of the theorem explosion: the registry's theorem count grew ~2.4x
    faster per problem than its type count, with 84% of added theorems used
    by a single annotation.

    Compares the mathematical content (conditions + conclusion) rather than
    the id, because the same fact keeps arriving under different names —
    e.g. `definite_integral_linearity_split` vs `integral_constant_multiple`,
    which are the additivity and homogeneity halves of one linearity theorem.
    The threshold is lower than the type side's: theorem prose is longer and
    more varied, so genuine restatements score lower."""
    theorems = registry.get("known_theorems", {})
    prop_tokens = _tokenize(" ".join([str(proposal.get("conditions", "")),
                                       str(proposal.get("conclusion", ""))]))
    best_id, best_score = None, 0.0
    for tid, existing in theorems.items():
        ex_tokens = _tokenize(" ".join([str(existing.get("conditions", "")),
                                         str(existing.get("conclusion", ""))]))
        if not prop_tokens or not ex_tokens:
            continue
        score = len(prop_tokens & ex_tokens) / len(prop_tokens | ex_tokens)
        if score > best_score:
            best_score, best_id = score, tid
    if best_id and best_score >= threshold:
        return (f"Possibly duplicates existing theorem `{best_id}` "
                f"(lexical overlap {best_score:.0%} on conditions+conclusion)")
    return ""


# ───────────────────────── production, Store-backed orchestrator ─────────────────────────

class ProductionOrchestrator:
    """The LLM-as-judge reviewer call is human-initiated and optional, not
    automatic. Earlier this ran unconditionally on every problem (a sanity
    check when there were no proposals, a gating review when there were) —
    a real, recurring cost on every single problem regardless of whether the
    human needed a second opinion. Now: after annotate/correct/verify
    succeeds, every problem parks at AWAITING_HUMAN, proposals or not. A
    human confident in a trivial problem calls `commit()` directly and never
    spends on a reviewer call. A human who isn't sure calls `request_review()`
    first, reads the LLM's opinion, and STILL makes the final call —
    accepting anyway, rejecting with their own feedback, or rejecting with
    the LLM's rationale attached. The LLM's verdict is informational; nothing
    here acts on it automatically.

    The one exception is auto mode (`auto_mode=True`), which deliberately
    inverts exactly that: the reviewer call becomes mandatory rather than
    optional, and its verdict becomes the decision, so a run needs no human
    at any point. Everything downstream is unchanged — same annotate/correct
    cycle, same registry merge, same NEEDS_NEW_METHOD staging — and the
    provenance is recorded separately (AUTO_ACCEPTED/AUTO_REJECTED plus
    `decided_by`, and `approved_by` on the merged registry entry) so nothing
    auto mode merged can ever be mistaken for a human-blessed entry. See
    auto_advance()."""

    def __init__(self, store: store_mod.Store, annotator: config.ModelSpec,
                 reviewer: config.ModelSpec, retry_budget: int = config.RETRY_BUDGET,
                 max_tokens: Optional[int] = None, auto_mode: bool = False,
                 auto_max_rounds: int = config.AUTO_MAX_REVIEW_ROUNDS,
                 session: Optional[config.SessionSpec] = None,
                 reviewer_routing: Optional[ReviewerRouting] = None,
                 flag_provider_errors: bool = True):
        self.store = store
        # FLAGGED means the model failed. With flag_provider_errors=False, a
        # call that could not be made at all leaves the problem resumable
        # (PENDING, or AWAITING_HUMAN at review) and raises ProviderUnavailable
        # for the runner to handle -- see _land and auto_advance.
        self.flag_provider_errors = flag_provider_errors
        self.reviewer_routing = reviewer_routing
        self.last_review_result: Optional[llm.LLMCallResult] = None
        self.annotator = annotator
        self.reviewer = reviewer
        self.retry_budget = retry_budget
        # Which exam family this orchestrator serves: it reads and writes that
        # family's registry, and only ever dequeues that family's problems.
        # Five of these run concurrently, one thread each. Defaulting to JEE
        # Advanced keeps every pre-split caller (scripts, the unscoped
        # /api/run/* routes) working against registry.json as before.
        self.session = session or config.SESSIONS[config.DEFAULT_SESSION_KEY]
        # Auto mode promotes the reviewer's advisory verdict into the actual
        # decision, so a run needs no human at any point. Everything else —
        # annotate/correct/verify, the registry merge, staging — is identical;
        # only the gate changes. See auto_advance().
        self.auto_mode = auto_mode
        self.auto_max_rounds = auto_max_rounds
        # Live-adjustable override for the annotate/correct/regenerate token
        # cap (config.MAX_TOKENS_BY_STAGE otherwise) — the GUI's dial for
        # trading reliability against OpenRouter spend, e.g. turning it down
        # when balance is low rather than editing config.py and restarting.
        self.max_tokens = max_tokens

    def _ledger(self, record: dict) -> None:
        self.store.log_llm_call(record)

    def enqueue(self, problems: list[config.Problem]) -> None:
        registry = registry_io.load_registry(self.session.registry_path)
        gen = registry.get("registry_generation", 0)
        for p in problems:
            self.store.upsert_problem_start(
                p.id, p.book, p.chapter, p.topic, str(p.image_path), gen,
                solution_image_path=str(p.solution_image_path) if p.solution_image_path else None)

    def process_next(self) -> Optional[str]:
        """Strict serial gate: never starts a new problem while one is
        AWAITING_HUMAN. Returns the problem_id processed, or None if
        blocked / nothing pending.

        In auto mode nothing stays parked: a problem already sitting at
        AWAITING_HUMAN (typically parked by an earlier human-gated run) is
        drained through auto_advance first, and each freshly annotated
        problem is advanced to DONE/FLAGGED before this returns.

        Both the gate and the queue are scoped to this session's exam
        families. Unscoped — as this was before the per-exam split — a single
        JEE problem parked for human review would stall all five sessions,
        and in auto mode a session could drain another exam's parked problem
        through its own reviewer and merge the result into the wrong
        registry."""
        parked = self.store.has_awaiting_human(self.session.books)
        if parked and not self.auto_mode:
            return None
        if parked:
            drained = self._next_awaiting_human_id()
            if drained is not None:
                self.auto_advance(drained)
                return drained

        row = self.store.next_pending_problem(self.session.books)
        if row is None:
            return None

        problem = self._problem_from_row(row)
        registry = registry_io.load_registry(self.session.registry_path)
        self.store.set_status(problem.id, "ANNOTATING")

        outcome = annotate_with_self_correction(problem, self.annotator, registry,
                                                 ledger_fn=self._ledger, retry_budget=self.retry_budget,
                                                 max_tokens=self.max_tokens)
        self._land(problem, outcome, registry)
        if self.auto_mode:
            self.auto_advance(problem.id)
        return problem.id

    def _next_awaiting_human_id(self) -> Optional[str]:
        # Oldest first, like the PENDING queue: several parked at once (a batch
        # requeued at the review stage) must drain in their original order.
        rows = self.store.list_problems(status="AWAITING_HUMAN", limit=100_000,
                                        books=self.session.books)
        return min(rows, key=lambda r: r["created_at"])["problem_id"] if rows else None

    def _land(self, problem: config.Problem, outcome: AnnotationOutcome, registry: dict) -> None:
        """Common landing point after any annotate/correct cycle, whether
        this is the first attempt or a resume after human-rejection
        feedback. FLAGGED on exhausted budget; otherwise always
        AWAITING_HUMAN — see the class docstring for why nothing here calls
        the reviewer automatically anymore."""
        self._persist_outcome(problem.id, outcome)
        if outcome.flagged and outcome.provider_error and not self.flag_provider_errors:
            # Restart from scratch rather than resume a conversation that ends
            # on an unanswered turn. created_at is kept, so it runs next.
            generation = registry_io.load_registry(self.session.registry_path).get(
                "registry_generation", 0)
            self.store.reset_problem(problem.id, generation)
            self.store.log_event(problem.id, "provider_error_requeued",
                                 {"error": outcome.flag_reason})
            raise ProviderUnavailable(outcome.flag_reason)
        if outcome.flagged:
            self.store.set_status(problem.id, "FLAGGED", error=outcome.flag_reason or "Retry budget exhausted")
            return
        if outcome.has_proposals:
            run_justification(outcome, self.annotator, self._ledger, problem.id)
            self._persist_outcome(problem.id, outcome)
            self._register_proposals(problem.id, outcome, registry)
        self.store.set_status(problem.id, "AWAITING_HUMAN")

    def request_review(self, problem_id: str) -> Optional[dict]:
        """Human-initiated, optional. Runs the reviewer prompt (proposal
        review if proposals are pending, sanity-check flavor otherwise —
        run_llm_review picks based on outcome.justification/annotation, same
        as before) and stores the verdict for the GUI. Does not gate
        anything: the human reads this and then still calls commit() or
        apply_human_decision() themselves."""
        row = self.store.get_problem(problem_id)
        if row is None:
            return None
        problem = self._problem_from_row(row)
        registry = registry_io.load_registry(self.session.registry_path)
        outcome = self._outcome_from_row(row)

        result, review = run_llm_review(problem, outcome, registry, self.reviewer, self._ledger,
                                        routing=self.reviewer_routing)
        self.last_review_result = result
        self.store.save_latest_review(problem_id, self.reviewer.slug, review)

        proposal_reviews = (review or {}).get("proposal_reviews", [])
        for pr in self.store.proposals_for_problem(problem_id):
            match = next((r for r in proposal_reviews if r.get("proposal_id") == pr["proposal_id"]), None)
            if match:
                self.store.set_llm_opinion(pr["id"], self.reviewer.slug, match.get("decision", ""),
                                            match.get("rationale", ""), match.get("amended_proposal"))
        return review

    # ---- auto mode: the reviewer's verdict stands in for the human's ----

    def auto_advance(self, problem_id: str) -> str:
        """Drives a problem parked at AWAITING_HUMAN to a terminal status
        with nobody in the loop: run the reviewer, promote its per-proposal
        verdict into the real decision, then either commit or feed the
        rejection rationale back as a correction round and re-review.

        Bounded by auto_max_rounds, because a rejection lands the corrected
        annotation right back at AWAITING_HUMAN — without a ceiling that is
        an unbounded annotate/review spend loop with no human watching it.
        On exhaustion the problem is FLAGGED rather than committed: auto mode
        never merges something it could not get a clean verdict on."""
        for round_n in range(1, self.auto_max_rounds + 1):
            row = self.store.get_problem(problem_id)
            if row is None:
                return "MISSING"
            if row["status"] != "AWAITING_HUMAN":
                # A correction round flagged out, or someone committed it
                # from the GUI mid-flight. Either way it's no longer ours.
                return row["status"]

            review = self.request_review(problem_id)
            failed_call = self.last_review_result is not None and not self.last_review_result.ok
            if review is None and failed_call and not self.flag_provider_errors:
                # No verdict because no call got through: stays AWAITING_HUMAN,
                # so the next run resumes it at this review.
                self.store.log_event(problem_id, "review_provider_error",
                                     {"error": self.last_review_result.error})
                raise ProviderUnavailable(f"reviewer call failed: {self.last_review_result.error}")
            if review is None:
                # The reviewer call failed or returned unparseable JSON. Its
                # verdict IS the gate here, so there is nothing to fall back
                # on — park it for a human instead of guessing.
                self.store.set_status(
                    problem_id, "FLAGGED",
                    error=f"Auto mode: reviewer {self.reviewer.slug} returned no usable verdict")
                return "FLAGGED"

            decisions = self._decisions_from_review(problem_id, review)
            if decisions:
                n_reject = sum(1 for d, _ in decisions.values() if d == "reject")
                self.store.log_event(problem_id, "auto_decision", {
                    "round": round_n, "reviewer": self.reviewer.slug,
                    "accepted": len(decisions) - n_reject, "rejected": n_reject})
                status = self._apply_decisions(problem_id, decisions, decided_by=self.reviewer.slug)
                if status != "AWAITING_HUMAN":
                    return status
                continue  # rejections resumed a correction round — review the result

            # No pending proposals, so the reviewer sanity-checked the
            # annotation's use of EXISTING types instead.
            sanity = review.get("sanity_check") or {}
            if sanity.get("verdict") == "CONCERNS" and round_n < self.auto_max_rounds:
                self.store.log_event(problem_id, "auto_decision", {
                    "round": round_n, "reviewer": self.reviewer.slug, "sanity": "CONCERNS"})
                if self._resume_correction(
                        problem_id,
                        f"## Reviewer ({self.reviewer.slug}): Concerns With Type Usage\n\n"
                        f"{sanity.get('notes') or '(no notes given)'}\n\n"
                        "Revise the annotation to address these specific concerns. Output the "
                        "complete, corrected annotation.") != "AWAITING_HUMAN":
                    return self.store.get_problem(problem_id)["status"]
                continue

            self.store.log_event(problem_id, "auto_decision", {
                "round": round_n, "reviewer": self.reviewer.slug,
                "sanity": sanity.get("verdict") or "none", "committed": True})
            self.commit(problem_id, approved_by=self.reviewer.slug)
            return "DONE"

        self.store.set_status(
            problem_id, "FLAGGED",
            error=(f"Auto mode: {self.auto_max_rounds} review round(s) with {self.reviewer.slug} "
                    f"did not converge — left for a human."))
        return "FLAGGED"

    def _decisions_from_review(self, problem_id: str, review: dict) -> dict[int, tuple]:
        """Maps the reviewer's verdicts onto the PENDING proposal rows in the
        {row_id: (accept|reject, feedback)} shape _apply_decisions expects.

        ACCEPT_WITH_CHANGES applies the amendment first — the same operation
        as the GUI's "Apply this amendment" button — so what merges is the
        corrected entry rather than the one the reviewer objected to. Two
        cases deliberately become rejections instead of acceptances, because
        a merge is permanent and silence is not approval: a proposal the
        reviewer returned no verdict for, and an ACCEPT_WITH_CHANGES whose
        amended_proposal is missing (the prompt requires one, so accepting
        the unamended original would merge exactly what it objected to)."""
        verdicts = {r.get("proposal_id"): r for r in (review.get("proposal_reviews") or [])}
        decisions: dict[int, tuple] = {}
        for pr in self.store.proposals_for_problem(problem_id):
            if pr["status"] != "PENDING":
                continue
            verdict = verdicts.get(pr["proposal_id"])
            if verdict is None:
                decisions[pr["id"]] = ("reject",
                    f"Reviewer {self.reviewer.slug} returned no verdict for "
                    f"`{pr['proposal_id']}` — auto mode does not merge an unreviewed proposal.")
                continue
            decision = (verdict.get("decision") or "").strip().upper()
            rationale = verdict.get("rationale") or "(no rationale given)"
            if decision == "ACCEPT":
                decisions[pr["id"]] = ("accept", rationale)
            elif decision == "ACCEPT_WITH_CHANGES":
                if self.store.apply_proposal_amendment(pr["id"]):
                    decisions[pr["id"]] = ("accept", f"Amended by {self.reviewer.slug}: {rationale}")
                else:
                    decisions[pr["id"]] = ("reject",
                        f"{self.reviewer.slug} returned ACCEPT_WITH_CHANGES without an "
                        f"amended_proposal, so there is nothing to merge. {rationale}")
            else:
                decisions[pr["id"]] = ("reject", rationale)
        return decisions

    def apply_human_decision(self, problem_id: str, decisions: dict[int, tuple]) -> None:
        """`decisions`: {proposal_row_id: (accept|reject, feedback_str)}.
        Empty dict is valid — nothing to decide on a no-proposal problem,
        which just commits. Any rejection sends feedback (the human's own,
        optionally informed by a previously-requested LLM opinion) back into
        the same conversation and resumes correction; no rejections commits
        whatever was accepted."""
        self._apply_decisions(problem_id, decisions, decided_by="human")

    def _apply_decisions(self, problem_id: str, decisions: dict[int, tuple],
                          decided_by: str) -> str:
        """Shared by both gates: the human one (decided_by='human') and auto
        mode (decided_by=the reviewer model's slug). Identical mechanics —
        only the recorded provenance and the wording of the rejection
        feedback differ. Returns the problem's resulting status."""
        by_human = decided_by == "human"
        rejections = []
        for row_id, (decision, feedback) in decisions.items():
            if decision == "accept":
                status = "HUMAN_ACCEPTED" if by_human else "AUTO_ACCEPTED"
            else:
                status = "HUMAN_REJECTED" if by_human else "AUTO_REJECTED"
            self.store.set_human_review(row_id, status, feedback, decided_by=decided_by)
            if decision == "reject":
                rejections.append(feedback or "(no reason given)")

        if rejections:
            heading = ("## Human Review: Proposal(s) Rejected" if by_human else
                        f"## Reviewer ({decided_by}): Proposal(s) Rejected")
            feedback_text = (heading + "\n\n" +
                              "\n".join(f"- {r}" for r in rejections) +
                              "\n\nRevise your annotation to avoid these proposals — reuse an "
                              "existing type/theorem, or propose a materially different one if "
                              "still needed. Output the complete, corrected annotation.")
            return self._resume_correction(problem_id, feedback_text)

        self.commit(problem_id, approved_by=decided_by)
        return "DONE"

    def _resume_correction(self, problem_id: str, feedback_text: str) -> str:
        """Feeds one block of reviewer/human feedback back into the same
        conversation and runs the correction cycle to its landing point.
        Returns the resulting status (AWAITING_HUMAN, or FLAGGED if the
        correction exhausted its budget)."""
        row = self.store.get_problem(problem_id)
        problem = self._problem_from_row(row)
        registry = registry_io.load_registry(self.session.registry_path)
        messages = self.store.load_conversation(problem_id)

        # The near-duplicate flags go back to the ANNOTATOR too, not just the
        # reviewer. It is the annotator that decides whether to re-propose on
        # the next turn, and it was the one party making that call blind.
        last = self.store.get_problem(problem_id)
        ann = json.loads(last["latest_annotation_json"]) if last["latest_annotation_json"] else {}
        flags = render_duplicate_warnings_block(ann.get("new_types") or [], registry,
                                                 ann.get("new_theorems") or [])
        feedback_text = f"{feedback_text}\n\n## Automated Near-Duplicate Check\n\n{flags}"

        attempt = row["attempt_count"] + 1
        # A decision (accept/reject) is a fresh mandate, not more of the
        # model's own unprompted self-correction — it shouldn't be crammed
        # into whatever's left of the original budget, most of which may have
        # been eaten by transient truncation retries that were never the
        # reviewer's fault. Extend the ceiling by a full budget's worth from
        # here, rather than reusing the static constant (which, if the
        # original cycle used all of it just to reach a valid annotation with
        # proposals, gives the rejection exactly one shot before an automatic
        # flag — observed in practice on wiley_objective_ch05_0009).
        resumed_budget = attempt + self.retry_budget - 1
        self.store.set_status(problem_id, "CORRECTING")
        outcome = resume_with_feedback(messages, feedback_text, self.annotator, registry,
                                        self._ledger, problem_id, resumed_budget, attempt,
                                        max_tokens=self.max_tokens)
        self._land(problem, outcome, registry)
        return self.store.get_problem(problem_id)["status"]

    def commit(self, problem_id: str, approved_by: str = "human") -> None:
        """Finalizes a problem. Merges any accepted type/theorem proposals
        into the registry — except ones whose verify.method is
        NEEDS_NEW_METHOD, which route to engineering staging instead (see
        registry_io.stage_needs_new_method_type); merging those would
        silently reintroduce the substitute_subexpression class of bug,
        since dispatch would fail on every use. Callable with zero pending
        proposals (the 'trivial problem, I'm confident' path) or after
        apply_human_decision/auto mode recorded accept/reject choices.
        `approved_by` is stamped onto every merged registry entry."""
        row = self.store.get_problem(problem_id)
        problem = self._problem_from_row(row)
        registry = registry_io.load_registry(self.session.registry_path)

        accepted_types, accepted_theorems = [], []
        for pr in self.store.proposals_for_problem(problem_id):
            if pr["status"] not in ("HUMAN_ACCEPTED", "AUTO_ACCEPTED"):
                continue
            payload = json.loads(pr["payload_json"])
            if pr["kind"] == "type" and validate.is_needs_new_method(payload):
                registry_io.stage_needs_new_method_type(payload, problem_id)
                self.store.finalize_proposal_status(pr["id"], "STAGED_FOR_ENGINEERING")
            elif pr["kind"] == "type":
                accepted_types.append(payload)
                self.store.finalize_proposal_status(pr["id"], "MERGED")
            else:
                accepted_theorems.append(payload)
                self.store.finalize_proposal_status(pr["id"], "MERGED")

        if accepted_types or accepted_theorems:
            registry = registry_io.merge_proposals(registry, accepted_types, accepted_theorems,
                                                    problem_id, approved_by=approved_by)
            registry_io.save_registry(registry, self.session.registry_path)
            self.store.log_registry_merge(registry["registry_generation"], problem_id,
                                           [t["id"] for t in accepted_types],
                                           [t["theorem_id"] for t in accepted_theorems],
                                           session=self.session.key)

        annotation = json.loads(row["latest_annotation_json"])
        verify_report = json.loads(row["latest_verify_report_json"]) if row["latest_verify_report_json"] else {}
        self._finalize_done(problem, annotation, verify_report, registry)

    # ---- helpers ----

    def _problem_from_row(self, row) -> config.Problem:
        solution = row["solution_image_path"] if "solution_image_path" in row.keys() else None
        return config.Problem(id=row["problem_id"], book=row["book"], chapter=row["chapter"],
                               topic=row["topic"], problem_label="", question_type="",
                               has_figure=False, correct_answer_hint="",
                               image_path=Path(row["image_path"]),
                               solution_image_path=Path(solution) if solution else None)

    def _outcome_from_row(self, row) -> AnnotationOutcome:
        return AnnotationOutcome(
            annotation=json.loads(row["latest_annotation_json"]) if row["latest_annotation_json"] else None,
            verify_report=json.loads(row["latest_verify_report_json"]) if row["latest_verify_report_json"] else None,
            messages=json.loads(row["messages_json"]) if row["messages_json"] else [],
            attempts_used=row["attempt_count"], flagged=False,
            justification=self._load_justification(row["problem_id"]),
        )

    def _persist_outcome(self, problem_id: str, outcome: AnnotationOutcome) -> None:
        self.store.save_conversation(problem_id, outcome.messages)
        if outcome.annotation is not None:
            self.store.save_latest_annotation(problem_id, outcome.annotation, outcome.verify_report or {})
        # attempt_count in the DB tracks calls made so far this run
        with self.store.cursor() as cur:
            cur.execute("UPDATE problems SET attempt_count=? WHERE problem_id=?",
                        (outcome.attempts_used, problem_id))

    def _register_proposals(self, problem_id: str, outcome: AnnotationOutcome, registry: dict) -> None:
        just_by_id = {j.get("proposal_id"): j for j in (outcome.justification or {}).get("justifications", [])}
        for nt in outcome.new_types:
            warning = duplicate_warning_for_type(nt, registry)
            self.store.add_proposal(problem_id, "type", nt["id"], nt,
                                     justification=just_by_id.get(nt["id"], {}).get("why_insufficient", ""),
                                     duplicate_warning=warning)
        for nt in outcome.new_theorems:
            self.store.add_proposal(problem_id, "theorem", nt["theorem_id"], nt,
                                     justification=just_by_id.get(nt["theorem_id"], {}).get("why_insufficient", ""),
                                     duplicate_warning=duplicate_warning_for_theorem(nt, registry))

    def _load_justification(self, problem_id: str) -> Optional[dict]:
        # Justification isn't persisted as its own column; it's reconstructed
        # from the proposals table's `justification` text for the review call.
        rows = self.store.proposals_for_problem(problem_id)
        if not rows:
            return None
        return {"justifications": [{"proposal_id": r["proposal_id"], "why_insufficient": r["justification"]}
                                    for r in rows]}

    def _finalize_done(self, problem: config.Problem, annotation: dict, verify_report: dict,
                        registry: dict) -> None:
        clean = {k: v for k, v in annotation.items() if k not in ("new_types", "new_theorems")}
        clean["_verify_report"] = verify_report
        clean["_registry_generation"] = registry.get("registry_generation", 0)
        out_dir = config.FINAL_ANNOTATIONS_DIR / problem.book
        out_dir.mkdir(parents=True, exist_ok=True)
        config.save_json_atomic(out_dir / f"{problem.id}.json", clean)
        self.store.set_status(problem.id, "DONE")
