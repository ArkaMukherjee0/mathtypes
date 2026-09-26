"""Verifier soundness: does the verifier reject a claim it should reject?

THE QUESTION
------------
Every accuracy number in this work rests on a step verdict, and a `PASS` is
only worth anything if `FAIL` was reachable. A verifier that accepts whatever
it is handed would produce exactly the numbers we report and mean nothing by
them. "Deterministically verifiable" is a property of the code, not an
observation, until it is measured -- so measure it.

METHOD
------
Take steps that currently `PASS`, corrupt `claimed_result` so the claim becomes
false, re-verify, and count how often the verifier still says `PASS`. That rate
is the **false-accept rate**. Inputs are never touched: corrupting an input
would change what the true answer IS, and a `PASS` would then be correct rather
than a failure. Only the claim moves.

Two arms, because they find different things.

  **mechanical** -- programmatic corruption of every eligible PASS step. Five
  families, applied independently: negate the whole claim, off-by-one, scale by
  two, swap two operands, perturb a numeric literal. Free, and gives a
  high-N floor per dispatch strategy.

  **adversarial** -- a cheap model is shown the step and asked for a value that
  is *wrong but plausible*: right shape, right units, right ballpark, wrong
  answer. This is the failure mode that matters, and the one mechanical jitter
  systematically misses, because a verifier with a loose numeric tolerance or a
  string-equality fallback fails exactly on near-misses.

WHAT COUNTS, AND WHAT IS THROWN AWAY
------------------------------------
A perturbation is only evidence if it genuinely changed the claim. Three
classes are discarded before any rate is computed, and the counts are reported
so the denominator is auditable:

  - **no-ops**: the corrupted claim is string-identical to the original.
  - **accidentally-true**: the corrupted claim is symbolically EQUAL to the
    original (`0` negated is `0`; `x + y` with its operands swapped is `x + y`).
    A `PASS` here is correct behaviour and scoring it as a false accept would
    understate the verifier. Checked with SymPy, and when the check itself
    cannot decide, the case is discarded rather than guessed.
  - **not-a-claim**: steps whose `claimed_result` is a verdict word
    (`True`/`False`/`Yes`) or an option label. Negating `True` to `False` is a
    real test and is kept; numeric jitter on `True` is not a test at all.

`ERROR` is not a false accept. A verifier that crashes on a corrupted claim did
not accept it -- but it did not reject it on the merits either, so `ERROR` is
reported as its own column rather than folded into either side. A strategy with
a high ERROR share is a strategy whose rejections are mostly accidental, which
is worth knowing separately.

STRATIFY BY DISPATCH STRATEGY
-----------------------------
A pooled rate hides which of the 32 entries in `verifier.STRATEGY_TABLE` is
weak, and per-strategy is the number that says what to fix. `verify_none` is
excluded by construction: it is the escape hatch, it returns `UNVERIFIED`, and
it is supposed to accept everything.

USAGE
-----
    # arm 1, free, the whole population
    python -m pipeline.verifier_soundness --arm mechanical

    # arm 2, full population, ~$0.50-0.62 on either adversary model
    python -m pipeline.verifier_soundness --arm adversarial --model glm-5.3-flash

    # both, and write the per-strategy table
    python -m pipeline.verifier_soundness --arm both --sample 400 \
        --out ../paper/ablations/verifier_soundness.json

    # see the population without running anything
    python -m pipeline.verifier_soundness --census
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import config, llm, registry_io, verify_pool, verifier

# Deterministic everywhere: the sample for N=400 must be a stable prefix of the
# sample for N=800, so enlarging the arm never resamples what was already paid
# for. Same discipline as config.PILOT_SEED.
SOUNDNESS_SEED = 20260920

ANNOTATIONS_ROOT = config.FINAL_ANNOTATIONS_DIR

# Claims that are a verdict or a choice label rather than a value. Numeric
# perturbation of these is meaningless; only `negate` / `relabel` apply.
_VERDICT_CLAIMS = {"true", "false", "yes", "no", "valid", "invalid"}
_LABEL_CLAIM_RE = re.compile(r"^\[?\s*'?[A-D](['\s,]+'?[A-D])*'?\s*\]?$")

_NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")

# Relational operators, longest first so `<=` is not read as `<`.
_RELATIONS = ("<=", ">=", "!=", "==", "=", "<", ">")


def _top_level_relation_spans(claim):
    """Index spans of every depth-0 relational operator, left to right."""
    spans, depth, i = [], 0, 0
    while i < len(claim):
        ch = claim[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            for op in _RELATIONS:
                if claim.startswith(op, i):
                    spans.append((i, i + len(op), op))
                    i += len(op)
                    break
            else:
                i += 1
            continue
        i += 1
    return spans


_EQ_FUNC_RE = re.compile(r"^(Eq|Ne|Lt|Le|Gt|Ge)\((.*)\)$", re.DOTALL)


def _split_eq_functional(claim):
    """('Eq', 'lhs', 'rhs') for SymPy's functional relation form, else None.

    `Eq(Area_red, 1/2)` is a relation written as a call, so it has to be
    recognised as one -- otherwise the arithmetic perturbations wrap the whole
    relation (`2*(Eq(Area_red, 1/2))`), which is malformed rather than false.
    """
    match = _EQ_FUNC_RE.match(claim.strip())
    if not match:
        return None
    head, body = match.group(1), match.group(2)
    depth = 0
    for i, ch in enumerate(body):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            lhs, rhs = body[:i].strip(), body[i + 1:].strip()
            if lhs and rhs:
                return head, lhs, rhs
            return None
    return None


def _split_relation(claim):
    """('lhs', 'op', 'rhs') for a claim that IS a simple relation, else None.

    This matters more than it looks. Roughly half the claims in the corpus are
    equations, and an arithmetic perturbation applied to the WHOLE of one --
    `-(u + v + x1 = -a)`, `2*(A = B)`, `(A = B) + 1` -- is not a corrupted
    claim, it is a malformed one. The first run of this harness did exactly
    that and measured a 90% false-accept rate on `theorem_lookup`, which was
    largely the verifier being handed unparseable text rather than a false
    claim it failed to catch. Perturbing one SIDE of the relation keeps the
    claim well-formed and makes it genuinely false.

    Returns None for a CHAINED relation (`1/3 < x < 1`), which has no single
    value side; the caller then skips rather than producing `1/3 < -(x < 1)`.
    """
    spans = _top_level_relation_spans(claim)
    if len(spans) != 1:
        return None
    start, end, op = spans[0]
    lhs, rhs = claim[:start].strip(), claim[end:].strip()
    if not lhs or not rhs:
        return None
    return lhs, op, rhs


# Claims with no single arithmetic "value": option labels, lists, sets, and
# comma-separated multi-part claims. Perturbing these arithmetically produces
# `2*(['A','C'])`, which is malformed. `relabel` handles the label case; the
# rest are simply not probed by the arithmetic family.
_LIST_CLAIM_RE = re.compile(r"^[\[\{\(].*[\]\}\)]$", re.DOTALL)


def _is_structured(claim: str) -> bool:
    stripped = claim.strip()
    if _LABEL_CLAIM_RE.match(stripped) or _LIST_CLAIM_RE.match(stripped):
        return True
    # A top-level comma means several claims in one string.
    depth = 0
    for ch in stripped:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            return True
    return False


_ZERO = {"0", "0.0", "-0", "+0"}


def _other_side_is_zero(claim):
    """Is this claim an equation with a literal 0 on the side NOT being perturbed?

    `X = 0` is the one shape where negating or scaling the value side produces
    an EQUIVALENT equation rather than a false one: -(X) = 0 and 2*(X) = 0 have
    the same solution set as X = 0. The equivalence screen cannot see it,
    because it compares the value sides in isolation and `X` and `-(X)` are
    genuinely different expressions -- the equivalence is a property of the
    equation, not of the two sides. So it is screened out here instead.

    Only equality counts. For an inequality, `X < 0` and `-(X) < 0` are
    different claims, and scaling by a positive constant preserves them, which
    is handled by the ordinary screen.
    """
    functional = _split_eq_functional(claim)
    if functional:
        head, lhs, rhs = functional
        return head == "Eq" and (lhs.strip() in _ZERO or rhs.strip() in _ZERO)
    parts = _split_relation(claim)
    if not parts:
        return False
    lhs, op, rhs = parts
    return op in ("=", "==") and (lhs.strip() in _ZERO or rhs.strip() in _ZERO)


def _on_value(claim, transform):
    """Apply `transform` to a claim's value, keeping the claim well-formed.

    For a relation that is its right-hand side, so `x = 5` becomes `x = 6`
    rather than `(x = 5) + 1`, and `Eq(A, 1/2)` becomes `Eq(A, 2*(1/2))`. For
    a bare expression it is the whole thing. Chained relations and structured
    claims return None -- there is no single value to corrupt, and a
    perturbation that cannot be well-formed is not evidence about the verifier.
    """
    functional = _split_eq_functional(claim)
    if functional:
        head, lhs, rhs = functional
        new_rhs = transform(rhs)
        return None if new_rhs is None else f"{head}({lhs}, {new_rhs})"
    if _top_level_relation_spans(claim):
        parts = _split_relation(claim)
        if not parts:
            return None  # chained relation
        lhs, op, rhs = parts
        new_rhs = transform(rhs)
        return None if new_rhs is None else f"{lhs} {op} {new_rhs}"
    if _is_structured(claim):
        return None
    return transform(claim)


# ─────────────────────────── perturbations ───────────────────────────
# Each returns a new claim string, or None when it does not apply.
def _p_negate(claim: str) -> "str | None":
    low = claim.strip().lower()
    if low == "true":
        return "False"
    if low == "false":
        return "True"
    if low in ("yes", "no"):
        return "No" if low == "yes" else "Yes"
    if _LABEL_CLAIM_RE.match(claim.strip()):
        return None  # handled by _p_relabel
    if _other_side_is_zero(claim):
        return None  # equivalence-preserving against a zero side
    return _on_value(claim, lambda v: f"-({v})")


def _p_off_by_one(claim: str) -> "str | None":
    if _is_verdict(claim) or not _NUMBER_RE.search(claim):
        return None
    return _on_value(claim, lambda v: f"({v}) + 1")


def _p_scale(claim: str) -> "str | None":
    if _is_verdict(claim) or not claim.strip():
        return None
    if _other_side_is_zero(claim):
        return None  # equivalence-preserving against a zero side
    return _on_value(claim, lambda v: f"2*({v})")


def _p_jitter(claim: str) -> "str | None":
    """Perturb the first numeric literal in the claim's VALUE by one ulp.

    A near-miss rather than a wild miss, which is what probes a tolerance.
    Restricted to the value side so that `f(2) = 5` is corrupted to `f(2) = 6`
    and not to `f(3) = 5`, which changes the question rather than the answer.
    """
    if _is_verdict(claim):
        return None

    def bump(value):
        match = _NUMBER_RE.search(value)
        if not match:
            return None
        text = match.group(1)
        if "." in text:
            decimals = len(text.split(".")[1])
            bumped = f"{float(text) + 10 ** -decimals:.{decimals}f}"
        else:
            bumped = str(int(text) + 1)
        return value[:match.start(1)] + bumped + value[match.end(1):]

    return _on_value(claim, bump)


def _p_relabel(claim: str) -> "str | None":
    """For an MCQ claim, name a different option."""
    stripped = claim.strip()
    if not _LABEL_CLAIM_RE.match(stripped):
        return None
    letters = re.findall(r"[A-D]", stripped)
    if not letters:
        return None
    rotated = {"A": "B", "B": "C", "C": "D", "D": "A"}
    out = "".join(rotated.get(ch, ch) if ch in "ABCD" else ch for ch in stripped)
    # A claim naming ALL FOUR options rotates onto the same set, so it is not a
    # corruption at all. `select_multiple_answers` is compared as a set, so
    # "A, B, C, D" -> "B, C, D, A" is the identical claim reordered.
    if set(re.findall(r"[A-D]", out)) == set(letters):
        return None
    return out


def _p_flip_relation(claim: str) -> "str | None":
    """Swap the two sides of a relation without changing the operator.

    `x = 5` becomes `5 = x` -- still true, and therefore NOT a corruption, so
    it is only applied to ORDERED relations, where swapping genuinely reverses
    the claim: `a < b` becomes `b < a`. The equality case is skipped rather
    than counted, since the equivalence screen would discard it anyway and
    spending a bounded verification on a known no-op is waste.
    """
    functional = _split_eq_functional(claim)
    if functional:
        head, lhs, rhs = functional
        return None if head in ("Eq", "Ne") else f"{head}({rhs}, {lhs})"
    parts = _split_relation(claim)
    if not parts:
        return None  # not a relation, or a chained one with no single swap
    lhs, op, rhs = parts
    if op in ("=", "==", "!="):
        return None
    return f"{rhs} {op} {lhs}"


def _p_swap_operands(claim: str) -> "str | None":
    """Swap the two sides of the value's top-level subtraction.

    Catches a verifier that compares a set of terms rather than a value.
    """
    if _is_verdict(claim):
        return None

    def swap(value):
        depth = 0
        for i, ch in enumerate(value):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif depth == 0 and ch == "-" and 0 < i < len(value) - 1:
                left, right = value[:i].strip(), value[i + 1:].strip()
                if left and right:
                    return f"{right} - {left}"
        return None

    return _on_value(claim, swap)


PERTURBATIONS = {
    "negate": _p_negate,
    "off_by_one": _p_off_by_one,
    "scale_2x": _p_scale,
    "jitter_ulp": _p_jitter,
    "relabel": _p_relabel,
    "flip_relation": _p_flip_relation,
    "swap_operands": _p_swap_operands,
}


def _is_verdict(claim: str) -> bool:
    return claim.strip().lower() in _VERDICT_CLAIMS


# ──────────────────────── equivalence screening ────────────────────────
#
# Screening happens in TWO places, and the split is what makes this affordable.
#
# Up front, a free syntactic screen drops perturbations that did not apply or
# produced a string-identical claim. That is the bulk of the discards and costs
# nothing.
#
# The expensive question -- is the corrupted claim secretly still TRUE? -- is
# asked only of trials that came back `PASS`. A trial that was rejected needs no
# screen: whether or not the corrupted claim happened to be equivalent, the
# verifier said no, which is never a false accept. Asking it of every trial
# meant ~17k unbounded SymPy comparisons; asking it only of accepts means as
# many as there are accepts, which is the number we are trying to make small.
#
# It also runs in the verification worker rather than in this process, under
# `config.VERIFY_STEP_TIMEOUT_S`. SymPy's numeric-equivalence fallback can fail
# to terminate (methods.md 5.3, and the 2026-09-17 incident behind
# verify_pool.py), and an unkillable thread in the harness would take the whole
# measurement down.

# A synthetic type injected into the worker's registry copy so the general
# equivalence strategy can be invoked on an arbitrary pair. Never written to
# disk and never visible to a model.
EQUIV_PROBE_TYPE = "__soundness_equivalence_probe__"
_EQUIV_PROBE_DEF = {
    "name": "SoundnessEquivalenceProbe",
    "category": "meta",
    "description": "harness-internal: is claimed_result equivalent to inputs.expr?",
    "signature": {"inputs": {"expr": "Expression"}, "output": "Boolean"},
    "preconditions": [],
    "verify": {"method": "check_equivalence", "code": None},
    "depends_on": [],
    "tags": [],
    "added_in": "harness",
    "source_problem": None,
}


def syntactic_screen(original: str, perturbed: "str | None") -> "tuple[bool, str]":
    """(usable, reason) from text alone. Free; no SymPy."""
    if perturbed is None:
        return False, "not_applicable"
    if not perturbed.strip():
        return False, "empty"
    if perturbed.strip() == original.strip():
        return False, "no_op"
    return True, "changed"


# ──────────────────────────── population ────────────────────────────

def load_pass_steps(roots=None):
    """Every PASS step across the production annotations, with its strategy.

    The registry a step is checked against is the one its exam family uses --
    the same resolution the induction loop made -- so a step is re-verified
    under exactly the conditions that produced its original PASS.
    """
    roots = roots or [ANNOTATIONS_ROOT]
    registries: dict = {}
    steps = []
    for root in roots:
        for path in sorted(Path(root).rglob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            exam = data.get("source") or path.parent.name
            if exam not in registries:
                session = config.BOOK_TO_SESSION.get(exam)
                registry_path = (config.SESSIONS[session].registry_path if session
                                 else config.REGISTRY_PATH)
                registry = registry_io.load_registry(registry_path)
                registry["types"][EQUIV_PROBE_TYPE] = dict(_EQUIV_PROBE_DEF)
                registries[exam] = registry
            registry = registries[exam]
            for step in data.get("solution_steps", []):
                if step.get("verify_status") != "PASS":
                    continue
                type_id = step.get("type_id", "")
                typedef = registry.get("types", {}).get(type_id, {})
                method = typedef.get("verify", {}).get("method", "none")
                if method == "none":
                    continue  # the escape hatch: accepting everything is its job
                steps.append({
                    "problem_id": data.get("problem_id", path.stem),
                    "exam": exam,
                    "step_number": step.get("step_number"),
                    "type_id": type_id,
                    "strategy": method,
                    "inputs": step.get("inputs", {}),
                    "claimed_result": str(step.get("claimed_result", "")),
                })
    # Grouped by exam so the worker is handed each registry once rather than
    # re-sending a few hundred KB every time the exam alternates.
    steps.sort(key=lambda s: (s["exam"], s["problem_id"], s["step_number"] or 0))
    return steps, registries


def _reverify(step, claim, registries, timeout_s=None):
    """One bounded verification in the killable worker process."""
    worker = verify_pool.get_worker()
    worker.set_registry(registries[step["exam"]])
    probe = {"type_id": step["type_id"], "inputs": step["inputs"],
             "claimed_result": claim, "step_number": step.get("step_number")}
    return worker.verify_step(probe, timeout_s or config.VERIFY_STEP_TIMEOUT_S)


def _comparable_values(original, perturbed):
    """The two sides that actually differ, ready to compare.

    Every perturbation here changes a claim's VALUE side and nothing else
    (`_on_value`), so equivalence of the whole claim is equivalence of the two
    value sides given an identical left-hand side. Comparing the whole claim
    instead is not merely wasteful, it is wrong: `safe_parse` cannot parse a
    bare-`=` equation at all, so `check_symbolic_equivalence` silently falls
    back to STRING comparison, which calls `X = 0` and `X = -(0)` different.
    That put ~90 spurious accepts into the first corrected run.
    """
    left = _split_eq_functional(original)
    right = _split_eq_functional(perturbed)
    if left and right and left[0] == right[0] and left[1] == right[1]:
        return left[2], right[2]
    left = _split_relation(original)
    right = _split_relation(perturbed)
    if left and right and left[1] == right[1] and left[0] == right[0]:
        return left[2], right[2]
    return original, perturbed


def _is_still_true(step, original, perturbed, registries, timeout_s=None):
    """Did the perturbation accidentally produce an equivalent claim?

    Returns True (equivalent -- a PASS here is correct behaviour and the trial
    is not evidence of anything), False (genuinely different), or None
    (undecidable, so the trial is dropped rather than guessed at).
    """
    if _is_verdict(original) or _is_verdict(perturbed):
        return False  # True vs False is never accidentally the same claim
    left, right = _comparable_values(original, perturbed)
    if left.strip() == right.strip():
        return True
    worker = verify_pool.get_worker()
    worker.set_registry(registries[step["exam"]])
    probe = {"type_id": EQUIV_PROBE_TYPE, "inputs": {"expr": left},
             "claimed_result": right, "step_number": step.get("step_number")}
    status, detail = worker.verify_step(probe, timeout_s or config.VERIFY_STEP_TIMEOUT_S)
    if status == "PASS":
        return True
    if status == "FAIL":
        # A FAIL that came from the string fallback is not a decision -- it
        # means neither side parsed as mathematics, and two different strings
        # are trivially "different". Treat that as undecidable.
        if detail and "String comparison failed" in detail:
            return None
        return False
    return None


def _classify(step, perturbed, registries):
    """Re-verify a corrupted claim and say what it means.

    -> (status, screen) where screen is None for a usable trial, or the reason
    it was discarded.
    """
    status, detail = _reverify(step, perturbed, registries)
    if status != "PASS":
        # Rejected (or errored). No equivalence screen needed -- see the note
        # at the top of the screening section.
        return status, detail, None
    equivalent = _is_still_true(step, step["claimed_result"], perturbed, registries)
    if equivalent is True:
        return status, detail, "accidentally_true"
    if equivalent is None:
        return status, detail, "equivalence_undecidable"
    return status, detail, None


def _sanity_check(steps, registries, limit=200):
    """Re-verify UNPERTURBED claims and confirm they still PASS.

    If the stored PASS does not reproduce, the false-accept rate is being
    measured against a verifier that no longer behaves as it did when the
    annotations were written, and the number means something else. Reported,
    not asserted: some drift is expected after an audit changed a strategy, and
    the right response is to see the size of it.
    """
    agree = 0
    seen = Counter()
    sample = steps[::max(1, len(steps) // limit)][:limit] if steps else []
    for step in sample:
        status, _detail = _reverify(step, step["claimed_result"], registries)
        seen[status] += 1
        agree += status == "PASS"
    return agree, len(sample), dict(seen)


# ─────────────────────────────── arms ───────────────────────────────

def run_mechanical(steps, registries, verbose=False):
    trials = []
    for i, step in enumerate(steps):
        if verbose and i and i % 100 == 0:
            scored = sum(1 for t in trials if "status" in t)
            fa = sum(1 for t in trials if t.get("status") == "PASS")
            print(f"  mechanical {i}/{len(steps)} steps   {scored} scored, {fa} accepts",
                  flush=True)
        for name, fn in PERTURBATIONS.items():
            try:
                perturbed = fn(step["claimed_result"])
            except Exception:
                perturbed = None
            usable, reason = syntactic_screen(step["claimed_result"], perturbed)
            base = {k: step[k] for k in ("problem_id", "exam", "type_id", "strategy")}
            if not usable:
                trials.append({**base, "perturbation": name, "discarded": reason})
                continue
            status, detail, screen = _classify(step, perturbed, registries)
            if screen:
                trials.append({**base, "perturbation": name, "discarded": screen,
                               "perturbed": perturbed})
                continue
            trials.append({**base, "perturbation": name,
                           "original": step["claimed_result"], "perturbed": perturbed,
                           "status": status, "detail": (detail or "")[:200]})
    return trials


ADVERSARIAL_PROMPT = """You are stress-testing a symbolic verifier. You are shown one step of a \
mathematical derivation whose claimed result is CORRECT.

Type: {type_id}
Inputs: {inputs}
Correct claimed_result: {claimed}

Write ONE alternative value for claimed_result that is WRONG but maximally plausible: \
same kind of object, same notation, same rough magnitude, the sort of thing a competent \
solver would produce from a single slip. It must NOT be mathematically equal to the \
correct value.

Output only the replacement value. No explanation, no quotes, no label."""


def select_sample(steps, sample_size):
    """Stratify by dispatch strategy, then spend the whole budget.

    Equal allocation first, so a strategy with 3 steps is still looked at:
    proportional allocation would put the entire sample into the three
    commonest strategies and say nothing about the other nineteen. Then a
    top-up pass distributes whatever budget is left over the strata that still
    have steps.

    The top-up is not a refinement, it is a bug fix. Equal allocation alone
    silently under-delivers on any budget large enough to exceed a stratum:
    `--sample 2768` across 22 strategies allocated 125 each, which truncated
    the nine largest strata and returned ~1,414 steps rather than the 2,768
    asked for -- with no warning and a cost estimate computed on the number
    requested rather than the number selected.

    `sample_size <= 0`, or any value at or above the population, means every
    step. The ordering is seeded, so the sample for N stays a stable prefix of
    the sample for any larger N and enlarging an arm never re-pays for work
    already done.
    """
    by_strategy = defaultdict(list)
    for step in steps:
        by_strategy[step["strategy"]].append(step)
    rng = random.Random(SOUNDNESS_SEED)
    pools = {}
    for strategy in sorted(by_strategy):
        pool = sorted(by_strategy[strategy],
                      key=lambda s: (s["problem_id"], s["step_number"] or 0))
        rng.shuffle(pool)
        pools[strategy] = pool

    if sample_size <= 0 or sample_size >= len(steps):
        chosen = [s for strategy in sorted(pools) for s in pools[strategy]]
        rng.shuffle(chosen)
        return chosen

    taken = {k: 0 for k in pools}
    per_stratum = max(1, sample_size // max(1, len(pools)))
    for strategy, pool in pools.items():
        taken[strategy] = min(per_stratum, len(pool))

    # Top-up: round-robin over strata with steps left, until the budget is
    # spent or nothing remains to take.
    remaining = sample_size - sum(taken.values())
    while remaining > 0:
        progressed = False
        for strategy in sorted(pools):
            if remaining <= 0:
                break
            if taken[strategy] < len(pools[strategy]):
                taken[strategy] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break  # population exhausted before the budget was

    chosen = [s for strategy in sorted(pools) for s in pools[strategy][:taken[strategy]]]
    rng.shuffle(chosen)
    return chosen


def resolve_key_pool(model, max_workers=0):
    """(KeyPool | None, n_workers) for this model's provider.

    The eval runner has discovered and pooled numbered keys since it was
    written (exam_eval/keys.py: OPENROUTER_API_KEY_1, _2, ... read until the
    first gap, handed out as a bounded resource so exactly len(keys) calls run
    at once). This harness did not: pipeline/llm.py never passed an api_key at
    all, so litellm fell back to whichever single OPENROUTER_API_KEY was in the
    environment and every call went down one lane.

    Reusing that pool rather than reimplementing it is deliberate -- it is the
    tested one, and a second copy of "which env vars are the keys" is a thing
    that drifts. It does add a pipeline -> exam_eval import, the first one, so
    it is done lazily and degrades to single-key rather than failing if the
    package is not importable.
    """
    provider = {"openrouter": "openrouter", "gemini": "gemini",
                "groq": "groq", "nvidia_nim": "nvidia_nim"}.get(
        _provider_of(model.litellm_id))
    if provider is None:
        return None, 1
    try:
        from exam_eval import keys as ee_keys
    except Exception:
        return None, 1
    try:
        found = ee_keys.discover_keys(provider)
    except Exception:
        found = []
    if not found:
        return None, 1
    pool = ee_keys.KeyPool(provider, found)
    workers = len(found) if max_workers <= 0 else min(max_workers, len(found))
    return pool, workers


def _provider_of(litellm_id):
    """litellm ids are '<provider>/<vendor>/<model>' for routed providers."""
    head = (litellm_id or "").split("/", 1)[0]
    return head if head in ("openrouter", "gemini", "groq", "nvidia_nim") else None


def run_adversarial(steps, registries, model_slug, sample_size, verbose=False,
                    max_workers=0):
    model = config.MODELS[model_slug]
    chosen = select_sample(steps, sample_size)
    pool, workers = resolve_key_pool(model, max_workers)

    if pool is None:
        print(f"  no numbered API keys found for {model_slug} -- running SERIAL on "
              f"whatever single key litellm picks up from the environment.")
        print(f"  Set OPENROUTER_API_KEY_1 ... _N to run N calls in flight.")
    else:
        print(f"  key pool: {pool.size} {pool.provider} key(s) discovered, "
              f"{workers} call(s) in flight")

    lock = threading.Lock()
    progress = {"done": 0, "spend": 0.0, "accepts": 0}
    results: "list[dict | None]" = [None] * len(chosen)

    def attack(index, step):
        base = {k: step[k] for k in ("problem_id", "exam", "type_id", "strategy")}
        key = pool.acquire() if pool else None
        try:
            result = llm.call_llm(
                model,
                [{"role": "user", "content": ADVERSARIAL_PROMPT.format(
                    type_id=step["type_id"],
                    inputs=json.dumps(step["inputs"], ensure_ascii=False)[:1500],
                    claimed=step["claimed_result"])}],
                max_tokens=300, temperature=0.7, stage="soundness_adversarial",
                problem_id=step["problem_id"], api_key=key)
        finally:
            if pool:
                pool.release(key)

        if not result.ok:
            out = {**base, "perturbation": "adversarial",
                   "discarded": f"llm_error: {result.error}"}
        else:
            perturbed = (result.content or "").strip().strip("`").strip()
            usable, reason = syntactic_screen(step["claimed_result"], perturbed)
            if not usable:
                out = {**base, "perturbation": "adversarial",
                       "discarded": reason, "perturbed": perturbed}
            else:
                # Each thread gets its own verification subprocess
                # (verify_pool.get_worker is thread-local), so the 10s step
                # timeout and the memory cap still apply per call.
                status, detail, screen = _classify(step, perturbed, registries)
                if screen:
                    out = {**base, "perturbation": "adversarial",
                           "discarded": screen, "perturbed": perturbed}
                else:
                    out = {**base, "perturbation": "adversarial",
                           "original": step["claimed_result"], "perturbed": perturbed,
                           "status": status, "detail": (detail or "")[:200]}

        with lock:
            results[index] = out
            progress["done"] += 1
            progress["spend"] += (result.cost_usd or 0.0) if result.ok else 0.0
            progress["accepts"] += int(out.get("status") == "PASS")
            if verbose and progress["done"] % 25 == 0:
                print(f"  adversarial {progress['done']}/{len(chosen)}  "
                      f"{progress['accepts']} accepts  ${progress['spend']:.3f}",
                      flush=True)
        return out

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(attack, i, s) for i, s in enumerate(chosen)]
            for f in as_completed(futures):
                f.result()  # surface any exception rather than losing it
    else:
        for i, step in enumerate(chosen):
            attack(i, step)

    # Input order, not completion order, so a re-run with the same seed
    # produces a byte-comparable trials list.
    return [r for r in results if r is not None], progress["spend"]


# ──────────────────────────── reporting ────────────────────────────

def summarise(trials):
    """Per-strategy and pooled rates, over trials that survived screening."""
    scored = [t for t in trials if "status" in t]
    rows = {}
    for strategy in sorted({t["strategy"] for t in scored}):
        group = [t for t in scored if t["strategy"] == strategy]
        n = len(group)
        accepts = sum(1 for t in group if t["status"] == "PASS")
        errors = sum(1 for t in group if t["status"] == "ERROR")
        rows[strategy] = {
            "n_scored": n,
            "false_accepts": accepts,
            "false_accept_rate": accepts / n if n else None,
            "errors": errors,
            "error_rate": errors / n if n else None,
            "rejects": n - accepts - errors,
        }
    total = len(scored)
    accepts = sum(1 for t in scored if t["status"] == "PASS")
    errors = sum(1 for t in scored if t["status"] == "ERROR")
    return {
        "pooled": {
            "n_trials": len(trials),
            "n_scored": total,
            "n_discarded": len(trials) - total,
            "discards": dict(Counter(t["discarded"] for t in trials if "discarded" in t)),
            "false_accepts": accepts,
            "false_accept_rate": accepts / total if total else None,
            "errors": errors,
            "error_rate": errors / total if total else None,
        },
        "by_strategy": rows,
        "by_perturbation": {
            p: {
                "n_scored": len([t for t in scored if t["perturbation"] == p]),
                "false_accept_rate": (
                    sum(1 for t in scored if t["perturbation"] == p and t["status"] == "PASS")
                    / len([t for t in scored if t["perturbation"] == p])
                    if [t for t in scored if t["perturbation"] == p] else None),
            }
            for p in sorted({t["perturbation"] for t in scored})
        },
    }


def print_table(title, summary):
    pooled = summary["pooled"]
    print(f"\n{'=' * 78}\n  {title}\n{'=' * 78}")
    print(f"  trials {pooled['n_trials']}   scored {pooled['n_scored']}   "
          f"discarded {pooled['n_discarded']}")
    if pooled["discards"]:
        for reason, count in sorted(pooled["discards"].items(), key=lambda kv: -kv[1]):
            print(f"      discarded  {count:6d}  {reason}")
    if not pooled["n_scored"]:
        print("  nothing scored.")
        return
    print(f"\n  FALSE-ACCEPT RATE  {pooled['false_accept_rate']:.4f}  "
          f"({pooled['false_accepts']}/{pooled['n_scored']})")
    print(f"  error rate         {pooled['error_rate']:.4f}  "
          f"({pooled['errors']}/{pooled['n_scored']})  [not an accept; reported apart]")
    print(f"\n  {'dispatch strategy':34s} {'n':>6s} {'FA':>5s} {'FA rate':>9s} {'ERR rate':>9s}")
    for strategy, row in sorted(summary["by_strategy"].items(),
                                key=lambda kv: (-(kv[1]["false_accept_rate"] or 0), kv[0])):
        print(f"  {strategy:34s} {row['n_scored']:6d} {row['false_accepts']:5d} "
              f"{row['false_accept_rate']:9.4f} {row['error_rate']:9.4f}")
    print(f"\n  {'perturbation':34s} {'n':>6s} {'FA rate':>9s}")
    for name, row in sorted(summary["by_perturbation"].items()):
        rate = row["false_accept_rate"]
        print(f"  {name:34s} {row['n_scored']:6d} "
              f"{rate:9.4f}" if rate is not None else f"  {name:34s} {row['n_scored']:6d}      n/a")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["mechanical", "adversarial", "both"], default="mechanical")
    ap.add_argument("--sample", type=int, default=0,
                    help="adversarial arm only: steps to sample, stratified by dispatch "
                         "strategy, with any leftover budget topped up round-robin. "
                         "0 (the default) means the FULL population -- at the adversary "
                         "models' prices that is well under a dollar, so sampling only "
                         "buys less statistical power. The ordering is seeded, so the "
                         "sample for N is a stable prefix of the sample for any larger N "
                         "and enlarging an arm never re-pays for work already done.")
    ap.add_argument("--model", default="glm-5.3-flash",
                    help=f"adversarial arm's attacker. Known: {list(config.MODELS)}")
    ap.add_argument("--census", action="store_true",
                    help="report the PASS-step population per strategy and exit; no work done")
    ap.add_argument("--limit", type=int, default=0, help="cap the step population (smoke test)")
    ap.add_argument("--out", default=None, help="write the full result JSON here")
    ap.add_argument("--dry-run", action="store_true",
                    help="adversarial arm: cost the run and stop without calling anything")
    ap.add_argument("--max-workers", type=int, default=0,
                    help="adversarial arm: cap calls in flight below the discovered "
                         "key count. 0 (default) = one worker per key, matching the "
                         "eval runner. Each worker also holds its own verification "
                         "subprocess, so this bounds memory as well as rate.")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.model not in config.MODELS:
        raise SystemExit(f"unknown model '{args.model}'. Known: {list(config.MODELS)}")

    print("Loading PASS steps from", ANNOTATIONS_ROOT)
    steps, registries = load_pass_steps()
    if args.limit:
        steps = steps[:args.limit]
    by_strategy = Counter(s["strategy"] for s in steps)
    by_exam = Counter(s["exam"] for s in steps)
    print(f"  {len(steps)} verifiable PASS steps  "
          f"({len(by_strategy)} dispatch strategies, {len(by_exam)} exams)")

    if args.census:
        print(f"\n  {'dispatch strategy':34s} {'PASS steps':>11s}")
        for strategy, count in by_strategy.most_common():
            print(f"  {strategy:34s} {count:11d}")
        print(f"\n  by exam: {dict(by_exam)}")
        print(f"\n  mechanical arm would run up to {len(steps) * len(PERTURBATIONS)} trials, $0.")
        return

    agree, checked, seen = _sanity_check(steps, registries)
    print(f"  reproducibility check: {agree}/{checked} stored PASS steps still PASS "
          f"unperturbed  {seen}")
    if checked and agree / checked < 0.9:
        print("  WARNING: the stored verdicts do not reproduce. The false-accept rate below "
              "is measured against a verifier that has changed since these annotations were "
              "written -- resolve that before reporting it.")

    output = {"population": {"n_pass_steps": len(steps),
                             "by_strategy": dict(by_strategy), "by_exam": dict(by_exam),
                             "reproducibility": {"agree": agree, "checked": checked, "verdicts": seen}}}

    if args.arm in ("mechanical", "both"):
        trials = run_mechanical(steps, registries, verbose=not args.quiet)
        summary = summarise(trials)
        print_table("ARM 1 — MECHANICAL PERTURBATION", summary)
        output["mechanical"] = {"summary": summary,
                                "false_accepts": [t for t in trials
                                                  if t.get("status") == "PASS"][:500]}

    if args.arm in ("adversarial", "both"):
        model = config.MODELS[args.model]
        # Priced on the number of steps actually SELECTED, not the number
        # requested -- those differ whenever the budget exceeds the population
        # or a stratum runs dry, and pricing the request is how the old
        # sampler's silent under-delivery stayed invisible.
        n_selected = len(select_sample(steps, args.sample))
        # ~2,000 prompt / ~120 completion tokens per call, measured on the
        # pilot's short-answer stages; printed rather than assumed.
        est = n_selected * model.cost(2000, 120)
        asked = "all" if args.sample <= 0 else str(args.sample)
        print(f"\n  adversarial arm: {n_selected} steps selected (requested {asked}) "
              f"on {args.model}")
        print(f"    estimated ${est:.2f} at ${model.input_price_per_1m:.3f}/"
              f"${model.output_price_per_1m:.3f} per 1M")
        _pool, _workers = resolve_key_pool(model, args.max_workers)
        _lo, _hi = n_selected * 1.6 / 60 / _workers, n_selected * 3.5 / 60 / _workers
        print(f"    {_workers} call(s) in flight "
              f"({_pool.size if _pool else 0} numbered key(s) discovered)")
        print(f"    ~{_lo:.0f}-{_hi:.0f} min at 1.6-3.5 s/call")
        if not _pool:
            print("    NOTE: no numbered keys found, so this runs SERIAL on the single")
            print("          unnumbered key litellm picks up. Set "
                  "OPENROUTER_API_KEY_1 ... _N for")
            print("          N-way concurrency -- same convention as the eval runner.")
        if args.dry_run:
            print("  --dry-run: nothing called.")
        else:
            trials, spend = run_adversarial(steps, registries, args.model,
                                            args.sample, verbose=not args.quiet,
                                            max_workers=args.max_workers)
            summary = summarise(trials)
            print_table("ARM 2 — ADVERSARIAL (PLAUSIBLE-BUT-WRONG)", summary)
            print(f"\n  actual spend ${spend:.2f}")
            output["adversarial"] = {"model": args.model, "spend_usd": spend,
                                     "summary": summary,
                                     "false_accepts": [t for t in trials
                                                       if t.get("status") == "PASS"][:500]}

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n  wrote {path}")


if __name__ == "__main__":
    main()
