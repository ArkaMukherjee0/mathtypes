"""Tests for the `state_verdict` terminal added to the CMI registry.

Driven through the real `verifier.verify_verdict`, and through
`build_verifier_dispatch` so the registry entry's `verify.method` is confirmed
to resolve rather than silently falling through to "Unknown verification
method" (which returns ERROR, not FAIL, and is easy to mistake for a pass).

The type exists because 5 of CMI's 17 hard-subset questions are keyed `Yes`,
`No`, `True` or `False` and the registry had no terminal that could express
any of them -- the model answered the mathematics and never stated the
conclusion. See verify_verdict's docstring.

What a verdict terminal must NOT become is a way to launder a guess as a
verified claim, so most of what follows is rejection cases: a token outside
the vocabulary, a claimed_result that contradicts the step's own verdict, a
Yes/True confusion, and a verdict with nothing behind it.

    python -m pytest pipeline/test_state_verdict.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import verifier  # noqa: E402

REGISTRY = Path(__file__).resolve().parent.parent / "registries" / "cmi.json"


@pytest.fixture(scope="module")
def reg():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def _step(verdict, claimed=None, proposition="S is a PID", basis="step 4"):
    return ({"proposition": proposition, "verdict": verdict, "basis": basis},
            verdict if claimed is None else claimed)


# --------------------------------------------------------------------------
# registry wiring
# --------------------------------------------------------------------------
def test_type_is_registered(reg):
    assert "state_verdict" in reg["types"]
    t = reg["types"]["state_verdict"]
    assert t["category"] == "terminal"
    assert t["verify"]["method"] == "verify_verdict"
    assert set(t["signature"]["inputs"]) == {"proposition", "verdict", "basis"}


def test_dispatch_resolves_to_the_real_verifier(reg):
    """An unregistered method returns ERROR with 'Unknown verification method',
    which is NOT a failure and would let every verdict step through as ERROR."""
    dispatch = verifier.build_verifier_dispatch(reg)
    assert dispatch["state_verdict"] is verifier.verify_verdict


def test_verify_step_reports_pass_through_the_registry(reg):
    dispatch = verifier.build_verifier_dispatch(reg)
    inputs, claimed = _step("Yes")
    status, _detail = verifier.verify_step(
        {"type_id": "state_verdict", "inputs": inputs, "claimed_result": claimed},
        reg, dispatch)
    assert status == "PASS"


# --------------------------------------------------------------------------
# accepted
# --------------------------------------------------------------------------
@pytest.mark.parametrize("verdict,claimed", [
    ("Yes", "Yes"), ("No", "No"), ("True", "True"), ("False", "False"),
    ("yes", "Yes"),          # case is normalized
    ("YES", "yes"),
    ("No.", "No"),           # trailing period
    ('"True"', "True"),      # stray quotes
])
def test_well_formed_verdicts_pass(verdict, claimed):
    inputs, _ = _step(verdict, claimed)
    ok, detail = verifier.verify_verdict(inputs, claimed, {})
    assert ok is True, detail


# --------------------------------------------------------------------------
# rejected -- each one is a way the terminal could otherwise be abused
# --------------------------------------------------------------------------
@pytest.mark.parametrize("inputs,claimed,why", [
    (*_step("Maybe"), "a token outside the closed vocabulary"),
    (*_step("42"), "a value is not a verdict"),
    (*_step("I is a prime ideal"), "prose is not a verdict -- this is the exact "
                                   "string cmi_2023_0017 was answered with"),
    ({"proposition": "S is a PID", "verdict": "Yes", "basis": "step 4"}, "No",
     "claimed_result contradicts the step's own verdict"),
    ({"proposition": "S is a PID", "verdict": "Yes", "basis": "step 4"}, "True",
     "Yes and True are not interchangeable"),
    ({"proposition": "the statement holds", "verdict": "False", "basis": "s1"}, "No",
     "False and No are not interchangeable"),
    ({"proposition": "", "verdict": "Yes", "basis": "step 4"}, "Yes",
     "a verdict must name what it decides"),
    ({"proposition": "S is a PID", "verdict": "Yes", "basis": ""}, "Yes",
     "a verdict must name its basis"),
    ({"proposition": "S is a PID", "verdict": "Yes", "basis": "s1"}, "",
     "no claimed_result at all"),
    ({"proposition": "S is a PID", "verdict": "", "basis": "s1"}, "Yes",
     "empty verdict"),
])
def test_malformed_verdicts_fail(inputs, claimed, why):
    ok, detail = verifier.verify_verdict(inputs, claimed, {})
    assert ok is False, f"should have FAILED ({why}); got {ok!r} / {detail!r}"


def test_failure_is_false_not_none():
    """None is ERROR, not FAIL. A body that 'never passes' only because it
    always raises is indistinguishable from one that works until you look --
    the standing lesson from the registry audits."""
    for bad in ("Maybe", "", "probably yes"):
        inputs, _ = _step(bad)
        ok, _ = verifier.verify_verdict(inputs, bad, {})
        assert ok is False


# --------------------------------------------------------------------------
# the answer actually reaches the grader
# --------------------------------------------------------------------------
def test_verdict_is_answer_bearing_for_extraction():
    """A PASSing verdict must be extractable as the final claim, or the type
    changes nothing: the CMI keys it exists for are Expression-formatted, and
    _extract_expression_result only looks at ANSWER_BEARING_STEP_TYPES."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "jee-adv-evals"))
    import hardset_mathtypes_runner as hm
    assert "state_verdict" in hm.ANSWER_BEARING_STEP_TYPES
    steps = [{"type": "informal_step", "claimed_result": "I is prime", "status": "UNVERIFIED"},
             {"type": "state_verdict", "claimed_result": "Yes", "status": "PASS"}]
    assert hm._extract_expression_result(steps, allow_unverified=False) == "Yes"


@pytest.mark.parametrize("claimed,key,correct", [
    ("Yes", "Yes", True),
    ("No", "No", True),
    ("True", "True", True),
    ("Yes", "No", False),
    ("True", "False", False),
])
def test_verdict_grades_against_the_official_key(claimed, key, correct):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "jee-adv-evals"))
    import hardset_mathtypes_runner as hm
    assert hm.score_claim(claimed, key, "Expression")["is_correct"] is correct
