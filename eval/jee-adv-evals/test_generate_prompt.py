"""Guards on the registry-size ablation's prompt adaptation.

The whole point of `generate_prompt.adapt_*` is that it changes the prompt for
an ablation rung and changes nothing else. These tests are what makes that a
fact rather than an intention: the first one fails the moment the adaptation
starts touching the prompt every published number was produced under.

    python -m pytest eval/jee-adv-evals/test_generate_prompt.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

import generate_prompt as gp  # noqa: E402

ABLATION_DIR = REPO / "mathtypes_v0.2.0" / "registries" / "ablation_size"
PRODUCTION_REGISTRIES = [
    REPO / "mathtypes_v0.2.0" / "registry.json",
    *sorted((REPO / "mathtypes_v0.2.0" / "registries").glob("*.json")),
]


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _production_registries():
    return [p for p in PRODUCTION_REGISTRIES
            if p.exists() and ".stash." not in p.name]


@pytest.mark.parametrize("path", _production_registries(), ids=lambda p: p.name)
def test_production_prompt_is_not_adapted(path):
    """No production registry carries the opt-in flag, and each of the three
    adapted slots renders the literal it replaced. Together these say the
    generated prompt is what it was before the ablation existed."""
    registry = _load(path)
    assert not gp.is_ablation_registry(registry)
    assert gp.adapt_syntax_rules(registry) == gp._FULL_SYNTAX_RULES
    assert gp.adapt_guidance(registry) == gp._FULL_GUIDANCE
    adapted = gp.adapt_examples(registry)
    assert [text for _heading, text in adapted] == [gp.EXAMPLE_1, gp.EXAMPLE_2, gp.EXAMPLE_3]


def _rungs():
    return sorted(ABLATION_DIR.glob("jee_r*.json"))


@pytest.mark.skipif(not ABLATION_DIR.exists(),
                    reason="ladder not built; run build_subset_registries.py")
@pytest.mark.parametrize("path", _rungs(), ids=lambda p: p.stem)
def test_rung_prompt_only_names_available_vocabulary(path):
    """Every type id and theorem id the ablation prompt tells the model to use
    resolves against that rung's registry.

    This is the property the ablation depends on. Without it the small rungs
    are measuring a prompt that instructs the model to emit semantic errors,
    which is not the same experiment as a small registry.
    """
    registry = _load(path)
    assert gp.is_ablation_registry(registry), f"{path.name} is missing size_ablation"
    types = set(registry["types"])
    theorems = set(registry.get("known_theorems", {}))

    for _heading, text in gp.adapt_examples(registry):
        for line in text.split("\n"):
            match = gp._CALL_RE.match(line)
            if not match:
                continue
            assert match.group(1) in types, f"{path.name}: example calls {match.group(1)!r}"
            theorem = gp._THEOREM_RE.search(line)
            if theorem:
                assert theorem.group(1) in theorems, \
                    f"{path.name}: example cites theorem {theorem.group(1)!r}"

    for needs, line in gp._GUIDANCE_LINES:
        if line in gp.adapt_guidance(registry):
            assert all(t in types for t in needs), f"{path.name}: guidance kept {line!r}"


@pytest.mark.skipif(not ABLATION_DIR.exists(),
                    reason="ladder not built; run build_subset_registries.py")
def test_ladder_is_nested_and_monotone_in_prompt_size():
    """Each rung's vocabulary contains the one below it, and the prompt grows
    with it. Nesting is what makes the sweep a single knob rather than six
    unrelated registries; if a rung ever stops being a superset, the x-axis
    stops meaning 'registry size'."""
    rungs = [(p, _load(p)) for p in _rungs()]
    assert len(rungs) >= 2
    sizes = []
    for (prev_path, prev), (path, cur) in zip(rungs, rungs[1:]):
        assert set(prev["types"]) <= set(cur["types"]), f"{path.stem} drops types from {prev_path.stem}"
        assert set(prev.get("known_theorems", {})) <= set(cur.get("known_theorems", {})), \
            f"{path.stem} drops theorems from {prev_path.stem}"
    for path, registry in rungs:
        sizes.append(len(gp.generate_system_prompt(registry)))
    assert sizes == sorted(sizes), f"prompt size not monotone across the ladder: {sizes}"


# ── the USER message names type ids too ───────────────────────────────────
# jee_eval_runner.build_user_message carries the terminal-step instruction
# ("use evaluate_expression or solve_linear"), which is as much a naming of
# registry vocabulary as the system prompt is. Same two guarantees apply.

import jee_eval_runner as jer  # noqa: E402

_QUESTION_TYPES = ["Numerical", "Expression", "MCQ-Multiple", "MCQ-Single", "Matching"]


@pytest.mark.parametrize("question_type", _QUESTION_TYPES)
@pytest.mark.parametrize("path", _production_registries(), ids=lambda p: p.name)
def test_production_user_message_is_byte_identical(path, question_type):
    """Passing a production registry must not change the user message at all.

    The no-registry call is what every stored result was produced under, so
    this is the regression that matters: a reworded instruction meaning the
    same thing is still a different prompt.
    """
    problem = {"question_type": question_type, "question_id": "x", "language": "English"}
    before = jer.build_user_message(problem, skip_images=True)
    after = jer.build_user_message(problem, skip_images=True, registry=_load(path))
    assert before == after


@pytest.mark.skipif(not ABLATION_DIR.exists(),
                    reason="ladder not built; run build_subset_registries.py")
@pytest.mark.parametrize("path", _rungs(), ids=lambda p: p.stem)
def test_rung_user_message_only_names_available_types(path):
    """No terminal-step instruction names a type this rung does not have."""
    registry = _load(path)
    types = set(registry["types"])
    # Every type id the instruction text could name, across all branches.
    named = {"evaluate_expression", "solve_linear", "solve_polynomial",
             "rewrite_expression", "substitute_value", "select_answer",
             "select_multiple_answers"}
    absent = named - types
    for question_type in _QUESTION_TYPES:
        text = jer.build_user_message(
            {"question_type": question_type, "question_id": "x"},
            skip_images=True, registry=registry)
        for type_id in absent:
            assert type_id not in text, \
                f"{path.stem}/{question_type}: instruction names absent type {type_id!r}"
