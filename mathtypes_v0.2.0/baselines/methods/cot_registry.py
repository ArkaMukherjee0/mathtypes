"""Control C1: chain of thought with the MathTypes registry in context.

  paper/llm-reviews/TRIAGE.md, section C (asked for by reviews c4, c5, c9).

MathTypes gives the solver two things CoT never sees: an exam-specific
vocabulary of operations and theorems (the registry), and deterministic
verification of every typed step. This control hands CoT the first and
withholds the second, so the gap between it and MathTypes is the part of the
gain that the registry text alone cannot explain.

What is held fixed, and against what:
  * The user turn is the direct (CoT) baseline's, byte for byte
    (exam_eval/run_hardset.run_one: build_question_prompt + the page crop).
  * The registry text is MathTypes' own, byte for byte: the same
    generate_type_reference / generate_theorem_reference renderers the
    MathTypes system prompt is assembled from, over the same per-exam
    registry file (pipeline/config.py SESSION_REGISTRY_PATHS), so ITA and IME
    share one registry here exactly as they do there.
  * No .mt syntax, no worked examples, no verifier, no correction pass: one
    call, graded exactly as CoT is.

Call budget: 1 of 4.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

from exam_eval import prompts as ee_prompts
from pipeline import config as pl_config

from .. import common

NAME = "cot_registry"

_GENERATE_PROMPT_DIR = Path(__file__).resolve().parents[3] / "eval" / "jee-adv-evals"
if str(_GENERATE_PROMPT_DIR) not in sys.path:
    sys.path.insert(0, str(_GENERATE_PROMPT_DIR))
from generate_prompt import generate_theorem_reference, generate_type_reference  # noqa: E402

# The framing is the only text this control adds. It names the registry as
# reference material and nothing more: no instruction to use a particular
# entry, and no mention of verification, which this arm does not have.
REGISTRY_FRAME = (
    "Below is a reference sheet of mathematical operations and theorems that are "
    "useful for problems from this exam. You may use any of them in your reasoning.\n\n"
    "## Operations\n\n{types}\n\n"
    "## Known Theorems\n\n{theorems}"
)


def registry_path_for_exam(exam: str) -> Path:
    """Same resolution as hardset_mathtypes_runner.registry_path_for_exam."""
    session = pl_config.BOOK_TO_SESSION.get(exam)
    if session is None:
        raise ValueError(f"no registry session for exam '{exam}'")
    return Path(pl_config.SESSION_REGISTRY_PATHS[session])


@lru_cache(maxsize=None)
def registry_block(exam: str) -> str:
    registry = json.loads(registry_path_for_exam(exam).read_text(encoding="utf-8"))
    return REGISTRY_FRAME.format(types=generate_type_reference(registry).rstrip(),
                                 theorems=generate_theorem_reference(registry))


def solve(q, session: common.Session, cfg) -> common.MethodResult:
    title = f"{q.exam} ({q.subject})" if q.subject else q.exam
    prompt_text = ee_prompts.build_question_prompt(
        title, q.question_type, q.answer_format, q.language)
    reg_path = registry_path_for_exam(q.exam)
    messages = [
        {"role": "system", "content": registry_block(q.exam)},
        session.user(prompt_text),
    ]
    extras = {"registry": reg_path.name}
    result = session.call(messages, stage="cot_with_registry")
    if not result.ok:
        return common.MethodResult(ok=False, error=result.error, extras=extras)
    return common.MethodResult(ok=True, graded_text=result.content, extras=extras)
