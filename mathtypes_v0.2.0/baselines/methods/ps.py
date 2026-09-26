"""Plan-and-Solve prompting, PS+ variant (Wang et al., ACL 2023).

  paper: https://arxiv.org/abs/2305.04091
  code:  third_party/Plan-and-Solve-Prompting/

Zero-shot, two stages: a trigger that makes the model plan before it
computes, then -- only if the first reply never states an answer -- a second
call whose sole job is to extract one.

Call budget (cap 4, typically 1.6 used):
  1. reasoning extraction     always
  2. answer extraction        only when stage 1 produced no answer marker
"""

from __future__ import annotations

import re

from exam_eval import prompts as ee_prompts

from .. import common

NAME = "ps"

# third_party/Plan-and-Solve-Prompting/prompt.py `prompt_301`, verbatim.
# This is PS+ (the "plus" is the extract-variables / check-calculation
# clause); `prompt_201` is plain PS. 301 is the one the paper reports for
# arithmetic datasets, so it is the one used here.
PS_PLUS_TRIGGER = (
    "Let's first understand the problem, extract relevant variables and their corresponding numerals, "
    "and devise a plan. Then, let's carry out the plan, calculate intermediate variables (pay attention to "
    "correct numeral calculation and commonsense), solve the problem step by step, and show the answer."
)

# third_party/Plan-and-Solve-Prompting/config.py:65, verbatim -- including
# the missing space after the comma, which is in the original and which the
# authors' own runs were conditioned on.
ANSWER_TRIGGER = "Therefore,the answer is"

# main.py:111 short-circuits the second call whenever the first reply already
# contains an answer marker. Extended here with "Final Answer:", because the
# hard-set prompt asks for exactly that form and the comparators key off it.
_HAS_ANSWER = re.compile(r"final\s*answer\s*:|therefore,?\s*the answer is|the answer is",
                         re.IGNORECASE)


def solve(q, session: common.Session, cfg) -> common.MethodResult:
    extras = {"needed_extraction_call": False, "trigger": "prompt_301"}

    # third_party/Plan-and-Solve-Prompting/prompt.py `construct_input` builds
    # 'Q:' + text + '\nA: ' + trigger. Here the question body is the attached
    # image, and the hard set's own answer-format instruction is appended so
    # PS+ is asked for its answer in the same shape every other row is --
    # otherwise PS+ would be the only method not told whether to answer with
    # a letter, a number or an expression.
    title = f"{q.exam} ({q.subject})" if q.subject else q.exam
    base = ee_prompts.build_question_prompt(
        title, q.question_type, q.answer_format, q.language)

    messages = [session.user(f"Q: {common.QUESTION_REF}\n\n{base}\n\nA: {PS_PLUS_TRIGGER}")]
    stage1 = session.call(messages, stage="reasoning_extraction")
    if not stage1.ok:
        return common.MethodResult(ok=False, error=stage1.error, extras=extras)

    if _HAS_ANSWER.search(stage1.content or ""):
        return common.MethodResult(ok=True, graded_text=stage1.content, extras=extras)

    # --- stage 2: answer extraction ----------------------------------------
    if session.remaining < 1:
        return common.MethodResult(ok=True, graded_text=stage1.content, extras=extras)

    extras["needed_extraction_call"] = True
    messages.append({"role": "assistant", "content": stage1.content})
    messages.append(session.user(
        f"{ANSWER_TRIGGER} ... Give it on the last line as `Final Answer: <your answer>`.",
        with_image=False,
    ))
    stage2 = session.call(messages, stage="answer_extraction", max_tokens=512)
    if not stage2.ok:
        # Stage 1's reasoning is still worth grading -- it just has no answer
        # marker, so it will most likely score no_answer. Report it rather
        # than throwing the whole question away as an API error.
        return common.MethodResult(ok=True, graded_text=stage1.content, extras=extras)

    return common.MethodResult(
        ok=True,
        graded_text=f"{stage1.content}\n\n{stage2.content}",
        extras=extras,
    )
