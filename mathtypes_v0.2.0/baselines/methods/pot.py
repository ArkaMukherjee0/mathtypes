"""Program of Thoughts (Chen et al., 2022).

  paper: https://arxiv.org/abs/2211.12588
  code:  third_party/Program-of-Thoughts/

"Disentangle computation from reasoning": the model writes a Python program
instead of doing arithmetic in natural language, and an interpreter -- not
the model -- produces the number.

Call budget (cap 4, typically 1.6 used):
  1. generate the program                                    always
  2. map the computed value onto a lettered choice           MCQ rows only
  3. natural-language fallback when the program won't run    ~25% of rows

Provenance of each prompt is cited at its definition. Deviations from the
reference implementation are listed in ../README.md.
"""

from __future__ import annotations

import re

from .. import common, execute

NAME = "pot"

# The mapping call is asked to complete "Closest Option: ", but reasoning
# models prepend a <think> block and chatty models re-state the scaffolding
# ("Final Answer: B", "Closest Option: B"). Strip both, or the label gets
# double-wrapped into "Final Answer: Final Answer: B" and the letter
# comparator sees a phrase instead of a letter.
_CHOICE_PREFIX = re.compile(r"^\s*(closest\s+options?|final\s+answer|answer)\s*[:\-]\s*",
                            re.IGNORECASE)


def _clean_choice(text: str) -> str:
    body = common.strip_think_blocks(text)
    for line in reversed((body or "").splitlines()):
        line = _CHOICE_PREFIX.sub("", line.strip()).strip()
        if line:
            return line
    return ""

# third_party/Program-of-Thoughts/run_gsm8k_zs.py:38-47, verbatim except that
# `# Question:` points at the attached image (the reference splices in a
# question string; ours are page crops) and sympy joins the import preamble
# because this corpus is symbolic far more often than GSM8K is.
#
# The reference targets code-davinci-002, a *completion* model: the prompt is
# a half-written function and the model continues it. Chat models won't
# continue a partial function, so the code block is presented as the thing to
# complete, with the contract stated explicitly. The contract itself --
# define solver(), final value in `ans` -- is unchanged, which is what
# execute.py depends on.
_ZS_PROGRAM_PROMPT = '''Answer this question by writing a Python program.

```python
import math
import numpy as np
import sympy

# Question: {question_ref}
# Answer this question by implementing a solver() function.
def solver():
    # Let's write a Python program step by step, and then return the answer
    # Firstly, we need define the following variable:
```

Complete the `solver()` function so that it returns the answer to the question in the attached image, then assign it with `ans = solver()`.
Output ONLY the Python program in a single ```python code block -- no explanation before or after it.{format_note}'''

# Per-answer_format nudges. These do NOT tell the model the answer; they tell
# it what shape `ans` must have so the program's return value can be scored by
# the same comparators the direct baseline uses.
#
# Note what is NOT here: any blanket "prefer a symbolic result over a float"
# instruction. That belongs to Expression rows only. Applied globally it
# steers the 35 jee_advanced rows (answer_format "") toward returning 3/4
# where the exam -- and therefore the comparator -- wants 0.75, which would
# be a PoT-specific handicap of our own making rather than a property of the
# published method. Rows where the direct baseline's prompt says nothing
# about format get no extra instruction here either.
_FORMAT_NOTE = {
    "Number": "\nThe answer is a single number, so `ans` must be a number.",
    "Expression": "\nThe answer is a closed-form expression, so return a sympy expression "
                  "rather than a rounded float (do not evaluate it numerically).",
    "SingleLetter": "\nThis is a multiple-choice question. Compute the underlying value; "
                    "`ans` should be that value, not the option label.",
    "MultiLetter": "\nThis question may have more than one correct choice. Compute the "
                   "underlying value(s); `ans` should be those value(s), not option labels.",
}

# third_party/Program-of-Thoughts/run_aqua_gpt4.py:30-70, verbatim -- all six
# exemplars, including the two that use "Prediction =" rather than
# "Prediction:" and the one whose prediction is a two-element list. They are
# reproduced exactly because trimming or tidying exemplars is precisely the
# kind of silent reimplementation that makes a baseline number unciteable.
_CLOSEST_OPTION_PROMPT = """
Find the closest options based on the question and prediction.

Question: A company produces 420 units of a particular computer component every month, at a production cost to the company of $110 per component, and sells all of the components by the end of each month. What is the minimum selling price per component that will guarantee that the yearly profit (revenue from sales minus production costs) will be at least $626,400 ?
Options: ['A)226', 'B)230', 'C)240', 'D)260', 'E)280']
Prediction: 234.28571428571428
Closest Option: B

Question: In how many ways can the letters of the word "PROBLEC" be rearranged to make 7 letter words such that none of the letters repeat?
Options: ['A)2!', 'B)3!', 'C)7!', 'D)8!', 'E)9!']
Prediction: 5040
Closest Option: C

Question: An exam is given in a certain class. The average (arithmetic mean) of the highest score and the lowest score is equal to x. If the average score for the entire class is equal to y and there are z students in the class, where z > 5, then in terms of x, y, and z, what is the average score for the class excluding the highest and lowest scorers?
Options: ['A)(zy - 2x)/z', 'B)(zy - 2)/z', 'C)(zx - y)/(z - 2)', 'D)(zy - 2x)/(z -2)', 'E)(zy - x)/(z + 2)']
Prediction: (-2*x + y*z)/(z - 2)
Closest Option: D

Question: Find the total no. of distinct bike no.'s that can beformed using 2 letters followed by 2 no.'s. How many letters need to be distinct?
Options: ["A)74453", "B)64543", "C)74325", "D)65000", "E)97656"]
Prediction = 67600
Closest Option: D

Question: A wire in the shape of rectangle of length 27 cm and breadth 17 cm is rebent to form a square. What will be the measure of each side?
Options: ['A)9', 'B)11', 'C)22', 'D)25', 'E)31']
Prediction = [-21.42428528562855, 21.42428528562855]
Closest Option: C

Question: A point on the edge of a fan blade that is rotating in a plane 10 centimeters from the center of the fan. What is the distance traveled, in centimeters, by this point after 30 seconds when the fan runs at the rate of 300 revolutions per minutes?
Options: ['A)750pi', 'B)1500pi', 'C)1875pi', 'D)3000pi', 'E)7500pi']
Prediction: 9424.77
Closest Option: D
"""

_CLOSEST_OPTION_TAIL = """
Question: {question_ref}
Options: as labelled in the attached image
Prediction: {prediction}
Closest Option: """

_MULTI_TAIL = """
Question: {question_ref}
Options: as labelled in the attached image
Prediction: {prediction}

This question may have more than one correct choice. Give every option the prediction supports, comma-separated, exactly as they are labelled in the image.
Closest Options: """


def solve(q, session: common.Session, cfg) -> common.MethodResult:
    fmt = (q.answer_format or "").strip()
    extras = {"program": None, "exec_status": None, "executed": None,
              "stdout": "", "stderr": "", "used_fallback": False,
              "mapped_choice": None}

    # --- 1. generate the program -------------------------------------------
    prompt = _ZS_PROGRAM_PROMPT.format(
        question_ref=common.QUESTION_REF, format_note=_FORMAT_NOTE.get(fmt, ""))
    gen = session.call([session.user(prompt)], stage="generate")
    if not gen.ok:
        return common.MethodResult(ok=False, error=gen.error, extras=extras)

    program = execute.synthesize_program(gen.content)
    extras["program"] = program

    # --- 2. execute it out-of-process ---------------------------------------
    run = execute.run_program(program, timeout_s=cfg.exec_timeout_s)
    extras.update(exec_status=run.status, executed=run.value,
                  stdout=run.stdout[-4000:], stderr=run.stderr[-4000:])

    if run.ok:
        prediction = execute.format_value(run.value, fmt)
        if prediction:
            # --- 3. map onto a lettered choice, for MCQ rows only ----------
            if fmt in ("SingleLetter", "MultiLetter") and session.remaining >= 1:
                tail = _MULTI_TAIL if fmt == "MultiLetter" else _CLOSEST_OPTION_TAIL
                mapped = session.call(
                    [session.user(_CLOSEST_OPTION_PROMPT + tail.format(
                        question_ref=common.QUESTION_REF, prediction=prediction))],
                    stage="closest_option", max_tokens=256,
                )
                choice = _clean_choice(mapped.content) if mapped.ok else ""
                if choice:
                    extras["mapped_choice"] = choice
                    return common.MethodResult(
                        ok=True, graded_text=common.final_answer_text(choice), extras=extras)
                # Mapping failed: fall through and grade the raw value, which
                # the letter comparator will almost certainly mark wrong. That
                # is the honest outcome -- do not silently retry into the
                # fallback and report a CoT answer as a PoT one.
            return common.MethodResult(
                ok=True, graded_text=common.final_answer_text(prediction), extras=extras)

    # --- 4. PoT+CoT fallback -----------------------------------------------
    # The paper pairs PoT with CoT and uses CoT wherever the program fails to
    # produce a value (§4.3, "PoT+CoT"). Without this, an unparseable program
    # scores 0 and PoT looks far weaker than it is.
    if session.remaining >= 1:
        extras["used_fallback"] = True
        from exam_eval import prompts as ee_prompts
        title = f"{q.exam} ({q.subject})" if q.subject else q.exam
        fb = session.call(
            [session.user(ee_prompts.build_question_prompt(
                title, q.question_type, q.answer_format, q.language))],
            stage="cot_fallback",
        )
        if fb.ok:
            return common.MethodResult(ok=True, graded_text=fb.content, extras=extras)
        return common.MethodResult(ok=False, error=fb.error, extras=extras)

    return common.MethodResult(
        ok=True, graded_text="", error=run.error,
        extras=extras)
