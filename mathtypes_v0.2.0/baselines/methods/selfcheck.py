"""SelfCheck (Miao et al., ICLR 2024).

  paper: https://arxiv.org/abs/2308.00436
  code:  third_party/SelfCheck/

Sample several solutions, have the model check each one's steps without
being told the answer, turn the per-step verdicts into a confidence weight,
and let the samples vote in proportion to that weight.

Call budget (cap 4, typically 3.3 used):
  1..n   sample n solutions at temperature 1.0        always  (n = 2)
  n+1..  one batched step-check per sample            only when the samples disagree

Both the sample count and the single-stage check are reductions from the
published configuration; see ../README.md for the full list.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from exam_eval import prompts as ee_prompts
from exam_eval import scoring as ee_scoring

from .. import common

NAME = "selfcheck"

# third_party/SelfCheck/script/run.py:98, verbatim (the GSM8K/MATH variant;
# run.py:87 is the same sentence with an AQuA-specific option clause). The
# step format is load-bearing -- the checker addresses steps by index.
_STEP_FORMAT_INSTRUCTION = (
    'Solve the following problem step by step. Please start each step with "Step :" '
    'and split sentences in each step with "\\n\\n".'
)

# third_party/SelfCheck/script/ablation_single_stage.py:99-105, verbatim.
# This is the authors' own single-stage ablation: one call checks a step,
# instead of the four-call target-extraction / information-collection /
# regeneration / comparison pipeline in run.py. Batched over all of a
# sample's steps here to fit the budget.
_CHECK_PROMPT = """The following is a question and a proposed step-by-step solution.

Question: {question_ref}

Solution:
{steps}

Check the correctness of every step above. Please consider the information it relies on and check step by step. Please end your response with one line per step, in exactly this form:

CHECK step <n>: Correct
CHECK step <n>: Wrong
CHECK step <n>: Not Sure"""

_CHECK_LINE = re.compile(r"check\s+step\s*(\d+)\s*:\s*(correct|wrong|not\s*sure)", re.IGNORECASE)

# third_party/SelfCheck/script/evaluate-prediction.py:105-108 `get_weight_1`,
# at the paper's default factors. evaluate-prediction.py:230-250 instead grid
# searches f1 and f2 over the evaluation set and reports the argmax; that is
# test-set tuning and is deliberately not replicated -- see README.
FAILED_WEIGHT = 0.5
NOT_SURE_WEIGHT = 0.2


def get_weight(failed_time: int, not_sure_time: int,
               failed_weight: float = FAILED_WEIGHT,
               not_sure_weight: float = NOT_SURE_WEIGHT) -> float:
    """evaluate-prediction.py:105 `get_weight_1`, transcribed:
        s = -failed*f1 - not_sure*f2
        return 2*exp(s)/(exp(s)+1)
    i.e. a clean sample weighs 1.0 and weight decays toward 0 as failures
    accumulate."""
    s = -failed_time * failed_weight - not_sure_time * not_sure_weight
    return 2 * math.exp(s) / (math.exp(s) + 1)


def _verdicts(text: str, n_steps: int) -> "list[int]":
    """Map the checker's per-step conclusions to the repo's -1/0/+1.

    ablation_single_stage.py:117-124 reads only the reply's last line for a
    single step; batching means we read the summary lines instead. Steps with
    no readable verdict count as 0 ("not sure"), matching that file's `else`
    branch, so an unparseable check softens a sample's weight rather than
    condemning it."""
    out = [0] * n_steps
    for m in _CHECK_LINE.finditer(text or ""):
        idx = int(m.group(1)) - 1
        if 0 <= idx < n_steps:
            word = m.group(2).lower()
            out[idx] = -1 if "wrong" in word else (1 if "correct" in word else 0)
    return out


def solve(q, session: common.Session, cfg) -> common.MethodResult:
    n_samples = max(1, cfg.selfcheck_samples)
    max_steps = cfg.selfcheck_max_steps
    extras = {"n_samples": n_samples, "samples": [], "agreed": None,
              "weights": [], "step_labels": [], "chosen_index": None}

    title = f"{q.exam} ({q.subject})" if q.subject else q.exam
    base = ee_prompts.build_question_prompt(
        title, q.question_type, q.answer_format, q.language)
    solve_prompt = f"{_STEP_FORMAT_INSTRUCTION}\n\n{base}"

    # --- 1. sample n solutions at temperature 1.0 --------------------------
    # run.py's sampling temperature (`args.t = 1.0`). Diversity is the whole
    # point: at temperature 0 every sample is identical and the vote is a
    # no-op.
    samples = []
    for i in range(n_samples):
        if session.remaining < 1:
            break
        r = session.call([session.user(solve_prompt)], stage=f"sample_{i + 1}", temperature=1.0)
        if r.ok:
            samples.append(r.content)
    if not samples:
        return common.MethodResult(ok=False, error="no sample produced", extras=extras)

    answers = [ee_scoring.extract_raw_answer(s) for s in samples]
    extras["samples"] = [{"answer": a, "n_steps": None} for a in answers]

    # --- 2. agreement short-circuit ----------------------------------------
    # Not in the paper (it always checks). Added to keep the method inside a
    # MathTypes-comparable budget: when the samples already agree, the
    # weighted vote cannot change the outcome regardless of the weights, so
    # the check calls would only cost tokens. Recorded per cell as `agreed`.
    distinct = {a for a in answers if a}
    if len(distinct) <= 1:
        extras["agreed"] = True
        extras["chosen_index"] = 0
        return common.MethodResult(ok=True, graded_text=samples[0], extras=extras)
    extras["agreed"] = False

    # --- 3. one batched step-check per sample ------------------------------
    weights, all_labels = [], []
    for i, sol in enumerate(samples):
        steps = common.split_into_steps(sol, max_steps)
        extras["samples"][i]["n_steps"] = len(steps)
        if not steps or session.remaining < 1:
            weights.append(get_weight(0, 0))
            all_labels.append([])
            continue
        chk = session.call(
            [session.user(_CHECK_PROMPT.format(
                question_ref=common.QUESTION_REF,
                steps=common.number_steps(steps)))],
            stage=f"check_{i + 1}",
        )
        if not chk.ok:
            weights.append(get_weight(0, 0))
            all_labels.append([])
            continue
        v = _verdicts(chk.content, len(steps))
        all_labels.append(v)
        weights.append(get_weight(sum(1 for x in v if x == -1),
                                  sum(1 for x in v if x == 0)))

    extras["weights"] = weights
    extras["step_labels"] = all_labels

    # --- 4. weighted vote ---------------------------------------------------
    # evaluate-prediction.py:120-140 `collect_prediction_and_verification`:
    # sum the weights per distinct predicted answer, drop None, take the max.
    # Ties resolve to the earliest sample, which is that function's behaviour
    # when the first key already holds the max.
    tally: "dict[str, float]" = defaultdict(float)
    for ans, w in zip(answers, weights):
        if ans:
            tally[ans] += w
    if not tally:
        extras["chosen_index"] = 0
        return common.MethodResult(ok=True, graded_text=samples[0], extras=extras)

    best = max(tally.items(), key=lambda kv: kv[1])[0]
    idx = next(i for i, a in enumerate(answers) if a == best)
    extras["chosen_index"] = idx
    extras["tally"] = dict(tally)
    return common.MethodResult(ok=True, graded_text=samples[idx], extras=extras)
