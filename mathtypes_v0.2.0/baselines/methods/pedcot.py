"""Pedagogical Chain-of-Thought (Peng et al., IJCAI-2024).

  paper: https://arxiv.org/abs/2405.06705  (IJCAI proceedings 2024/381)
  repo:  third_party/PedCoT-IJCAI24/  -- data + README only, NO code is
         published, so the prompts below are transcribed from the paper's
         Appendix B / Table 6, which prints the complete T1 and T2 templates.

PedCoT finds mistakes; it does not solve. Its prompts are built on the Bloom
Cognitive Model's lower three ability levels, one pedagogical principle each:
  (1) Remember   -> which mathematical concepts should apply
  (2) Understand -> which key analyses should be derived
  (3) Apply      -> which calculations should be carried out
Stage 1 "Regenerate" produces those three expectations *without seeing the
candidate's step*, which is what stops the model from lazily restating what
it was shown. Stage 2 "Extract-Compare" pulls the actuals out of the
candidate and labels each principle.

Adapted here into solve -> verify -> correct, which is the paper's own stated
motivation ("transferred to instruct LLMs in mistake finding and
self-correction", §3.2) and the structure MathTypes is most comparable to.

Call budget (cap 4, typically 3.7 used):
  1. solve, with numbered steps                      always
  2. Stage-1 Regenerate (blind)                      always
  3. Stage-2 Extract-Compare                         always
  4. correct from the first flagged step             only if a mistake was found
"""

from __future__ import annotations

import re

from exam_eval import prompts as ee_prompts

from .. import common

NAME = "pedcot"

# The paper's four principle labels (§3.1). Order matters for _parse_labels:
# 'contradiction-found' must be tested before the others so a sentence that
# mentions several labels resolves to the decisive one.
LABELS = ("contradiction-found", "correct-and-aligned",
          "reasonable-but-incomplete", "nothing-extracted")

# --- Stage-1 instruction template T1 ---------------------------------------
# Appendix B, Table 6, "Stage-1 Prompt", verbatim. The paper conditions on
# steps a_1..a_{i-1} and asks about "the next step"; we run one cycle per
# trace rather than per step (see README deviations), so the model is asked
# for the expectations of the solution path as a whole. The three numbered
# instructions are unchanged word for word -- they are the PPP.
_T1 = """You are given a math problem and several initial steps of the solution process.

Question: {question_ref}

Initial steps:
(none yet -- this is the start of the solution)

Execute the following instructions sequentially.
1. List the mathematical concepts that should be applied in the next step for solving the problem.
2. List the key analyses that should be derived in the next step for solving the problem.
3. List the mathematical expressions that have not been fully computed yet in the question and the initial steps. Then carefully calculate their corresponding results step by step."""

# --- Stage-2 instruction template T2 ---------------------------------------
# Appendix B, Table 6, "Stage-2 Prompt", verbatim, with the per-principle
# "Finally, output a label from the options (...)" sentences preserved exactly
# -- they are what makes the output parseable into the four-label vocabulary.
# The only structural change: the paper labels one step, we label every step
# in one pass, so each instruction asks for a label per step.
_T2 = """You are given a math problem and the full solution process proposed by a student.

Question: {question_ref}

The student's answer steps are:
{steps}

Execute the following instructions sequentially.
1. First extract the mathematical concepts employed in each actual step. Below is the correct mathematical concepts should be applied. Give a detailed comparison between the extracted concepts and the correct mathematical concepts.
{g1}
Finally, for EACH step, output a label from the options (correct-and-aligned, reasonable-but-incomplete, nothing-extracted, and contradiction-found) to categorize the use of mathematical concepts for that step.

2. First extract the key analyses present in each actual step. Below is the correct analyses should be derived. Give a detailed comparison between the actual analyses and the correct analyses.
{g2}
Finally, for EACH step, output a label from the options (correct-and-aligned, reasonable-but-incomplete, nothing-extracted, and contradiction-found) to categorize the problem solving approach for that step.

3. First extract the calculation results present in each actual step. Below is the correct calculation to be done. If any calculation results are extracted from the actual steps, list their corresponding results in the correct calculations, and give a detailed comparison between the extracted calculation results and correct results.
{g3}
Finally, for EACH step, output a label from the options (correct-and-aligned, reasonable-but-incomplete, nothing-extracted, and contradiction-found) to categorize the correctness of calculations for that step.

End your reply with a summary block in exactly this form, one line per step:
LABELS step <n>: <concepts label> | <analyses label> | <calculations label>"""

_SOLVE_SUFFIX = (
    "\n\nSet out your solution as explicitly numbered steps, starting each one on its own line "
    "as \"(step 1)\", \"(step 2)\", and so on."
)

_CORRECTION = """Your solution to the problem in the attached image was reviewed and a mistake was identified.

The first incorrect step is (step {n}):
{step_text}

The reviewer's assessment:
{assessment}

Redo the solution. Keep the steps before (step {n}) if they are sound, fix (step {n}), and carry on from there to a corrected final answer.{answer_rule}"""

_LABEL_LINE = re.compile(r"labels?\s+step\s*(\d+)\s*:\s*(.+)", re.IGNORECASE)


def _split_g(text: str) -> "tuple[str, str, str]":
    """Split the Stage-1 reply into G(1), G(2), G(3).

    Appendix B: "We sequentially split the Stage-1 response G to k segments
    corresponding to each pedagogical principle with \\n\\n3., \\n\\n2. and
    \\n\\n1." Done in that order, exactly as described, with a whole-text
    fallback for each segment so a model that ignores the numbering still
    yields usable (if undifferentiated) Stage-2 input rather than three
    empty strings."""
    body = common.strip_reasoning_scaffold(text)
    rest, g3 = _cut(body, "3.")
    rest, g2 = _cut(rest, "2.")
    _, g1 = _cut(rest, "1.")
    if not (g1 or g2 or g3):
        return body, body, body
    return (g1 or body), (g2 or body), (g3 or body)


def _cut(text: str, marker: str) -> "tuple[str, str]":
    idx = text.rfind("\n\n" + marker)
    if idx < 0:
        idx = text.rfind("\n" + marker)
    if idx < 0:
        return text, ""
    return text[:idx], text[idx:].strip()


def _parse_labels(text: str, n_steps: int) -> "list[list[str]]":
    """Read the per-step, per-principle labels out of the Stage-2 reply.

    Prefers the explicit `LABELS step n:` summary block; falls back to
    scanning each step's paragraph for label words. A step we cannot read a
    label for is recorded as an empty list, which `first_mistake` treats as
    'no contradiction' -- an unreadable check must not be able to invent a
    mistake."""
    out = [[] for _ in range(n_steps)]
    for m in _LABEL_LINE.finditer(text or ""):
        idx = int(m.group(1)) - 1
        if 0 <= idx < n_steps:
            found = [lab for part in m.group(2).split("|")
                     for lab in LABELS if lab in part.lower()]
            out[idx] = found
    return out


def first_mistake(labels: "list[list[str]]") -> "int | None":
    """The paper's rule, §3.1, exactly:
        L_step = 0  iff  exists k such that L(k) = contradiction-found
        L_trace = 0 iff  exists i such that L_step(i) = 0
    and "once the first step mistake is found, the trace is identified as
    mistake found and the iteration can stop" -- so this returns the first
    such index rather than a set."""
    for i, per_principle in enumerate(labels):
        if any(lab == "contradiction-found" for lab in per_principle):
            return i
    return None


def solve(q, session: common.Session, cfg) -> common.MethodResult:
    extras = {"steps": [], "g_segments": None, "principle_labels": [],
              "first_mistake_step": None, "corrected": False}

    title = f"{q.exam} ({q.subject})" if q.subject else q.exam
    base = ee_prompts.build_question_prompt(
        title, q.question_type, q.answer_format, q.language)

    # --- 1. solve -----------------------------------------------------------
    first = session.call([session.user(base + _SOLVE_SUFFIX)], stage="solve")
    if not first.ok:
        return common.MethodResult(ok=False, error=first.error, extras=extras)
    solution = first.content

    steps = common.split_into_steps(solution, cfg.max_steps)
    extras["steps"] = steps
    if not steps or session.remaining < 2:
        # Nothing checkable, or no budget for a full TIP cycle. Grade the
        # solve output as-is rather than spending a half-cycle we can't use.
        return common.MethodResult(ok=True, graded_text=solution, extras=extras)

    # --- 2. Stage-1 Regenerate (blind: the steps are NOT shown) -------------
    s1 = session.call([session.user(_T1.format(question_ref=common.QUESTION_REF))],
                      stage="pedcot_stage1_regenerate")
    if not s1.ok:
        return common.MethodResult(ok=True, graded_text=solution, extras=extras)
    g1, g2, g3 = _split_g(s1.content)
    extras["g_segments"] = {"g1": g1, "g2": g2, "g3": g3}

    # --- 3. Stage-2 Extract-Compare ----------------------------------------
    s2 = session.call(
        [session.user(_T2.format(
            question_ref=common.QUESTION_REF,
            steps=common.number_steps(steps),
            g1=g1, g2=g2, g3=g3,
        ))],
        stage="pedcot_stage2_extract_compare",
    )
    if not s2.ok:
        return common.MethodResult(ok=True, graded_text=solution, extras=extras)

    labels = _parse_labels(s2.content, len(steps))
    extras["principle_labels"] = labels
    bad = first_mistake(labels)
    extras["first_mistake_step"] = None if bad is None else bad + 1

    if bad is None or session.remaining < 1:
        # Trace judged clean -> the paper stops here, and so do we (3 calls).
        return common.MethodResult(ok=True, graded_text=solution, extras=extras)

    # --- 4. correct from the flagged step ----------------------------------
    _, answer_rule = ee_prompts._kind_and_answer_rule(q.question_type, q.answer_format)
    corr = session.call(
        [session.user(_CORRECTION.format(
            n=bad + 1, step_text=steps[bad],
            assessment=common.strip_reasoning_scaffold(s2.content)[-4000:],
            answer_rule="\n\n" + answer_rule,
        ))],
        stage="pedcot_correct",
    )
    if not corr.ok:
        return common.MethodResult(ok=True, graded_text=solution, extras=extras)

    extras["corrected"] = True
    return common.MethodResult(ok=True, graded_text=corr.content, extras=extras)
