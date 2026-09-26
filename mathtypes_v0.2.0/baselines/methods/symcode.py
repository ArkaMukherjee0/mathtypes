"""SymCode+ (Bagheri Nezhad, Li & Agrawal, Findings of EACL 2026).

  paper: https://arxiv.org/abs/2510.25975
  code:  none published -- the prompt is Listing 1 of the paper, verbatim
         except item 6's brace-escaping typo (see Deviations).

The model writes one self-contained SymPy script that reasons in comments,
verifies its own solution (substitution, domain checks, asserts) and prints
the answer as LaTeX \\boxed{}. The script is executed; if it raises or times
out, the traceback goes back to the model with the paper's instruction to
"debug the following code based on the provided error message" (§3.2), and
the cycle repeats until the script runs or the budget is spent.

This is the published method closest to MathTypes: both put SymPy between the
model and its answer, both feed execution errors back. The difference the
comparison isolates is WHAT is checked -- SymCode checks that a free-form
script runs (and whatever assertions the model chose to write); MathTypes
checks every typed step's claimed result against the verifier.

Call budget (cap 4, the MathTypes-matched cap):
  1. generate the script                             always
  2-4. debug rounds                                  only while the script raises
The paper's own limit is "a preset iteration limit (e.g., 2-3 attempts)";
3 debug rounds is its upper end and the cap every other method here runs to.

Deviations (listed again in ../README.md):
  - {problem_text} holds a pointer to the attached page image plus the answer
    shape, since the questions are page crops (same as every method here).
  - Item 6 of Listing 1 is corrected from `print(r"\boxed{}".format(...))`
    to `print(r"\boxed{{{}}}".format(...))`. As published, the line prints
    `\boxedX` with no braces ({} is the format slot) -- almost certainly a
    lost level of brace-escaping, since the template is itself filled with
    str.format ({problem_text}). The corrected line is the one the paper's own
    example scripts use (appendix: `print(r"\boxed{{{}}}".format(latex_final))`),
    and it is what the paper's metric requires: the answer "inside the
    `boxed{}` output".

Not deviated from -- grading stays as strict as the paper's:
  - Only `\boxed{...}` is read as an answer. A script that prints anything
    else has given none; nothing is rescued at grading time.
  - Debugging fires only on a raised error or a timeout (§3.2). A clean exit
    ends the loop, with or without a printed answer.
Cells run under the verbatim (typo) prompt were archived to
results_baselines/_backups/ on 2026-09-24 and re-run.
"""

from __future__ import annotations

from exam_eval import prompts as ee_prompts

from .. import common, execute

NAME = "symcode"

# Listing 1, verbatim except item 6's print line (see the module docstring).
# The paper's typesetting renders the fences as ‘‘‘ and the quotes around 'x'
# as ’; those are the ``` and ' of the original.
_PROMPT = """You are an expert mathematical reasoner. Your output must be ONLY a single Python code block fenced as ```python ... ``` with no prose before or after.
Inside that single Python script:
1. Import SymPy with `import sympy as sp`
2. Add explicit step-by-step reasoning as comments throughout your code
3. Document the problem setup:
   - Clearly identify variables, constraints, and goals in comments
   - Define symbols with appropriate assumptions (e.g., sp.symbols('x', positive=True, integer=True))
4. Include intermediate reasoning steps:
   - Each step should have a comment explaining the mathematical reasoning
   - Use meaningful variable names that reflect their purpose
   - Show the algebraic manipulations clearly
5. For verification:
   - Substitute solutions back into original equations
   - Check domain constraints (e.g., integer solutions, positive values)
   - Filter invalid solutions
6. Print ONLY the final answer in LaTeX boxed form:
   print(r"\\boxed{{{}}}".format(final_answer))
# PROBLEM
{problem_text}
# END PROBLEM"""

# §3.2: the model "is instructed to 'debug the following code based on the
# provided error message.'" The quoted sentence is used verbatim; the paper
# gives no fuller template, so the code and the traceback follow it as-is.
_DEBUG = """Debug the following code based on the provided error message.

```python
{code}
```

Error message:
```
{error}
```"""

# What the final answer must look like, so the printed value can be scored by
# the same comparators as every other method. Says nothing about the answer.
_SHAPE = {
    "SingleLetter": "The final answer is the label of the one correct choice, exactly as it is "
                    "labeled in the image (for example C or 2).",
    "MultiLetter": "The final answer is the labels of every correct choice, comma-separated, "
                   "exactly as they are labeled in the image (for example A,C).",
    "Number": "The final answer is a single number.",
    "Expression": "The final answer is an exact closed-form expression.",
}


def _problem_text(q) -> str:
    kind_line, _rule = ee_prompts._kind_and_answer_rule(q.question_type, q.answer_format)
    fmt = (q.answer_format or "").strip()
    has_choices = fmt in ("SingleLetter", "MultiLetter")
    parts = [f"The problem is {common.QUESTION_REF}"
             + (", including its answer choices." if has_choices else "."),
             kind_line]
    if fmt in _SHAPE:
        parts.append(_SHAPE[fmt])
    return "\n".join(parts)


def _boxed(stdout: str) -> "str | None":
    """The last `\\boxed{...}` in stdout (balanced braces), else None.

    Strict on purpose, as the paper's metric is: anything else the script
    prints (including the brace-less `\\boxedX` of the uncorrected template)
    is not an answer."""
    text = stdout or ""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    rest = text[idx + len("\\boxed"):]
    depth = 0
    for i, ch in enumerate(rest):
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            return rest[1:i].strip() or None
    return None


def solve(q, session: common.Session, cfg) -> common.MethodResult:
    extras = {"attempts": [], "debug_rounds": 0, "boxed": None}
    prompt = _PROMPT.replace("{problem_text}", _problem_text(q))
    messages = [session.user(prompt)]

    while session.remaining >= 1:
        stage = "generate" if not extras["attempts"] else f"debug_{extras['debug_rounds']}"
        gen = session.call(messages, stage=stage)
        if not gen.ok:
            if not extras["attempts"]:
                return common.MethodResult(ok=False, error=gen.error, extras=extras)
            break
        code = execute.extract_code_block(gen.content)
        run = execute.run_script(code, timeout_s=cfg.exec_timeout_s)
        answer = _boxed(run.stdout) if run.status == "ok" else None
        extras["attempts"].append({
            "status": run.status, "boxed": answer, "program": code[-6000:],
            "stdout": run.stdout[-2000:], "error": (run.error or "")[-2000:],
        })
        if run.status == "ok":
            # A clean exit ends the loop (§3.2), answer or not.
            extras["boxed"] = answer
            return common.MethodResult(
                ok=True, graded_text=common.final_answer_text(answer) if answer else "",
                extras=extras)
        if session.remaining < 1:
            break
        extras["debug_rounds"] += 1
        messages = messages + [
            {"role": "assistant", "content": gen.content},
            session.user(_DEBUG.format(code=code, error=run.error), with_image=False),
        ]

    # Budget spent and every script raised or timed out. Graded as "no
    # answer" -- SymCode has no natural-language fallback.
    return common.MethodResult(ok=True, graded_text="", extras=extras)
