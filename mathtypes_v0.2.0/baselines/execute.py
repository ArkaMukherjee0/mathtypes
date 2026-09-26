"""Out-of-process Python sandbox for Program of Thoughts.

The reference implementation
(third_party/Program-of-Thoughts/tool.py:138 `safe_execute`) runs the
model's program with a bare `exec()` in the host interpreter, guarded only
by func_timeout. That is not safe -- the program is LLM output, it can
import os and touch anything the runner can, and a C-level hang or a
segfault takes the whole sweep down with it. func_timeout also isn't
installed here.

So: same contract (define solver(), final value lands in `ans`), different
executor. The program runs in a child interpreter, in a fresh scratch cwd
that is deleted afterwards, under a hard wall-clock timeout, with every
credential stripped from its environment. A hang costs one question, not
the run, and a program that goes looking for os.environ finds no keys.

Interpreter isolation flags (-I / -S) are deliberately NOT used: PoT
programs import math, numpy and sympy by construction (the prompt preamble
tells them to), sympy and numpy live in the *user* site-packages dir here,
and both flags suppress it -- which turned every such program into a
ModuleNotFoundError. Scrubbing the env is the part that was actually worth
having; hiding site-packages just broke the method.

This is a robustness boundary, not a security boundary: a child process can
still reach the filesystem. Don't point this at untrusted third-party model
endpoints without a real sandbox.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional

EXEC_TIMEOUT_S = 10

# Printed around the repr so we can find it even if the program itself
# writes to stdout (models routinely leave debug prints in).
_SENTINEL = "__POT_ANSWER__"

# Emits BOTH a numeric and a symbolic rendering of `ans`, because the two
# are needed by different comparators and the child has no idea which
# answer_format this question uses. tool.py:54 `simplify_ans` collapses
# straight to `round(float(ans), 2)`, which is fine for GSM8K but destroys
# `pi/4` -- and Expression is the single largest answer_format in this hard
# set (52 of 160). pot.py picks the rendering per question.
_HARNESS = f'''
import json, sys

def __pot_part(x):
    num, text = None, None
    if isinstance(x, bool):
        return {{"num": None, "text": "yes" if x else "no"}}
    try:
        text = str(x)
    except Exception:
        text = None
    try:
        f = float(x)
        if f == f and abs(f) != float("inf"):
            num = f
    except Exception:
        pass
    return {{"num": num, "text": text}}

def __pot_emit(ans):
    if ans is None:
        out = None
    else:
        if isinstance(ans, dict):
            vals = list(ans.values())
            ans = vals[0] if len(vals) == 1 else vals
        if "numpy" in str(type(ans)):
            try:
                ans = ans.item() if getattr(ans, "shape", ()) == () else list(ans.reshape(-1))
            except Exception:
                pass
        if isinstance(ans, (list, tuple)):
            parts = [__pot_part(x) for x in ans]
            if len(parts) == 0:
                out = None
            elif len(parts) == 1:
                out = parts[0]
            else:
                out = {{"num": None,
                       "text": ", ".join(p["text"] for p in parts if p["text"] is not None),
                       "parts": parts}}
        else:
            out = __pot_part(ans)
    sys.stdout.write("\\n{_SENTINEL}" + json.dumps(out, default=str) + "{_SENTINEL}\\n")
'''


@dataclass
class ExecResult:
    status: str                      # "ok" | "no_answer" | "error" | "timeout"
    value: object = None             # {"num": float|None, "text": str|None, "parts": [...]}
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.value is not None


def synthesize_program(completion: str) -> str:
    """Pull runnable Python out of the model's reply.

    The paper's `synthesize_program` (tool.py:157) glues a raw completion
    onto its prompt prefix and keeps indented lines -- that works for a
    code-completion model. Chat models return fenced blocks instead (often
    after a paragraph of prose, and reasoning models after a <think> block),
    so prefer the last fenced block and fall back to the raw text."""
    import re

    text = re.sub(r"<(think|thought|thinking)>.*?</\1>", "", completion or "",
                  flags=re.DOTALL | re.IGNORECASE)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    program = blocks[-1] if blocks else text

    program = program.strip("\n")
    if "ans = solver()" not in program and "ans=solver()" not in program:
        program += "\n\nans = solver()"
    return program


_SECRET_HINTS = ("API_KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def _child_env() -> "dict[str, str]":
    """The parent env minus anything that looks like a credential. The child
    still needs PATH/PYTHONPATH/SYSTEMROOT to start an interpreter and import
    numpy+sympy, but it has no business seeing GROQ_API_KEY_1."""
    return {k: v for k, v in os.environ.items()
            if not any(h in k.upper() for h in _SECRET_HINTS)}


def run_program(program: str, *, timeout_s: int = EXEC_TIMEOUT_S) -> ExecResult:
    workdir = tempfile.mkdtemp(prefix="pot_exec_")
    script = os.path.join(workdir, "program.py")
    source = _HARNESS + "\n" + program + "\n\ntry:\n    __pot_emit(ans)\nexcept NameError:\n    pass\n"
    try:
        with open(script, "w", encoding="utf-8") as f:
            f.write(source)
        try:
            proc = subprocess.run(
                [sys.executable, script],
                cwd=workdir, capture_output=True, text=True, env=_child_env(),
                timeout=timeout_s, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return ExecResult(status="timeout", error=f"exceeded {timeout_s}s")

        stdout, stderr = proc.stdout or "", proc.stderr or ""
        if _SENTINEL in stdout:
            import json
            raw = stdout.split(_SENTINEL)[1]
            try:
                value = json.loads(raw)
            except Exception as e:
                return ExecResult(status="error", stdout=stdout, stderr=stderr,
                                  error=f"undecodable answer: {e}")
            if value is None:
                return ExecResult(status="no_answer", stdout=stdout, stderr=stderr,
                                  error="solver() returned None")
            return ExecResult(status="ok", value=value, stdout=stdout, stderr=stderr)

        if proc.returncode != 0:
            return ExecResult(status="error", stdout=stdout, stderr=stderr,
                              error=(stderr.strip().splitlines() or ["nonzero exit"])[-1])
        return ExecResult(status="no_answer", stdout=stdout, stderr=stderr,
                          error="program defined no `ans`")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def format_value(value: object, answer_format: str = "") -> str:
    """Render the executed value for the "Final Answer:" line the comparators
    read, choosing the rendering that `answer_format`'s comparator can act on.

    Expression -> the symbolic text, so scoring._expressions_match can parse
    `pi/4` instead of being handed 0.7853981633974483 and failing to match
    `\\frac{\\pi}{4}`. Everything else prefers the numeric rendering, which is
    what _numbers_match wants; integral floats lose the `.0` so the letter and
    string comparators behave too."""
    if not isinstance(value, dict):
        return "" if value is None else str(value)

    num, text = value.get("num"), value.get("text")
    if (answer_format or "").strip() == "Expression" and text:
        return text
    if num is None:
        return text or ""
    if isinstance(num, float) and num.is_integer():
        return str(int(num))
    return str(num)


# ---------------------------------------------------------------------------
# Whole-script execution (SymCode)
#
# SymCode's contract is not PoT's: there is no solver()/ans, the script prints
# its answer as LaTeX \boxed{...} and signals a failed self-check by raising
# (typically AssertionError). So the harness above does not apply; the same
# child-process, scrubbed-env, hard-timeout sandbox does.
# ---------------------------------------------------------------------------

def extract_code_block(completion: str) -> str:
    """The last fenced python block, <think> blocks removed first; the raw
    text if there is no fence (some models drop it despite being told)."""
    import re

    text = re.sub(r"<(think|thought|thinking)>.*?</\1>", "", completion or "",
                  flags=re.DOTALL | re.IGNORECASE)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return (blocks[-1] if blocks else text).strip("\n")


def run_script(program: str, *, timeout_s: int = EXEC_TIMEOUT_S) -> ExecResult:
    """Run a script as-is. status "ok" means exit code 0; `value` is left None
    and the caller reads stdout. A nonzero exit carries the traceback tail in
    `error`, which is what SymCode feeds back to the model."""
    workdir = tempfile.mkdtemp(prefix="symcode_exec_")
    script = os.path.join(workdir, "program.py")
    try:
        with open(script, "w", encoding="utf-8") as f:
            f.write(program + "\n")
        try:
            proc = subprocess.run(
                [sys.executable, script],
                cwd=workdir, capture_output=True, text=True, env=_child_env(),
                timeout=timeout_s, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return ExecResult(status="timeout", error=f"TimeoutError: script exceeded {timeout_s}s")
        stdout, stderr = proc.stdout or "", proc.stderr or ""
        if proc.returncode != 0:
            # The traceback, not just its last line: SymCode appends "the
            # captured error message and traceback" to the history (§3.2).
            # Paths are the scratch dir's, so replace them with a stable name.
            tb = stderr.replace(script, "program.py").strip()
            return ExecResult(status="error", stdout=stdout, stderr=stderr,
                              error=tb[-3000:] or "nonzero exit")
        return ExecResult(status="ok", stdout=stdout, stderr=stderr)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
