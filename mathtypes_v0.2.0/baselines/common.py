"""Shared plumbing for the baseline methods: the per-question call budget,
the LLM session that enforces it, and step-splitting helpers.

The budget is the whole point of this module. MathTypes uses 1 solve call
plus up to 3 correction passes, exiting as soon as the verifier reports a
clean compile -- measured over results_hardset_mathtypes/mt-hardset-pp that
is a mean of 2.15-2.44 calls per question against a hard cap of 4. Every
baseline here is held to the same cap so the comparison table is a
comparison of *scaffolds*, not of inference spend. `calls_used` is recorded
on every result cell, so the writeup reports the measured mean rather than
asserting parity.

Methods never call llm.call_llm directly; they go through Session.call,
which draws the cap down, records a trace entry, and raises BudgetExhausted
rather than silently overspending.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from exam_eval import config, llm

# The MathTypes-matched ceiling. Overridable per-run with --max-calls, but
# changing it makes the row non-comparable -- say so in the writeup if you do.
DEFAULT_MAX_CALLS = 4

# Every question is a page crop, so the reference implementations' {question}
# string slot has nothing to fill it. Rather than adding a transcription call
# (lossy, and an extra call against the budget), each stage carries the image
# and this phrase stands in for the question text.
QUESTION_REF = "the question shown in the attached image"


class BudgetExhausted(RuntimeError):
    """Raised by Session.call when a method asks for one call too many.

    Methods are written to stay under the cap on their own; this is the
    backstop that turns a budgeting bug into a loud failure on one question
    instead of a quiet cost overrun across a whole sweep."""


@dataclass
class TraceEntry:
    stage: str
    ok: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    error: Optional[str] = None
    text: str = ""


@dataclass
class Session:
    """A capped sequence of LLM calls for one question.

    Holds the checked-out API key for the whole question (the key is
    acquired/released by the caller, matching run_hardset.run_one), so all
    of a question's calls share one key and one rate-limit budget.
    """

    model: config.ModelSpec
    api_key: str
    image_path: Path
    max_calls: int = DEFAULT_MAX_CALLS
    temperature: float = config.DEFAULT_TEMPERATURE
    transient_retries: "int | None" = None  # None = llm.TRANSIENT_RETRY_BUDGET

    calls_used: int = 0
    trace: "list[TraceEntry]" = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.max_calls - self.calls_used

    def user(self, text: str, *, with_image: bool = True) -> dict:
        """A user turn. The image rides on the first turn of a conversation;
        follow-ups in the same conversation inherit it from context, so
        `with_image=False` there keeps the payload (and the prompt-token
        bill) from re-uploading a base64 PNG on every turn."""
        if with_image:
            return llm.build_user_message(text, self.image_path)
        return {"role": "user", "content": text}

    def call(
        self,
        messages: "list[dict]",
        *,
        stage: str,
        temperature: "float | None" = None,
        max_tokens: "int | None" = -1,
    ) -> llm.LLMCallResult:
        if self.calls_used >= self.max_calls:
            raise BudgetExhausted(
                f"{stage}: would be call {self.calls_used + 1} of a {self.max_calls}-call budget"
            )
        self.calls_used += 1
        result = llm.call_llm(
            self.model,
            messages,
            self.api_key,
            max_tokens=max_tokens,
            temperature=self.temperature if temperature is None else temperature,
            transient_retries=self.transient_retries,
        )
        self.trace.append(TraceEntry(
            stage=stage, ok=result.ok,
            prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
            latency_s=round(result.latency_s, 3), error=result.error,
            text=result.content,
        ))
        return result

    def totals(self) -> dict:
        return {
            "prompt_tokens": sum(t.prompt_tokens for t in self.trace),
            "completion_tokens": sum(t.completion_tokens for t in self.trace),
            "latency_s": round(sum(t.latency_s for t in self.trace), 3),
        }


@dataclass
class MethodResult:
    """What every method hands back to the runner.

    `graded_text` is fed verbatim to exam_eval.scoring.score_response, which
    looks for a trailing "Final Answer:" line. Methods whose answer comes out
    of a program or a vote synthesize that line via `final_answer_text`.
    """

    ok: bool
    graded_text: str = ""
    error: Optional[str] = None
    extras: dict = field(default_factory=dict)


def final_answer_text(value: Any) -> str:
    """Wrap a computed value in the convention scoring.extract_raw_answer
    expects. Mirrors hardset_mathtypes_runner.grade_against_truth, which does
    the same thing for a value pulled out of a verification report."""
    return f"Final Answer: {value}"


# ---------------------------------------------------------------------------
# Step splitting
#
# PedCoT and SelfCheck are both step-level methods, so they need the solution
# broken into steps. Both ask the model to emit an explicit step marker, but
# models drift, so this falls back through progressively looser patterns
# rather than returning a single blob (which would silently reduce either
# method to a whole-trace check).
# ---------------------------------------------------------------------------

# Explicit markers, which both methods actually ask the model for.
_EXPLICIT_STEP_PATTERNS = [
    re.compile(r"^\s*\(?\s*step\s*(\d+)\s*\)?\s*[:.\-]?\s*", re.IGNORECASE),
    re.compile(r"^\s*step\s*[:.\-]\s*", re.IGNORECASE),          # SelfCheck's literal 'Step :'
]
# Last-resort marker, used ONLY when the model emitted no explicit ones.
# Applying it alongside them would shred a single step containing a numbered
# sub-list ("1. differentiate  2. substitute") into several pseudo-steps, and
# both PedCoT and SelfCheck label steps by index -- so a mis-split doesn't
# just add noise, it misaligns every label after it.
_BARE_NUMBER_PATTERN = re.compile(r"^\s*(\d+)\s*[.)]\s+")

_STEP_PATTERNS = _EXPLICIT_STEP_PATTERNS + [_BARE_NUMBER_PATTERN]

_THINK_BLOCK = re.compile(r"<(think|thought|thinking)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_LINE = re.compile(r"^\s*final\s*answer\s*:.*$", re.IGNORECASE | re.MULTILINE)


def strip_think_blocks(text: str) -> str:
    """Drop hidden-CoT blocks only, keeping the presented answer intact.

    Use this when the reply's last line IS the payload (a mapped option
    label, a short extraction). `strip_reasoning_scaffold` would delete a
    "Final Answer: B" line and leave nothing behind."""
    return _THINK_BLOCK.sub("", text or "").strip()


def strip_reasoning_scaffold(text: str) -> str:
    """Drop <think> blocks and the trailing Final Answer line.

    Reasoning models emit a long hidden-CoT block that is not part of the
    *presented* solution; including it would make step splitting meaningless
    (hundreds of pseudo-steps) and would leak the model's scratch work into
    PedCoT's Stage-2 comparison, which is supposed to see only the answer
    steps."""
    text = _THINK_BLOCK.sub("", text or "")
    text = _FINAL_ANSWER_LINE.sub("", text)
    return text.strip()


def split_into_steps(text: str, max_steps: int) -> "list[str]":
    """Best-effort split of a solution into numbered steps, capped.

    The cap is a budget control, not a formatting choice: PedCoT's Stage-2
    prompt and SelfCheck's check prompt both grow with step count, and an
    uncapped reasoning-model trace can run to 60+ paragraphs. Steps past the
    cap are folded into the last kept step so no reasoning is silently
    dropped from the checker's view."""
    body = strip_reasoning_scaffold(text)
    if not body:
        return []

    lines = body.split("\n")

    # Prefer explicit markers; only fall back to bare numbering when the model
    # emitted none, so a numbered sub-list inside one step stays inside it.
    patterns = _EXPLICIT_STEP_PATTERNS
    if not any(p.match(ln) for ln in lines for p in _EXPLICIT_STEP_PATTERNS):
        patterns = [_BARE_NUMBER_PATTERN]

    steps: "list[list[str]]" = []
    for line in lines:
        if line.strip() and any(p.match(line) for p in patterns):
            steps.append([line])
        elif steps:
            steps[-1].append(line)
        elif line.strip():
            steps.append([line])

    chunks = ["\n".join(c).strip() for c in steps]
    chunks = [c for c in chunks if c]

    if not chunks:
        return []
    if len(chunks) <= max_steps:
        return chunks
    # Fold the overflow into the final kept step rather than truncating it.
    head = chunks[: max_steps - 1]
    tail = "\n\n".join(chunks[max_steps - 1:])
    return head + [tail]


def number_steps(steps: "list[str]", *, start: int = 1, label: str = "step") -> str:
    """Render steps back with explicit (step N) markers, so the checking
    prompts can refer to a step by index regardless of how the model
    originally formatted them."""
    out = []
    for i, s in enumerate(steps, start=start):
        stripped = s
        for p in _STEP_PATTERNS:
            stripped = p.sub("", stripped, count=1)
        out.append(f"({label} {i}) {stripped.strip()}")
    return "\n\n".join(out)


def fingerprint_for(litellm_id: str, method: str) -> str:
    """Same idea as config.fingerprint_for, extended to cover this package's
    own prompt sources -- so editing a baseline's prompt marks its cells
    stale without disturbing the direct baseline's fingerprints."""
    import hashlib

    h = hashlib.sha256()
    h.update(config.fingerprint_for(litellm_id).encode())
    h.update(method.encode())
    here = Path(__file__).resolve().parent
    for rel in ("common.py", f"methods/{method}.py"):
        p = here / rel
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]
