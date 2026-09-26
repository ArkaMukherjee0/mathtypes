"""Extracts the model's final answer from its response text and scores it
against the official answer key.

Scoring rule (confirmed with the user): exact-set match for both MCQ and
MSQ — no partial credit — which is also the official UGC-CSIR MSQ marking
scheme, so MCQ and MSQ don't need separate comparison logic; normalizing
both sides to a sorted tuple of option numbers and comparing for equality
covers both uniformly. A response with no parseable "Final Answer:" line is
scored as *unattempted* (0, no penalty), distinct from a parsed-but-wrong
answer (penalized at the question's own `wrong_marks`) — mirroring how the
real exam scores a blank response.
"""

from __future__ import annotations

import re

_FINAL_ANSWER_RE = re.compile(r"final\s*answer\s*:?\s*([0-9]+(?:\s*,\s*[0-9]+)*)", re.IGNORECASE)


def extract_answer(response_text: str) -> str | None:
    """Returns the raw matched option-number text of the LAST "Final
    Answer:" occurrence (tolerates the model echoing the instructions
    earlier in its own reasoning), or None if no match at all."""
    if not response_text:
        return None
    matches = _FINAL_ANSWER_RE.findall(response_text)
    if not matches:
        return None
    nums = sorted(set(int(x) for x in re.findall(r"\d+", matches[-1])))
    if not nums:
        return None
    return ",".join(str(n) for n in nums)


def _normalize(answer_str: str | None) -> tuple[int, ...]:
    return tuple(sorted(set(int(x) for x in re.findall(r"\d+", answer_str or ""))))


def score_response(response_text: str, correct_answer: str, correct_marks: float, wrong_marks: float) -> dict:
    """Returns {status, extracted_answer, is_correct, score}.
    status is one of: "correct", "incorrect", "no_answer"."""
    extracted = extract_answer(response_text)
    if extracted is None:
        return {"status": "no_answer", "extracted_answer": None, "is_correct": False, "score": 0.0}
    is_correct = _normalize(extracted) == _normalize(correct_answer)
    score = correct_marks if is_correct else -wrong_marks
    return {
        "status": "correct" if is_correct else "incorrect",
        "extracted_answer": extracted,
        "is_correct": is_correct,
        "score": score,
    }
