"""Parse a pasted-in answer key into {question_number_str: answer_str}.

Two input forms are accepted, auto-detected:

    "1:C 2:A 3:D 4:B ..."      -- explicit pairs, any of ":", ".", ")", "-"
                                  as the separator, whitespace/newlines/
                                  commas between pairs
    "C A D B E A ..."          -- positional: token i is the answer to
                                  question i, starting at 1

Numeric answers (Numerical/NAT questions) and multi-select answers
("1,2,4") both parse fine as opaque strings on the right-hand side --
this module never validates the answer format itself, only extracts it.
"""

import re

_PAIR_RE = re.compile(r"(\d+)\s*[:.\-)]\s*([A-Za-z0-9,]+)")
_POSITIONAL_TOKEN_RE = re.compile(r"[A-Za-z0-9](?:,[A-Za-z0-9])*")


def parse_answer_key(text: str) -> "dict[str, str]":
    """Returns {question_number_str: answer_str}. Raises ValueError on
    empty/unparseable input so the caller can show a clear dialog error
    rather than silently storing an empty key."""
    text = text.strip()
    if not text:
        raise ValueError("Empty answer key text.")

    pairs = _PAIR_RE.findall(text)
    if pairs:
        return {qnum: ans.upper() for qnum, ans in pairs}

    tokens = _POSITIONAL_TOKEN_RE.findall(text)
    if not tokens:
        raise ValueError(
            "Could not parse answer key. Use either '1:C 2:A ...' or a plain "
            "sequence of answers 'C A D B ...' (one per question, in order)."
        )
    return {str(i + 1): tok.upper() for i, tok in enumerate(tokens)}


def format_answer_key_preview(parsed: "dict[str, str]", limit: int = 12) -> str:
    items = sorted(parsed.items(), key=lambda kv: (len(kv[0]), kv[0]))
    shown = ", ".join(f"{q}:{a}" for q, a in items[:limit])
    more = f"  (+{len(items) - limit} more)" if len(items) > limit else ""
    return f"{len(items)} answer(s) parsed: {shown}{more}"
