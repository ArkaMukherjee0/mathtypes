"""Thin litellm wrapper for the CSIR-NET eval: one call site, an explicit
per-call `api_key` (so the worker pool's checked-out key is what's actually
used, not whatever single env var litellm would default to), and the same
transient-error backoff shape as `pipeline/llm.py` in this repo.
"""

from __future__ import annotations

import base64
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import litellm

from . import config

litellm.suppress_debug_info = True

TRANSIENT_RETRY_BUDGET = 4
TRANSIENT_BACKOFF_BASE = 2.0  # seconds; exponential: 2, 4, 8, 16


@dataclass
class LLMCallResult:
    call_id: str
    ok: bool
    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    litellm_cost_usd: Optional[float] = None
    latency_s: float = 0.0
    error: Optional[str] = None
    raw_finish_reason: Optional[str] = None


def _image_to_data_uri(image_path: Path) -> str:
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_user_message(text: str, image_path: Path) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": _image_to_data_uri(image_path)}},
            {"type": "text", "text": text},
        ],
    }


def _extract_text(response) -> str:
    # Some reasoning models put the real answer outside `.content`.
    msg = response.choices[0].message
    for attr in ("content", "reasoning_content", "reasoning", "thinking"):
        val = getattr(msg, attr, None)
        if val:
            return val
    return ""


def call_llm(
    model: config.ModelSpec,
    messages: list[dict],
    api_key: str,
    *,
    max_tokens: "int | None" = -1,  # sentinel: -1 means "use model.max_tokens"; pass None explicitly for no cap
    temperature: float = config.DEFAULT_TEMPERATURE,
) -> LLMCallResult:
    """One logical call, with transient-error backoff. Never raises —
    callers check `.ok`. The same `api_key` (the worker's checked-out key)
    is reused across retries within this call, not re-drawn from the pool.

    max_tokens is omitted from the litellm call entirely when it resolves to
    None, rather than being passed as `max_tokens=None` -- some providers
    reject that kwarg outright. Most callers should leave `max_tokens` at
    its default and let it fall through to `model.max_tokens` (see
    config.ModelSpec) rather than passing a value here directly."""
    if max_tokens == -1:
        max_tokens = model.max_tokens
    call_id = uuid.uuid4().hex[:12]
    attempt = 0
    last_error = ""

    while attempt <= TRANSIENT_RETRY_BUDGET:
        attempt += 1
        start = time.monotonic()
        try:
            call_kwargs = dict(model=model.litellm_id, messages=messages, temperature=temperature, api_key=api_key)
            if max_tokens is not None:
                call_kwargs["max_tokens"] = max_tokens
            response = litellm.completion(**call_kwargs)
            latency = time.monotonic() - start
            usage = response.get("usage", {}) or {}
            prompt_tokens = usage.get("prompt_tokens", 0) or 0
            completion_tokens = usage.get("completion_tokens", 0) or 0
            litellm_cost = None
            try:
                litellm_cost = litellm.completion_cost(completion_response=response)
            except Exception:
                pass  # expected: litellm has no price-table entry for these model ids yet

            return LLMCallResult(
                call_id=call_id,
                ok=True,
                content=_extract_text(response),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                litellm_cost_usd=litellm_cost,
                latency_s=latency,
                raw_finish_reason=response.choices[0].finish_reason,
            )

        except (litellm.RateLimitError, litellm.APIConnectionError, litellm.Timeout) as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt > TRANSIENT_RETRY_BUDGET:
                break
            time.sleep(TRANSIENT_BACKOFF_BASE ** attempt)
        except litellm.AuthenticationError as e:
            last_error = f"AuthenticationError: {e}"
            break  # not transient, don't burn the retry budget
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            break

    return LLMCallResult(call_id=call_id, ok=False, error=last_error, latency_s=0.0)
