"""Thin LiteLLM wrapper: one call site, an explicit per-call `api_key` (so
the worker pool's checked-out key is what's actually used, not whatever
single env var litellm would default to), and transient-error backoff.

Uses `litellm.completion()` (the OpenAI Chat Completions-shaped SDK call --
see https://github.com/BerriAI/litellm) with a multimodal user message
(image_url + text), which is what every model registered in config.MODELS
needs (each question is a page-crop image, not text).
"""

from __future__ import annotations

import base64
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import litellm

from . import capacity, config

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
    transient_retries: "int | None" = None,  # None = TRANSIENT_RETRY_BUDGET
) -> LLMCallResult:
    """One logical call, with transient-error backoff. Never raises —
    callers check `.ok`. The same `api_key` (the worker's checked-out key)
    is reused across retries within this call, not re-drawn from the pool.

    max_tokens is omitted from the litellm call entirely when it resolves to
    None, rather than passed as `max_tokens=None` -- some providers reject
    that kwarg outright."""
    if max_tokens == -1:
        max_tokens = model.max_tokens
    call_id = uuid.uuid4().hex[:12]

    if model.provider == "vertex_gemini" and not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        # Fail fast, once, instead of burning the retry budget on every
        # worker against the same missing-auth error: Vertex needs a
        # service-account file, which `api_key` (the pool's placeholder
        # token here -- see keys.py) cannot substitute for.
        return LLMCallResult(
            call_id=call_id, ok=False,
            error="GOOGLE_APPLICATION_CREDENTIALS is not set. Vertex AI authenticates via a "
                  "service-account JSON file, not an API key -- set that env var to its path.",
        )

    attempt = 0
    last_error = ""
    budget = TRANSIENT_RETRY_BUDGET if transient_retries is None else transient_retries

    while attempt <= budget:
        attempt += 1
        start = time.monotonic()
        try:
            call_kwargs = dict(model=model.litellm_id, messages=messages, temperature=temperature, api_key=api_key)
            if model.provider == "vertex_gemini":
                # api_key above is a placeholder concurrency token (see
                # keys.py) -- litellm's vertex_ai route ignores it and
                # authenticates via GOOGLE_APPLICATION_CREDENTIALS instead.
                # Project/location DO matter and aren't inferable the same
                # way, so they're passed explicitly on every call.
                call_kwargs["vertex_project"] = config.VERTEX_PROJECT
                call_kwargs["vertex_location"] = config.VERTEX_LOCATION
            if max_tokens is not None:
                call_kwargs["max_tokens"] = max_tokens
            # Under the provider's capacity gate: on a shared endpoint that is
            # momentarily full (NVIDIA NIM's "Worker local total request limit
            # reached (16/16)"), this blocks and retries with backoff instead
            # of surfacing an exception, and holds every other worker's NEW
            # call back while it does. Non-capacity errors pass straight
            # through to the handlers below. See capacity.py.
            response = capacity.call_with_gate(
                model.provider, lambda: litellm.completion(**call_kwargs)
            )
            latency = time.monotonic() - start
            if not response.choices:
                # A reasoning model can legitimately spend its whole
                # max_tokens budget on hidden reasoning before ever emitting
                # visible content (observed directly wiring in Gemini 3.8
                # Flash's Vertex route with a small test cap) -- litellm
                # then reports zero choices rather than one choice with
                # empty content, and response.choices[0] below would raise
                # a bare unhelpful IndexError. Not transient (the same
                # prompt/budget just reproduces it), so fail this cell with
                # a clear message instead.
                raise RuntimeError(
                    f"empty choices in response (likely max_tokens exhausted on hidden "
                    f"reasoning before any visible output; usage={dict(response.get('usage', {}) or {})!r})"
                )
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
            if attempt > budget:
                break
            time.sleep(TRANSIENT_BACKOFF_BASE ** attempt)
        except litellm.AuthenticationError as e:
            last_error = f"AuthenticationError: {e}"
            break  # not transient, don't burn the retry budget
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            break

    return LLMCallResult(call_id=call_id, ok=False, error=last_error, latency_s=0.0)
