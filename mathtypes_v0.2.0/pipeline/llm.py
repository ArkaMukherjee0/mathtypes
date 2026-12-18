"""Thin litellm wrapper: one call site, consistent usage/cost capture, a
small backoff retry for transient failures, and a pluggable ledger callback
so both the pilot (JSONL ledger) and the production orchestrator (SQLite)
can log every call the same way.

This is deliberately NOT the self-correction loop — that's a business-logic
retry (revise a wrong step) that lives in orchestrator.py. This module only
retries on things like rate limits / transient network errors, the same
class of problem eval/jee-adv-evals/jee_eval_runner.py:250-287 punted on
entirely (it gave up on the first exception).
"""

from __future__ import annotations

import base64
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import litellm

from . import config

# eval/jee-adv-evals/jee_eval_runner.py:56-67 had to do this per-model to
# stop litellm raising on preview models it has no price data for. We price
# everything ourselves (config.MODELS), so just make litellm's own cost
# calculator a no-op risk rather than a crash risk for every model we use.
litellm.suppress_debug_info = True

TRANSIENT_RETRY_BUDGET = 4
TRANSIENT_BACKOFF_BASE = 2.0  # seconds; exponential: 2, 4, 8, 16
BACKOFF_CAP_S = 60.0

# Vertex 429/5xx retry on a deadline, not a count. Gemini 3.1 Pro on
# Vertex/global returns 429 RESOURCE_EXHAUSTED whenever the shared capacity
# pool is full, in stalls of 3-45 s; the 4-retry budget above (~30 s) could not
# outlast one, and flagged 18 of 24 seed-ablation problems.
VERTEX_RETRY_DEADLINE_S = float(os.environ.get("PIPELINE_VERTEX_RETRY_DEADLINE_S", "600"))
# Other routes keep the count-based budget unless a runner sets a deadline
# (run_seed_ablation: 600 s for the OpenRouter annotator).
OTHER_RETRY_DEADLINE_S: Optional[float] = None
# When set (run_seed_ablation sets "seed"), every attempt is also written to
# exam_eval.router's shared ledger as "<prefix>-reviewer" / "<prefix>-annotator".
ROUTER_CONSUMER_PREFIX: Optional[str] = None

# litellm surfaces a dropped stream as a bare APIError ("peer closed connection
# without sending complete message body"), not as an APIConnectionError.
_DROPPED_CONNECTION = re.compile(
    r"peer closed connection|incomplete chunked read|connection (?:reset|aborted)"
    r"|remoteprotocolerror", re.IGNORECASE)


@dataclass
class LLMCallResult:
    call_id: str
    ok: bool
    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    litellm_cost_usd: Optional[float] = None
    latency_s: float = 0.0
    error: Optional[str] = None
    raw_finish_reason: Optional[str] = None
    # A failed call whose last error was a provider condition (429, 5xx,
    # dropped connection) rather than a bad request: worth retrying later.
    transient: bool = False
    litellm_id: str = ""


def _image_to_data_uri(image_path: Path) -> str:
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_user_message(text: str, image_path: Optional[Path] = None,
                        extra_image_paths: Optional[list[Path]] = None) -> dict:
    """`extra_image_paths` are attached after `image_path`, in order. Used for
    the training corpus, which crops the official worked solution to its own
    image instead of baking it into the question crop."""
    paths = [p for p in [image_path, *(extra_image_paths or [])] if p is not None]
    if not paths:
        return {"role": "user", "content": text}
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            *({"type": "image_url", "image_url": {"url": _image_to_data_uri(p)}} for p in paths),
        ],
    }


def _extract_text(response) -> str:
    # Mirrors jee_eval_runner.py:263-276's fallback chain for reasoning
    # models that put the real answer outside `.content`.
    msg = response.choices[0].message
    for attr in ("content", "reasoning_content", "reasoning", "thinking"):
        val = getattr(msg, attr, None)
        if val:
            return val
    return ""


# ───────────────────────── Vertex AI (google-genai) ─────────────────────────
# Models with a "vertex/" litellm_id skip litellm entirely and are called with
# google-genai against Vertex AI -- the exact client configuration confirmed
# working by hand (vertexai=True, project $VERTEX_PROJECT, location "global",
# service-account auth via GOOGLE_APPLICATION_CREDENTIALS). Everything above
# the transport -- retries, ledger records, our own pricing -- is shared with
# the litellm path, so callers cannot tell the two apart.

class VertexTransientError(Exception):
    """429 / 5xx / network: retried with the same backoff as litellm's."""

    def __init__(self, message: str, code: Optional[int] = None):
        super().__init__(message)
        self.code = code


class VertexAuthError(Exception):
    """401 / 403 / missing credentials file: not retried."""


_VERTEX_TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}
_vertex_client = None
_vertex_client_lock = threading.Lock()


def _get_vertex_client():
    global _vertex_client
    with _vertex_client_lock:
        if _vertex_client is None:
            creds = Path(config.VERTEX_CREDENTIALS_PATH)
            if not creds.is_file():
                raise VertexAuthError(
                    f"Vertex service-account file not found: {creds}. Set "
                    "GOOGLE_APPLICATION_CREDENTIALS to its path.")
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(creds)
            from google import genai
            _vertex_client = genai.Client(vertexai=True, project=config.VERTEX_PROJECT,
                                          location=config.VERTEX_LOCATION)
        return _vertex_client


def _to_genai_contents(messages: list[dict]):
    """OpenAI-shaped messages -> (system_instruction, contents). Handles the
    shapes build_user_message produces: plain-string content, or a list of
    text parts and base64 data-URI images."""
    from google.genai import types
    system, contents = [], []
    for msg in messages:
        content = msg.get("content")
        items = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
        parts = []
        for item in items:
            if item.get("type") == "text":
                if item.get("text"):
                    parts.append(types.Part.from_text(text=item["text"]))
            elif item.get("type") == "image_url":
                url = item["image_url"]["url"]
                if not url.startswith("data:"):
                    raise ValueError(f"Vertex path only accepts data-URI images, got {url[:40]!r}")
                header, b64 = url.split(",", 1)
                mime = header[len("data:"):].split(";")[0] or "image/png"
                parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime))
        if msg["role"] == "system":
            system.extend(p.text for p in parts if p.text)
        elif parts:
            contents.append(types.Content(
                role="model" if msg["role"] == "assistant" else "user", parts=parts))
    return ("\n\n".join(system) or None), contents


def _vertex_completion(model: config.ModelSpec, messages: list[dict], *,
                       max_tokens: int, temperature: float) -> tuple[str, int, int, str]:
    """-> (text, prompt_tokens, completion_tokens, finish_reason).

    completion_tokens includes thinking tokens: Vertex bills them as output,
    and they come back separately in thoughts_token_count (candidates_token_count
    can even be None on a short answer). finish_reason is mapped onto litellm's
    vocabulary, because orchestrator._truncation_retry_message keys off "length".
    """
    from google.genai import errors, types
    import httpx

    if os.environ.get("ROUTER_FORCE_VERTEX_429") == "1":
        raise VertexTransientError("429 RESOURCE_EXHAUSTED (forced by ROUTER_FORCE_VERTEX_429)", code=429)
    client = _get_vertex_client()
    system, contents = _to_genai_contents(messages)
    try:
        response = client.models.generate_content(
            model=model.litellm_id[len(config.VERTEX_PREFIX):],
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
                temperature=temperature,
            ),
        )
    except errors.APIError as e:
        if e.code in _VERTEX_TRANSIENT_CODES:
            raise VertexTransientError(str(e), code=e.code) from e
        if e.code in (401, 403):
            raise VertexAuthError(str(e)) from e
        raise
    except (httpx.TransportError, TimeoutError) as e:
        raise VertexTransientError(f"{type(e).__name__}: {e}") from e

    usage = response.usage_metadata
    prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
    completion_tokens = ((usage.candidates_token_count or 0)
                         + (usage.thoughts_token_count or 0)) if usage else 0

    finish = "unknown"
    if response.candidates and response.candidates[0].finish_reason:
        name = response.candidates[0].finish_reason.name
        finish = {"STOP": "stop", "MAX_TOKENS": "length"}.get(name, name.lower())
    elif response.prompt_feedback and response.prompt_feedback.block_reason:
        finish = f"blocked:{response.prompt_feedback.block_reason.name.lower()}"

    text = ""
    if response.candidates and response.candidates[0].content:
        # Skip thought-summary parts; .text would also warn about them.
        text = "".join(p.text for p in (response.candidates[0].content.parts or [])
                       if p.text and not p.thought)
    return text, prompt_tokens, completion_tokens, finish


def call_llm(
    model: config.ModelSpec,
    messages: list[dict],
    *,
    max_tokens: int = 8000,
    temperature: float = 0.2,
    stage: str = "unknown",
    problem_id: str = "",
    ledger_fn: Optional[Callable[[dict], None]] = None,
    api_key: Optional[str] = None,
    retry_deadline_s: Optional[float] = None,
    route_override: Optional[str] = None,
) -> LLMCallResult:
    """One logical call, with transient-error backoff and ledger logging.
    Never raises — callers check `.ok`, and `.transient` on a failure.

    Transient errors retry until a deadline when one applies (retry_deadline_s,
    else VERTEX_RETRY_DEADLINE_S on Vertex, OTHER_RETRY_DEADLINE_S elsewhere),
    backing off exponentially up to BACKOFF_CAP_S; otherwise for
    TRANSIENT_RETRY_BUDGET retries. `route_override` serves the same model
    through config.EXPLICIT_ROUTES for this one call."""
    if route_override:
        model = config.route_spec(model, route_override)
    call_id = uuid.uuid4().hex[:12]
    is_vertex = model.litellm_id.startswith(config.VERTEX_PREFIX)
    deadline_s = retry_deadline_s if retry_deadline_s is not None else (
        VERTEX_RETRY_DEADLINE_S if is_vertex else OTHER_RETRY_DEADLINE_S)
    give_up_at = time.monotonic() + deadline_s if deadline_s is not None else None
    tracker = _RouterTracker(model, stage, problem_id)
    attempt = 0
    last_error = ""
    transient = False

    try:
        while True:
            attempt += 1
            start = time.monotonic()
            try:
                result = _attempt(model, messages, max_tokens, temperature, api_key, call_id, start)
            except (litellm.AuthenticationError, VertexAuthError) as e:
                last_error, transient = f"AuthenticationError: {e}", False
                tracker.attempt("error", time.monotonic() - start)
                break  # not transient, don't burn the retry budget
            except Exception as e:
                last_error, transient = f"{type(e).__name__}: {e}", _is_transient(e)
                tracker.attempt(_outcome(e), time.monotonic() - start)
                if not transient:
                    break
                wait = TRANSIENT_BACKOFF_BASE ** attempt
                if give_up_at is None:
                    if attempt > TRANSIENT_RETRY_BUDGET:
                        break
                else:
                    left = give_up_at - time.monotonic()
                    if left <= 0:
                        break
                    wait = min(wait, BACKOFF_CAP_S, left)
                tracker.waiting()
                time.sleep(wait)
                continue
            tracker.attempt("ok", result.latency_s, result.prompt_tokens, result.completion_tokens,
                            result.litellm_cost_usd if result.litellm_cost_usd is not None
                            else result.cost_usd)
            if ledger_fn:
                ledger_fn(_to_ledger_record(result, model, stage, problem_id, attempt))
            return result
    finally:
        tracker.done()

    result = LLMCallResult(call_id=call_id, ok=False, error=last_error, latency_s=0.0,
                           transient=transient, litellm_id=model.litellm_id)
    if ledger_fn:
        ledger_fn(_to_ledger_record(result, model, stage, problem_id, attempt))
    return result


def _is_transient(e: Exception) -> bool:
    if isinstance(e, (litellm.RateLimitError, litellm.APIConnectionError, litellm.Timeout,
                      VertexTransientError)):
        return True
    return isinstance(e, litellm.APIError) and bool(_DROPPED_CONNECTION.search(str(e)))


def _outcome(e: Exception) -> str:
    """-> an exam_eval.router calls.outcome value."""
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    if isinstance(e, litellm.RateLimitError) or code == 429:
        return "429"
    if code in (500, 502, 503, 504):
        return "5xx"
    if _is_transient(e):
        return "conn"
    return "error"


class _RouterTracker:
    """Mirrors one logical call into exam_eval.router's shared ledger: each
    attempt's outcome, and while a Vertex call is backing off, the `waiting`
    snapshot the PRM job's Vertex lane yields to. A no-op unless
    ROUTER_CONSUMER_PREFIX is set. A ledger failure never fails the call."""

    def __init__(self, model: config.ModelSpec, stage: str, problem_id: str):
        self.router = None
        if not ROUTER_CONSUMER_PREFIX:
            return
        from exam_eval import router
        self.router = router
        role = "reviewer" if stage == "review" else "annotator"
        self.consumer = f"{ROUTER_CONSUMER_PREFIX}-{role}"
        self.route = ("vertex" if model.litellm_id.startswith(config.VERTEX_PREFIX)
                      else model.litellm_id.split("/", 1)[0])
        self.item_key = f"{problem_id}|{stage}"
        self.wait_since: Optional[float] = None

    def _safe(self, fn, *args, **kwargs) -> None:
        try:
            fn(*args, **kwargs)
        except Exception as e:
            print(f"  [router] ledger write failed: {type(e).__name__}: {e}", file=sys.stderr)

    def attempt(self, outcome: str, latency_s: float, in_tok: Optional[int] = None,
                out_tok: Optional[int] = None, cost_usd: Optional[float] = None) -> None:
        if self.router:
            self._safe(self.router.record_call, self.consumer, self.route, outcome,
                       latency_s=round(latency_s, 3), in_tok=in_tok, out_tok=out_tok,
                       cost_usd=cost_usd, item_key=self.item_key)

    def waiting(self) -> None:
        if self.router and self.route == "vertex":
            if self.wait_since is None:
                self.wait_since = time.time()
            self._safe(self.router.set_waiting, self.consumer, True, since=self.wait_since,
                       item_key=self.item_key)

    def done(self) -> None:
        if self.router and self.wait_since is not None:
            self._safe(self.router.set_waiting, self.consumer, False, since=self.wait_since,
                       item_key=self.item_key, waited_s=time.time() - self.wait_since)


def _attempt(model: config.ModelSpec, messages: list[dict], max_tokens: int, temperature: float,
             api_key: Optional[str], call_id: str, start: float) -> LLMCallResult:
    """One provider round trip. Raises on any provider error."""
    litellm_cost = None
    if model.litellm_id.startswith(config.VERTEX_PREFIX):
        content, prompt_tokens, completion_tokens, finish_reason = _vertex_completion(
            model, messages, max_tokens=max_tokens, temperature=temperature)
    else:
        # api_key=None lets litellm fall back to the single
        # <PROVIDER>_API_KEY in the environment, which is what every
        # caller did before the soundness harness needed a key pool --
        # so this stays backward compatible for the orchestrator and the
        # pilot, which pass nothing.
        response = litellm.completion(
            model=model.litellm_id,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **({"api_key": api_key} if api_key else {}),
        )
        usage = response.get("usage", {}) or {}
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0
        content = _extract_text(response)
        finish_reason = response.choices[0].finish_reason
        try:
            litellm_cost = litellm.completion_cost(completion_response=response)
        except Exception:
            pass  # expected for preview models litellm has no price table entry for
    return LLMCallResult(
        call_id=call_id,
        ok=True,
        content=content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=model.cost(prompt_tokens, completion_tokens),
        litellm_cost_usd=litellm_cost,
        latency_s=time.monotonic() - start,
        raw_finish_reason=finish_reason,
        litellm_id=model.litellm_id,
    )


def _to_ledger_record(result: LLMCallResult, model: config.ModelSpec, stage: str,
                       problem_id: str, attempt: int) -> dict:
    return {
        "call_id": result.call_id,
        "ts": time.time(),
        "model_slug": model.slug,
        "litellm_id": model.litellm_id,
        "stage": stage,
        "problem_id": problem_id,
        "attempt": attempt,
        "ok": result.ok,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "cost_usd": round(result.cost_usd, 6),
        "litellm_cost_usd": result.litellm_cost_usd,
        "latency_s": round(result.latency_s, 3),
        "error": result.error,
    }
