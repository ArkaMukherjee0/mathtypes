"""Provider-wide admission gate for shared-capacity endpoints.

Motivation: NVIDIA NIM's free tier serves Nemotron 3 Nano Omni out of a pool
shared with every other user of the endpoint, with a hard ceiling on
*simultaneous* requests. When the ceiling is reached the call fails with

    ServiceUnavailableError: Nvidia_nimException - ResourceExhausted:
    Worker local total request limit reached (16/16)

which is NOT a rate limit (no quota was consumed, nothing to wait out on a
per-minute reset) and NOT a permanent error -- it means "somebody else has
the slot right now, come back in a moment". Both call sites' retry loops
(exam_eval/llm.py and jee_eval_runner.call_llm) classified it under the
catch-all `except Exception: break`, so a single unlucky moment burned the
whole cell as LLM_ERROR. On a 15-question TMUA run against a busy endpoint
that was 10 of the first 10 cells.

What this module adds, per provider, shared by every worker thread:

  1. An adaptive concurrency semaphore ("local semaphore"): at most
     `_permits` of our own calls are in flight at once. Halved on every
     capacity error, grown back by one after a run of clean calls -- AIMD,
     the same control law TCP uses, because the contended resource is shared
     with parties we cannot see or coordinate with.

  2. A stall window: a capacity error closes the gate for an exponentially
     backed-off interval, so no NEW call starts while the endpoint is full.
     In-flight calls are never interrupted -- they run to completion and
     drain our share of the pool, which is the whole point: piling more
     attempts onto a full endpoint is what keeps it full.

  3. Retry priority: the worker that hit the error keeps a ticket that makes
     it first through the gate when it reopens, ahead of any queued fresh
     work. "Finish the pending worker first" rather than letting a thundering
     herd of new jobs take the slot it has been waiting for.

  4. An exponential-backoff retry loop that keeps trying (budget/deadline
     bounded -- see the env overrides below) instead of failing the cell.

Only capacity errors are handled here; every other exception is re-raised
untouched for the caller's existing handlers (RateLimitError's
provider-stated retryDelay, AuthenticationError's no-retry break, ...).

Env overrides (all optional):
    MATHTYPES_<PROVIDER>_MAX_CONCURRENCY   initial/ceiling permits, e.g.
                                         MATHTYPES_NVIDIA_NIM_MAX_CONCURRENCY=8
    MATHTYPES_CAPACITY_RETRY_BUDGET        max capacity retries per call (12)
    MATHTYPES_CAPACITY_MAX_WAIT_S          backoff ceiling per sleep (60)
    MATHTYPES_CAPACITY_DEADLINE_S          total capacity wait per call (900)
"""

from __future__ import annotations

import os
import random
import re
import sys
import threading
import time

# Initial (and maximum) simultaneous calls WE will make to a provider, before
# AIMD shrinks it. nvidia_nim's 16 is the endpoint's own documented ceiling,
# shared with all other users -- so it is an upper bound we will essentially
# never be allowed to use in full, not a target. Providers absent from this
# map are ungated on concurrency (the key pool already bounds them) and only
# get the stall/backoff behavior.
PROVIDER_MAX_CONCURRENCY: "dict[str, int]" = {
    "nvidia_nim": 16,
}

_UNLIMITED = 1 << 30

BACKOFF_BASE = 2.0
FIRST_WAIT_S = 3.0
JITTER = 0.25          # +/- fraction applied to each sleep, to de-synchronize
                       # workers that all failed against the same full endpoint
GROW_AFTER_SUCCESSES = 8   # clean calls needed before permits += 1


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


RETRY_BUDGET = _env_int("MATHTYPES_CAPACITY_RETRY_BUDGET", 12)
MAX_WAIT_S = _env_float("MATHTYPES_CAPACITY_MAX_WAIT_S", 60.0)
DEADLINE_S = _env_float("MATHTYPES_CAPACITY_DEADLINE_S", 900.0)


# ===================================================================
# CLASSIFICATION
# ===================================================================

# Phrases that mean "the shared pool is momentarily full", as opposed to
# "you have used up your quota" (a rate limit, which the callers already
# handle by honoring the provider's stated retryDelay) or "your request is
# bad" (permanent). Matched case-insensitively against str(exception).
_CAPACITY_PATTERNS = re.compile(
    r"worker local total request limit reached"   # NVIDIA NIM, verbatim
    r"|resource[_ ]?exhausted"                    # NIM's gRPC status name
    r"|no (?:available|free) workers?"
    r"|too many concurrent"
    r"|concurrency limit"
    r"|(?:at|over) capacity"
    r"|capacity exceeded"
    r"|(?:model|server|service) is (?:currently )?(?:overloaded|busy)"
    r"|overloaded_error",
    re.IGNORECASE,
)

# Exception types that can never be a transient capacity condition, whatever
# their message happens to contain.
_NEVER_CAPACITY = (
    "AuthenticationError", "PermissionDeniedError", "NotFoundError",
    "BadRequestError", "UnsupportedParamsError", "ContentPolicyViolationError",
    "ContextWindowExceededError", "InvalidRequestError",
)


def is_capacity_error(exc: BaseException) -> bool:
    """True for "the shared endpoint is momentarily full", which is worth
    waiting out, and only for that."""
    for cls in type(exc).__mro__:
        if cls.__name__ in _NEVER_CAPACITY:
            return False
    return bool(_CAPACITY_PATTERNS.search(str(exc)))


# ===================================================================
# THE GATE
# ===================================================================

class CapacityGate:
    """Admission control for one provider, shared by all worker threads.

    Thread-safe. A worker's lifecycle for one provider call is
    `admit()` -> the call -> `note_success()`/`stall()` -> `release()`,
    which `call_with_gate` below drives; call sites should use that rather
    than these methods directly.
    """

    def __init__(self, provider: str, max_concurrency: "int | None" = None):
        self.provider = provider
        env_name = f"MATHTYPES_{provider.upper()}_MAX_CONCURRENCY"
        ceiling = _env_int(env_name, max_concurrency if max_concurrency else _UNLIMITED)
        self.ceiling = max(1, ceiling)
        self._cv = threading.Condition()
        self._permits = self.ceiling     # current AIMD concurrency allowance
        self._active = 0                 # calls in flight right now
        self._waiting_retry = 0          # workers holding a priority ticket
        self._resume_at = 0.0            # monotonic; no new call starts before this
        self._streak = 0                 # consecutive capacity errors (backoff exponent)
        self._clean = 0                  # successes since the last shrink
        self._stall_events = 0           # capacity errors coalesced into this stall
        self._stalled = False
        self._stall_started = 0.0

    # -- admission ------------------------------------------------------

    def admit(self, *, priority: bool = False) -> None:
        """Block until this thread may start a call.

        `priority=True` is a worker coming back from a capacity error: it
        waits out the stall window but jumps ahead of fresh work, so the
        slot it has been backing off for is not taken by a job that never
        waited. It consumes its retry ticket on the way through.
        """
        with self._cv:
            while True:
                now = time.monotonic()
                if now < self._resume_at:
                    self._cv.wait(timeout=self._resume_at - now)
                    continue
                if self._stalled:
                    self._end_stall_locked(now)
                # Fresh work holds off entirely while a backed-off worker is
                # queued -- "finish the pending worker first".
                if not priority and self._waiting_retry > 0:
                    self._cv.wait(timeout=0.25)
                    continue
                if self._active >= self._permits:
                    self._cv.wait(timeout=0.25)
                    continue
                self._active += 1
                if priority:
                    self._waiting_retry -= 1
                return

    def release(self) -> None:
        """Give back the in-flight slot taken by admit()."""
        with self._cv:
            self._active -= 1
            self._cv.notify_all()

    # -- feedback -------------------------------------------------------

    def note_success(self) -> None:
        """A clean call: reset the backoff and edge concurrency back up."""
        with self._cv:
            self._streak = 0
            self._clean += 1
            if self._permits < self.ceiling and self._clean >= GROW_AFTER_SUCCESSES:
                self._permits += 1
                self._clean = 0
            self._cv.notify_all()

    def stall(self, attempt: int, reason: str = "") -> float:
        """Record a capacity error and close the gate. Returns how long the
        caller should sleep before retrying.

        Called while still holding the in-flight slot: the slot is converted
        into a priority retry ticket atomically, so there is no window in
        which a fresh job can slip in ahead.
        """
        with self._cv:
            now = time.monotonic()
            self._streak += 1
            self._clean = 0
            # Multiplicative decrease, once per stall window rather than once
            # per erroring thread -- N threads failing against the same full
            # endpoint is one signal, not N.
            first_of_window = not self._stalled
            if first_of_window:
                before = min(self._permits, max(self._active, 1))
                self._permits = max(1, before // 2)
            wait = min(MAX_WAIT_S, FIRST_WAIT_S * (BACKOFF_BASE ** (self._streak - 1)))
            wait *= 1.0 + random.uniform(-JITTER, JITTER)
            self._resume_at = max(self._resume_at, now + wait)
            self._waiting_retry += 1
            self._stall_events += 1
            if first_of_window:
                self._stalled = True
                self._stall_started = now
                self._notify(
                    f"endpoint full -- pausing new calls {wait:.1f}s, "
                    f"concurrency -> {self._permits}, "
                    f"{max(self._active - 1, 0)} call(s) draining"
                    + (f"\n      cause: {reason}" if reason else "")
                )
            self._cv.notify_all()
            return wait

    def open_in(self) -> float:
        """Seconds until the stall window lets a fresh call in (0 = open now).
        For a dispatcher that should not take work off a shared queue only to
        hold it behind a closed gate."""
        with self._cv:
            return max(0.0, self._resume_at - time.monotonic())

    def abandon_ticket(self) -> None:
        """Drop a priority ticket without using it (gave up, or the retry
        loop exited on a different error)."""
        with self._cv:
            if self._waiting_retry > 0:
                self._waiting_retry -= 1
            self._cv.notify_all()

    def snapshot(self) -> dict:
        """Current gate state, for a runner's end-of-run report."""
        with self._cv:
            return {
                "provider": self.provider,
                "permits": self._permits,
                "ceiling": None if self.ceiling >= _UNLIMITED else self.ceiling,
                "active": self._active,
                "waiting_retry": self._waiting_retry,
                "stalled": self._stalled,
            }

    # -- internals ------------------------------------------------------

    def _end_stall_locked(self, now: float) -> None:
        held = now - self._stall_started
        events = self._stall_events
        self._stalled = False
        self._stall_events = 0
        self._notify(f"reopened after {held:.1f}s ({events} capacity error(s) absorbed)")

    def _notify(self, msg: str) -> None:
        """Straight to stderr: hardset_mathtypes_runner captures each
        worker's stdout into a per-problem buffer that is only flushed when
        the problem finishes, which is exactly when a "we are stalled right
        now" line is no longer news."""
        try:
            print(f"  [capacity:{self.provider}] {msg}", file=sys.stderr, flush=True)
        except Exception:
            pass


# ===================================================================
# REGISTRY + THE WRAPPER CALL SITES USE
# ===================================================================

_gates: "dict[str, CapacityGate]" = {}
_gates_lock = threading.Lock()

# Called as fn(provider, exc) on every capacity error, in the failing thread.
# Lets prm_probe's hybrid mode count each Vertex 429 in exam_eval.router's
# ledger, including the ones this module absorbs without the caller seeing.
CAPACITY_ERROR_OBSERVERS: list = []


def gate_for(provider: "str | None") -> CapacityGate:
    """The process-wide gate for `provider` (created on first use)."""
    key = provider or "default"
    with _gates_lock:
        gate = _gates.get(key)
        if gate is None:
            gate = CapacityGate(key, PROVIDER_MAX_CONCURRENCY.get(key))
            _gates[key] = gate
        return gate


def provider_of(litellm_id: str) -> str:
    """litellm's "<provider>/<model>" id -> the provider segment, which is
    also the keys.py pool name (nvidia_nim/..., groq/..., openrouter/...)."""
    return litellm_id.split("/", 1)[0] if "/" in litellm_id else litellm_id


def call_with_gate(provider: "str | None", fn):
    """Run `fn()` under `provider`'s capacity gate, retrying it for as long
    as the endpoint is merely full.

    Returns fn()'s value. Any non-capacity exception propagates immediately
    and untouched, so the caller's existing rate-limit/auth/generic handling
    is unchanged. A capacity error propagates only once the retry budget or
    the per-call deadline is spent.
    """
    gate = gate_for(provider)
    give_up_at = time.monotonic() + DEADLINE_S
    attempt = 0
    holding_ticket = False
    try:
        while True:
            gate.admit(priority=holding_ticket)
            holding_ticket = False  # consumed by admit()
            try:
                out = fn()
            except BaseException as exc:
                if not is_capacity_error(exc):
                    gate.release()
                    raise
                for observer in CAPACITY_ERROR_OBSERVERS:
                    try:
                        observer(provider, exc)
                    except Exception:
                        pass
                attempt += 1
                # The provider's own words, so "endpoint full" is never the only
                # thing a log says about why calls are being held back.
                reason = " ".join(f"{type(exc).__name__}: {exc}".split())[:300]
                wait = gate.stall(attempt, reason=reason)   # converts our slot into a ticket
                holding_ticket = True
                gate.release()
                if attempt > RETRY_BUDGET or time.monotonic() + wait > give_up_at:
                    raise
                time.sleep(wait)
                continue
            else:
                gate.note_success()
                gate.release()
                return out
    finally:
        if holding_ticket:
            gate.abandon_ticket()
