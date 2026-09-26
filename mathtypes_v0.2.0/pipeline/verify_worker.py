"""Child-process entry point for step verification.

Runs `verifier.verify_step` in a process the parent can *kill*. That is the
whole point of this module's existence, and it is worth being explicit about
why a thread could never do the job:

verify_theorem_lookup exec()s verification code straight out of the registry
(verifier.py:1650). That code is LLM-authored and calls into sympy freely --
69 known_theorems entries call simplify() today, and the annotator proposes
more every run. sympy's simplify() on a gamma/factorial-bearing expression
routes through combsimp -> gammasimp -> factor -> heuristic GCD, which can
blow integer coefficients up to thousands of digits. The arithmetic at the
bottom of that is `math.gcd` on huge ints: a single C call that holds the GIL
and cannot be interrupted by any in-process mechanism -- not a timeout, not
sys.settrace, not a signal on Windows.

Observed in production 2026-09-17: one such call pinned a core for 45+
minutes at 866MB RSS. verify_runner's 10s timeout fired correctly and the
caller moved on, but the abandoned thread kept the GIL, which starved the
thread holding store._db_lock, which blocked the asyncio event loop inside
the /api/events SSE generator -- and the entire console went dark.

Killing the process is the only backstop that actually holds. Note that
disabling the heuristic GCD is NOT an alternative: it is the fast path.
Measured on an expanded 4-variable polynomial (224 terms, 98-bit
coefficients), factor() takes 0.12s with USE_HEU_GCD on and >75s with it
off. It goes pathological rarely; it is not slow in general.

Protocol: 4-byte big-endian length prefix + UTF-8 JSON, both directions.
    -> {"cmd": "load", "registry": {...}}      <- {"ok": true}
    -> {"cmd": "step", "step": {...}}          <- {"status": "...", "detail": "..."}
    -> {"cmd": "ping"}                         <- {"ok": true}
"""

from __future__ import annotations

import json
import os
import struct
import sys

_HEADER = struct.Struct(">I")


def _send(stream, obj: dict) -> None:
    payload = json.dumps(obj, default=str).encode("utf-8")
    stream.write(_HEADER.pack(len(payload)))
    stream.write(payload)
    stream.flush()


def _recv(stream) -> dict | None:
    header = stream.read(_HEADER.size)
    if not header or len(header) < _HEADER.size:
        return None
    (length,) = _HEADER.unpack(header)
    body = stream.read(length)
    if body is None or len(body) < length:
        return None
    return json.loads(body.decode("utf-8"))


def main() -> int:
    # The protocol owns the real stdout. Anything in verifier.py or in
    # exec'd registry code that print()s would otherwise inject raw text
    # into the framed stream and desynchronise the parent, so stdout is
    # duplicated away first and sys.stdout is repointed at stderr, where
    # stray output is merely noise instead of corruption.
    proto_out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    proto_in = sys.stdin.buffer
    sys.stdout = sys.stderr

    # Imported after the stdout swap: importing sympy is the expensive part
    # of starting a worker (~1s), and it is paid once per process rather
    # than once per step, which is what makes a persistent worker viable.
    from . import verifier as v1_verifier

    registry: dict = {}
    dispatch: dict = {}

    while True:
        try:
            msg = _recv(proto_in)
        except Exception:
            return 1
        if msg is None:
            return 0  # parent closed the pipe

        cmd = msg.get("cmd")
        try:
            if cmd == "load":
                registry = msg.get("registry") or {}
                dispatch = v1_verifier.build_verifier_dispatch(registry)
                _send(proto_out, {"ok": True})
            elif cmd == "step":
                status, detail = v1_verifier.verify_step(
                    msg.get("step") or {}, registry, dispatch)
                _send(proto_out, {"status": status, "detail": detail})
            elif cmd == "ping":
                _send(proto_out, {"ok": True})
            else:
                _send(proto_out, {"error": f"unknown command {cmd!r}"})
        except Exception as e:
            # A crash verifying one step must not take the worker down --
            # that is an ERROR for that step, same as the in-process path
            # returned, and the next step still gets a warm process.
            _send(proto_out, {"status": "ERROR",
                              "detail": f"Verification crashed in worker: {type(e).__name__}: {e}"})


if __name__ == "__main__":
    sys.exit(main())
