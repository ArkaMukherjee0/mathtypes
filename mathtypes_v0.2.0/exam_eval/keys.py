"""Multi-key API pools: discover GEMINI_API_KEY_1, GEMINI_API_KEY_2, ... /
GROQ_API_KEY_1, GROQ_API_KEY_2, ... from the environment and hand them out
as a bounded resource pool so exactly `len(keys)` calls to that provider run
concurrently — the "N keys -> N simultaneous calls" worker queue.

A `queue.Queue` pre-loaded with the keys is the pool: a worker blocks on
`acquire()` until a key is free, uses it for the whole call (including any
transient-error retries inside llm.call_llm), then `release()`s it back.
Combined with `ThreadPoolExecutor(max_workers=len(keys))` in run_eval.py,
this ties concurrency exactly to key count regardless of how many tasks are
queued behind it.
"""

from __future__ import annotations

import os
import queue

from . import config


def discover_keys(provider: str) -> list[str]:
    """Reads <PREFIX>_1, <PREFIX>_2, ... until the first gap. Stopping at
    the first missing index (rather than scanning all of os.environ) means
    a typo'd/skipped index silently truncates the pool instead of being
    silently ignored — surfaced via the count printed at startup."""
    prefix = config.PROVIDER_KEY_ENV_PREFIX[provider]
    if provider == "vertex_gemini" and os.environ.get("VERTEX_CONCURRENCY"):
        # Explicit and wins over any VERTEX_GEMINI_API_KEY_n placeholders. On
        # Vertex these "keys" are only concurrency tokens -- every call
        # authenticates with the one service-account file -- so a lone
        # VERTEX_GEMINI_API_KEY_1 (e.g. set to the key file's path) silently
        # made every Vertex run strictly serial.
        return [f"vertex-worker-{n}" for n in range(1, int(os.environ["VERTEX_CONCURRENCY"]) + 1)]
    found = []
    i = 1
    while True:
        val = os.environ.get(f"{prefix}_{i}")
        if not val:
            break
        found.append(val)
        i += 1
    if not found and provider == "vertex_gemini" and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        # Vertex authenticates via one shared service-account file, not a
        # per-worker bearer key -- there is nothing to "discover" here.
        # Manufacture config.VERTEX_DEFAULT_CONCURRENCY placeholder tokens
        # so the "N keys -> N concurrent workers" pool below still applies;
        # they are never sent anywhere (litellm's vertex_ai route ignores
        # the api_key kwarg entirely -- see llm.py). Set
        # VERTEX_GEMINI_API_KEY_1, _2, ... explicitly (any placeholder
        # value) to override the concurrency this defaults to.
        found = [f"vertex-worker-{n}" for n in range(1, config.VERTEX_DEFAULT_CONCURRENCY + 1)]
    return found


class KeyPool:
    """A checkout/return pool of API keys for one provider."""

    def __init__(self, provider: str, keys: list[str]):
        if not keys:
            prefix = config.PROVIDER_KEY_ENV_PREFIX[provider]
            if provider == "vertex_gemini":
                raise RuntimeError(
                    "No Vertex AI access configured. Set GOOGLE_APPLICATION_CREDENTIALS "
                    "to your service-account JSON path (this is what actually "
                    f"authenticates the calls); optionally also set {prefix}_1, "
                    f"{prefix}_2, ... (any placeholder value -- count controls "
                    f"concurrency, default {config.VERTEX_DEFAULT_CONCURRENCY} if omitted)."
                )
            raise RuntimeError(
                f"No API keys found for provider {provider!r}. Set {prefix}_1, "
                f"{prefix}_2, ... in the environment (numbering must start at 1 "
                f"with no gaps)."
            )
        self.provider = provider
        self.size = len(keys)
        self._q: "queue.Queue[str]" = queue.Queue()
        for k in keys:
            self._q.put(k)

    def acquire(self) -> str:
        return self._q.get()

    def release(self, key: str) -> None:
        self._q.put(key)


def build_pools(providers: set[str]) -> dict[str, KeyPool]:
    pools = {}
    for provider in sorted(providers):
        keys = discover_keys(provider)
        pools[provider] = KeyPool(provider, keys)
    return pools
