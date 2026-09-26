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
    found = []
    i = 1
    while True:
        val = os.environ.get(f"{prefix}_{i}")
        if not val:
            break
        found.append(val)
        i += 1
    return found


class KeyPool:
    """A checkout/return pool of API keys for one provider."""

    def __init__(self, provider: str, keys: list[str]):
        if not keys:
            prefix = config.PROVIDER_KEY_ENV_PREFIX[provider]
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
