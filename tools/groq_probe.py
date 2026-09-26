"""Hit Groq directly and print exactly what comes back -- status, rate-limit
headers, error body -- with no litellm and no retry/capacity layer in between.

    python tools/groq_probe.py                         # 1 small call, key from GROQ_API_KEY_1
    python tools/groq_probe.py --calls 8 --parallel 4  # reproduce load
    python tools/groq_probe.py --big                   # ~12k-token prompt, like a MathTypes pass
    python tools/groq_probe.py --model qwen/qwen3.6-27b --key gsk_...

How to read the status code:
  200  fine -- compare x-ratelimit-remaining-* with what a run needs
  429  YOUR key's rate limit (RPM / TPM / RPD / TPD); retry-after says how long.
       The body names which limit ("... on tokens per minute (TPM): Limit N, Used N").
  498  flex-tier capacity exceeded (Groq-side, not your quota)
  503  Groq-side overload / model unavailable ("over capacity")
  413  request too large for the model's TPM limit on this tier
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

URL = "https://api.groq.com/openai/v1/chat/completions"


def one_call(i, key, model, big, max_tokens):
    filler = ("Consider the function f(x) = x**3 - 3*x + 1 on [-2, 2]. " * 400) if big else ""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": filler + "Reply with the single word: ok"}],
        "max_tokens": max_tokens,     # the MathTypes runner sends 16384 for Qwen on Groq
        "temperature": 0,
    }
    t0 = time.monotonic()
    try:
        r = httpx.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
    except Exception as e:
        return i, None, {}, f"{type(e).__name__}: {e}", time.monotonic() - t0
    hdr = {k: v for k, v in r.headers.items()
           if k.lower().startswith(("x-ratelimit", "retry-after", "x-groq", "x-request-id"))}
    try:
        payload = r.json()
    except Exception:
        payload = r.text[:2000]
    return i, r.status_code, hdr, payload, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("GROQ_API_KEY_1") or os.environ.get("GROQ_API_KEY"))
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--calls", type=int, default=1)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--big", action="store_true", help="~12k-token prompt")
    ap.add_argument("--max-tokens", type=int, default=16384)
    a = ap.parse_args()
    if not a.key:
        raise SystemExit("no key: pass --key or set GROQ_API_KEY_1")
    print(f"model={a.model} calls={a.calls} parallel={a.parallel} big={a.big} "
          f"max_tokens={a.max_tokens} key=...{a.key[-4:]}\n")
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        for i, status, hdr, payload, dt in ex.map(
                lambda n: one_call(n, a.key, a.model, a.big, a.max_tokens), range(a.calls)):
            print(f"--- call {i}  status={status}  {dt:.1f}s")
            for k, v in sorted(hdr.items()):
                print(f"    {k}: {v}")
            if status == 200:
                u = payload.get("usage", {})
                print(f"    usage: prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')}")
            else:
                print("    body:", json.dumps(payload, indent=2)[:1500] if isinstance(payload, dict) else payload)


if __name__ == "__main__":
    main()
