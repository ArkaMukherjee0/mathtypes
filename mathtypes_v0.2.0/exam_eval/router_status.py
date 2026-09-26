"""Status of the overnight hybrid-routed runs, from the router ledger alone.

    python -m exam_eval.router_status              # once
    python -m exam_eval.router_status --watch 30   # refresh every 30 s

Read-only (except --set-budget): opens the ledger in SQLite read-only mode and
never calls a provider, so it is safe to run at any time from any terminal. The OpenRouter
"key endpoint" figure is the last poll some job recorded (every 5 min).
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

from . import router

SELF_SOLVE_DIR = (Path(__file__).resolve().parent / "results_hardset" / "prm-self-solve"
                  / "gemini-3.1-pro" / "run_1")
SELF_SOLVE_TOTAL = int(os.environ.get("ROUTER_SELF_SOLVE_TOTAL", "171"))


def _dur(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _track(eta: "float | None", deadline: "float | None") -> str:
    if eta is None or deadline is None:
        return ""
    return "ON TRACK" if eta <= deadline else f"BEHIND ({_dur(eta - deadline)} past deadline)"


def _self_solve_line() -> str:
    import json
    if not SELF_SOLVE_DIR.is_dir():
        return "self-solve    (no cells on disk)"
    ok = 0
    for f in SELF_SOLVE_DIR.rglob("*.json"):
        try:
            ok += bool((json.loads(f.read_text(encoding="utf-8")).get("call") or {}).get("ok"))
        except Exception:
            pass
    return f"self-solve    {ok}/{SELF_SOLVE_TOTAL}" + ("  done" if ok >= SELF_SOLVE_TOTAL else "")


def _lane_line(name: str, snap, now: float) -> str:
    ts, s = snap
    stale = "" if now - ts < 180 else f"  (snapshot {_dur(now - ts)} old)"
    eta = s.get("eta")
    state = s.get("state")
    return (f"{name:13s} {s.get('done', 0)}/{s.get('total', 0)}  v{s.get('done_v', 0)} "
            f"o{s.get('done_o', 0)}  lanes v{s.get('lanes_v', 0)} o{s.get('lanes_o', 0)}  "
            f"need {s.get('r_need', 0):.0f}/h have {s.get('r_v', 0):.0f}/h  "
            f"ETA {router.clock(eta) if eta else '-'}  "
            f"{state.upper() if state not in (None, 'running') else _track(eta, s.get('deadline'))}"
            f"{stale}")


def _seed_waits(since: float) -> "list[float]":
    with router._db(readonly=True) as con:
        rows = con.execute("SELECT json FROM snapshots WHERE consumer=? AND ts>=?",
                           (f"{router.SEED_REVIEWER}:wait", since)).fetchall()
    import json
    out = []
    for r in rows:
        d = json.loads(r["json"])
        if not d.get("waiting") and d.get("waited_s") is not None:
            out.append(float(d["waited_s"]))
    return out


def render() -> str:
    now = time.time()
    start = router.run_start(readonly=True)
    prm = router.latest_snapshot(router.PRM, readonly=True)
    seed = router.latest_snapshot("seed", readonly=True)
    base = router.latest_snapshot(router.BASELINES, readonly=True)
    deadlines = [s[1].get("deadline") for s in (prm, seed, base) if s and s[1].get("deadline")]
    lines = []

    head = router.clock(now)
    if deadlines:
        d = max(deadlines)
        head += f"  deadline {router.clock(d)} ({_dur(d - now)} left)"
    lines.append(head)

    spent = router.openrouter_spend(readonly=True)
    cap = router.openrouter_cap_usd(readonly=True)
    key = router.latest_snapshot("openrouter:key", readonly=True)
    or_line = f"OpenRouter  ${spent:.2f} spent tonight / " + (f"${cap:.2f} cap" if cap is not None
                                                            else "no cap yet")
    if key:
        or_line += (f" | key endpoint: ${key[1].get('remaining', 0):.2f} left "
                    f"({_dur(now - key[0])} ago)")
    lines.append(or_line)

    h = router.vertex_health(exclude=[router.BASELINES], readonly=True)
    p50 = f"{h['p50_latency_s']:.0f} s" if h["p50_latency_s"] is not None else "-"
    lines.append(f"VERTEX      30m: ok {h['ok']} | 429 {h['429']} ({h['p429']:.0%}) | p50 {p50}")

    for name, snap in (("prm-verdicts", prm), ("baselines", base)):
        if snap:
            lines.append(_lane_line(name, snap, now))
    bh = router.vertex_health(consumers=[router.BASELINES], readonly=True)
    if bh["attempts"]:
        lines.append(f"  (baselines, Gemini 3.8 Flash on Vertex, 30m: ok {bh['ok']} | 429 {bh['429']} "
                     f"({bh['p429']:.0%}))")

    if seed:
        ts, s = seed
        waits = _seed_waits(start)
        wait = f"reviewer wait p50 {statistics.median(waits):.0f} s" if waits else "no reviewer waits"
        with router._db(readonly=True) as con:
            n_fb, fb_cost = con.execute(
                "SELECT COUNT(*), COALESCE(SUM(cost_usd), 0) FROM calls WHERE consumer=? AND "
                "route=? AND outcome=? AND ts>=?",
                (router.SEED_REVIEWER, router.OPENROUTER, router.OK, start)).fetchone()
        eta = s.get("eta")
        stale = "" if now - ts < 1800 else f"  (snapshot {_dur(now - ts)} old)"
        state = s.get("state")
        lines.append(
            f"seed          {s.get('done', 0)}/{s.get('total', 0)}    {wait} | {n_fb} fallback "
            f"call{'s' if n_fb != 1 else ''} (${fb_cost:.2f})  "
            f"ETA {router.clock(eta) if eta else '-'}  "
            f"{state.upper() if state not in (None, 'running') else _track(eta, s.get('deadline'))}"
            f"{stale}")

    lines.append(_self_solve_line())

    events = router.recent_events(6, readonly=True)
    for i, e in enumerate(events):
        prefix = "events  " if i == 0 else "        "
        lines.append(f"{prefix}{router.clock(e['ts'])} {e['consumer']} {e['kind']} {e['detail'] or ''}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    ap.add_argument("--set-budget", type=float, default=None, metavar="USD",
                    help="set tonight's OpenRouter cap for every running job (after a top-up), "
                         "then show status. The only option that writes")
    args = ap.parse_args()
    if args.set_budget is not None:
        router.set_openrouter_cap(args.set_budget)
        print(f"OpenRouter cap set to ${args.set_budget:.2f}; jobs pick it up on their next check.")
    if not router.LEDGER_PATH.exists():
        raise SystemExit(f"no router ledger at {router.LEDGER_PATH} (no routed job has started)")
    while True:
        out = render()
        if args.watch and sys.stdout.isatty():
            print("\033[2J\033[H", end="")
        print(out, flush=True)
        if not args.watch:
            return
        if not sys.stdout.isatty():
            print()
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
