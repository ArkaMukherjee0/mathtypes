"""Two-lane Vertex + OpenRouter dispatch for a batch of independent items.

paper/ablations/HYBRID_ROUTING.md §5.3, shared by `prm_probe verdicts --hybrid`
and `baselines.runner --hybrid`. A Vertex lane (w_v workers under the capacity
gate) and an OpenRouter lane (0..max_o workers) pop from one queue. Every tick
a controller sizes the OpenRouter lane to Vertex's shortfall against the
deadline, within exam_eval.router's budget for the consumer, and shrinks it back
to zero when Vertex recovers.

  - Strata are dispatched round-robin, so any prefix of the finished items is
    close to balanced: a run cut short by the budget or the deadline is a
    smaller sample, not a skewed one.
  - A failed item goes back to the front of the queue. Failures that say
    something about the call use up one of MAX_ATTEMPTS; running out of Vertex
    capacity does not.
  - At the deadline no new item starts; in-flight ones finish.

The caller supplies `work(route, item) -> Outcome`, which makes the call(s) on
that route and persists the result if it wants to.
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Optional

from . import capacity, router

MAX_ATTEMPTS = 3


@dataclass
class Outcome:
    ok: bool
    # False = a capacity give-back: requeued without using up an attempt.
    counts_attempt: bool = True
    cost_usd: float = 0.0
    latency_s: Optional[float] = None
    in_tok: Optional[int] = None
    out_tok: Optional[int] = None
    error: Optional[str] = None
    line: str = ""  # what the progress log shows for this item


def round_robin(items: list, stratum_fn: Callable) -> list:
    by: dict = {}
    for item in items:
        by.setdefault(stratum_fn(item), deque()).append(item)
    out = []
    while by:
        for s in list(by):
            out.append(by[s].popleft())
            if not by[s]:
                del by[s]
    return out


class _Queue:
    """The one queue both lanes pop from. Pops and bookkeeping share a lock,
    so an item is never in flight on both routes."""

    def __init__(self, items: list, key_fn, stratum_fn):
        self._lock = threading.Lock()
        self._q = deque(items)
        self._key, self._stratum = key_fn, stratum_fn
        self.total = len(items)
        self.in_flight = {router.VERTEX: 0, router.OPENROUTER: 0}
        self.done = {router.VERTEX: 0, router.OPENROUTER: 0}
        self.by_stratum = defaultdict(Counter)
        self.attempts = Counter()
        self.dropped: list = []
        self.stop = threading.Event()

    def pop(self, route: str):
        with self._lock:
            if self.stop.is_set() or not self._q:
                return None
            self.in_flight[route] += 1
            return self._q.popleft()

    def finish(self, route: str, item, ok: bool, counts_attempt: bool) -> "tuple[str, int]":
        """-> ("done" | "requeued" | "dropped", items done so far)."""
        with self._lock:
            self.in_flight[route] -= 1
            n = sum(self.done.values())
            if ok:
                self.done[route] += 1
                self.by_stratum[self._stratum(item)][route] += 1
                return "done", n + 1
            k = self._key(item)
            if counts_attempt:
                self.attempts[k] += 1
                if self.attempts[k] >= MAX_ATTEMPTS:
                    self.dropped.append(item)
                    return "dropped", n
            self._q.appendleft(item)
            return "requeued", n

    def remaining(self) -> int:
        with self._lock:
            return len(self._q) + sum(self.in_flight.values())

    def finished(self) -> bool:
        with self._lock:
            return (self.stop.is_set() or not self._q) and not any(self.in_flight.values())


def run(items: list, *, consumer: str, key_fn: Callable, stratum_fn: Callable,
        work: Callable[[str, object], Outcome], deadline_ts: float, w_v: int,
        provider_v: str, provider_o: str, openrouter_ok: bool,
        est_cost_usd: Callable[[], float], yield_to_seed_reviewer: bool,
        on_drop: Optional[Callable[[object], None]] = None,
        log: Callable[[str], None] = print, label: str = "item") -> dict:
    """Run `items` to completion or to the deadline. Returns a summary dict."""
    tick_s = float(os.environ.get("ROUTER_TICK_S", "60"))
    if "MATHTYPES_CAPACITY_DEADLINE_S" not in os.environ:
        # An item stuck on 429s gives itself back after 10 min, not 15, so the
        # OpenRouter lane can take it.
        capacity.DEADLINE_S = 600.0

    q = _Queue(round_robin(items, stratum_fn), key_fn, stratum_fn)
    sizer = router.LaneSizer()
    hold = router.LaneHold() if yield_to_seed_reviewer else None
    gate_v = capacity.gate_for(provider_v)
    or_admit = threading.Lock()
    t0 = time.time()

    def observe(provider, exc):
        route = {provider_v: router.VERTEX, provider_o: router.OPENROUTER}.get(provider)
        if route:
            router.record_call(consumer, route, router.classify_error(str(exc)))
    capacity.CAPACITY_ERROR_OBSERVERS.append(observe)

    def settle(route: str, item, out: Outcome) -> None:
        status, n = q.finish(route, item, out.ok, out.counts_attempt)
        outcome = router.OK if out.ok else router.classify_error(str(out.error))
        # A final 429 was already counted by `observe` as the gate absorbed it.
        if out.ok or outcome != router.R429:
            router.record_call(consumer, route, outcome, latency_s=out.latency_s, in_tok=out.in_tok,
                               out_tok=out.out_tok, cost_usd=out.cost_usd if out.ok else 0.0,
                               item_key=str(key_fn(item)))
        if status == "dropped" and on_drop:
            on_drop(item)
        what = "" if out.ok else f"{status.upper()} {str(out.error)[:70]}"
        log(f"  [{n}/{q.total}] {route[0]} {out.line} {what}  {time.time() - t0:.0f}s")

    def vertex_worker():
        while not q.finished():
            wait = gate_v.open_in()
            if wait > 0 or (hold is not None and hold.active()):
                time.sleep(min(max(wait, 5.0), 15.0))
                continue
            item = q.pop(router.VERTEX)
            if item is None:
                time.sleep(2)
                continue
            if router.force_vertex_429():
                router.record_call(consumer, router.VERTEX, router.R429, item_key=str(key_fn(item)))
                q.finish(router.VERTEX, item, ok=False, counts_attempt=False)
                time.sleep(30)
                continue
            settle(router.VERTEX, item, _safe_work(work, router.VERTEX, item))

    def openrouter_worker(slot: int):
        while not q.finished():
            if not openrouter_ok or slot >= sizer.current:
                time.sleep(5)
                continue
            cost = est_cost_usd()
            with or_admit:
                try:
                    avail = router.available_usd(consumer)
                except Exception as e:
                    log(f"  [router] budget check failed: {e}")
                    avail = 0.0
                committed = q.in_flight[router.OPENROUTER] * cost
                item = q.pop(router.OPENROUTER) if avail - committed >= cost else None
            if item is None:
                time.sleep(10)
                continue
            settle(router.OPENROUTER, item, _safe_work(work, router.OPENROUTER, item))

    def snapshot(state: str, d: "router.LaneDecision | None" = None) -> None:
        per_o = router.PER_O_PER_H.get(consumer, 40.0)
        rate = (d.r_v + sizer.current * per_o) if d else 0.0
        rem = q.remaining()
        router.record_snapshot(consumer, {
            "label": label, "done": sum(q.done.values()), "total": q.total,
            "done_v": q.done[router.VERTEX], "done_o": q.done[router.OPENROUTER],
            "lanes_v": w_v, "lanes_o": sizer.current,
            "r_need": d.r_need if d else 0.0, "r_v": d.r_v if d else 0.0,
            "eta": time.time() + rem / rate * 3600 if rate > 0 and rem else None,
            "deadline": deadline_ts, "state": state, "dropped": len(q.dropped)})

    def controller():
        last_escalate = 0.0
        while not q.finished():
            if time.time() >= deadline_ts and not q.stop.is_set():
                q.stop.set()
                log(f"  {router.clock(deadline_ts)} deadline: no new {label}s; letting "
                    f"{sum(q.in_flight.values())} in flight finish")
                router.record_event(consumer, "deadline", "stopped admitting new work")
            try:
                d = router.lane_target(consumer, remaining=q.remaining(),
                                       in_flight_o=q.in_flight[router.OPENROUTER],
                                       deadline_ts=deadline_ts, cost_usd=est_cost_usd())
            except Exception as e:
                log(f"  [router] controller tick failed: {e}")
                time.sleep(tick_s)
                continue
            prev, _ = sizer.update(d.target_o)
            sizer.clamp(d.budget_n)
            cur = sizer.current
            if cur != prev:
                why = (f"r_v {d.r_v:.0f}/h {'<' if d.r_v < d.r_need else '>='} need "
                       f"{d.r_need:.0f}/h, budget ${d.budget_usd:.2f}")
                msg = f"scale-{'up' if cur > prev else 'down'} o{prev}->{cur} ({why})"
                log(f"  [router] {msg}")
                router.record_event(consumer, "lanes", msg)
            if d.escalate and time.time() - last_escalate >= 600:
                last_escalate = time.time()
                msg = (f"ESCALATE: need ${d.shortfall_usd:.2f} more OpenRouter credit to finish "
                       f"by {router.clock(deadline_ts)} (r_v {d.r_v:.0f}/h, need {d.r_need:.0f}/h, "
                       f"${d.budget_usd:.2f} available). Top up, then `python -m "
                       "exam_eval.router_status --set-budget <USD>`; the lane resumes on the next tick.")
                log(f"  {msg}")
                router.record_event(consumer, "escalate", msg)
            snapshot("running", d)
            end = time.time() + tick_s
            while time.time() < end and not q.finished():
                time.sleep(1)

    router.record_event(consumer, "start", f"{q.total} {label}s, deadline {router.clock(deadline_ts)}")
    threads = ([threading.Thread(target=vertex_worker, daemon=True) for _ in range(w_v)]
               + [threading.Thread(target=openrouter_worker, args=(i,), daemon=True)
                  for i in range(router.MAX_O)]
               + [threading.Thread(target=controller, daemon=True)])
    for th in threads:
        th.start()
    try:
        for th in threads:
            th.join()
    finally:
        capacity.CAPACITY_ERROR_OBSERVERS.remove(observe)

    complete = not q.stop.is_set() and not q.dropped and q.remaining() == 0
    state = "done" if complete else ("stopped" if q.stop.is_set() else "incomplete")
    snapshot(state)
    summary = {
        "deadline": router.clock(deadline_ts), "planned": q.total,
        "done_by_route": dict(q.done),
        "done_by_stratum": {" / ".join(map(str, s)): dict(c) for s, c in sorted(q.by_stratum.items())},
        "dropped_after_attempts": [str(key_fn(i)) for i in q.dropped],
        "not_started": q.remaining(),
        "openrouter_spend_usd": round(router.openrouter_spend(consumer=consumer, since=t0), 4),
        "complete": complete, "state": state, "wall_clock_s": round(time.time() - t0),
    }
    router.record_event(consumer, "finished", f"{state}: {summary['done_by_route']}")
    return summary


def _safe_work(work, route, item) -> Outcome:
    """A bug in one item's work must not kill a lane thread."""
    try:
        return work(route, item)
    except Exception as e:
        return Outcome(ok=False, error=f"{type(e).__name__}: {e}", line=str(item)[:60])
