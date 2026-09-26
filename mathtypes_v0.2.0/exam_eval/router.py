"""Hybrid Vertex -> OpenRouter routing for the overnight runs.

Design and numbers: paper/ablations/HYBRID_ROUTING.md. Three processes (PRM
verdicts, the seed-sensitivity run, self-solve) share one Vertex quota and one
OpenRouter balance, so the coordination state is on disk, in a WAL-mode SQLite
ledger every process reads and writes:

    calls(ts, consumer, route, outcome, latency_s, in_tok, out_tok, cost_usd, item_key)
    snapshots(ts, consumer, json)      progress + wait state, for router_status
    events(ts, consumer, kind, detail) every routing decision, for router_status
    meta(key, value)                   run start, OpenRouter balance at start

This module is route-agnostic: it decides WHICH route a call takes, and each
caller makes the call with its own client (exam_eval/llm.py via litellm,
pipeline/llm.py via google-genai) and reports the outcome with record_call().

Stdlib only (httpx is imported lazily, for the OpenRouter key endpoint), and it
does not import exam_eval.config, so pipeline/ can import it freely.

Env:
    ROUTER_LEDGER_PATH          ledger file (default mathtypes_v0.2.0/router_ledger.sqlite3).
                                Start each night with a fresh one: spend is counted
                                from the ledger's creation.
    OR_BUDGET_USD               OpenRouter cap for the night, recorded in the
                                ledger by the first budget check of a job started
                                with it. Default: the key endpoint's balance at the
                                first poll, minus $0.50. After a top-up, raise it
                                for running jobs with
                                `python -m exam_eval.router_status --set-budget X`.
    ROUTER_RESERVE_<CONSUMER>_USD   override a priority reserve (see RESERVE_USD)
    ROUTER_SELF_SOLVE_UNTIL     HH:MM IST at which the self-solve reserve is
                                released (default 23:30; "0" releases it now)
    ROUTER_FORCE_VERTEX_429=1   test hook: every Vertex attempt is a 429
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import statistics
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

LEDGER_PATH = Path(os.environ.get(
    "ROUTER_LEDGER_PATH", Path(__file__).resolve().parent.parent / "router_ledger.sqlite3"))

IST = timezone(timedelta(hours=5, minutes=30))

VERTEX = "vertex"
OPENROUTER = "openrouter"

# calls.outcome values. Only "ok" counts toward rate_v; "429" toward p429.
OK, R429, R5XX, CONN, ERROR = "ok", "429", "5xx", "conn", "error"

# Consumers, in priority order for OpenRouter dollars (§5.1). The seed
# annotator has no other route, so its reserve is held first.
SEED_ANNOTATOR = "seed-annotator"
SELF_SOLVE = "self-solve"
SEED_REVIEWER = "seed-reviewer"
PRM = "prm"
# The prompting-baseline sweep (baselines.runner --hybrid). Not in the original
# plan, so it comes last: it spends only what the PRM leaves, and PRM only
# outranks it through ROUTER_RESERVE_PRM_USD.
BASELINES = "baselines"
OR_PRIORITY = [SEED_ANNOTATOR, SELF_SOLVE, SEED_REVIEWER, PRM, BASELINES]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


# Held back from every lower-priority consumer until the owner has spent it.
# The seed reviewer's is not in the doc; it covers ~12 fallback calls.
RESERVE_USD = {
    SEED_ANNOTATOR: _env_float("ROUTER_RESERVE_SEED_ANNOTATOR_USD", 11.0),
    SELF_SOLVE: _env_float("ROUTER_RESERVE_SELF_SOLVE_USD", 2.40),
    SEED_REVIEWER: _env_float("ROUTER_RESERVE_SEED_REVIEWER_USD", 1.50),
    PRM: _env_float("ROUTER_RESERVE_PRM_USD", 0.0),
}

# rate_v: trailing window, and the prior used until MIN_OBSERVED successes.
# Baselines: gemini-3.8-flash on Vertex managed 17 ps / 14 pot cells an hour
# through its 429s (bl-hardset-v1).
WINDOW_S = 1800.0
MIN_OBSERVED = 20
PRIOR_PER_H = {PRM: 45.0, SEED_REVIEWER: 5.0, BASELINES: 15.0}

# Lane controller (§5.3). per_o = items/h one OpenRouter worker delivers,
# derated. PRM: median 50 s/verdict. Baselines: a cell is 1-4 flash calls.
PRM_VERDICT_COST_USD = 0.121
PER_O_PER_H = {PRM: _env_float("ROUTER_PER_O_PER_H", 40.0),
               BASELINES: _env_float("ROUTER_PER_O_PER_H_BASELINES", 40.0)}
MAX_O = 6
TAIL_S = 15 * 60
SAFETY = 1.15
UP_TICKS, DOWN_TICKS = 2, 3

# Seed reviewer patience (§5.2) and the PRM lane hold it triggers (§5.1).
P_SEED_MIN_S, P_SEED_MAX_S = 120.0, 600.0
WAIT_FRESH_S = 300.0
LANE_HOLD_MAX_S = 180.0
LANE_HOLD_COOLDOWN_S = 60.0

KEY_POLL_S = 300.0
_KEY_SNAPSHOT = "openrouter:key"

_init_lock = threading.Lock()
_initialized: set = set()


# ─────────────────────────────── ledger ───────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL, consumer TEXT NOT NULL, route TEXT NOT NULL, outcome TEXT NOT NULL,
    latency_s REAL, in_tok INTEGER, out_tok INTEGER, cost_usd REAL, item_key TEXT);
CREATE INDEX IF NOT EXISTS idx_calls_route_ts ON calls(route, ts);
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL, consumer TEXT NOT NULL, json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_snapshots_consumer_ts ON snapshots(consumer, ts);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL, consumer TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@contextmanager
def _db(readonly: bool = False):
    """One short-lived connection per operation: safe from any thread and any
    process, and WAL keeps readers (router_status) off the writers' backs."""
    path = LEDGER_PATH
    if readonly:
        if not path.exists():
            raise FileNotFoundError(f"no router ledger at {path}")
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)
    else:
        con = sqlite3.connect(path, timeout=30)
        with _init_lock:
            if str(path) not in _initialized:
                con.execute("PRAGMA journal_mode=WAL")
                con.executescript(_SCHEMA)
                con.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('run_start', ?)",
                            (str(time.time()),))
                con.commit()
                _initialized.add(str(path))
    con.row_factory = sqlite3.Row
    try:
        yield con
        if not readonly:
            con.commit()
    finally:
        con.close()


def record_call(consumer: str, route: str, outcome: str, *, latency_s: "float | None" = None,
                in_tok: "int | None" = None, out_tok: "int | None" = None,
                cost_usd: "float | None" = None, item_key: "str | None" = None) -> None:
    with _db() as con:
        con.execute("INSERT INTO calls(ts, consumer, route, outcome, latency_s, in_tok, out_tok, "
                    "cost_usd, item_key) VALUES (?,?,?,?,?,?,?,?,?)",
                    (time.time(), consumer, route, outcome, latency_s, in_tok, out_tok,
                     cost_usd, item_key))


def record_snapshot(consumer: str, data: dict) -> None:
    with _db() as con:
        con.execute("INSERT INTO snapshots(ts, consumer, json) VALUES (?,?,?)",
                    (time.time(), consumer, json.dumps(data, default=str)))


def record_event(consumer: str, kind: str, detail: str = "") -> None:
    with _db() as con:
        con.execute("INSERT INTO events(ts, consumer, kind, detail) VALUES (?,?,?,?)",
                    (time.time(), consumer, kind, detail))


def latest_snapshot(consumer: str, *, readonly: bool = False) -> "tuple[float, dict] | None":
    with _db(readonly) as con:
        row = con.execute("SELECT ts, json FROM snapshots WHERE consumer=? ORDER BY id DESC LIMIT 1",
                          (consumer,)).fetchone()
    return (row["ts"], json.loads(row["json"])) if row else None


def recent_events(limit: int = 8, *, readonly: bool = False) -> "list[sqlite3.Row]":
    with _db(readonly) as con:
        return con.execute("SELECT ts, consumer, kind, detail FROM events ORDER BY id DESC LIMIT ?",
                           (limit,)).fetchall()


def _meta(key: str, *, readonly: bool = False) -> "str | None":
    with _db(readonly) as con:
        row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None


def run_start(*, readonly: bool = False) -> float:
    return float(_meta("run_start", readonly=readonly) or 0.0)


def classify_error(text: str) -> str:
    """A provider error message -> a calls.outcome value."""
    t = text or ""
    if re.search(r"\b429\b|resource[_ ]?exhausted|ratelimit|rate limit", t, re.I):
        return R429
    if re.search(r"\b50[0234]\b|internalserver|serviceunavailable|overloaded", t, re.I):
        return R5XX
    if re.search(r"peer closed|connection|timeout|timed out|incomplete", t, re.I):
        return CONN
    return ERROR


def force_vertex_429() -> bool:
    return os.environ.get("ROUTER_FORCE_VERTEX_429") == "1"


# ─────────────────────────── time + deadlines ───────────────────────────

def parse_deadline(text: str, now: "float | None" = None) -> float:
    """"08:00" -> the next 08:00 IST; "+20m" / "+2h" -> relative; else ISO
    (naive = IST). Returns a Unix timestamp."""
    now = time.time() if now is None else now
    text = text.strip()
    m = re.fullmatch(r"\+(\d+(?:\.\d+)?)([mh])", text)
    if m:
        return now + float(m.group(1)) * (60 if m.group(2) == "m" else 3600)
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if m:
        base = datetime.fromtimestamp(now, IST)
        at = base.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=0, microsecond=0)
        if at.timestamp() <= now:
            at += timedelta(days=1)
        return at.timestamp()
    dt = datetime.fromisoformat(text)
    return (dt if dt.tzinfo else dt.replace(tzinfo=IST)).timestamp()


def clock(ts: float) -> str:
    return datetime.fromtimestamp(ts, IST).strftime("%H:%M")


def _self_solve_reserve_until() -> float:
    """The first ROUTER_SELF_SOLVE_UNTIL (default 23:30 IST) after the run
    started, so every process on the night resolves the same instant."""
    spec = os.environ.get("ROUTER_SELF_SOLVE_UNTIL", "23:30")
    if spec.strip() in ("0", "off", ""):
        return 0.0
    return parse_deadline(spec, now=run_start())


# ─────────────────────────────── Vertex health ───────────────────────────────

def vertex_rate(consumer: str, *, window_s: float = WINDOW_S, now: "float | None" = None,
                readonly: bool = False) -> float:
    """rate_v: successful Vertex calls per hour for `consumer` over the trailing
    window, or the consumer's prior until MIN_OBSERVED successes exist. Read
    from the ledger, never from probe calls: a small probe getting through says
    nothing about a 15k-token call.

    The prior also gives way once the window holds MIN_OBSERVED Vertex attempts
    of any outcome: a Vertex that 429s everything from the start never reaches
    MIN_OBSERVED successes, and must not be credited with the prior's rate."""
    now = time.time() if now is None else now
    with _db(readonly) as con:
        total = con.execute(
            "SELECT COUNT(*) FROM calls WHERE consumer=? AND route=? AND outcome=?",
            (consumer, VERTEX, OK)).fetchone()[0]
        attempts = con.execute(
            "SELECT COUNT(*) FROM calls WHERE consumer=? AND route=? AND ts>=?",
            (consumer, VERTEX, now - window_s)).fetchone()[0]
        if total < MIN_OBSERVED and attempts < MIN_OBSERVED:
            return PRIOR_PER_H.get(consumer, 0.0)
        first_any = con.execute("SELECT MIN(ts) FROM calls WHERE consumer=? AND route=?",
                                (consumer, VERTEX)).fetchone()[0] or now
        n = con.execute(
            "SELECT COUNT(*) FROM calls WHERE consumer=? AND route=? AND outcome=? AND ts>=?",
            (consumer, VERTEX, OK, now - window_s)).fetchone()[0]
    # A consumer younger than the window would read low over the full window.
    span = max(min(window_s, now - first_any), 600.0)
    return n * 3600.0 / span


def vertex_health(*, window_s: float = WINDOW_S, now: "float | None" = None,
                  consumers: "list[str] | None" = None, exclude: "list[str] | None" = None,
                  readonly: bool = False) -> dict:
    """Trailing-window Vertex attempts: ok count, 429 count, p429, and the p50
    latency of successful calls. `consumers` / `exclude` pick whose: the
    baselines sweep calls a different model (Gemini 3.8 Flash), whose capacity
    pool is not Gemini 3.1 Pro's."""
    now = time.time() if now is None else now
    sql, params = "SELECT outcome, latency_s FROM calls WHERE route=? AND ts>=?", [VERTEX, now - window_s]
    if consumers:
        sql += f" AND consumer IN ({','.join('?' * len(consumers))})"
        params += consumers
    if exclude:
        sql += f" AND consumer NOT IN ({','.join('?' * len(exclude))})"
        params += exclude
    with _db(readonly) as con:
        rows = con.execute(sql, params).fetchall()
    n_ok = sum(r["outcome"] == OK for r in rows)
    n_429 = sum(r["outcome"] == R429 for r in rows)
    lat = [r["latency_s"] for r in rows if r["outcome"] == OK and r["latency_s"] is not None]
    return {"ok": n_ok, "429": n_429, "attempts": len(rows),
            "p429": n_429 / len(rows) if rows else 0.0,
            "p50_latency_s": statistics.median(lat) if lat else None}


# ─────────────────────────────── OpenRouter budget ───────────────────────────────

def _openrouter_key() -> "str | None":
    return os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY_1")


def _poll_key_endpoint() -> "dict | None":
    """GET /api/v1/key -> {"data": {"limit", "limit_remaining", "usage", ...}}.
    A key without its own limit reports limit_remaining=null; its spendable
    balance is then the account's, from GET /api/v1/credits ->
    {"data": {"total_credits", "total_usage"}}."""
    key = _openrouter_key()
    if not key:
        return None
    import httpx
    headers = {"Authorization": f"Bearer {key}"}
    try:
        r = httpx.get("https://openrouter.ai/api/v1/key", headers=headers, timeout=15)
        r.raise_for_status()
        data = r.json().get("data") or {}
        remaining = data.get("limit_remaining")
        source = "key limit"
        if remaining is None:
            c = httpx.get("https://openrouter.ai/api/v1/credits", headers=headers, timeout=15)
            c.raise_for_status()
            cd = c.json().get("data") or {}
            remaining = float(cd["total_credits"]) - float(cd["total_usage"])
            source = "account credits"
        return {"remaining": float(remaining), "usage": data.get("usage"),
                "limit": data.get("limit"), "source": source}
    except Exception as e:  # network or shape change: fall back to the ledger cap alone
        record_event("router", "key-endpoint-error", f"{type(e).__name__}: {e}"[:300])
        return None


def openrouter_key_remaining(*, max_age_s: float = KEY_POLL_S) -> "float | None":
    """Remaining credit per the key endpoint, polled at most every max_age_s
    across ALL processes (the last poll is a snapshot in the shared ledger)."""
    snap = latest_snapshot(_KEY_SNAPSHOT)
    if snap and time.time() - snap[0] < max_age_s:
        return snap[1].get("remaining")
    polled = _poll_key_endpoint()
    if polled is None:
        return snap[1].get("remaining") if snap else None
    record_snapshot(_KEY_SNAPSHOT, polled)
    with _db() as con:
        con.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('or_balance_at_start', ?)",
                    (str(polled["remaining"]),))
    return polled["remaining"]


_cap_seeded = False


def set_openrouter_cap(usd: float) -> None:
    """The night's OpenRouter cap, for every process: running jobs read it on
    their next budget check (router_status --set-budget, after a top-up)."""
    with _db() as con:
        con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('or_cap_usd', ?)", (str(usd),))
    record_event("router", "budget", f"OpenRouter cap set to ${usd:.2f}")


def openrouter_cap_usd(*, readonly: bool = False) -> "float | None":
    """The cap recorded in the ledger. A process started with OR_BUDGET_USD
    records it once, at its first check, so the latest-started job's env wins
    and a running job never needs a restart to see a raise. With nothing
    recorded: the balance at the first key poll, less $0.50."""
    global _cap_seeded
    if not readonly and not _cap_seeded and "OR_BUDGET_USD" in os.environ:
        _cap_seeded = True
        set_openrouter_cap(_env_float("OR_BUDGET_USD", 0.0))
    recorded = _meta("or_cap_usd", readonly=readonly)
    if recorded is not None:
        return float(recorded)
    start = _meta("or_balance_at_start", readonly=readonly)
    return float(start) - 0.50 if start is not None else None


def openrouter_spend(*, consumer: "str | None" = None, since: "float | None" = None,
                     readonly: bool = False) -> float:
    since = run_start(readonly=readonly) if since is None else since
    sql = "SELECT COALESCE(SUM(cost_usd), 0) FROM calls WHERE route=? AND ts>=?"
    params: list = [OPENROUTER, since]
    if consumer:
        sql += " AND consumer=?"
        params.append(consumer)
    with _db(readonly) as con:
        return float(con.execute(sql, params).fetchone()[0])


def openrouter_remaining() -> float:
    """min(cap - tonight's ledger spend, what the key endpoint says is left).
    Unknown on both counts = 0: no fallback spend on a guess."""
    cap = openrouter_cap_usd()
    key_left = openrouter_key_remaining()
    if cap is None and key_left is None:
        return 0.0
    ledger_left = cap - openrouter_spend() if cap is not None else math.inf
    return max(0.0, min(ledger_left, key_left if key_left is not None else math.inf))


def available_usd(consumer: str) -> float:
    """OpenRouter dollars `consumer` may spend now: what is left, minus the
    unspent reserves of every consumer ahead of it in OR_PRIORITY."""
    left = openrouter_remaining()
    rank = OR_PRIORITY.index(consumer) if consumer in OR_PRIORITY else len(OR_PRIORITY)
    held = 0.0
    for higher in OR_PRIORITY[:rank]:
        reserve = RESERVE_USD.get(higher, 0.0)
        if higher == SELF_SOLVE and time.time() >= _self_solve_reserve_until():
            reserve = 0.0
        if reserve:
            held += max(0.0, reserve - openrouter_spend(consumer=higher))
    return max(0.0, left - held)


def choose_route(consumer: str, *, est_cost_usd: float, vertex_patience_expired: bool) -> str:
    """Vertex unless the caller's patience on it has run out AND its share of
    the OpenRouter budget covers this call. Out of budget means keep waiting
    on Vertex, never fail."""
    if vertex_patience_expired and available_usd(consumer) >= est_cost_usd:
        return OPENROUTER
    return VERTEX


# ─────────────────────────── seed reviewer (§5.2) ───────────────────────────

def seed_patience_s(deadline_ts: float, remaining_problems: int,
                    projected_finish_ts: "float | None" = None) -> float:
    """P_seed = clamp((deadline - projected_finish) / remaining, 2 min, 10 min):
    the slack before the deadline, spread over the problems still to do."""
    finish = time.time() if projected_finish_ts is None else projected_finish_ts
    per = (deadline_ts - finish) / max(remaining_problems, 1)
    return min(P_SEED_MAX_S, max(P_SEED_MIN_S, per))


def set_waiting(consumer: str, waiting: bool, *, since: "float | None" = None,
                item_key: str = "", waited_s: "float | None" = None) -> None:
    """The reviewer's open Vertex wait, which the PRM Vertex lane yields to.
    The closing snapshot (waiting=False) carries how long it lasted."""
    record_snapshot(f"{consumer}:wait", {"waiting": waiting, "since": since, "item_key": item_key,
                                         "waited_s": waited_s})


class LaneHold:
    """§5.1: while the seed reviewer has an open Vertex wait (a `waiting`
    snapshot under WAIT_FRESH_S old), the PRM Vertex lane admits no new calls.
    It holds for at most LANE_HOLD_MAX_S at a time, then admits for
    LANE_HOLD_COOLDOWN_S before it may hold again. In-flight calls are
    untouched. Thread-safe; the ledger is read at most every 10 s."""

    def __init__(self, consumer: str = SEED_REVIEWER):
        self._key = f"{consumer}:wait"
        self._lock = threading.Lock()
        self._checked = 0.0
        self._seed_waiting = False
        self._hold_until = 0.0
        self._cooldown_until = 0.0

    def active(self) -> bool:
        now = time.time()
        with self._lock:
            if now - self._checked >= 10.0:
                self._checked = now
                try:
                    snap = latest_snapshot(self._key)
                except Exception:
                    snap = None
                self._seed_waiting = bool(snap and snap[1].get("waiting")
                                          and now - snap[0] < WAIT_FRESH_S)
            if now < self._hold_until:
                return self._seed_waiting
            if self._seed_waiting and now >= self._cooldown_until:
                self._hold_until = now + LANE_HOLD_MAX_S
                self._cooldown_until = self._hold_until + LANE_HOLD_COOLDOWN_S
                return True
            return False


# ─────────────────────────── PRM controller (§5.3) ───────────────────────────

@dataclass
class LaneDecision:
    target_o: int
    r_need: float
    r_v: float
    budget_usd: float
    budget_n: int
    t_left_h: float
    escalate: bool
    shortfall_usd: float


def lane_target(consumer: str, *, remaining: int, in_flight_o: int, deadline_ts: float,
                cost_usd: float, per_o_per_h: "float | None" = None, max_o: int = MAX_O,
                r_v: "float | None" = None, budget_usd: "float | None" = None,
                now: "float | None" = None) -> LaneDecision:
    """One controller tick. `remaining` = queued + in flight; `cost_usd` = one
    item on OpenRouter.

        T_left   = deadline - now - TAIL
        r_need   = 1.15 * R / T_left
        target_o = 0 if r_v >= r_need else min(max_o, ceil((r_need - r_v) / per_o))
        target_o = min(target_o, budget_n - in_flight_o)
    """
    now = time.time() if now is None else now
    per_o = PER_O_PER_H.get(consumer, 40.0) if per_o_per_h is None else per_o_per_h
    t_left_h = max(deadline_ts - now - TAIL_S, 60.0) / 3600.0
    r_need = SAFETY * remaining / t_left_h
    r_v = vertex_rate(consumer) if r_v is None else r_v
    budget_usd = available_usd(consumer) if budget_usd is None else budget_usd
    budget_n = int(budget_usd // cost_usd) if cost_usd > 0 else max_o

    target = 0 if r_v >= r_need else min(max_o, math.ceil((r_need - r_v) / per_o))
    target = max(0, min(target, budget_n - in_flight_o))

    # Items Vertex will not reach by the deadline, priced; less what is on hand.
    from_o = max(0.0, remaining - r_v * t_left_h)
    shortfall = max(0.0, from_o * cost_usd - budget_usd)
    escalate = (r_v + max_o * per_o < r_need) or (budget_n <= 0 and r_v < r_need)
    return LaneDecision(target, r_need, r_v, budget_usd, budget_n, t_left_h, escalate, shortfall)


class LaneSizer:
    """Hysteresis on the OpenRouter lane size: scale up only after UP_TICKS
    consecutive ticks ask for more, down only after DOWN_TICKS ask for less.
    The budget ceiling is not subject to hysteresis -- see clamp()."""

    def __init__(self, up_ticks: int = UP_TICKS, down_ticks: int = DOWN_TICKS):
        self.current = 0
        self._up_ticks, self._down_ticks = up_ticks, down_ticks
        self._up = self._down = 0

    def update(self, target: int) -> "tuple[int, int]":
        """-> (previous, current)."""
        prev = self.current
        if target > self.current:
            self._up, self._down = self._up + 1, 0
            if self._up >= self._up_ticks:
                self.current, self._up = target, 0
        elif target < self.current:
            self._down, self._up = self._down + 1, 0
            if self._down >= self._down_ticks:
                self.current, self._down = target, 0
        else:
            self._up = self._down = 0
        return prev, self.current

    def clamp(self, ceiling: int) -> None:
        self.current = max(0, min(self.current, ceiling))
