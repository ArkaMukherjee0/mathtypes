"""SQLite persistence for the production orchestrator + GUI.

One file, five tables. This is what makes crash recovery and the review
queue possible: the orchestrator writes state transitions here as they
happen (not just at the end of a problem), so a killed process resumes
exactly where it left off — same pattern as
mathtypes_v0.2.0/annotations_tool/storage.py's fsync-before-record
durability, and the compute_resume_state scan-on-disk-artifacts approach in
eval/jee-adv-evals/jee_eval_runner.py:647-737, but backed by a real DB
instead of directory scanning since we also need live GUI queries.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from . import config


def _book_clause(books: Sequence[str] | None) -> tuple[list[str], list[Any]]:
    """(where-fragments, params) restricting a `problems` query to a session's
    exam families. `books` is a small fixed tuple from config.SessionSpec, never
    user input, but it is still parameterised rather than interpolated.

    None means unscoped — that is the pre-split behaviour every existing caller
    relies on, so it stays the default everywhere."""
    if not books:
        return [], []
    placeholders = ",".join("?" for _ in books)
    return [f"book IN ({placeholders})"], list(books)

SCHEMA = """
CREATE TABLE IF NOT EXISTS problems (
    problem_id TEXT PRIMARY KEY,
    book TEXT, chapter TEXT, topic TEXT, image_path TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',
    attempt_count INTEGER NOT NULL DEFAULT 0,
    registry_generation_at_start INTEGER,
    messages_json TEXT,              -- full running conversation, the "same chat window" semantic
    latest_annotation_json TEXT,
    latest_verify_report_json TEXT,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
-- Every session's queue query filters on book and status and orders by
-- created_at (next_pending_problem) or checks status alone
-- (has_awaiting_human). With five workers polling, this turns each of those
-- into an index seek instead of a scan of the whole problems table.
CREATE INDEX IF NOT EXISTS idx_problems_book_status ON problems(book, status, created_at);

CREATE TABLE IF NOT EXISTS llm_calls (
    call_id TEXT PRIMARY KEY,
    problem_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    model_slug TEXT NOT NULL,
    attempt INTEGER,
    ok INTEGER NOT NULL,
    prompt_tokens INTEGER, completion_tokens INTEGER,
    cost_usd REAL, litellm_cost_usd REAL, latency_s REAL,
    error TEXT,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_problem ON llm_calls(problem_id);
CREATE INDEX IF NOT EXISTS idx_llm_calls_ts ON llm_calls(ts);

CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem_id TEXT NOT NULL,
    kind TEXT NOT NULL,              -- 'type' | 'theorem'
    proposal_id TEXT NOT NULL,       -- the type id / theorem_id proposed
    payload_json TEXT NOT NULL,
    justification TEXT,
    status TEXT NOT NULL DEFAULT 'PENDING',  -- PENDING -> HUMAN_ACCEPTED/HUMAN_REJECTED (or AUTO_* in auto mode) -> MERGED/STAGED_FOR_ENGINEERING
    human_feedback TEXT,
    llm_reviewer_slug TEXT,
    llm_review_rationale TEXT,
    llm_review_decision TEXT,        -- the LLM's ACCEPT/ACCEPT_WITH_CHANGES/REJECT opinion — advisory, never touches `status`
    llm_amended_proposal_json TEXT,  -- set only on ACCEPT_WITH_CHANGES; apply_proposal_amendment() copies it into payload_json
    duplicate_warning TEXT,
    created_at REAL NOT NULL,
    decided_at REAL
);
CREATE INDEX IF NOT EXISTS idx_proposals_problem ON proposals(problem_id);
CREATE INDEX IF NOT EXISTS idx_proposals_status ON proposals(status);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem_id TEXT,
    kind TEXT NOT NULL,
    detail_json TEXT,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS registry_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    generation INTEGER NOT NULL,
    problem_id TEXT,
    types_added_json TEXT,
    theorems_added_json TEXT,
    ts REAL NOT NULL
);
"""


# Columns added after the initial schema shipped. CREATE TABLE IF NOT EXISTS
# doesn't retrofit existing databases, so these run as best-effort ALTER TABLE
# on every startup — cheap, and sqlite3.OperationalError ("duplicate column")
# is the expected/ignored outcome once a column already exists.
_MIGRATIONS = [
    "ALTER TABLE problems ADD COLUMN latest_review_json TEXT",
    "ALTER TABLE problems ADD COLUMN latest_review_reviewer_slug TEXT",
    "ALTER TABLE problems ADD COLUMN latest_review_at REAL",
    "ALTER TABLE proposals ADD COLUMN llm_review_decision TEXT",
    "ALTER TABLE proposals ADD COLUMN llm_amended_proposal_json TEXT",
    # Training-corpus problems crop the official worked solution to a second
    # image. Without it persisted here, _problem_from_row rebuilds the
    # Problem without it and every production annotate/review call silently
    # drops the solution the annotator is supposed to be transcribing.
    "ALTER TABLE problems ADD COLUMN solution_image_path TEXT",
    # Who made the accept/reject call: 'human', or the reviewer model's slug
    # when auto mode decided it. status alone can't carry this past commit —
    # both paths end at MERGED/STAGED_FOR_ENGINEERING.
    "ALTER TABLE proposals ADD COLUMN decided_by TEXT",
    # Per-exam split: five registries each bump their own registry_generation,
    # so a growth series pooled across all of them is meaningless. Rows written
    # before the split are left NULL and attributed to jee_advanced, which is
    # what the single shared registry became — see registry_growth_series.
    "ALTER TABLE registry_log ADD COLUMN session TEXT",
    # Lets the SSE stream be demultiplexed per session panel. NULL on
    # problem-scoped events, which the GUI attributes via the problem's book.
    "ALTER TABLE events ADD COLUMN session TEXT",
    # Which serving route answered: a model can be called through more than one
    # (config.EXPLICIT_ROUTES). NULL on older rows = the registered route.
    "ALTER TABLE llm_calls ADD COLUMN litellm_id TEXT",
]


class Store:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or config.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Guards every use of self._conn. Python's sqlite3 module is NOT
        # safe for concurrent statement execution on one Connection from
        # multiple threads, even with check_same_thread=False (that flag
        # only lifts the same-thread requirement — it adds no locking of
        # its own). This process genuinely has concurrent access: FastAPI
        # runs sync endpoints in a thread pool, so multiple HTTP requests
        # (worse with several browser tabs open, as happened here) can call
        # into _store from different threads at the same instant, plus the
        # pilot worker thread doing the same independently. Confirmed by
        # reproducing it directly: 8 threads hammering list_problems/
        # log_event concurrently raised sqlite3.InterfaceError ("bad
        # parameter or other API misuse") within a few hundred calls. WAL
        # mode (below) fixes lock-wait stalls but does nothing for this —
        # it's a Python/C-API thread-safety issue, not a SQLite file-lock
        # one. This lock serializes all access process-wide, which
        # eliminates the concurrent-misuse case entirely; each cursor()
        # block is a few fast local statements, so the added serialization
        # is not a meaningful cost for this workload.
        self._db_lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        # WAL mode lets readers proceed concurrently with a writer instead of
        # blocking on SQLite's default rollback-journal exclusive lock. This
        # process has real concurrent access: the pilot worker thread writes
        # occasionally while up to 3 independent 4-5s poll loops (dashboard,
        # queue, pilot status) read constantly. Without WAL, a write from the
        # worker can stall a poll behind SQLite's lock for the full `timeout`
        # above, and enough of those piling up reads as the server going
        # unresponsive even though the worker thread itself never stopped —
        # confirmed happening in practice (ledger.jsonl kept advancing while
        # /api/pilot/estimate hung indefinitely in the browser).
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        for stmt in _MIGRATIONS:
            try:
                self._conn.execute(stmt)
            except sqlite3.OperationalError:
                pass  # column already exists
        self._conn.commit()
        self._repair_pre_fix_llm_review_status()

    def _repair_pre_fix_llm_review_status(self) -> None:
        """One-time, idempotent repair for rows written by the old
        set_llm_review, which wrote the LLM's ACCEPT/REJECT decision
        directly into `status` — a valid human-decision status is never
        literally 'ACCEPT'/'REJECT' (those are PENDING, HUMAN_ACCEPTED,
        HUMAN_REJECTED, MERGED, STAGED_FOR_ENGINEERING), so any row in that
        state is unambiguously a pre-fix artifact: the LLM's opinion got
        stuck where the human's decision belongs, and the proposal silently
        vanished from the review screen's PENDING-only list before a human
        ever acted on it. Restores it to PENDING and preserves the opinion
        (already sitting in llm_review_rationale, uncorrupted) in the new
        llm_review_decision column instead. Safe to run every startup: once
        repaired, status is 'PENDING' and no longer matches."""
        with self.cursor() as cur:
            cur.execute(
                "UPDATE proposals SET llm_review_decision=status, status='PENDING' "
                "WHERE status IN ('ACCEPT', 'REJECT') AND llm_review_decision IS NULL"
            )
            if cur.rowcount:
                print(f"[store] repaired {cur.rowcount} proposal(s) stuck by the pre-fix "
                      f"set_llm_review status bug — restored to PENDING.")

    @contextmanager
    def cursor(self) -> Iterator[sqlite3.Cursor]:
        with self._db_lock:
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    # ---- problems ----

    def upsert_problem_start(self, problem_id: str, book: str, chapter: str, topic: str,
                              image_path: str, registry_generation: int,
                              solution_image_path: str | None = None) -> None:
        now = time.time()
        with self.cursor() as cur:
            cur.execute(
                """INSERT INTO problems (problem_id, book, chapter, topic, image_path,
                       solution_image_path, status, attempt_count,
                       registry_generation_at_start, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'PENDING', 0, ?, ?, ?)
                   ON CONFLICT(problem_id) DO NOTHING""",
                (problem_id, book, chapter, topic, image_path, solution_image_path,
                 registry_generation, now, now),
            )

    def set_status(self, problem_id: str, status: str, *, error: str | None = None) -> None:
        with self.cursor() as cur:
            cur.execute(
                "UPDATE problems SET status=?, error=?, updated_at=? WHERE problem_id=?",
                (status, error, time.time(), problem_id),
            )
        self.log_event(problem_id, "status_change", {"status": status, "error": error})

    def revert_to_decision_point(self, problem_id: str) -> int:
        """Best-effort revert for 'the correction after my decision went
        badly, let me redecide' — NOT a true point-in-time snapshot restore.
        No conversation/annotation version history is kept (every attempt
        overwrites messages_json/latest_annotation_json in place), so the
        current annotation and conversation stay whatever the failed resume
        last produced — which is usually a superset of the pre-decision work
        rather than a regression, not a loss. What IS restored: any
        HUMAN_ACCEPTED/HUMAN_REJECTED proposals go back to PENDING —
        human_feedback and the LLM reviewer's opinion (llm_review_decision/
        llm_review_rationale) are untouched, so "Use this as my feedback"
        and the human's own typed feedback are both exactly as they were —
        and the problem returns to AWAITING_HUMAN so a fresh decision can be
        submitted, this time under whatever correction budget/logic is
        current. Auto-mode decisions (AUTO_ACCEPTED/AUTO_REJECTED) revert the
        same way — taking a problem auto mode decided and handing it back to
        a human is exactly this operation. Returns the number of proposals
        reverted."""
        with self.cursor() as cur:
            cur.execute(
                "UPDATE proposals SET status='PENDING' WHERE problem_id=? "
                "AND status IN ('HUMAN_ACCEPTED', 'HUMAN_REJECTED', 'AUTO_ACCEPTED', 'AUTO_REJECTED')",
                (problem_id,),
            )
            n = cur.rowcount
            cur.execute(
                "UPDATE problems SET status='AWAITING_HUMAN', error=NULL, updated_at=? WHERE problem_id=?",
                (time.time(), problem_id),
            )
        self.log_event(problem_id, "revert_to_decision_point", {"proposals_reverted": n})
        return n

    def reset_problem(self, problem_id: str, registry_generation: int) -> None:
        """Puts a problem back to PENDING with a clean slate — clears the
        conversation, latest annotation/verify report, attempt count, and
        error, and drops any proposal rows left over from the previous
        attempt (a fresh run will produce its own if it proposes anything;
        stale ones would otherwise linger in the review UI). Does NOT touch
        llm_calls — the cost ledger stays a complete record of every attempt,
        re-runs included, which is what the dashboard's cost totals expect.
        `registry_generation` should be the CURRENT generation at reset time,
        not the original one, since a re-run is usually meant to reflect any
        registry changes since the last attempt.

        Deliberately does NOT touch `created_at`. next_pending_problem()
        orders by it, so stamping it with `now` sent every retried problem to
        the very back of the queue — behind every problem that had never been
        attempted. A rerun would then appear to do nothing for hours while the
        worker chewed through the backlog, which is the opposite of what
        asking for a rerun means. Keeping the original value restores the
        problem to its original place in the ordering, so it runs next."""
        now = time.time()
        with self.cursor() as cur:
            cur.execute(
                """UPDATE problems SET status='PENDING', attempt_count=0, error=NULL,
                       messages_json=NULL, latest_annotation_json=NULL,
                       latest_verify_report_json=NULL, registry_generation_at_start=?,
                       updated_at=?
                   WHERE problem_id=?""",
                (registry_generation, now, problem_id),
            )
            cur.execute("DELETE FROM proposals WHERE problem_id=?", (problem_id,))
        self.log_event(problem_id, "reset", {})

    def bump_attempt(self, problem_id: str) -> int:
        with self.cursor() as cur:
            cur.execute("UPDATE problems SET attempt_count = attempt_count + 1, updated_at=? WHERE problem_id=?",
                        (time.time(), problem_id))
            cur.execute("SELECT attempt_count FROM problems WHERE problem_id=?", (problem_id,))
            row = cur.fetchone()
            return row["attempt_count"] if row else 0

    def save_conversation(self, problem_id: str, messages: list[dict]) -> None:
        with self.cursor() as cur:
            cur.execute("UPDATE problems SET messages_json=?, updated_at=? WHERE problem_id=?",
                        (json.dumps(messages), time.time(), problem_id))

    def load_conversation(self, problem_id: str) -> list[dict]:
        row = self.get_problem(problem_id)
        if row and row["messages_json"]:
            return json.loads(row["messages_json"])
        return []

    def save_latest_annotation(self, problem_id: str, annotation: dict, verify_report: dict) -> None:
        with self.cursor() as cur:
            cur.execute(
                "UPDATE problems SET latest_annotation_json=?, latest_verify_report_json=?, updated_at=? WHERE problem_id=?",
                (json.dumps(annotation), json.dumps(verify_report), time.time(), problem_id),
            )

    def get_problem(self, problem_id: str) -> Optional[sqlite3.Row]:
        with self.cursor() as cur:
            cur.execute("SELECT * FROM problems WHERE problem_id=?", (problem_id,))
            return cur.fetchone()

    def list_problems(self, status: str | None = None, limit: int = 500,
                      books: Sequence[str] | None = None) -> list[sqlite3.Row]:
        where, params = _book_clause(books)
        if status:
            where.append("status=?")
            params.append(status)
        sql = "SELECT * FROM problems"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    def next_pending_problem(self, books: Sequence[str] | None = None) -> Optional[sqlite3.Row]:
        """`books` scopes the queue to one session's exam families. Without it
        every session would race for the same head-of-queue row and annotate
        another exam's problem against its own registry."""
        where, params = _book_clause(books)
        where.append("status='PENDING'")
        with self.cursor() as cur:
            cur.execute(
                "SELECT * FROM problems WHERE " + " AND ".join(where)
                + " ORDER BY created_at ASC LIMIT 1", params)
            return cur.fetchone()

    def all_known_problem_ids(self) -> set[str]:
        with self.cursor() as cur:
            cur.execute("SELECT problem_id FROM problems")
            return {r["problem_id"] for r in cur.fetchall()}

    def has_awaiting_human(self, books: Sequence[str] | None = None) -> bool:
        """Scoped for the same reason as next_pending_problem, but the stakes
        are higher: this is the strict-serial gate in
        orchestrator.process_next. Unscoped, one JEE problem parked for human
        review would halt all five sessions."""
        where, params = _book_clause(books)
        where.append("status='AWAITING_HUMAN'")
        with self.cursor() as cur:
            cur.execute("SELECT 1 FROM problems WHERE " + " AND ".join(where) + " LIMIT 1", params)
            return cur.fetchone() is not None

    def status_counts(self, books: Sequence[str] | None = None) -> dict[str, int]:
        """Counted in SQL. The dashboard previously pulled up to 5000 full rows
        — including messages_json, the entire running conversation — and
        counted them in Python on every 5s poll. That was tolerable for one
        panel and is not for five."""
        where, params = _book_clause(books)
        sql = "SELECT status, COUNT(*) n FROM problems"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " GROUP BY status"
        with self.cursor() as cur:
            cur.execute(sql, params)
            return {r["status"]: r["n"] for r in cur.fetchall()}

    # ---- llm calls ----

    def log_llm_call(self, record: dict) -> None:
        with self.cursor() as cur:
            cur.execute(
                """INSERT OR REPLACE INTO llm_calls
                   (call_id, problem_id, stage, model_slug, attempt, ok, prompt_tokens,
                    completion_tokens, cost_usd, litellm_cost_usd, latency_s, error, ts, litellm_id)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (record["call_id"], record.get("problem_id", ""), record["stage"], record["model_slug"],
                 record.get("attempt"), int(record["ok"]), record.get("prompt_tokens", 0),
                 record.get("completion_tokens", 0), record.get("cost_usd", 0.0),
                 record.get("litellm_cost_usd"), record.get("latency_s", 0.0), record.get("error"),
                 record.get("ts", time.time()), record.get("litellm_id")),
            )

    def cost_summary(self, books: Sequence[str] | None = None) -> dict:
        """`books` scopes spend to one session by joining through
        problems.book. llm_calls has no book column of its own; the join is
        cheap (hundreds of rows, indexed on problem_id) and avoids a migration
        that would leave historical rows untagged anyway."""
        if books:
            placeholders = ",".join("?" for _ in books)
            src = ("llm_calls l JOIN problems p ON p.problem_id = l.problem_id "
                   f"WHERE l.ok=1 AND p.book IN ({placeholders})")
            params: list[Any] = list(books)
        else:
            src, params = "llm_calls l WHERE l.ok=1", []
        with self.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) n, COALESCE(SUM(l.cost_usd),0) total, "
                        f"COALESCE(AVG(l.cost_usd),0) avg_call FROM {src}", params)
            row = cur.fetchone()
            cur.execute(f"SELECT l.model_slug, COUNT(*) n, COALESCE(SUM(l.cost_usd),0) total "
                        f"FROM {src} GROUP BY l.model_slug", params)
            by_model = {r["model_slug"]: {"calls": r["n"], "cost_usd": r["total"]} for r in cur.fetchall()}
            cur.execute(f"SELECT l.stage, COUNT(*) n, COALESCE(SUM(l.cost_usd),0) total "
                        f"FROM {src} GROUP BY l.stage", params)
            by_stage = {r["stage"]: {"calls": r["n"], "cost_usd": r["total"]} for r in cur.fetchall()}
        return {"total_calls": row["n"], "total_cost_usd": row["total"],
                "avg_cost_per_call": row["avg_call"], "by_model": by_model, "by_stage": by_stage}

    # ---- proposals ----

    def add_proposal(self, problem_id: str, kind: str, proposal_id: str, payload: dict,
                      justification: str = "", duplicate_warning: str = "") -> int:
        with self.cursor() as cur:
            cur.execute(
                """INSERT INTO proposals (problem_id, kind, proposal_id, payload_json,
                       justification, duplicate_warning, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (problem_id, kind, proposal_id, json.dumps(payload), justification,
                 duplicate_warning, time.time()),
            )
            return cur.lastrowid

    def set_llm_opinion(self, proposal_row_id: int, reviewer_slug: str, decision: str, rationale: str,
                         amended_proposal: dict | None = None) -> None:
        """Records the LLM reviewer's OPINION only — deliberately does not
        touch `status`. `status` is the human decision lifecycle (PENDING ->
        HUMAN_ACCEPTED/HUMAN_REJECTED -> MERGED/STAGED_FOR_ENGINEERING); the
        LLM's verdict is advisory context for that decision, not a
        replacement for it. The predecessor of this method (set_llm_review)
        wrote `decision` into `status` directly, which was correct under the
        old automatic-gate design (the LLM's REJECT WAS the terminal
        outcome) but is wrong under the human-initiated-review design: a
        proposal a human requested a review on would flip out of PENDING
        and silently disappear from the review screen's proposals list
        before the human ever got to act on it."""
        with self.cursor() as cur:
            cur.execute(
                "UPDATE proposals SET llm_reviewer_slug=?, llm_review_rationale=?, "
                "llm_review_decision=?, llm_amended_proposal_json=? WHERE id=?",
                (reviewer_slug, rationale, decision,
                 json.dumps(amended_proposal) if amended_proposal is not None else None,
                 proposal_row_id),
            )

    def apply_proposal_amendment(self, proposal_row_id: int) -> bool:
        """Replaces payload_json with the reviewer's amended_proposal — the
        human-triggered action after an ACCEPT_WITH_CHANGES verdict.
        Returns False if there's no amendment to apply."""
        with self.cursor() as cur:
            cur.execute("SELECT llm_amended_proposal_json FROM proposals WHERE id=?", (proposal_row_id,))
            row = cur.fetchone()
            if row is None or not row["llm_amended_proposal_json"]:
                return False
            cur.execute("UPDATE proposals SET payload_json=? WHERE id=?",
                        (row["llm_amended_proposal_json"], proposal_row_id))
            return True

    def set_human_review(self, proposal_row_id: int, decision: str, feedback: str,
                          decided_by: str = "human") -> None:
        """`decision` is the terminal status string (HUMAN_ACCEPTED/
        HUMAN_REJECTED, or AUTO_ACCEPTED/AUTO_REJECTED when auto mode decided
        it). `decided_by` records the actor — 'human' or the reviewer model's
        slug — and is what survives the later transition to MERGED."""
        with self.cursor() as cur:
            cur.execute(
                "UPDATE proposals SET status=?, human_feedback=?, decided_at=?, decided_by=? WHERE id=?",
                (decision, feedback, time.time(), decided_by, proposal_row_id),
            )

    def finalize_proposal_status(self, proposal_row_id: int, status: str) -> None:
        """Post-commit status transition — HUMAN_ACCEPTED -> MERGED or
        STAGED_FOR_ENGINEERING, so the audit trail shows what actually
        happened to an accepted proposal, not just that it was accepted."""
        with self.cursor() as cur:
            cur.execute("UPDATE proposals SET status=? WHERE id=?", (status, proposal_row_id))

    # ---- on-demand LLM review (human-initiated, optional — see orchestrator.request_review) ----

    def save_latest_review(self, problem_id: str, reviewer_slug: str, review: dict | None) -> None:
        with self.cursor() as cur:
            cur.execute(
                "UPDATE problems SET latest_review_json=?, latest_review_reviewer_slug=?, "
                "latest_review_at=? WHERE problem_id=?",
                (json.dumps(review) if review is not None else None, reviewer_slug, time.time(), problem_id),
            )

    def proposals_for_problem(self, problem_id: str) -> list[sqlite3.Row]:
        with self.cursor() as cur:
            cur.execute("SELECT * FROM proposals WHERE problem_id=? ORDER BY id", (problem_id,))
            return cur.fetchall()

    def pending_proposal_count(self, problem_id: str) -> int:
        with self.cursor() as cur:
            cur.execute("SELECT COUNT(*) n FROM proposals WHERE problem_id=? AND status='PENDING'",
                        (problem_id,))
            return cur.fetchone()["n"]

    # ---- events (SSE feed source) ----

    def log_event(self, problem_id: str | None, kind: str, detail: dict,
                  session: str | None = None) -> None:
        """`session` tags run_started/run_stopped/status_change so the SSE
        stream can be demultiplexed per session panel — five sessions sharing
        one event stream is otherwise unreadable. Problem-scoped events can
        leave it None and be attributed via the problem's book."""
        with self.cursor() as cur:
            cur.execute(
                "INSERT INTO events (problem_id, kind, detail_json, ts, session) VALUES (?,?,?,?,?)",
                (problem_id, kind, json.dumps(detail), time.time(), session))

    def events_since(self, event_id: int, limit: int = 200) -> list[sqlite3.Row]:
        with self.cursor() as cur:
            cur.execute("SELECT * FROM events WHERE id > ? ORDER BY id ASC LIMIT ?", (event_id, limit))
            return cur.fetchall()

    def log_registry_merge(self, generation: int, problem_id: str, types_added: list[str],
                            theorems_added: list[str], session: str | None = None) -> None:
        with self.cursor() as cur:
            cur.execute(
                "INSERT INTO registry_log (generation, problem_id, types_added_json, "
                "theorems_added_json, ts, session) VALUES (?,?,?,?,?,?)",
                (generation, problem_id, json.dumps(types_added), json.dumps(theorems_added),
                 time.time(), session),
            )

    def registry_growth_series(self, session: str | None = None) -> list[dict]:
        """Untagged rows predate the per-exam split and all belong to the
        single shared registry that became JEE Advanced's, so they are returned
        for that session and withheld from the other four — otherwise every new
        session would appear to start life with 63 generations of history."""
        sql = ("SELECT generation, ts, types_added_json, theorems_added_json, session "
               "FROM registry_log")
        params: list[Any] = []
        if session:
            if session == config.DEFAULT_SESSION_KEY:
                sql += " WHERE session IS NULL OR session=?"
            else:
                sql += " WHERE session=?"
            params.append(session)
        sql += " ORDER BY ts ASC"
        with self.cursor() as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
