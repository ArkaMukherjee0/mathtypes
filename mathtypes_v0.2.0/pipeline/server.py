"""FastAPI console: telemetry dashboard, review queue, and the accept/reject
gate that unblocks the strict-serial orchestrator.

Run: python -m pipeline.server   (from mathtypes_v0.2.0/), then open one of
the two URLs it prints — localhost, or the LAN one for phone/laptop access
from elsewhere on the same network. No auth on either.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, orchestrator, registry_io, store as store_mod, validate

app = FastAPI(title="MathTypes Console")

_PROCESS_STARTED_AT = time.time()

# Every file whose behavior actually matters for what an LLM call costs and
# does. Edited backend code only takes effect on process restart (reload=False
# in main()) — static files are re-read from disk every request so the GUI
# updates instantly, which made a stale backend process invisible twice in a
# row, the second time burning real API spend on pre-fix logic. This is
# computed fresh on every /api/dashboard poll so a mid-session edit shows up
# within seconds instead of requiring the user to remember or guess.
_WATCHED_CODE_FILES = [
    Path(__file__).resolve().parent / name
    for name in ("orchestrator.py", "config.py", "llm.py", "verify_runner.py",
                  "validate.py", "registry_io.py", "verifier.py", "store.py", "server.py")
] + sorted((Path(__file__).resolve().parent / "prompts").glob("*.md"))


def _code_staleness() -> dict:
    changed = []
    latest = _PROCESS_STARTED_AT
    for f in _WATCHED_CODE_FILES:
        try:
            mtime = f.stat().st_mtime
        except OSError:
            continue
        latest = max(latest, mtime)
        if mtime > _PROCESS_STARTED_AT:
            changed.append(f.name)
    return {"stale": bool(changed), "changed_files": sorted(set(changed)),
            "process_started_at": _PROCESS_STARTED_AT, "latest_code_mtime": latest}


_store = store_mod.Store()

# One record per exam family, each independently start/stoppable and each
# bound to its own registry file via config.SESSIONS. They share this process,
# this Store (whose _db_lock already serializes all SQLite access) and this
# lock; what they do NOT share is a queue, a registry, or a run flag.
#
# Before the per-exam split this was a single `_state` dict — one annotator,
# one running flag, one worker thread for everything. The unscoped /api/run/*
# routes below still drive exactly one of these records (jee_advanced), which
# is what makes them keep working unchanged.
_state_lock = threading.Lock()


def _new_session_state(key: str) -> dict:
    return {
        "key": key,
        "annotator_slug": config.PRODUCTION_ANNOTATOR_SLUG,
        "reviewer_slug": config.PRODUCTION_REVIEWER_SLUG,
        # Live-adjustable annotate/correct/regenerate token cap — defaults to
        # config.py's static value but can be turned down from the GUI (e.g.
        # when OpenRouter balance is low) without editing code or restarting.
        "max_tokens": config.MAX_TOKENS_BY_STAGE["annotate"],
        # Auto mode: no human gate at all — the reviewer's verdict becomes the
        # accept/reject decision (orchestrator.auto_advance). Off by default and
        # never persisted, so a server restart always comes back human-gated
        # rather than silently resuming autonomous spend.
        "auto_mode": False,
        "running": False,
        "worker_thread": None,
        "current_problem_id": None,
        "started_at": None,
    }


_sessions: dict[str, dict] = {key: _new_session_state(key) for key in config.SESSIONS}


def _session_state(key: str) -> dict:
    """Resolve a session key or 400. Unknown keys are a client bug, not
    something to silently paper over with the default — a typo'd key that
    quietly started JEE Advanced would be an expensive surprise."""
    if key not in _sessions:
        raise HTTPException(status_code=404,
                            detail=f"unknown session '{key}'; known: {sorted(_sessions)}")
    return _sessions[key]


def _build_orchestrator(session_key: str) -> orchestrator.ProductionOrchestrator:
    st = _session_state(session_key)
    with _state_lock:
        annotator = config.MODELS[st["annotator_slug"]]
        reviewer = config.MODELS[st["reviewer_slug"]]
        max_tokens = st["max_tokens"]
        auto_mode = st["auto_mode"]
    return orchestrator.ProductionOrchestrator(_store, annotator, reviewer, max_tokens=max_tokens,
                                                auto_mode=auto_mode,
                                                session=config.SESSIONS[session_key])


def _worker_loop(session_key: str):
    st = _sessions[session_key]
    try:
        while True:
            with _state_lock:
                if not st["running"]:
                    return
            orch = _build_orchestrator(session_key)
            problem_id = orch.process_next()
            with _state_lock:
                st["current_problem_id"] = problem_id
            if problem_id is None:
                time.sleep(2.0)
                continue
            # loop immediately to the next problem unless we just blocked on human review
    finally:
        # Without this, a worker killed by an unhandled exception leaves
        # running=True forever: the badge shows RUNNING, Start refuses as
        # "already running", and the session is wedged until a server restart.
        with _state_lock:
            st["running"] = False
            st["current_problem_id"] = None


# ───────────────────────── pilot: automated, no human gate, GUI-monitored ─────────────────────────
#
# The pilot has no accept/reject step anywhere — annotation and review cells
# run fully automatically (pilot/run_pilot.py never touches
# ProductionOrchestrator). What this section adds is visibility and a stop
# valve: a live grid of what's been produced, and pause/resume/stop, so a
# bug that surfaces mid-run (garbage annotations, a stuck model) can be
# caught before it burns through the rest of the budget. Disk — the same
# pilot/results/ files pilot/run_pilot.py already writes and reads — stays
# the single source of truth for what's done; this only adds transient
# in-memory state for what's RUNNING right now, which can't be read off
# disk since it isn't written until the cell finishes.

_pilot_lock = threading.Lock()
_pilot_state = {
    "control": "IDLE",        # IDLE | RUNNING | PAUSED | STOPPING | STOPPED | DONE
    "config": None,           # dict: n, annotators, reviewers, variant, reference_annotator, book, max_tokens, skip_reviews
    "current_cell": None,     # {"kind","annotator_slug","reviewer_slug","problem_id"} or None between cells
    "worker_thread": None,
    "started_at": None,
    "events": [],             # ring buffer, most-recent-first
    "recovered": False,       # this process never called /api/pilot/start itself — config was restored from disk
}
_PILOT_EVENTS_MAX = 200


def _pilot_save_active_run() -> None:
    config.PILOT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.save_json_atomic(config.PILOT_ACTIVE_RUN_PATH,
                             {"config": _pilot_state["config"], "started_at": _pilot_state["started_at"]})


def _pilot_clear_active_run() -> None:
    try:
        config.PILOT_ACTIVE_RUN_PATH.unlink()
    except FileNotFoundError:
        pass


def _pilot_load_active_run_on_startup() -> None:
    """Runs once at import time (process startup). A leftover active-run
    file means the last run was neither finished nor explicitly stopped —
    most likely the process was killed/restarted mid-run (a crash, or the
    deliberate restart needed to pick up a code change). Restores the
    config and parks control at PAUSED rather than auto-resuming: the cell
    results are already safe on disk regardless, but actually spending more
    money should still be an explicit click, same principle as pause/resume
    generally. See _pilot_worker/pilot_resume for the other half — resuming
    from this state has to actually start a new worker thread, since the
    one that was running died with the old process."""
    if not config.PILOT_ACTIVE_RUN_PATH.exists():
        return
    try:
        data = config.load_json(config.PILOT_ACTIVE_RUN_PATH)
    except Exception:
        return
    _pilot_state["config"] = data.get("config")
    _pilot_state["started_at"] = data.get("started_at")
    _pilot_state["control"] = "PAUSED"
    _pilot_state["recovered"] = True


_pilot_load_active_run_on_startup()


def _pilot_control() -> str:
    with _pilot_lock:
        return _pilot_state["control"]


def _pilot_log_event(event: dict) -> None:
    with _pilot_lock:
        _pilot_state["events"].insert(0, event)
        del _pilot_state["events"][_PILOT_EVENTS_MAX:]
    _store.log_event(None, "pilot_cell_done", event)  # rides the existing SSE stream too


def _pilot_wait_if_paused() -> None:
    while _pilot_control() == "PAUSED":
        time.sleep(1.0)


def _pilot_worker() -> None:
    from pilot import run_pilot  # local import: pilot/ is a sibling package, only importable once
    from pipeline import registry_io as _registry_io  # already imported at module scope; kept local for clarity

    with _pilot_lock:
        cfg = dict(_pilot_state["config"])
        _pilot_state["recovered"] = False  # this process is now actively driving the run, however it started

    problems = run_pilot.select_problems(cfg["n"], cfg.get("book"))
    problems_by_id = {p.id: p for p in problems}
    registry = _registry_io.load_registry()  # frozen for the whole run, same as the CLI pilot

    ann_cells, rev_cells = run_pilot.build_grid(
        problems, cfg["annotators"], cfg["reviewers"], cfg["variant"], cfg.get("reference_annotator"))
    to_run_ann = [c for c in ann_cells if not c.exists]
    to_run_rev = [] if cfg.get("skip_reviews") else [c for c in rev_cells if not c.exists]

    for cell in to_run_ann:
        _pilot_wait_if_paused()
        if _pilot_control() in ("STOPPING", "STOPPED"):
            break
        annotator_slug, problem_id = cell.key
        with _pilot_lock:
            _pilot_state["current_cell"] = {"kind": "annotation", "annotator_slug": annotator_slug,
                                             "problem_id": problem_id}
        run_pilot.run_annotation_cell(cell, problems_by_id[problem_id], registry, max_tokens=cfg.get("max_tokens"))
        data = config.load_json(cell.path) if cell.path.exists() else {}
        meta = data.get("_meta", {})
        _pilot_log_event({"kind": "annotation", "annotator_slug": annotator_slug, "problem_id": problem_id,
                           "status": "FLAGGED" if meta.get("flagged") else "DONE",
                           "cost_usd": meta.get("cost_usd", 0), "attempts": meta.get("attempts_used"),
                           "ts": time.time()})

    with _pilot_lock:
        _pilot_state["current_cell"] = None

    if _pilot_control() not in ("STOPPING", "STOPPED"):
        for cell in to_run_rev:
            _pilot_wait_if_paused()
            if _pilot_control() in ("STOPPING", "STOPPED"):
                break
            reviewer_slug, annotator_slug, problem_id = cell.key
            with _pilot_lock:
                _pilot_state["current_cell"] = {"kind": "review", "reviewer_slug": reviewer_slug,
                                                 "annotator_slug": annotator_slug, "problem_id": problem_id}
            run_pilot.run_review_cell(cell, registry, problems_by_id)
            data = config.load_json(cell.path) if cell.path.exists() else {}
            meta = data.get("_meta", {})
            _pilot_log_event({"kind": "review", "reviewer_slug": reviewer_slug, "annotator_slug": annotator_slug,
                               "problem_id": problem_id, "status": "DONE" if meta.get("ok") else "ERROR",
                               "cost_usd": meta.get("cost_usd", 0), "ts": time.time()})

    with _pilot_lock:
        _pilot_state["current_cell"] = None
        _pilot_state["control"] = "STOPPED" if _pilot_state["control"] in ("STOPPING", "STOPPED") else "DONE"
    _pilot_clear_active_run()  # naturally finished or explicitly stopped — nothing left to recover
    _store.log_event(None, "pilot_run_finished", {"control": _pilot_state["control"]})


class PilotConfigRequest(BaseModel):
    n: int = 30
    annotators: list[str]
    reviewers: list[str]
    variant: str = "crossed"
    reference_annotator: Optional[str] = None
    book: Optional[str] = None
    max_tokens: Optional[int] = None
    skip_reviews: bool = False


def _validate_pilot_config(req: PilotConfigRequest) -> None:
    for s in req.annotators + req.reviewers:
        if s not in config.MODELS:
            raise HTTPException(400, f"unknown model slug '{s}'")
    if req.variant not in ("crossed", "round_robin", "reference"):
        raise HTTPException(400, "variant must be crossed, round_robin, or reference")
    if req.variant == "reference" and not req.reference_annotator:
        raise HTTPException(400, "reference_annotator is required for variant=reference")


@app.post("/api/pilot/estimate")
def pilot_estimate(req: PilotConfigRequest):
    """Dry-run equivalent — no API calls, just the same cost math
    pilot/run_pilot.py's --dry-run prints, returned as data."""
    from pilot import run_pilot
    _validate_pilot_config(req)
    problems = run_pilot.select_problems(req.n, req.book)
    ann_cells, rev_cells = run_pilot.build_grid(
        problems, req.annotators, req.reviewers, req.variant, req.reference_annotator)
    to_run_ann = [c for c in ann_cells if not c.exists]
    to_run_rev = [] if req.skip_reviews else [c for c in rev_cells if not c.exists]
    est = run_pilot.compute_estimate(to_run_ann, to_run_rev)
    return {"n_problems_selected": len(problems), "n_problems_requested": req.n,
            "n_annotation_cells_total": len(ann_cells), "n_review_cells_total": len(rev_cells), **est}


@app.post("/api/pilot/start")
def pilot_start(req: PilotConfigRequest):
    _validate_pilot_config(req)
    with _pilot_lock:
        if _pilot_state["control"] in ("RUNNING", "PAUSED"):
            raise HTTPException(400, "a pilot run is already active — stop or resume it first")
        _pilot_state["config"] = req.model_dump()
        _pilot_state["control"] = "RUNNING"
        _pilot_state["started_at"] = time.time()
        _pilot_state["events"] = []
        _pilot_state["recovered"] = False
        t = threading.Thread(target=_pilot_worker, daemon=True)
        _pilot_state["worker_thread"] = t
        t.start()
    _pilot_save_active_run()
    _store.log_event(None, "pilot_run_started", req.model_dump())
    return {"ok": True}


@app.post("/api/pilot/pause")
def pilot_pause():
    with _pilot_lock:
        if _pilot_state["control"] == "RUNNING":
            _pilot_state["control"] = "PAUSED"
    return {"ok": True}


@app.post("/api/pilot/resume")
def pilot_resume():
    with _pilot_lock:
        if _pilot_state["control"] != "PAUSED":
            raise HTTPException(400, f"nothing paused to resume (control={_pilot_state['control']})")
        _pilot_state["control"] = "RUNNING"
        # A normal in-process pause just has the worker thread blocked in
        # _pilot_wait_if_paused, polling this flag — flipping it is enough.
        # A run RECOVERED from a server restart has no such thread (it died
        # with the old process); nothing is watching this flag unless a new
        # one is started here.
        t = _pilot_state["worker_thread"]
        if t is None or not t.is_alive():
            new_thread = threading.Thread(target=_pilot_worker, daemon=True)
            _pilot_state["worker_thread"] = new_thread
            new_thread.start()
    return {"ok": True}


@app.post("/api/pilot/stop")
def pilot_stop():
    with _pilot_lock:
        if _pilot_state["control"] not in ("RUNNING", "PAUSED"):
            return {"ok": True}
        t = _pilot_state["worker_thread"]
        if t is not None and t.is_alive():
            # Worker is running (or paused-and-blocked) in this process —
            # let it notice STOPPING and wind itself down/clean up normally.
            _pilot_state["control"] = "STOPPING"
        else:
            # Recovered-but-never-resumed: no thread is watching any flag,
            # so there's nothing to gracefully wait for. Stop immediately.
            _pilot_state["control"] = "STOPPED"
    if _pilot_state["control"] == "STOPPED":
        _pilot_clear_active_run()
    return {"ok": True}


@app.get("/api/pilot/status")
def pilot_status():
    from pilot import run_pilot
    with _pilot_lock:
        cfg = dict(_pilot_state["config"]) if _pilot_state["config"] else None
        control = _pilot_state["control"]
        current = _pilot_state["current_cell"]
        events = list(_pilot_state["events"][:50])
        started_at = _pilot_state["started_at"]
        recovered = _pilot_state["recovered"]

    if cfg is None:
        return {"control": "IDLE", "grid": None, "events": [], "current_cell": None, "recovered": False}

    problems = run_pilot.select_problems(cfg["n"], cfg.get("book"))
    ann_cells, rev_cells = run_pilot.build_grid(
        problems, cfg["annotators"], cfg["reviewers"], cfg["variant"], cfg.get("reference_annotator"))

    grid = []
    total_cost = 0.0
    n_done = 0
    for p in problems:
        row = {"problem_id": p.id, "chapter": p.chapter, "topic": p.topic, "cells": {}}
        for a in cfg["annotators"]:
            if current and current.get("kind") == "annotation" and current.get("annotator_slug") == a \
                    and current.get("problem_id") == p.id:
                row["cells"][a] = {"status": "RUNNING"}
                continue
            path = run_pilot.annotation_path(a, p.id)
            if path.exists():
                meta = config.load_json(path).get("_meta", {})
                status = "FLAGGED" if meta.get("flagged") else "DONE"
                cost = meta.get("cost_usd", 0) or 0
                row["cells"][a] = {"status": status, "cost_usd": cost, "attempts": meta.get("attempts_used")}
                total_cost += cost
                n_done += 1
            else:
                row["cells"][a] = {"status": "PENDING"}
        grid.append(row)

    rev_done = sum(1 for c in rev_cells if c.path.exists())

    return {
        "control": control, "config": cfg, "current_cell": current, "events": events, "started_at": started_at,
        "grid": grid, "annotators": cfg["annotators"], "recovered": recovered,
        "progress": {"n_done": n_done, "n_total": len(problems) * len(cfg["annotators"]),
                     "total_cost_usd": total_cost},
        "review_progress": {"n_done": rev_done, "n_total": len(rev_cells)},
    }


@app.get("/api/pilot/cell/{annotator_slug}/{problem_id}")
def pilot_cell_detail(annotator_slug: str, problem_id: str):
    from pilot import run_pilot
    path = run_pilot.annotation_path(annotator_slug, problem_id)
    if not path.exists():
        raise HTTPException(404, "not found")
    data = config.load_json(path)
    return {
        "annotation": data.get("annotation"), "verify_report": data.get("verify_report"),
        "justification": data.get("justification"), "meta": data.get("_meta"),
        "image_url": f"/api/preview_image/{problem_id}",
    }


class EnqueueRequest(BaseModel):
    book: Optional[str] = None
    limit: int = 50
    corpus: str = "books"                     # "books" | "training"
    papers: Optional[list[str]] = None        # training paper keys; None = config.PILOT_TRAINING_PAPERS


class RunConfigRequest(BaseModel):
    annotator_slug: str
    reviewer_slug: str
    max_tokens: Optional[int] = None
    auto_mode: Optional[bool] = None


class DecisionItem(BaseModel):
    proposal_row_id: int
    decision: str  # "accept" | "reject"
    feedback: str = ""


class DecideRequest(BaseModel):
    decisions: list[DecisionItem]


@app.get("/api/models")
def list_models():
    return [{"slug": m.slug, "display_name": m.display_name,
             "input_price_per_1m": m.input_price_per_1m,
             "output_price_per_1m": m.output_price_per_1m}
            for m in config.MODELS.values()]


@app.post("/api/session/{session_key}/configure")
def session_configure(session_key: str, req: RunConfigRequest):
    st = _session_state(session_key)
    if req.annotator_slug not in config.MODELS or req.reviewer_slug not in config.MODELS:
        raise HTTPException(400, "unknown model slug")
    if req.max_tokens is not None and req.max_tokens < 500:
        raise HTTPException(400, "max_tokens must be at least 500 — anything lower can't fit a valid JSON annotation")
    with _state_lock:
        st["annotator_slug"] = req.annotator_slug
        st["reviewer_slug"] = req.reviewer_slug
        if req.max_tokens is not None:
            st["max_tokens"] = req.max_tokens
        if req.auto_mode is not None:
            st["auto_mode"] = req.auto_mode
            auto_mode = req.auto_mode
        else:
            auto_mode = st["auto_mode"]
    if req.auto_mode is not None:
        _store.log_event(None, "auto_mode_changed",
                          {"auto_mode": auto_mode, "reviewer_slug": req.reviewer_slug},
                          session=session_key)
    return {"ok": True, "auto_mode": auto_mode, "session": session_key}


@app.post("/api/run/configure")
def configure(req: RunConfigRequest):
    """Pre-split route. Drives JEE Advanced, which is what the single shared
    session became."""
    return session_configure(config.DEFAULT_SESSION_KEY, req)


def _corpus_problems(corpus: str, papers: Optional[list[str]] = None) -> list:
    """Both corpora, behind one call. Kept as a dispatch rather than merging
    them in config.iter_all_problems() so the book corpus's deterministic
    ordering — and every pilot result computed against it — stays fixed."""
    if corpus == "training":
        try:
            return config.iter_training_problems(papers or config.PILOT_TRAINING_PAPERS)
        except ValueError as e:
            raise HTTPException(400, str(e))
    if corpus == "books":
        return config.iter_all_problems()
    raise HTTPException(400, f"unknown corpus '{corpus}' (expected 'books' or 'training')")


@app.post("/api/session/{session_key}/enqueue")
def session_enqueue(session_key: str, req: EnqueueRequest):
    """Enqueues into this session's own slice. The session's `books` are the
    filter, so a request can never load another family's problems into a
    queue whose worker would annotate them against the wrong registry — the
    optional `book` field only narrows further (ITA alone out of ITA+IME)."""
    _session_state(session_key)
    spec = config.SESSIONS[session_key]
    problems = _corpus_problems(req.corpus, req.papers)
    if req.book:
        if req.book not in spec.books:
            raise HTTPException(400, f"book '{req.book}' does not belong to session "
                                     f"'{session_key}' (its books: {list(spec.books)})")
        problems = [p for p in problems if p.book == req.book]
    else:
        problems = [p for p in problems if p.book in spec.books]
    problems = config.deterministic_pilot_order(problems)[: req.limit]
    orch = _build_orchestrator(session_key)
    orch.enqueue(problems)
    return {"enqueued": len(problems), "corpus": req.corpus, "session": session_key}


@app.post("/api/enqueue")
def enqueue(req: EnqueueRequest):
    """Pre-split route; enqueues into JEE Advanced."""
    return session_enqueue(config.DEFAULT_SESSION_KEY, req)


@app.post("/api/session/{session_key}/start")
def session_start(session_key: str):
    st = _session_state(session_key)
    staleness = _code_staleness()
    with _state_lock:
        # The liveness check matters: `running` alone said nothing about
        # whether the thread still existed. Stopping mid-problem (the flag is
        # only read at the top of each iteration) and starting again spawned a
        # SECOND worker while the first was still finishing, and both then ran
        # the same session's queue. Same check pilot_resume already did.
        t = st["worker_thread"]
        alive = t is not None and t.is_alive()
        if st["running"] and alive:
            return {"ok": True, "already_running": True, "session": session_key,
                    "code_staleness": staleness}
        if alive:
            # Draining from a previous stop — let it exit rather than doubling up.
            raise HTTPException(409, "previous worker for this session is still finishing its "
                                     "current problem; try again in a moment")
        st["running"] = True
        st["started_at"] = time.time()
        t = threading.Thread(target=_worker_loop, args=(session_key,), daemon=True,
                             name=f"worker-{session_key}")
        st["worker_thread"] = t
        t.start()
    _store.log_event(None, "run_started", {"code_staleness": staleness}, session=session_key)
    return {"ok": True, "session": session_key, "code_staleness": staleness}


@app.post("/api/session/{session_key}/stop")
def session_stop(session_key: str):
    st = _session_state(session_key)
    with _state_lock:
        st["running"] = False
    _store.log_event(None, "run_stopped", {}, session=session_key)
    # Honest about what stopping does: the flag is checked at the top of each
    # loop iteration, so an in-flight problem runs to completion — including
    # its remaining correction rounds — and keeps spending until it lands.
    return {"ok": True, "session": session_key,
            "note": "in-flight problem will finish before the worker exits"}


@app.post("/api/run/start")
def run_start():
    """Pre-split route; starts JEE Advanced."""
    return session_start(config.DEFAULT_SESSION_KEY)


@app.post("/api/run/stop")
def run_stop():
    """Pre-split route; stops JEE Advanced."""
    return session_stop(config.DEFAULT_SESSION_KEY)


@app.get("/api/sessions")
def list_sessions():
    """Every session's live state in one poll — what the session strip renders.
    Deliberately one call rather than five: the GUI polls this every few
    seconds and five separate dashboard round-trips per tick was the obvious
    way to make the console feel slower than it did before the split."""
    out = []
    for key, spec in config.SESSIONS.items():
        st = _sessions[key]
        with _state_lock:
            running, current = st["running"], st["current_problem_id"]
            annotator, reviewer = st["annotator_slug"], st["reviewer_slug"]
            auto_mode, max_tokens = st["auto_mode"], st["max_tokens"]
        counts = _store.status_counts(spec.books)
        try:
            reg = registry_io.load_registry(spec.registry_path)
            reg_info = {"types": len(reg.get("types", {})),
                        "theorems": len(reg.get("known_theorems", {})),
                        "generation": reg.get("registry_generation", 0),
                        "exists": True}
        except FileNotFoundError:
            reg_info = {"types": 0, "theorems": 0, "generation": 0, "exists": False}
        out.append({
            "key": key,
            "display_name": spec.display_name,
            "books": list(spec.books),
            "registry_path": spec.registry_path.name,
            "registry": reg_info,
            "running": running,
            "current_problem_id": current,
            "annotator_slug": annotator,
            "reviewer_slug": reviewer,
            "auto_mode": auto_mode,
            "max_tokens": max_tokens,
            "counts": counts,
            "cost_usd": _store.cost_summary(spec.books)["total_cost_usd"],
        })
    return {"sessions": out, "code_staleness": _code_staleness()}


@app.get("/api/session/{session_key}/dashboard")
def session_dashboard(session_key: str):
    st = _session_state(session_key)
    books = config.SESSIONS[session_key].books
    registry = registry_io.load_registry(config.SESSIONS[session_key].registry_path)
    cost = _store.cost_summary(books)
    # Counted in SQL rather than by pulling every row: this used to fetch up to
    # 5000 full problems — messages_json and all — on every 5s poll, which is
    # five times worse now that five panels can be open.
    status_counts = _store.status_counts(books)
    total_problems = sum(status_counts.values())
    n_done = status_counts.get("DONE", 0)
    avg_cost_per_problem = (cost["total_cost_usd"] / n_done) if n_done else 0.0
    last_cost = None
    with _store.cursor() as cur:
        if books:
            placeholders = ",".join("?" for _ in books)
            cur.execute(
                "SELECT l.problem_id, MAX(l.ts) mts FROM llm_calls l "
                "JOIN problems p ON p.problem_id = l.problem_id "
                f"WHERE p.book IN ({placeholders}) "
                "GROUP BY l.problem_id ORDER BY mts DESC LIMIT 1", list(books))
        else:
            cur.execute("SELECT problem_id, MAX(ts) mts FROM llm_calls "
                        "GROUP BY problem_id ORDER BY mts DESC LIMIT 1")
        row = cur.fetchone()
        if row:
            cur.execute("SELECT COALESCE(SUM(cost_usd),0) c FROM llm_calls WHERE problem_id=?",
                        (row["problem_id"],))
            last_cost = cur.fetchone()["c"]
    with _state_lock:
        running = st["running"]
        annotator_slug = st["annotator_slug"]
        reviewer_slug = st["reviewer_slug"]
        max_tokens = st["max_tokens"]
        auto_mode = st["auto_mode"]
    return {
        "session": session_key,
        "display_name": config.SESSIONS[session_key].display_name,
        "books": list(books),
        "running": running,
        "annotator_slug": annotator_slug,
        "reviewer_slug": reviewer_slug,
        "max_tokens": max_tokens,
        "auto_mode": auto_mode,
        "auto_max_rounds": config.AUTO_MAX_REVIEW_ROUNDS,
        "registry": {"path": config.SESSIONS[session_key].registry_path.name,
                     "types": len(registry["types"]),
                     "theorems": len(registry.get("known_theorems", {})),
                     "categories": len(registry.get("categories", {})),
                     "generation": registry.get("registry_generation", 0)},
        "registry_growth": _store.registry_growth_series(session_key),
        "status_counts": status_counts,
        "total_problems": total_problems,
        "cost": cost,
        "avg_cost_per_problem": avg_cost_per_problem,
        "last_problem_cost": last_cost,
        "code_staleness": _code_staleness(),
    }


@app.get("/api/dashboard")
def dashboard():
    """Pre-split route; reports JEE Advanced."""
    return session_dashboard(config.DEFAULT_SESSION_KEY)


@app.get("/api/problems")
def list_problems(status: str = "needs_attention", limit: int = 300,
                  session: Optional[str] = None):
    """General browsing endpoint covering every problem status, not just
    AWAITING_HUMAN/FLAGGED — this is how a DONE problem becomes visible and
    clickable in the GUI at all. `status`: a specific status value, "all",
    or "needs_attention" (the default — AWAITING_HUMAN + FLAGGED).
    `session`: restrict to one session's exam families; omitted means every
    problem, which is what the pre-split GUI expected and still gets."""
    books = None
    if session:
        _session_state(session)
        books = config.SESSIONS[session].books
    if status == "all":
        rows = _store.list_problems(limit=limit, books=books)
    elif status == "needs_attention":
        rows = _store.list_problems(status="AWAITING_HUMAN", limit=limit, books=books) + \
               _store.list_problems(status="FLAGGED", limit=limit, books=books)
        rows.sort(key=lambda r: r["updated_at"], reverse=True)
    else:
        rows = _store.list_problems(status=status, limit=limit, books=books)

    def summarize(row):
        n_types, n_theorems, needs_new_method = 0, 0, False
        for pr in _store.proposals_for_problem(row["problem_id"]):
            if pr["status"] != "PENDING":
                continue
            if pr["kind"] == "type":
                n_types += 1
                if validate.is_needs_new_method(json.loads(pr["payload_json"])):
                    needs_new_method = True
            else:
                n_theorems += 1
        return {"problem_id": row["problem_id"], "book": row["book"], "chapter": row["chapter"],
                "topic": row["topic"], "status": row["status"], "attempt_count": row["attempt_count"],
                "new_types": n_types, "new_theorems": n_theorems, "needs_new_method": needs_new_method,
                "error": row["error"], "updated_at": row["updated_at"],
                "session": config.BOOK_TO_SESSION.get(row["book"])}

    return {"problems": [summarize(r) for r in rows]}


def _session_key_for_problem(row) -> str:
    """Which session owns a problem, from its book. Every human action on a
    problem — review, commit, decide, rerun — has to run against the registry
    its own family owns, not whichever session the GUI happened to have
    selected. Books outside the five families (the parked wiley/cengage book
    runs) fall back to the default so those rows stay actionable."""
    book = row["book"] if row is not None else None
    return config.BOOK_TO_SESSION.get(book, config.DEFAULT_SESSION_KEY)


def _orchestrator_for_problem(problem_id: str):
    """(row, orchestrator) bound to the problem's own session."""
    row = _store.get_problem(problem_id)
    if row is None:
        raise HTTPException(404, "not found")
    return row, _build_orchestrator(_session_key_for_problem(row))


@app.post("/api/problem/{problem_id}/rerun")
def rerun(problem_id: str):
    row = _store.get_problem(problem_id)
    if row is None:
        raise HTTPException(404, "not found")
    spec = config.SESSIONS[_session_key_for_problem(row)]
    registry = registry_io.load_registry(spec.registry_path)
    _store.reset_problem(problem_id, registry.get("registry_generation", 0))
    return {"ok": True}


@app.post("/api/problem/{problem_id}/revert_to_decision")
def revert_to_decision(problem_id: str):
    """Not a true snapshot restore (no version history) — see
    Store.revert_to_decision_point's docstring for exactly what this does
    and doesn't recover."""
    row = _store.get_problem(problem_id)
    if row is None:
        raise HTTPException(404, "not found")
    n = _store.revert_to_decision_point(problem_id)
    return {"ok": True, "proposals_reverted": n}


@app.get("/api/problem/{problem_id}")
def problem_detail(problem_id: str):
    row = _store.get_problem(problem_id)
    if row is None:
        raise HTTPException(404, "not found")
    annotation = json.loads(row["latest_annotation_json"]) if row["latest_annotation_json"] else None
    verify_report = json.loads(row["latest_verify_report_json"]) if row["latest_verify_report_json"] else None
    messages = json.loads(row["messages_json"]) if row["messages_json"] else []
    proposals = [dict(p) for p in _store.proposals_for_problem(problem_id)]
    for p in proposals:
        p["payload"] = json.loads(p["payload_json"])
        p["requires_new_verify_method"] = p["kind"] == "type" and validate.is_needs_new_method(p["payload"])
        p["llm_amended_proposal"] = json.loads(p["llm_amended_proposal_json"]) if p.get("llm_amended_proposal_json") else None
        # apply_proposal_amendment copies the amendment string verbatim over
        # payload_json, so exact equality is what "already applied" means.
        # Without this the card looks identical before and after applying —
        # both panes show the same JSON and the button still invites a click.
        p["amendment_applied"] = bool(p.get("llm_amended_proposal_json")) and \
            p["llm_amended_proposal_json"] == p["payload_json"]
    latest_review = json.loads(row["latest_review_json"]) if row["latest_review_json"] else None
    return {
        "problem_id": row["problem_id"], "book": row["book"], "chapter": row["chapter"],
        "topic": row["topic"], "status": row["status"], "attempt_count": row["attempt_count"],
        "error": row["error"], "annotation": annotation, "verify_report": verify_report,
        "conversation": messages, "proposals": proposals,
        "image_url": f"/api/image/{problem_id}",
        "solution_image_url": (f"/api/solution_image/{problem_id}"
                                if _row_solution_path(row) else None),
        "latest_review": latest_review,
        "latest_review_reviewer_slug": row["latest_review_reviewer_slug"],
        "latest_review_at": row["latest_review_at"],
    }


@app.post("/api/problem/{problem_id}/request_review")
def request_review(problem_id: str):
    """Human-initiated, optional LLM-as-judge call — the cost lever. Never
    invoked automatically; see ProductionOrchestrator's class docstring."""
    _, orch = _orchestrator_for_problem(problem_id)
    review = orch.request_review(problem_id)
    return {"ok": True, "review": review}


@app.post("/api/problem/{problem_id}/commit")
def commit(problem_id: str):
    """Commits directly without per-proposal decisions — the 'trivial
    problem, no proposals (or I'm confident enough to skip reviewing them),
    just finish it' path."""
    row, orch = _orchestrator_for_problem(problem_id)
    if row["status"] != "AWAITING_HUMAN":
        raise HTTPException(400, "problem is not awaiting human review")
    orch.commit(problem_id)
    return {"ok": True}


def _row_solution_path(row) -> Optional[str]:
    """sqlite3.Row raises KeyError on an absent column rather than returning
    None, and a DB created before the solution_image_path migration won't
    have it until the next startup."""
    return row["solution_image_path"] if "solution_image_path" in row.keys() else None


@app.get("/api/image/{problem_id}")
def problem_image(problem_id: str):
    row = _store.get_problem(problem_id)
    if row is None or not row["image_path"]:
        raise HTTPException(404, "not found")
    path = Path(row["image_path"])
    if not path.exists():
        raise HTTPException(404, "image missing on disk")
    return FileResponse(path)


@app.get("/api/solution_image/{problem_id}")
def problem_solution_image(problem_id: str):
    """The official worked solution, for training-corpus problems that crop
    it separately. Book problems have none — their crop already contains it."""
    row = _store.get_problem(problem_id)
    if row is None:
        raise HTTPException(404, "not found")
    solution = _row_solution_path(row)
    if not solution:
        raise HTTPException(404, "no solution image for this problem")
    path = Path(solution)
    if not path.exists():
        raise HTTPException(404, "solution image missing on disk")
    return FileResponse(path)


@app.get("/api/next_problem_preview")
def next_problem_preview(session: Optional[str] = None):
    """Lets you see what's about to be annotated before spending anything on
    it — the PENDING problem already sitting in the queue, or if nothing's
    enqueued yet, the next one the deterministic ordering would pick.
    Answer-only exercises are already excluded by iter_all_problems()'s
    default filter, so this never previews something with no solution.

    `session` scopes the preview to that session's own queue head, which is
    the problem it would actually pick up next."""
    books = None
    if session:
        _session_state(session)
        books = config.SESSIONS[session].books
    row = _store.next_pending_problem(books)
    if row is not None:
        return {"problem_id": row["problem_id"], "book": row["book"], "chapter": row["chapter"],
                "topic": row["topic"], "enqueued": True, "image_url": f"/api/image/{row['problem_id']}"}
    known_ids = _store.all_known_problem_ids()
    for p in config.deterministic_pilot_order(config.iter_all_problems()):
        if p.id not in known_ids:
            return {"problem_id": p.id, "book": p.book, "chapter": p.chapter, "topic": p.topic,
                    "enqueued": False, "image_url": f"/api/preview_image/{p.id}"}
    return {"problem_id": None}


@app.get("/api/preview_image/{problem_id}")
def preview_image(problem_id: str):
    """Image lookup for a problem that isn't in the DB yet (see
    next_problem_preview) — the normal /api/image/{id} route only works
    once a problem has an actual `problems` row."""
    for p in [*config.iter_all_problems(), *config.iter_training_problems()]:
        if p.id == problem_id:
            if not p.image_path.exists():
                raise HTTPException(404, "image missing on disk")
            return FileResponse(p.image_path)
    raise HTTPException(404, "not found")


@app.post("/api/problem/{problem_id}/proposal/{row_id}/apply_amendment")
def apply_amendment(problem_id: str, row_id: int):
    """Copies the reviewer's amended_proposal (ACCEPT_WITH_CHANGES) over the
    proposal's stored payload. Purely a data edit — status stays PENDING, so
    the human still explicitly accepts/rejects afterward via the normal
    decide flow; this just fixes the mechanical issue the reviewer flagged
    first."""
    applied = _store.apply_proposal_amendment(row_id)
    if not applied:
        raise HTTPException(400, "no amendment available for this proposal")
    return {"ok": True}


@app.post("/api/problem/{problem_id}/decide")
def decide(problem_id: str, req: DecideRequest):
    row, orch = _orchestrator_for_problem(problem_id)
    if row["status"] != "AWAITING_HUMAN":
        raise HTTPException(400, "problem is not awaiting human review")
    decisions = {d.proposal_row_id: (d.decision, d.feedback) for d in req.decisions}
    orch.apply_human_decision(problem_id, decisions)
    return {"ok": True}


@app.get("/api/events")
async def events_stream():
    async def gen():
        last_id = 0
        while True:
            rows = _store.events_since(last_id)
            for r in rows:
                last_id = r["id"]
                # Session tag so five panels can each filter the one stream.
                # Run-level events carry it directly; problem-level ones are
                # attributed through the problem's book, which is how a
                # status_change lands in the right panel.
                session = r["session"] if "session" in r.keys() else None
                if session is None and r["problem_id"]:
                    prow = _store.get_problem(r["problem_id"])
                    if prow is not None:
                        session = config.BOOK_TO_SESSION.get(prow["book"])
                payload = {"id": r["id"], "problem_id": r["problem_id"], "kind": r["kind"],
                           "detail": json.loads(r["detail_json"]) if r["detail_json"] else {},
                           "ts": r["ts"], "session": session}
                yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(gen(), media_type="text/event-stream")


_static_dir = Path(__file__).resolve().parent / "static"
_static_dir.mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")


def _lan_ip() -> str | None:
    """Best-effort LAN-facing IP: opens a UDP socket toward a public address
    (no packet is actually sent for UDP without .send()) purely to ask the OS
    which local interface would be used, then reads that interface's address.
    Standard cross-platform trick — works even with no default gateway
    reachable, and never touches the network for real."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except OSError:
        return None


def main():
    import uvicorn
    lan_ip = _lan_ip()
    print("MathTypes Console starting.")
    print("  Local:   http://127.0.0.1:8420")
    if lan_ip:
        print(f"  Network: http://{lan_ip}:8420  (phone/laptop on the same Wi-Fi/LAN)")
    print("  No login on this console — anyone on your network who reaches that URL can")
    print("  trigger paid API calls, edit the registry, etc. Fine on a trusted home network;")
    print("  don't do this on shared/public Wi-Fi.")
    # host="0.0.0.0" binds every network interface, not just loopback — that's
    # what makes the Network URL above reachable from other devices at all.
    uvicorn.run("pipeline.server:app", host="0.0.0.0", port=8420, reload=False)


if __name__ == "__main__":
    main()
