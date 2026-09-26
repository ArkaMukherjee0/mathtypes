"""Disk persistence for the exam annotator: per-paper output directory,
JSONL record storage, resumable UI state, an append-only session event
log, and question-id generation.

Layout per paper (under `annotations/<exam>/<paper_key>/`):
    images/<id>.png        -- assembled question crop
    images/<id>_soln.png   -- assembled solution crop (when present)
    questions.jsonl        -- one JSON object per line, appended per question
    events.jsonl           -- append-only per-session telemetry events
    .state.json            -- resumable UI state (last page, panel values,
                               answer key, id counter)

Durability contract, unchanged from csir_net_annotator/storage.py: PNGs are
written first, then the JSONL line is appended with an explicit flush+fsync,
so a crash mid-write never leaves a JSONL entry pointing at a missing image.
"""

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_BASE_DIR = Path(__file__).resolve().parent.parent  # mathtypes_v0.2.0/

# The split selects the output ROOT, not an extra path segment inside one
# root. Keeping "eval" pointed at the existing `annotations/` means no
# already-annotated record moves and no embedded `image_path` is invalidated
# (csir_net_eval/data.py, exam_eval/config.py and pipeline/config.py all
# resolve paths against that root today); training data simply lands in a
# sibling tree that can be zipped, shared or deleted on its own.
ANNOTATIONS_ROOTS = {
    "eval": _BASE_DIR / "annotations",
    "train": _BASE_DIR / "annotations_training",
}

# Back-compat alias: migrate_csir.py and any older caller that imports
# ANNOTATIONS_ROOT still means the eval root.
ANNOTATIONS_ROOT = ANNOTATIONS_ROOTS["eval"]


def annotations_root(split: str) -> Path:
    if split not in ANNOTATIONS_ROOTS:
        valid = ", ".join(sorted(ANNOTATIONS_ROOTS))
        raise KeyError(f"Unknown split {split!r}. Valid splits: {valid}")
    return ANNOTATIONS_ROOTS[split]

_DEFAULT_STATE: "dict[str, Any]" = {
    "last_page_index": 0,
    "last_solution_page_index": 0,
    "next_seq": 1,
    "answer_key": {},          # {question_number_str: answer_str}, from bulk paste
    # per-question fields that should NOT persist across records
    "question_number": "",
    "correct_answer": "",
    "answer_source": "none",   # "bulk_key" | "manual" | "none"
    # format/behavior fields that DO persist across records
    "language": "",            # filled from paper.languages[0] on first load
    "question_type": "MCQ",
    "answer_format": "SingleLetter",
    "is_proof": False,
    "subject": "Mathematics",
    "topic": "",
    "marks": "",
    "negative_marks": "0",
    "has_figure": False,
    "notes": "",
}

_sha256_cache: "dict[str, str]" = {}


def file_sha256(path: Path) -> str:
    """Full-file sha256, cached per absolute path for the life of the
    process -- computed once per session at load, not once per record."""
    key = str(Path(path).resolve())
    if key in _sha256_cache:
        return _sha256_cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _sha256_cache[key] = digest
    return digest


def pdf_provenance(path: Path, page_count: int) -> "dict[str, Any]":
    return {
        "path": _relative_to_repo(path),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
        "page_count": page_count,
    }


def _relative_to_repo(path: Path) -> str:
    repo_root = Path(__file__).resolve().parent.parent.parent
    try:
        return str(Path(path).resolve().relative_to(repo_root)).replace("\\", "/")
    except ValueError:
        return str(path)


def new_session_id() -> str:
    return f"{now_iso()}-{uuid.uuid4().hex[:8]}"


class PaperStorage:
    def __init__(self, exam: str, paper_key: str, split: str = "eval"):
        self.exam = exam
        self.paper_key = paper_key
        self.split = split
        self.root = annotations_root(split)
        self.paper_dir = self.root / exam / paper_key
        self.images_dir = self.paper_dir / "images"
        self.jsonl_path = self.paper_dir / "questions.jsonl"
        self.events_path = self.paper_dir / "events.jsonl"
        self.state_path = self.paper_dir / ".state.json"
        self.images_dir.mkdir(parents=True, exist_ok=True)

    # ---- UI state (resume) ----

    def load_state(self) -> "dict[str, Any]":
        state = json.loads(json.dumps(_DEFAULT_STATE))  # deep copy
        if self.state_path.exists():
            try:
                saved = json.loads(self.state_path.read_text(encoding="utf-8"))
                state.update(saved)
            except (json.JSONDecodeError, OSError):
                pass  # corrupt/missing state -> fall back to defaults + jsonl rebuild below
        if state["next_seq"] == 1 and self.jsonl_path.exists():
            state["next_seq"] = self._max_seq_from_jsonl() + 1
        return state

    def save_state(self, state: "dict[str, Any]") -> None:
        self.state_path.write_text(
            json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _max_seq_from_jsonl(self) -> int:
        max_seq = 0
        for record in self.iter_records():
            seq = record.get("seq", 0)
            if isinstance(seq, int) and seq > max_seq:
                max_seq = seq
        return max_seq

    def resync_next_seq(self, state: "dict[str, Any]") -> "tuple[int, int]":
        """Force `next_seq` back down to `max(seq in questions.jsonl) + 1`,
        regardless of its current value. The normal self-heal in
        load_state() only kicks in when next_seq==1 (a fresh/corrupt
        .state.json); if you manually delete a faulty trailing record from
        questions.jsonl (and its image), next_seq is left stranded high
        with nothing to bring it back down on its own. Call this, then
        save_state(state), to fix that. Returns (old_next_seq, new_next_seq).
        Does NOT renumber/compact ids already on disk -- a gap in `seq`/`id`
        from a deleted record is fine and expected; only `question_number`
        continuity matters for coverage.py's gap detection."""
        old = state.get("next_seq", 1)
        new = self._max_seq_from_jsonl() + 1
        state["next_seq"] = new
        return old, new

    # ---- ID generation ----

    def next_id(self, state: "dict[str, Any]") -> "tuple[str, int]":
        """Derive the next (question_id_string, seq) pair, mutating
        state['next_seq'] in place. Caller must persist `state` (via
        save_state) after this succeeds."""
        seq = state["next_seq"]
        state["next_seq"] = seq + 1
        return f"{self.paper_key}_{seq:04d}", seq

    # ---- records ----

    def append_record(self, image, solution_image, record: "dict[str, Any]") -> Path:
        """Save the question PNG (and solution PNG, if present) first, then
        append the metadata record as one JSONL line with an explicit
        flush+fsync. PNGs before JSONL so a crash never leaves a record
        pointing at a missing image."""
        image_path = self.images_dir / record["image_filename"]
        image.save(image_path, format="PNG")

        if solution_image is not None and record.get("solution_image_filename"):
            soln_path = self.images_dir / record["solution_image_filename"]
            solution_image.save(soln_path, format="PNG")

        line = json.dumps(record, ensure_ascii=False)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        return image_path

    def iter_records(self):
        if not self.jsonl_path.exists():
            return
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def count_records(self) -> int:
        return sum(1 for _ in self.iter_records())

    def image_path_prefix(self) -> str:
        """The `image_path` prefix stored in each record, relative to
        mathtypes_v0.2.0/ -- e.g. "annotations/csir_net/csir_net_2024/images"
        for eval, "annotations_training/..." for train. Derived from the
        actual output root so record paths and the real output directory can
        never drift apart."""
        return f"{self.paper_dir.relative_to(_BASE_DIR).as_posix()}/images"

    def used_question_numbers(self) -> "set[str]":
        return {str(r.get("question_number", "")) for r in self.iter_records()}

    # ---- event telemetry ----

    def log_event(self, session_id: str, event: str, payload: "Optional[dict]" = None) -> None:
        entry = {
            "ts": now_iso(), "session_id": session_id,
            "paper": self.paper_key, "event": event,
            "payload": payload or {},
        }
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def iter_events(self):
        if not self.events_path.exists():
            return
        with open(self.events_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


class SessionTimer:
    """Tracks the small per-question telemetry block: wall-clock duration
    since the question was started, plus counts of the drawing actions
    taken to produce it. Reset after every save."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._start = time.monotonic()
        self.started_at_iso = now_iso()
        self.boxes_drawn = 0
        self.crops_undone = 0
        self.clears = 0
        self.pages_visited: "list[int]" = []

    def note_page(self, page_1idx: int):
        if not self.pages_visited or self.pages_visited[-1] != page_1idx:
            self.pages_visited.append(page_1idx)

    def duration_s(self) -> float:
        return round(time.monotonic() - self._start, 1)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
