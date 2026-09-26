"""Disk persistence for the CSIR-NET annotation tool: per-paper output
directory, JSONL record storage, resumable UI state, and question-ID
generation.

Layout per paper (under `annotations/<paper_key>/`):
    images/<id>.png       -- assembled crop for each finished question
    questions.jsonl        -- one JSON object per line, appended per question
    .state.json             -- resumable UI state (last page, panel values, counter)
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ANNOTATIONS_ROOT = Path(__file__).resolve().parent.parent / "annotations"

_DEFAULT_STATE: dict[str, Any] = {
    "last_page_index": 0,
    "next_seq": 1,
    # per-question fields that should NOT persist across records
    "question_number": "",
    "question_id": "",
    "correct_answer": "",
    # format/behavior fields that DO persist across records (exam-software
    # boilerplate is identical for almost every question)
    "language": "English",
    "question_type": "MCQ",
    "option_shuffling": False,
    "display_question_number": True,
    "is_question_mandatory": False,
    "calculator": True,
    "response_time": "N.A",
    "think_time": "N.A",
    "minimum_instruction_time": "0",
    "single_line_question_option": False,
    "option_orientation": "Vertical",
    "allowed_progression": True,
    "number_of_replay": "999",
    "play_on_load": False,
    "control_enable": True,
    "replay_interval_seconds": "0",
    "allow_volume_control": False,
    "correct_marks": "2",
    "wrong_marks": "0.5",
    "notes": "",
}


class PaperStorage:
    def __init__(self, paper_key: str):
        self.paper_key = paper_key
        self.paper_dir = ANNOTATIONS_ROOT / paper_key
        self.images_dir = self.paper_dir / "images"
        self.jsonl_path = self.paper_dir / "questions.jsonl"
        self.state_path = self.paper_dir / ".state.json"
        self.images_dir.mkdir(parents=True, exist_ok=True)

    # ---- UI state (resume) ----

    def load_state(self) -> dict[str, Any]:
        state = dict(_DEFAULT_STATE)
        if self.state_path.exists():
            try:
                saved = json.loads(self.state_path.read_text(encoding="utf-8"))
                state.update(saved)
            except (json.JSONDecodeError, OSError):
                pass  # corrupt/missing state -> fall back to defaults + jsonl rebuild below
        if state["next_seq"] == 1 and self.jsonl_path.exists():
            state["next_seq"] = self._max_seq_from_jsonl() + 1
        return state

    def save_state(self, state: dict[str, Any]) -> None:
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

    # ---- ID generation ----

    def next_id(self, state: dict[str, Any], language: str) -> tuple[str, int]:
        """Derive the next (question_id_string, seq) pair, mutating
        state['next_seq'] in place. Caller must persist `state` (via
        save_state) after this succeeds."""
        seq = state["next_seq"]
        state["next_seq"] = seq + 1
        lang_suffix = "en" if language.lower().startswith("en") else "hi"
        return f"{self.paper_key}_{seq:04d}_{lang_suffix}", seq

    # ---- records ----

    def append_record(self, image: "Any", record: dict[str, Any]) -> Path:
        """Save the assembled PNG then append the metadata record as one
        JSONL line. PNG is written first so a crash mid-write never leaves
        a JSONL entry pointing at a missing image."""
        image_path = self.images_dir / record["image_filename"]
        image.save(image_path, format="PNG")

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


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
