"""Disk persistence for the annotation tool: per-book output directory,
JSONL record storage, resumable UI state, and problem-ID generation.

Layout per book (under `annotations/<book_key>/`):
    images/<id>.png       -- assembled crop for each finished problem
    annotations.jsonl      -- one JSON object per line, appended per problem
    .state.json             -- resumable UI state (last page, panel values, counters)
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ANNOTATIONS_ROOT = Path(__file__).resolve().parent.parent / "annotations"

_DEFAULT_STATE: dict[str, Any] = {
    "last_page_index": 0,
    "chapter": "",
    "topic": "",
    "question_type": "Subjective",
    "has_figure": False,
    "problem_label": "",
    "notes": "",
    "chapter_order": [],  # list of chapter strings, in first-seen order -> index+1 is chapter number
    "next_counter_by_chapter": {},  # {"1": 3, "2": 1, ...}
}


class BookStorage:
    def __init__(self, book_key: str):
        self.book_key = book_key
        self.book_dir = ANNOTATIONS_ROOT / book_key
        self.images_dir = self.book_dir / "images"
        self.jsonl_path = self.book_dir / "annotations.jsonl"
        self.state_path = self.book_dir / ".state.json"
        self.images_dir.mkdir(parents=True, exist_ok=True)

    # ---- UI state (resume) ----

    def load_state(self) -> dict[str, Any]:
        state = dict(_DEFAULT_STATE)
        state["next_counter_by_chapter"] = {}
        state["chapter_order"] = []
        if self.state_path.exists():
            try:
                saved = json.loads(self.state_path.read_text(encoding="utf-8"))
                state.update(saved)
            except (json.JSONDecodeError, OSError):
                pass  # corrupt/missing state -> fall back to defaults + jsonl rebuild below
        # Safety net: if counters look empty but records exist on disk (e.g. state
        # file lost or never written), rebuild counters from the JSONL so IDs
        # never collide.
        if not state["next_counter_by_chapter"] and self.jsonl_path.exists():
            self._rebuild_counters_from_jsonl(state)
        return state

    def save_state(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(
            json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _rebuild_counters_from_jsonl(self, state: dict[str, Any]) -> None:
        chapter_order: list[str] = []
        counters: dict[str, int] = {}
        for record in self.iter_records():
            chapter = record.get("chapter", "")
            if chapter not in chapter_order:
                chapter_order.append(chapter)
            chapter_num = str(chapter_order.index(chapter) + 1)
            counters[chapter_num] = counters.get(chapter_num, 0) + 1
        state["chapter_order"] = chapter_order
        state["next_counter_by_chapter"] = counters

    # ---- ID generation ----

    def next_id(self, state: dict[str, Any], chapter: str) -> str:
        """Derive the next problem ID for `chapter`, mutating `state`'s
        chapter_order / next_counter_by_chapter in place. Caller must
        persist `state` (via save_state) after this succeeds."""
        chapter_order: list[str] = state["chapter_order"]
        if chapter not in chapter_order:
            chapter_order.append(chapter)
        chapter_num = chapter_order.index(chapter) + 1

        counters: dict[str, int] = state["next_counter_by_chapter"]
        key = str(chapter_num)
        counters[key] = counters.get(key, 0) + 1
        seq = counters[key]

        return f"{self.book_key}_ch{chapter_num:02d}_{seq:04d}"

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
