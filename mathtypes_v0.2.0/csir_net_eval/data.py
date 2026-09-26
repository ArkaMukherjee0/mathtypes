"""Loads question records from the annotator tool's output
(`../annotations/csir_net/<paper_key>/questions.jsonl`), produced today by
`exam_annotator/` (schema 2.0.0; migrated from `csir_net_annotator/`'s
1.0.0 schema by `exam_annotator/migrate_csir.py`) -- and resolves each
record's image to an absolute path."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Question:
    id: str                 # e.g. "csir_net_2024_0001_en" -- unique, used as the result-cell key
    paper: str               # e.g. "csir_net_2024"
    year: int
    question_number: int
    language: str
    question_type: str       # "MCQ" | "MSQ"
    correct_answer: str      # e.g. "3" or "1,2,4"
    correct_marks: float
    wrong_marks: float
    image_path: Path


def load_questions(paper_key: str, languages: list[str] | None = None) -> list[Question]:
    jsonl_path = config.ANNOTATIONS_ROOT / "csir_net" / paper_key / "questions.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"No questions.jsonl for paper {paper_key!r} at {jsonl_path} — "
            f"run exam_annotator/migrate_csir.py --apply first (migrating from "
            f"csir_net_annotator/'s old flat layout)."
        )
    out = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if languages is not None and rec["language"] not in languages:
                continue
            image_path = config.BASE_DIR / rec["image_path"]
            if not image_path.exists():
                continue  # guards against a moved/deleted image with a dangling record
            out.append(Question(
                id=rec["id"],
                paper=rec.get("paper", paper_key),
                year=rec.get("year", 0),
                question_number=int(rec["question_number"]),
                language=rec["language"],
                question_type=rec.get("question_type", "MCQ"),
                correct_answer=rec["correct_answer"],
                correct_marks=float(rec["marks"]),
                wrong_marks=float(rec["negative_marks"]),
                image_path=image_path,
            ))
    return out


def load_all(paper_keys: list[str], languages: list[str] | None = None) -> list[Question]:
    out = []
    for paper_key in paper_keys:
        out.extend(load_questions(paper_key, languages))
    return out
