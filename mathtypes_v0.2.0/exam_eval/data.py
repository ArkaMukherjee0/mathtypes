"""Loads question records from exam_annotator's output
(`../annotations/<exam>/<paper_key>/questions.jsonl`, schema 2.0.0) across
however many exams/papers are selected, and resolves each record's image to
an absolute path.

Imports exam_annotator.papers directly for the paper registry rather than
re-deriving it -- papers.py and storage.py are both leaf modules (stdlib
imports only, no sibling imports back into exam_annotator's flat-import
app.py/pdf_render.py/assemble.py), so importing them as a subpackage from
here is safe. Deliberately does NOT call `papers.get_paper()` (which
validates the source PDFs still exist) -- eval only needs the already-
annotated jsonl+images, decoupling it from whether the raw PDFs are still
in place.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from exam_annotator import papers as ea_papers
from exam_annotator import storage as ea_storage

from . import config


@dataclass(frozen=True)
class Question:
    id: str
    exam: str
    paper: str
    paper_title: str
    year: int
    question_number: str
    language: str
    question_type: str
    answer_format: str
    correct_answer: str
    marks: float
    negative_marks: float
    image_path: Path


def _to_float(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def load_questions_for_paper(paper_key: str) -> "list[Question]":
    paper = ea_papers.PAPERS[paper_key]
    storage = ea_storage.PaperStorage(paper.exam, paper_key)
    out = []
    for rec in storage.iter_records():
        if rec.get("is_proof"):
            continue  # no fixed answer -- not gradeable by this runner (see export.py's proof split)
        correct_answer = rec.get("correct_answer", "")
        if not correct_answer:
            continue  # answer not yet sourced for this question -- skip rather than score against ""
        image_path = config.BASE_DIR / rec["image_path"]
        if not image_path.exists():
            continue  # guards against a moved/deleted image with a dangling record
        out.append(Question(
            id=rec["id"], exam=rec.get("exam", paper.exam), paper=rec.get("paper", paper_key),
            paper_title=rec.get("paper_title", paper.title), year=rec.get("year", paper.year),
            question_number=str(rec.get("question_number", "")),
            language=rec.get("language", "English"),
            question_type=rec.get("question_type", ""),
            answer_format=rec.get("answer_format", ""),
            correct_answer=correct_answer,
            marks=_to_float(rec.get("marks"), 0.0),
            negative_marks=_to_float(rec.get("negative_marks"), 0.0),
            image_path=image_path,
        ))
    return out


def load_all(exam_keys: "list[str]", paper_keys: "list[str] | None" = None,
             languages: "list[str] | None" = None) -> "list[Question]":
    exam_set = set(exam_keys)
    out = []
    for key, paper in ea_papers.PAPERS.items():
        if paper.exam not in exam_set:
            continue
        if paper_keys is not None and key not in paper_keys:
            continue
        qs = load_questions_for_paper(key)
        if languages is not None:
            qs = [q for q in qs if q.language in languages]
        out.extend(qs)
    return out
