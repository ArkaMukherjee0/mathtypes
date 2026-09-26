"""Registry of source PDFs for the MathTypes v0.2.0 annotation pipeline.

Each entry maps a short `book_key` (used in filenames/IDs) to its title,
absolute PDF path, and subject. `book_key` must be filesystem-safe
(lowercase, underscores only) since it names the output subfolder under
`annotations/`.
"""

from pathlib import Path
from typing import NamedTuple

_JEE_BOOKS_DIR = Path(__file__).resolve().parent.parent.parent / "datasets" / "jee_practice_books"


class BookInfo(NamedTuple):
    key: str
    title: str
    pdf_path: Path
    subject: str


BOOKS: dict[str, BookInfo] = {
    "wiley_objective": BookInfo(
        key="wiley_objective",
        title="Wiley Objective — Problems in Mathematics for JEE",
        pdf_path=_JEE_BOOKS_DIR / "wiley_problems_in_mathematics.pdf",
        subject="Mixed",
    ),
    "cengage_algebra": BookInfo(
        key="cengage_algebra",
        title="Cengage JEE Advanced — Algebra",
        pdf_path=_JEE_BOOKS_DIR / "cengage" / "Cengage JEE Advanced Algebra.pdf",
        subject="Algebra",
    ),
    "cengage_calculus": BookInfo(
        key="cengage_calculus",
        title="Cengage JEE Advanced — Calculus",
        pdf_path=_JEE_BOOKS_DIR / "cengage" / "Cengage JEE Advanced Calculus.pdf",
        subject="Calculus",
    ),
    "cengage_coordinate_geometry": BookInfo(
        key="cengage_coordinate_geometry",
        title="Cengage JEE Advanced — Coordinate Geometry",
        pdf_path=_JEE_BOOKS_DIR / "cengage" / "Cengage JEE Advanced Coordinate Geometry.pdf",
        subject="Coordinate Geometry",
    ),
    "cengage_trigonometry": BookInfo(
        key="cengage_trigonometry",
        title="Cengage JEE Advanced — Trigonometry",
        pdf_path=_JEE_BOOKS_DIR / "cengage" / "Cengage JEE Advanced Trigonometry.pdf",
        subject="Trigonometry",
    ),
    "cengage_vectors_3d": BookInfo(
        key="cengage_vectors_3d",
        title="Cengage JEE Advanced — Vectors and 3D Geometry",
        pdf_path=_JEE_BOOKS_DIR / "cengage" / "Cengage JEE Advanced Vectors and 3D Geometry.pdf",
        subject="Vectors and 3D Geometry",
    ),
}


def get_book(key: str) -> BookInfo:
    if key not in BOOKS:
        valid = ", ".join(sorted(BOOKS))
        raise KeyError(f"Unknown book key {key!r}. Valid keys: {valid}")
    book = BOOKS[key]
    if not book.pdf_path.exists():
        raise FileNotFoundError(f"PDF for book {key!r} not found at {book.pdf_path}")
    return book
