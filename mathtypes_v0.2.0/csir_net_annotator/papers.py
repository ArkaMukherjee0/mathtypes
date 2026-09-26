"""Registry of source CSIR-NET Mathematical Sciences question papers.

Each entry maps a short `paper_key` (used in filenames/IDs) to its title,
absolute PDF path, and exam year. `paper_key` must be filesystem-safe
(lowercase, underscores only) since it names the output subfolder under
`annotations/`.
"""

from pathlib import Path
from typing import NamedTuple

_PAPERS_DIR = Path(__file__).resolve().parent.parent.parent / "datasets" / "csir_net_math_papers"


class PaperInfo(NamedTuple):
    key: str
    title: str
    pdf_path: Path
    year: int


PAPERS: dict[str, PaperInfo] = {
    "csir_net_2024": PaperInfo(
        key="csir_net_2024",
        title="CSIR-NET Mathematical Sciences — 25 Jul 2024",
        pdf_path=_PAPERS_DIR / "MATHEMATICAL SCIENCES 25JUL24.pdf",
        year=2024,
    ),
    "csir_net_2025": PaperInfo(
        key="csir_net_2025",
        title="CSIR-NET Mathematical Sciences — 28 Jul 2025",
        pdf_path=_PAPERS_DIR / "MATHEMATICAL SCIENCES 28JUL25.pdf",
        year=2025,
    ),
}


def get_paper(key: str) -> PaperInfo:
    if key not in PAPERS:
        valid = ", ".join(sorted(PAPERS))
        raise KeyError(f"Unknown paper key {key!r}. Valid keys: {valid}")
    paper = PAPERS[key]
    if not paper.pdf_path.exists():
        raise FileNotFoundError(f"PDF for paper {key!r} not found at {paper.pdf_path}")
    return paper
