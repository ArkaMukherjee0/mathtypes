"""Rasterize PDF pages to PIL images, uniformly for both vector-text and
scanned-page PDFs (both are just rendered to pixels at a fixed DPI).

Copied verbatim from csir_net_annotator/pdf_render.py rather than shared as
a package import -- see exam_annotator/README.md for why.

Requires PyMuPDF (`pip install PyMuPDF`, imported as `fitz`). If unavailable,
swap this module for a `pypdfium2`-backed implementation behind the same
`PageRenderer` interface (`render(page_index) -> PIL.Image`, `page_count`).
"""

from collections import OrderedDict
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError as exc:  # pragma: no cover - environment guard
    raise ImportError(
        "PyMuPDF is required to render PDF pages. Install it with "
        "`pip install PyMuPDF` (imports as `fitz`)."
    ) from exc

from PIL import Image

DEFAULT_DPI = 200
_CACHE_SIZE = 4


class PageRenderer:
    """Opens one PDF and renders pages to PIL images at a fixed DPI,
    with a small LRU cache so re-visiting recent pages is instant."""

    def __init__(self, pdf_path: Path, dpi: int = DEFAULT_DPI):
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(self.pdf_path)
        self.dpi = dpi
        self._doc = fitz.open(str(self.pdf_path))
        self._matrix = fitz.Matrix(dpi / 72, dpi / 72)
        self._cache: "OrderedDict[int, Image.Image]" = OrderedDict()

    @property
    def page_count(self) -> int:
        return self._doc.page_count

    def page_text(self, page_index: int) -> str:
        """Extract the page's text layer (empty for a pure image scan).
        Used by verify_registry.py to sanity-check year/paper mappings."""
        if not (0 <= page_index < self.page_count):
            raise IndexError(f"page_index {page_index} out of range [0, {self.page_count})")
        return self._doc[page_index].get_text()

    def render(self, page_index: int) -> Image.Image:
        """Render a 0-indexed page to a PIL RGB image, using the cache."""
        if page_index in self._cache:
            self._cache.move_to_end(page_index)
            return self._cache[page_index]
        if not (0 <= page_index < self.page_count):
            raise IndexError(
                f"page_index {page_index} out of range [0, {self.page_count})"
            )
        page = self._doc[page_index]
        pix = page.get_pixmap(matrix=self._matrix)
        mode = "RGBA" if pix.alpha else "RGB"
        img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
        if mode == "RGBA":
            img = img.convert("RGB")
        self._cache[page_index] = img
        if len(self._cache) > _CACHE_SIZE:
            self._cache.popitem(last=False)
        return img

    def close(self):
        self._doc.close()
