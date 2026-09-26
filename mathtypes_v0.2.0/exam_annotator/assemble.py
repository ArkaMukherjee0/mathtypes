"""Assemble one or more crops -- from either PDF document, or pasted from
the clipboard -- into a single vertically-stacked PNG representing one
question (or one solution) in one language.

Crop coordinates are stored twice on purpose: `bbox_px` at the fixed
render DPI, and `bbox_pdf` in PDF points (72dpi user space, resolution-
independent). Storing both means any crop can be regenerated at a future
DPI without reopening the GUI -- the whole point of this tool is that no
annotation ever has to be redone. See exam_annotator/README.md.
"""

from typing import NamedTuple, Optional

from PIL import Image

from pdf_render import PageRenderer

SEPARATOR_PX = 12
SEPARATOR_COLOR = (255, 255, 255)


class Crop(NamedTuple):
    doc: str                                        # "question" | "solution"
    page_index: int                                 # 0-indexed PDF page
    bbox_px: "tuple[int, int, int, int]"             # (x0, y0, x1, y1) at render_dpi
    bbox_pdf: "tuple[float, float, float, float]"    # same box in PDF points (72dpi)


def px_to_pdf(bbox_px: "tuple[int, int, int, int]", dpi: int) -> "tuple[float, float, float, float]":
    scale = 72.0 / dpi
    return tuple(round(v * scale, 3) for v in bbox_px)


def stack_images(pieces: "list[Image.Image]") -> Image.Image:
    """Stack already-cropped images vertically, left-aligned on a white
    canvas as wide as the widest piece. Shared by PDF crops (stack_crops)
    and clipboard pastes (multiple snips per question)."""
    if not pieces:
        raise ValueError("stack_images requires at least one image")

    total_width = max(p.width for p in pieces)
    total_height = sum(p.height for p in pieces) + SEPARATOR_PX * (len(pieces) - 1)

    canvas = Image.new("RGB", (total_width, total_height), SEPARATOR_COLOR)
    y_cursor = 0
    for piece in pieces:
        canvas.paste(piece.convert("RGB"), (0, y_cursor))
        y_cursor += piece.height + SEPARATOR_PX

    return canvas


def crop_piece(crop: Crop, renderer: PageRenderer) -> Image.Image:
    page_img = renderer.render(crop.page_index)
    x0, y0, x1, y1 = crop.bbox_px
    x0, x1 = sorted((max(0, x0), min(page_img.width, x1)))
    y0, y1 = sorted((max(0, y0), min(page_img.height, y1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError(f"Degenerate crop bbox {crop.bbox_px} on page {crop.page_index}")
    return page_img.crop((x0, y0, x1, y1))


def stack_crops(crops: "list[Crop]", renderers: "dict[str, Optional[PageRenderer]]") -> Image.Image:
    """Crop each bbox from its page (in the renderer named by `crop.doc`)
    and stack them vertically. `renderers` maps "question"/"solution" to
    the PageRenderer for that document."""
    if not crops:
        raise ValueError("stack_crops requires at least one crop")
    pieces = []
    for crop in crops:
        renderer = renderers.get(crop.doc)
        if renderer is None:
            raise ValueError(f"No renderer available for doc {crop.doc!r}")
        pieces.append(crop_piece(crop, renderer))
    return stack_images(pieces)
