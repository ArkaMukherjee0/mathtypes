"""Assemble one or more page crops (possibly spanning pages) into a single
vertically-stacked PNG representing one question (in one language)."""

from typing import NamedTuple

from PIL import Image

from pdf_render import PageRenderer

SEPARATOR_PX = 12
SEPARATOR_COLOR = (255, 255, 255)


class Crop(NamedTuple):
    page_index: int  # 0-indexed PDF page
    bbox_px: tuple[int, int, int, int]  # (x0, y0, x1, y1) in rendered-page pixels


def stack_crops(crops: list[Crop], renderer: PageRenderer) -> Image.Image:
    """Crop each bbox from its rendered page and stack them vertically,
    left-aligned on a white canvas as wide as the widest crop."""
    if not crops:
        raise ValueError("stack_crops requires at least one crop")

    pieces: list[Image.Image] = []
    for crop in crops:
        page_img = renderer.render(crop.page_index)
        x0, y0, x1, y1 = crop.bbox_px
        x0, x1 = sorted((max(0, x0), min(page_img.width, x1)))
        y0, y1 = sorted((max(0, y0), min(page_img.height, y1)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise ValueError(f"Degenerate crop bbox {crop.bbox_px} on page {crop.page_index}")
        pieces.append(page_img.crop((x0, y0, x1, y1)))

    total_width = max(p.width for p in pieces)
    total_height = sum(p.height for p in pieces) + SEPARATOR_PX * (len(pieces) - 1)

    canvas = Image.new("RGB", (total_width, total_height), SEPARATOR_COLOR)
    y_cursor = 0
    for piece in pieces:
        canvas.paste(piece, (0, y_cursor))
        y_cursor += piece.height + SEPARATOR_PX

    return canvas
