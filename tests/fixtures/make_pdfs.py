"""Build the synthetic fixture PDFs in ``tests/fixtures/pdfs/`` (needs reportlab, a dev dep).

Run: ``uv run python tests/fixtures/make_pdfs.py``. The output is committed; nothing here is
real letter text.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

OUT = Path(__file__).resolve().parent / "pdfs"
PAGE_W, PAGE_H = 612, 792
PARAGRAPH = (
    "This synthetic paragraph exists only to give the text layer more than two hundred "
    "characters so that the extractor sees a healthy page and does not need any OCR at all."
)
IMAGE_WORDS = ["DEFICIENCY", "SYNTHETIC", "LETTER"]


def _canvas(name: str) -> Canvas:
    return Canvas(str(OUT / name), pagesize=(PAGE_W, PAGE_H), invariant=1)


def make_text_pdf() -> None:
    c = _canvas("text_two_pages.pdf")
    for n in (1, 2):
        c.drawString(72, 720, f"Page {n} of the synthetic text fixture")
        for i, chunk in enumerate((PARAGRAPH[:90], PARAGRAPH[90:])):
            c.drawString(72, 690 - 14 * i, chunk)
        c.showPage()
    c.save()


def make_image_pdf() -> None:
    """One page that is a single full-page image of rendered text, with no text layer."""
    img = Image.new("L", (1275, 1650), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=110)
    for i, word in enumerate(IMAGE_WORDS):
        draw.text((100, 200 + 250 * i), word, fill=0, font=font)
    c = _canvas("image_only.pdf")
    c.drawImage(ImageReader(img.convert("1")), 0, 0, PAGE_W, PAGE_H)
    c.showPage()
    c.save()


def make_redacted_pdf() -> None:
    c = _canvas("redacted.pdf")
    c.drawString(72, 720, "Page 3 — STN 000000 — Dr. Test")
    c.drawString(72, 690, "(b) (4)")
    c.showPage()
    c.save()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_text_pdf()
    make_image_pdf()
    make_redacted_pdf()
