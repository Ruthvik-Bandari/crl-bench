"""Normalized document text for the retrieval corpus: PDF text layers and eCFR sections.

PDFs use the pypdfium2 text layer only (no OCR), so the text never depends on a Tesseract
version. Pages go through ``extract.normalize.normalize_text`` and are joined with a blank
line, exactly like the canonical letter text (D-013). Pages with under ``LOW_TEXT_CHARS``
non-space characters are listed in ``low_text_pages``: a scanned guidance yields no text and
no chunks, and the build report names it instead of hiding the gap.

``ich_valid_from`` keeps ``ich-dates.yaml`` authoritative; the page-1 "Current Step 4
version dated" regex is only a fallback (and a build-time cross-check).
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Mapping
from datetime import date, datetime

import pypdfium2 as pdfium
import pytesseract
from PIL import Image
from pydantic import BaseModel, ConfigDict

from crl_bench.catalogs.ecfr import CfrSection
from crl_bench.corpus.ich_dates import IchDate
from crl_bench.extract.normalize import normalize_text
from crl_bench.extract.pages import OCR_DPI, OcrEngine, OcrUnavailableError
from crl_bench.schemas import CharSpan

LOW_TEXT_CHARS = 200
PAGE_SEPARATOR = "\n\n"
_STEP4 = re.compile(r"Current\s+Step\s+4\s+version\s+dated\s+(\d{1,2}\s+\w+\s+\d{4})")


class TextExtractionError(RuntimeError):
    """The PDF could not be opened or read."""


class DocText(BaseModel):
    """A document's normalized text with the spans that locate pages or CFR paragraphs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    page_spans: list[CharSpan] = []  # page n (1-based) is page_spans[n - 1]; PDFs only
    low_text_pages: list[int] = []  # 1-based pages with fewer than LOW_TEXT_CHARS characters
    paragraph_spans: list[tuple[str, CharSpan]] = []  # eCFR only: (label, span) per paragraph


class PinnedTesseract:
    """The PR 2 Tesseract pipeline with the language and page segmentation mode spelled out.

    ``name`` carries the Tesseract version, language and psm, so it is recorded in a document's
    ``extractor`` and a different engine shows up as drift. One OpenMP thread keeps it stable.
    """

    LANG = "eng"
    PSM = 3

    def __init__(self) -> None:
        if shutil.which("tesseract") is None:
            raise OcrUnavailableError("Tesseract not found; install it (brew install tesseract)")
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        self.name = f"tesseract-{pytesseract.get_tesseract_version()}-{self.LANG}-psm{self.PSM}"

    def image_to_text(self, image: Image.Image) -> str:
        return str(pytesseract.image_to_string(image, lang=self.LANG, config=f"--psm {self.PSM}"))


def document_text(pdf_bytes: bytes) -> DocText:
    """Text-layer text of a PDF; raises ``TextExtractionError`` when it cannot be read."""
    return _read(pdf_bytes, None)


def ocr_document_text(pdf_bytes: bytes, engine: OcrEngine) -> DocText:
    """OCR text of every page, for a PDF whose text layer is empty (a scan)."""
    return _read(pdf_bytes, engine)


def _read(pdf_bytes: bytes, engine: OcrEngine | None) -> DocText:
    try:
        pdf = pdfium.PdfDocument(pdf_bytes)
    except pdfium.PdfiumError as exc:
        raise TextExtractionError(f"cannot open PDF: {exc}") from exc
    parts: list[str] = []
    spans: list[CharSpan] = []
    low: list[int] = []
    pos = 0
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            try:
                if engine is None:
                    textpage = page.get_textpage()
                    try:
                        raw = textpage.get_text_range()
                    finally:
                        textpage.close()
                else:
                    raw = engine.image_to_text(page.render(scale=OCR_DPI / 72).to_pil())
            except pdfium.PdfiumError as exc:
                raise TextExtractionError(f"cannot read page {i + 1}: {exc}") from exc
            finally:
                page.close()
            text = normalize_text(raw)
            if i:
                pos += len(PAGE_SEPARATOR)
            spans.append(CharSpan(start=pos, end=pos + len(text)))
            if len("".join(text.split())) < LOW_TEXT_CHARS:
                low.append(i + 1)
            parts.append(text)
            pos += len(text)
    finally:
        pdf.close()
    return DocText(text=PAGE_SEPARATOR.join(parts), page_spans=spans, low_text_pages=low)


def cfr_document_text(section: CfrSection) -> DocText:
    """Heading line, then one ``"<label> <text>"`` line per paragraph, joined by newlines."""
    lines = [f"§ {section.section_id} {section.heading}".strip()]
    spans: list[tuple[str, CharSpan]] = []
    pos = len(lines[0])
    for para in section.paragraphs:
        line = f"{para.label} {para.text}".strip()
        pos += 1  # the "\n" before the line
        spans.append((para.label, CharSpan(start=pos, end=pos + len(line))))
        lines.append(line)
        pos += len(line)
    return DocText(text="\n".join(lines), paragraph_spans=spans)


def ich_step4_date(page1_text: str) -> date | None:
    """The "Current Step 4 version dated <d Month yyyy>" date of a cover page, or ``None``."""
    match = _STEP4.search(page1_text)
    if match is None:
        return None
    try:
        return datetime.strptime(" ".join(match.group(1).split()), "%d %B %Y").date()
    except ValueError:
        return None


def ich_valid_from(
    code: str, page1_text: str, dates: Mapping[str, IchDate]
) -> tuple[date | None, str]:
    """``(valid_from, source)``: the committed yaml wins, then the page-1 line, else undated.

    An undated ICH document (``None``) is never eligible under the point-in-time rule.
    """
    entry = dates.get(code)
    if entry is not None:
        return entry.date, "ich_dates_yaml"
    found = ich_step4_date(page1_text)
    return (found, "ich_step4_page1") if found is not None else (None, "ich_dates_yaml")
