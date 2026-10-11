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

import re
from collections.abc import Mapping
from datetime import date, datetime

import pypdfium2 as pdfium
from pydantic import BaseModel, ConfigDict

from crl_bench.catalogs.ecfr import CfrSection
from crl_bench.corpus.ich_dates import IchDate
from crl_bench.extract.normalize import normalize_text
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


def document_text(pdf_bytes: bytes) -> DocText:
    """Text-layer text of a PDF; raises ``TextExtractionError`` when it cannot be read."""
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
                textpage = page.get_textpage()
                try:
                    raw = textpage.get_text_range()
                finally:
                    textpage.close()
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
