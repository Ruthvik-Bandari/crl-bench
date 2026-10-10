"""Page-level text extraction from stored PDFs, with an OCR fallback.

Each PDF yields ``<out_dir>/<archive>/<pdf sha256>.jsonl``: one :class:`PageText` row per page,
in page order. A page is OCR'd when its text layer is thin or an image covers much of it; the
OCR text is used only when clearly longer than the layer text.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_raw
import pytesseract
from PIL import Image
from pydantic import ValidationError

from crl_bench.extract.redaction import is_fully_redacted
from crl_bench.hashing import sha256_file
from crl_bench.io import write_jsonl
from crl_bench.schemas import PageText, PdfRecord

EXTRACTOR_VERSION = "pages-1"
MIN_LAYER_CHARS = 200
IMAGE_AREA_OCR_RATIO = 0.5
OCR_WIN_FACTOR = 1.2
OCR_DPI = 300


class OcrUnavailableError(RuntimeError):
    """Tesseract is not installed."""


class PdfExtractionError(RuntimeError):
    """One PDF could not be extracted; the message names the file, archive and path."""


class OcrEngine(Protocol):
    name: str

    def image_to_text(self, image: Image.Image) -> str: ...


class TesseractEngine:
    def __init__(self) -> None:
        if shutil.which("tesseract") is None:
            raise OcrUnavailableError(
                "Tesseract not found. Install it: `brew install tesseract` (macOS) or "
                "`apt-get install tesseract-ocr` (Debian/Ubuntu)."
            )
        self.name = f"tesseract {pytesseract.get_tesseract_version()}"

    def image_to_text(self, image: Image.Image) -> str:
        return str(pytesseract.image_to_string(image))


@dataclass(frozen=True, slots=True)
class ExtractionStats:
    pdfs_done: int
    pdfs_skipped: int
    pages: int
    ocr_pages: int
    ocr_used_pages: int
    fully_redacted_pages: int
    seconds: float


def pdf_output_path(out_dir: Path, record: PdfRecord) -> Path:
    return out_dir / record.source_archive.value / f"{record.member_sha256}.jsonl"


def _image_area_ratio(page: pdfium.PdfPage) -> float:
    width, height = page.get_size()
    area = width * height
    if area <= 0:
        return 0.0
    total = 0.0
    for obj in page.get_objects(filter=(pdfium_raw.FPDF_PAGEOBJ_IMAGE,)):
        left, bottom, right, top = obj.get_bounds()
        total += max(0.0, right - left) * max(0.0, top - bottom)
    return float(min(1.0, total / area))


def _extract_page(
    page: pdfium.PdfPage, pdf_sha256: str, page_no: int, engine: OcrEngine
) -> PageText:
    textpage = page.get_textpage()
    try:
        layer_text = textpage.get_text_range()
    finally:
        textpage.close()
    layer_chars = len(layer_text.strip())
    ratio = _image_area_ratio(page)

    text, method = layer_text, "text_layer"
    ocr_chars: int | None = None
    ocr_engine: str | None = None
    if layer_chars < MIN_LAYER_CHARS or ratio >= IMAGE_AREA_OCR_RATIO:
        ocr_text = engine.image_to_text(page.render(scale=OCR_DPI / 72).to_pil())
        ocr_chars = len(ocr_text.strip())
        ocr_engine = engine.name
        if ocr_chars > OCR_WIN_FACTOR * layer_chars:
            text, method = ocr_text, "ocr"
    return PageText(
        pdf_sha256=pdf_sha256,
        page_no=page_no,
        method=method,  # type: ignore[arg-type]
        text=text,
        layer_chars=layer_chars,
        ocr_chars=ocr_chars,
        image_area_ratio=ratio,
        fully_redacted=is_fully_redacted(text),
        extractor_version=EXTRACTOR_VERSION,
        ocr_engine=ocr_engine,
    )


def extract_pdf_pages(pdf_path: Path, pdf_sha256: str, engine: OcrEngine) -> list[PageText]:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        rows = []
        for i in range(len(doc)):
            page = doc[i]
            try:
                rows.append(_extract_page(page, pdf_sha256, i + 1, engine))
            finally:
                page.close()
        return rows
    finally:
        doc.close()


def _page_count(pdf_path: Path) -> int:
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def _read_rows(path: Path) -> list[PageText] | None:
    try:
        lines = path.read_text("utf-8").splitlines()
        return [PageText.model_validate_json(line) for line in lines]
    except (OSError, ValueError, ValidationError):
        return None


def load_pdf_pages(out_dir: Path, record: PdfRecord) -> list[PageText]:
    """Read the stored page rows of one PDF; raises if missing or malformed."""
    path = pdf_output_path(out_dir, record)
    rows = _read_rows(path)
    if rows is None:
        raise FileNotFoundError(f"page rows for {record.file_name} missing or invalid: {path}")
    return rows


def _is_current(out_path: Path, pdf_path: Path, engine_name: str) -> list[PageText] | None:
    """Existing rows when complete, from this extractor version and this OCR engine."""
    if not out_path.is_file():
        return None
    rows = _read_rows(out_path)
    if rows is None or any(r.extractor_version != EXTRACTOR_VERSION for r in rows):
        return None
    if any(r.ocr_engine is not None and r.ocr_engine != engine_name for r in rows):
        return None
    return rows if len(rows) == _page_count(pdf_path) else None


def _extract_record(
    record: PdfRecord, pdf_path: Path, out_path: Path, engine: OcrEngine
) -> tuple[list[PageText], bool]:
    """Rows for one PDF and whether they were freshly extracted."""
    rows = _is_current(out_path, pdf_path, engine.name)
    if rows is not None:
        return rows, False
    actual = sha256_file(pdf_path)
    if actual != record.member_sha256:
        raise ValueError(
            f"stored PDF sha256 {actual[:12]} does not match member_sha256 "
            f"{record.member_sha256[:12]}"
        )
    rows = extract_pdf_pages(pdf_path, record.member_sha256, engine)
    write_jsonl(out_path, rows)
    return rows, True


def extract_all(
    records: list[PdfRecord], raw_dir: Path, out_dir: Path, engine: OcrEngine
) -> ExtractionStats:
    start = time.monotonic()
    done = skipped = pages = ocr_pages = ocr_used = redacted = 0
    for record in records:
        pdf_path = (
            raw_dir
            / "openfda-crl-pdfs"
            / record.source_archive.value
            / f"{record.member_sha256}.pdf"
        )
        out_path = pdf_output_path(out_dir, record)
        try:
            rows, fresh = _extract_record(record, pdf_path, out_path, engine)
        except (pdfium.PdfiumError, OSError, ValueError) as exc:
            raise PdfExtractionError(
                f"{record.file_name} ({record.source_archive.value} archive, {pdf_path}): {exc}"
            ) from exc
        if fresh:
            done += 1
        else:
            skipped += 1
        pages += len(rows)
        ocr_pages += sum(r.ocr_chars is not None for r in rows)
        ocr_used += sum(r.method == "ocr" for r in rows)
        redacted += sum(r.fully_redacted for r in rows)
    return ExtractionStats(
        done, skipped, pages, ocr_pages, ocr_used, redacted, time.monotonic() - start
    )
