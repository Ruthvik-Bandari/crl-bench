from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.extract import pages
from crl_bench.extract.pages import (
    PdfExtractionError,
    TesseractEngine,
    extract_all,
    extract_pdf_pages,
)
from crl_bench.hashing import sha256_bytes, sha256_file
from crl_bench.schemas import PageText, PdfRecord, SourceArchive

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "pdfs"
SHA = "a" * 64


class FakeEngine:
    name = "fake 1.0"

    def __init__(self, text: str = "ocr words here") -> None:
        self.text = text
        self.calls = 0

    def image_to_text(self, image: Image.Image) -> str:
        assert image.width > 1000  # rendered at 300 dpi
        self.calls += 1
        return self.text


def test_text_pdf_is_not_ocrd() -> None:
    engine = FakeEngine()
    rows = extract_pdf_pages(FIXTURES / "text_two_pages.pdf", SHA, engine)
    assert [r.page_no for r in rows] == [1, 2]
    assert all(r.method == "text_layer" and r.ocr_chars is None for r in rows)
    assert all(r.ocr_engine is None and not r.fully_redacted for r in rows)
    assert all(r.layer_chars >= 200 and r.image_area_ratio == 0 for r in rows)
    assert "synthetic text fixture" in rows[0].text
    assert engine.calls == 0


def test_image_page_is_ocrd_and_uses_ocr_text() -> None:
    engine = FakeEngine("DEFICIENCY SYNTHETIC LETTER")
    (row,) = extract_pdf_pages(FIXTURES / "image_only.pdf", SHA, engine)
    assert engine.calls == 1
    assert row.layer_chars == 0
    assert row.image_area_ratio >= 0.9
    assert row.method == "ocr"
    assert row.text == "DEFICIENCY SYNTHETIC LETTER"
    assert row.ocr_chars == len("DEFICIENCY SYNTHETIC LETTER")
    assert row.ocr_engine == "fake 1.0"
    assert row.extractor_version == pages.EXTRACTOR_VERSION


def test_redacted_page_is_flagged_and_keeps_layer_text_when_ocr_not_longer() -> None:
    engine = FakeEngine("(b) (4)")  # thin layer -> OCR runs, but is not 1.2x longer
    (row,) = extract_pdf_pages(FIXTURES / "redacted.pdf", SHA, engine)
    assert engine.calls == 1
    assert row.method == "text_layer"
    assert row.ocr_chars is not None
    assert "(b) (4)" in row.text
    assert row.fully_redacted is True


def _records(tmp_path: Path) -> tuple[list[PdfRecord], Path]:
    raw = tmp_path / "raw"
    records = []
    for name in ("text_two_pages", "image_only", "redacted"):
        sha = sha256_file(FIXTURES / f"{name}.pdf")
        target = raw / "openfda-crl-pdfs" / "approved" / f"{sha}.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIXTURES / f"{name}.pdf", target)
        records.append(
            PdfRecord(
                file_name=f"{name}.pdf",
                source_archive=SourceArchive.APPROVED,
                member_sha256=sha,
                bytes=target.stat().st_size,
                letter_ids=[],
            )
        )
    return records, raw


def test_extract_all_writes_jsonl_and_resumes(tmp_path: Path) -> None:
    records, raw = _records(tmp_path)
    out = tmp_path / "out"
    engine = FakeEngine("DEFICIENCY SYNTHETIC LETTER")
    first = extract_all(records, raw, out, engine)
    assert (first.pdfs_done, first.pdfs_skipped, first.pages) == (3, 0, 4)
    assert (first.ocr_pages, first.ocr_used_pages, first.fully_redacted_pages) == (2, 1, 1)
    path = out / "approved" / f"{records[0].member_sha256}.jsonl"
    written = [PageText.model_validate_json(x) for x in path.read_text("utf-8").splitlines()]
    assert [r.page_no for r in written] == [1, 2]
    assert {r.pdf_sha256 for r in written} == {records[0].member_sha256}

    calls = engine.calls
    second = extract_all(records, raw, out, engine)
    assert (second.pdfs_done, second.pdfs_skipped, second.pages) == (0, 3, 4)
    assert second.ocr_pages == 2
    assert engine.calls == calls


def test_changed_extractor_version_or_truncation_reextracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records, raw = _records(tmp_path)
    out = tmp_path / "out"
    engine = FakeEngine()
    extract_all(records, raw, out, engine)
    calls = engine.calls

    monkeypatch.setattr(pages, "EXTRACTOR_VERSION", "pages-2")
    redo = extract_all(records, raw, out, engine)
    assert redo.pdfs_done == 3
    assert engine.calls > calls

    # Dropping a row makes the page count disagree, so that PDF is redone.
    path = out / "approved" / f"{records[0].member_sha256}.jsonl"
    path.write_text(path.read_text("utf-8").splitlines()[0] + "\n", "utf-8")
    again = extract_all(records, raw, out, engine)
    assert (again.pdfs_done, again.pdfs_skipped) == (1, 2)


def test_changed_ocr_engine_reextracts_only_pdfs_with_ocr_rows(tmp_path: Path) -> None:
    records, raw = _records(tmp_path)
    out = tmp_path / "out"
    extract_all(records, raw, out, FakeEngine())

    class NewEngine(FakeEngine):
        name = "fake 2.0"

    new = NewEngine()
    redo = extract_all(records, raw, out, new)
    # text_two_pages has no OCR'd rows, so it cannot be stale; the other two are.
    assert (redo.pdfs_done, redo.pdfs_skipped) == (2, 1)
    assert new.calls > 0
    again = extract_all(records, raw, out, new)
    assert (again.pdfs_done, again.pdfs_skipped) == (0, 3)


def test_missing_pdf_error_names_file_archive_and_path(tmp_path: Path) -> None:
    records, raw = _records(tmp_path)
    path = raw / "openfda-crl-pdfs" / "approved" / f"{records[1].member_sha256}.pdf"
    path.unlink()
    with pytest.raises(PdfExtractionError) as info:
        extract_all(records, raw, tmp_path / "out", FakeEngine())
    msg = str(info.value)
    assert "image_only.pdf" in msg
    assert "approved" in msg
    assert str(path) in msg


def test_unreadable_pdf_error_names_file(tmp_path: Path) -> None:
    junk = b"not a pdf"
    sha = sha256_bytes(junk)
    path = tmp_path / "raw" / "openfda-crl-pdfs" / "approved" / f"{sha}.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(junk)  # sha matches, so the failure comes from PDFium itself
    record = PdfRecord(
        file_name="junk.pdf",
        source_archive=SourceArchive.APPROVED,
        member_sha256=sha,
        bytes=len(junk),
        letter_ids=[],
    )
    with pytest.raises(PdfExtractionError, match=r"junk\.pdf \(approved archive"):
        extract_all([record], tmp_path / "raw", tmp_path / "out", FakeEngine())


def test_stored_pdf_sha_mismatch_raises_before_extracting(tmp_path: Path) -> None:
    records, raw = _records(tmp_path)
    path = raw / "openfda-crl-pdfs" / "approved" / f"{records[0].member_sha256}.pdf"
    shutil.copy(FIXTURES / "redacted.pdf", path)  # valid PDF, wrong content
    engine = FakeEngine()
    with pytest.raises(PdfExtractionError, match=r"text_two_pages\.pdf.*does not match"):
        extract_all(records, raw, tmp_path / "out", engine)
    assert not (tmp_path / "out" / "approved" / f"{records[0].member_sha256}.jsonl").exists()


def test_cli_fails_clearly_without_tesseract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    result = CliRunner().invoke(app, ["extract", "pages"])
    assert result.exit_code == 1
    assert "brew install tesseract" in result.stderr


@pytest.mark.ocr
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_real_tesseract_reads_image_fixture() -> None:
    engine = TesseractEngine()
    assert engine.name.startswith("tesseract ")
    (row,) = extract_pdf_pages(FIXTURES / "image_only.pdf", SHA, engine)
    assert row.method == "ocr"
    assert "DEFICIENCY" in row.text.upper()
