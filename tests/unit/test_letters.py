from __future__ import annotations

import json
import platform
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from crl_bench.extract import pages as pages_module
from crl_bench.extract.letters import (
    EXTRACTOR_VERSION,
    MIN_USABLE_CHARS,
    ExtractionResult,
    MixedOcrEngineError,
    build_all,
    build_letter,
    extract_letters,
    join_pages,
    render_report,
)
from crl_bench.extract.meta import build_meta, tessdata_sha256
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.ingest.openfda import Letter
from crl_bench.io import write_jsonl
from crl_bench.schemas import (
    CharSpan,
    ExclusionReason,
    ExtractedLetter,
    ExtractionMeta,
    ExtractionQuality,
    LetterRecord,
    PageSpan,
    PageText,
    PdfArchiveInfo,
    PdfRecord,
    PdfSnapshotMeta,
    SourceArchive,
)

SHA = "b" * 64
A = SourceArchive.APPROVED


def record(
    letter_id: str, file_name: str, exclusion: ExclusionReason | None = None
) -> LetterRecord:
    return LetterRecord(
        letter_id=letter_id,
        source_archive=A,
        source_file_name=file_name,
        letter_date=None,
        letter_type=None,
        application_numbers=[],
        application_type=None,
        company_name=None,
        family_id=f"fam-{letter_id}",
        text_sha256=None,
        text_chars=0,
        exclusion=exclusion,
    )


def page(no: int, text: str, *, ocr: bool = False, redacted: bool = False) -> PageText:
    return PageText(
        pdf_sha256=SHA,
        page_no=no,
        method="ocr" if ocr else "text_layer",
        text=text,
        layer_chars=len(text),
        ocr_chars=len(text) if ocr else None,
        image_area_ratio=0.0,
        fully_redacted=redacted,
        extractor_version="pages-1",
        ocr_engine="fake" if ocr else None,
    )


def pdf(file_name: str, letter_ids: list[str]) -> PdfRecord:
    return PdfRecord(
        file_name=file_name, source_archive=A, member_sha256=SHA, bytes=1, letter_ids=letter_ids
    )


def test_page_offsets_round_trip_and_redactions_index_canonical_text() -> None:
    pages = [page(1, "First page (b)(4) text"), page(2, ""), page(3, "Third (b)(6) page")]
    letter = Letter(record("l1", "l1.pdf"), "openfda text")
    res = build_letter(letter, pdf("l1.pdf", ["l1"]), lambda _r: pages)
    ext = res.letter
    assert ext.text_source == "pdf"
    assert ext.text == "\n\n".join(p.text for p in pages)
    assert len(ext.page_spans) == 3
    for ps, p in zip(ext.page_spans, pages, strict=True):
        assert ext.text[ps.span.start : ps.span.end] == p.text
    assert [r.exemption for r in ext.redactions] == ["b4", "b6"]
    for r in ext.redactions:
        assert ext.text[r.span.start : r.span.end] == r.raw
    assert ext.text_sha256 == sha256_text(ext.text)


def test_leading_blank_page_does_not_shift_offsets() -> None:
    text, spans = join_pages([page(1, ""), page(2, "abc")])
    assert text == "\n\nabc"
    assert text[spans[1].span.start : spans[1].span.end] == "abc"


def test_multi_letter_pdf_falls_back_to_openfda() -> None:
    letter = Letter(record("l1", "m.pdf"), "openfda body (b)(4)")

    def boom(_r: PdfRecord) -> list[PageText]:
        raise AssertionError("pages must not be read")

    res = build_letter(letter, pdf("m.pdf", ["l1", "l2"]), boom)
    assert res.letter.text_source == "openfda"
    assert res.letter.text == "openfda body (b)(4)"
    assert res.letter.page_spans == []
    assert res.quality.pdf_chars is None
    assert res.quality.pages is None
    assert res.quality.ocr_pages == 0
    assert res.quality.fully_redacted_pages is None
    assert res.letter.fully_redacted_pages is None


def test_no_pdf_falls_back_and_excluded_letters_are_skipped() -> None:
    letters = [
        Letter(record("b", "none.pdf"), "x" * 600),
        Letter(record("a", "z.pdf", ExclusionReason.DUPLICATE), "dup"),
    ]
    out = build_all(letters, [], lambda _r: [])
    assert [r.quality.letter_id for r in out] == ["b"]
    assert out[0].quality.text_source == "openfda"


def test_usable_boundaries() -> None:
    def usable(n: int) -> bool:
        pages = [page(1, "x" * n)]
        letter = Letter(record("l", "l.pdf"), "")
        return build_letter(letter, pdf("l.pdf", ["l"]), lambda _r: pages).quality.usable

    assert not usable(MIN_USABLE_CHARS - 1)
    assert usable(MIN_USABLE_CHARS)
    letter = Letter(record("l", "l.pdf"), "y" * MIN_USABLE_CHARS)
    assert build_letter(letter, None, lambda _r: []).quality.usable


def test_all_pages_fully_redacted_is_unusable_but_one_clean_page_is_usable() -> None:
    letter = Letter(record("l", "l.pdf"), "")
    body = "x" * 600
    red = "Page 1\n(b) (4)\n"
    # Redaction is recomputed from the page text, so the stored flag is irrelevant.
    all_red = [page(1, red), page(2, red)]
    some = [page(1, red), page(2, body)]
    assert not build_letter(letter, pdf("l.pdf", ["l"]), lambda _r: all_red).quality.usable
    res = build_letter(letter, pdf("l.pdf", ["l"]), lambda _r: some)
    assert res.quality.usable
    assert res.letter.fully_redacted_pages == [1]


def test_statute_matches_are_counted_as_suppressed() -> None:
    letter = Letter(record("l", "l.pdf"), "")
    res = build_letter(
        letter, pdf("l.pdf", ["l"]), lambda _r: [page(1, "section 505(b)(2) and (b)(4) here")]
    )
    assert res.raw_markers == 2
    assert res.quality.redactions == 1
    report, _ = render_report([res])
    assert "suppressed in canonical text: 1" in report


def _write_export(tmp_path: Path, page_rows: list[PageText]) -> tuple[Path, Path, Path]:
    """One letter with a PDF (pages given) and one openFDA-only letter. Returns the dirs."""
    secret = "SECRETLETTERBODY " * 50
    letters = [Letter(record("l1", "l1.pdf"), "ignored"), Letter(record("l2", "o.pdf"), secret)]
    raw = tmp_path / "raw" / "openfda-crl" / "2026-10-05"
    raw.mkdir(parents=True)
    rows = []
    for lt in letters:
        d = json.loads(lt.record.model_dump_json())
        d["text"] = lt.text
        d["text_sha256"] = sha256_text(lt.text)
        d["text_chars"] = len(lt.text)
        rows.append(d)
    (raw / "letters.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    manifests = tmp_path / "manifests"
    recs = [pdf("l1.pdf", ["l1"])]
    write_jsonl(manifests / "openfda-crl-pdfs-2026-10-05.jsonl", recs)
    manifest_bytes = (manifests / "openfda-crl-pdfs-2026-10-05.jsonl").read_bytes()
    meta = PdfSnapshotMeta(
        source="openfda_crl_pdfs",
        letters_export_date=date(2026, 10, 5),
        letters_manifest_sha256=SHA,
        archives=[
            PdfArchiveInfo(
                source_archive=A,
                url="https://x",
                archive_sha256=SHA,
                archive_bytes=1,
                member_count=1,
                non_pdf_members=0,
            )
        ],
        downloaded_at=datetime.now(UTC),
        record_count=1,
        manifest_sha256=sha256_bytes(manifest_bytes),
    )
    (manifests / "openfda-crl-pdfs-2026-10-05.meta.json").write_text(
        meta.model_dump_json(), "utf-8"
    )
    pages_dir = tmp_path / "pages"
    write_jsonl(pages_dir / "approved" / f"{SHA}.jsonl", page_rows)
    return tmp_path / "raw", manifests, pages_dir


def _run_export(tmp_path: Path, page_rows: list[PageText]) -> ExtractionResult:
    raw, manifests, pages_dir = _write_export(tmp_path, page_rows)
    return extract_letters(
        raw,
        manifests,
        pages_dir,
        tmp_path / "interim",
        tmp_path / "reports" / "q.md",
        date(2026, 10, 5),
    )


def test_extract_letters_ignores_stored_fully_redacted_flag(tmp_path: Path) -> None:
    red = "Page 1\n(b) (4)\n"
    body = "x" * 600
    # Stored flags deliberately contradict the page text; the outcome must not depend on them.
    honest = [page(1, red, redacted=True), page(2, body, redacted=False)]
    flipped = [page(1, red, redacted=False), page(2, body, redacted=True)]
    outcomes = []
    for name, rows in (("a", honest), ("b", flipped)):
        res = _run_export(tmp_path / name, rows)
        ext = next(
            ExtractedLetter.model_validate_json(line)
            for line in res.extracted_path.read_text("utf-8").splitlines()
            if json.loads(line)["letter_id"] == "l1"
        )
        qual = next(
            ExtractionQuality.model_validate_json(line)
            for line in res.manifest_path.read_text("utf-8").splitlines()
            if json.loads(line)["letter_id"] == "l1"
        )
        outcomes.append((ext.fully_redacted_pages, qual.fully_redacted_pages, qual.usable))
    assert outcomes[0] == outcomes[1] == ([1], 1, True)


def test_quality_rows_and_report_have_no_text(tmp_path: Path) -> None:
    assert "text" not in ExtractionQuality.model_fields
    res = _run_export(tmp_path, [page(1, "PDFBODY " * 80)])
    assert res.m0_pass
    manifest = res.manifest_path.read_text("utf-8")
    report = res.report_path.read_text("utf-8")
    for out in (manifest, report):
        assert "SECRETLETTERBODY" not in out
        assert "PDFBODY" not in out
    assert all("text" not in json.loads(line) for line in manifest.splitlines())
    assert "PDFBODY" in res.extracted_path.read_text("utf-8")
    assert "fully redacted pages unknown" in report


def test_extraction_meta_contents_and_determinism(tmp_path: Path) -> None:
    res = _run_export(tmp_path, [page(1, "PDFBODY " * 80), page(2, "OCR " * 80, ocr=True)])
    meta_path = res.manifest_path.with_name("extraction-2026-10-05.meta.json")
    meta = ExtractionMeta.model_validate_json(meta_path.read_text("utf-8"))
    assert meta.letters_export_date == date(2026, 10, 5)
    assert meta.letters_extractor_version == EXTRACTOR_VERSION == "letters-2"
    assert meta.pages_extractor_version == pages_module.EXTRACTOR_VERSION
    assert meta.ocr_engines == ["fake"]
    assert meta.pypdfium2_version
    assert meta.pdfium_version
    assert meta.platform.system == platform.system()
    assert meta.platform.python == platform.python_version()
    assert meta.manifest_sha256 == sha256_bytes(res.manifest_path.read_bytes())
    first = meta_path.read_bytes()
    again = _run_export(
        tmp_path / "again", [page(1, "PDFBODY " * 80), page(2, "OCR " * 80, ocr=True)]
    )
    assert again.manifest_path.read_bytes() == res.manifest_path.read_bytes()
    assert again.manifest_path.with_name(meta_path.name).read_bytes() == first


def test_mixed_ocr_engines_are_refused(tmp_path: Path) -> None:
    other = page(2, "OCR " * 80, ocr=True).model_copy(update={"ocr_engine": "other 2"})
    with pytest.raises(MixedOcrEngineError, match=r"fake, other 2"):
        _run_export(tmp_path, [page(1, "A " * 100, ocr=True), other])


def test_build_meta_lists_sorted_distinct_non_null_engines() -> None:
    rows = [
        page(1, "a", ocr=True),
        page(2, "b"),
        page(3, "c", ocr=True).model_copy(update={"ocr_engine": "aaa"}),
    ]
    meta = build_meta(date(2026, 10, 5), "p", "l", rows, SHA, None)
    assert meta.ocr_engines == ["aaa", "fake"]
    assert meta.tessdata_sha256 is None


def test_tessdata_sha256_lookup_order(tmp_path: Path) -> None:
    by_env = tmp_path / "env"
    by_env.mkdir()
    (by_env / "eng.traineddata").write_bytes(b"env-data")
    by_list = tmp_path / "list"
    by_list.mkdir()
    (by_list / "eng.traineddata").write_bytes(b"list-data")
    listing = f'List of available languages in "{by_list}/" (1):\neng\n'
    assert tessdata_sha256({"TESSDATA_PREFIX": str(by_env)}, lambda: listing) == sha256_bytes(
        b"env-data"
    )
    assert tessdata_sha256({}, lambda: listing) == sha256_bytes(b"list-data")
    assert tessdata_sha256({}, lambda: "") is None
    assert tessdata_sha256({"TESSDATA_PREFIX": str(tmp_path / "nope")}, lambda: listing) is None


def test_normalization_applies_per_page_before_joining() -> None:
    raw_pages = [
        page(1, "one\r\ndash\ufffe\nboard \ue001 item"),
        page(2, "caf\u0065\u0301 (b)(4)\x0c end"),
    ]
    res = build_letter(Letter(record("l", "l.pdf"), "x"), pdf("l.pdf", ["l"]), lambda _r: raw_pages)
    ext = res.letter
    assert ext.text == "one\ndashboard \u2022 item\n\ncaf\u00e9 (b)(4)  end"
    for ps, expected in zip(
        ext.page_spans, ["one\ndashboard \u2022 item", "caf\u00e9 (b)(4)  end"], strict=True
    ):
        assert ext.text[ps.span.start : ps.span.end] == expected
    (red,) = ext.redactions
    assert ext.text[red.span.start : red.span.end] == "(b)(4)"
    assert raw_pages[0].text.count("\r") == 1  # raw page rows are untouched


def test_openfda_fallback_text_is_normalized() -> None:
    letter = Letter(record("l", "none.pdf"), "a\r\nb\ufffe\nc")
    res = build_letter(letter, None, lambda _r: [])
    assert res.letter.text == "a\nbc"
    assert res.quality.openfda_chars == 4


def test_report_counts_fully_redacted_over_pdf_letters_only() -> None:
    red = "Page 1\n(b) (4)"
    pdf_res = build_letter(
        Letter(record("p", "p.pdf"), ""),
        pdf("p.pdf", ["p"]),
        lambda _r: [page(1, red), page(2, "x" * 600)],
    )
    fda_res = build_letter(Letter(record("o", "o.pdf"), "y" * 600), None, lambda _r: [])
    assert pdf_res.quality.fully_redacted_pages == 1
    assert fda_res.quality.fully_redacted_pages is None
    report, _ = render_report([pdf_res, fda_res])
    assert "Fully redacted pages: 1" in report
    assert "at least one fully redacted page: 1" in report


def _letter_fields(**extra: object) -> dict[str, object]:
    return {
        "letter_id": "l",
        "text": "abc",
        "text_sha256": sha256_text("abc"),
        "redactions": [],
        "extractor_version": "letters-2",
        **extra,
    }


def test_extracted_letter_source_invariants() -> None:
    span = [PageSpan(page_no=1, span=CharSpan(start=0, end=3))]
    ok: list[dict[str, object]] = [
        {"text_source": "pdf", "page_spans": span, "fully_redacted_pages": []},
        {"text_source": "openfda", "page_spans": [], "fully_redacted_pages": None},
    ]
    bad: list[dict[str, object]] = [
        {"text_source": "pdf", "page_spans": [], "fully_redacted_pages": []},
        {"text_source": "openfda", "page_spans": span, "fully_redacted_pages": None},
        {"text_source": "pdf", "page_spans": span, "fully_redacted_pages": None},
        {"text_source": "openfda", "page_spans": [], "fully_redacted_pages": []},
    ]
    for extra in ok:
        ExtractedLetter.model_validate(_letter_fields(**extra))
    for extra in bad:
        with pytest.raises(ValidationError):
            ExtractedLetter.model_validate(_letter_fields(**extra))


def test_extraction_quality_source_invariants() -> None:
    def fields(**extra: object) -> dict[str, object]:
        return {
            "letter_id": "l",
            "text_sha256": "0" * 64,
            "chars": 1,
            "openfda_chars": 1,
            "redactions": 0,
            "openfda_redactions": 0,
            "ocr_pages": 0,
            "usable": True,
            **extra,
        }

    ok: list[dict[str, object]] = [
        {"text_source": "pdf", "pdf_chars": 1, "pages": 1, "fully_redacted_pages": 0},
        {"text_source": "openfda", "pdf_chars": None, "pages": None, "fully_redacted_pages": None},
    ]
    bad: list[dict[str, object]] = [
        {"text_source": "pdf", "pdf_chars": None, "pages": 1, "fully_redacted_pages": 0},
        {"text_source": "pdf", "pdf_chars": 1, "pages": None, "fully_redacted_pages": 0},
        {"text_source": "pdf", "pdf_chars": 1, "pages": 1, "fully_redacted_pages": None},
        {"text_source": "openfda", "pdf_chars": 1, "pages": None, "fully_redacted_pages": None},
        {"text_source": "openfda", "pdf_chars": None, "pages": None, "fully_redacted_pages": 0},
    ]
    for extra in ok:
        ExtractionQuality.model_validate(fields(**extra))
    for extra in bad:
        with pytest.raises(ValidationError):
            ExtractionQuality.model_validate(fields(**extra))
