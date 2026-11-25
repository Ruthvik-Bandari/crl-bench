"""Choose the canonical text of each included letter and report extraction quality.

A letter whose PDF holds only that letter uses the PDF page texts joined by a blank line, with
exact page offsets. Letters in multi-letter PDFs, or without a PDF, keep the openFDA text.
Outputs: ``extracted.jsonl`` (contains text; git-ignored) and a text-free quality manifest.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from crl_bench.extract import pages as pages_module
from crl_bench.extract.meta import build_meta, tessdata_sha256
from crl_bench.extract.normalize import normalize_text
from crl_bench.extract.pages import load_pdf_pages
from crl_bench.extract.redaction import MARKER_RE, find_redactions, is_fully_redacted
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.ingest.openfda import Letter, load_letters
from crl_bench.ingest.pdfs import load_pdf_records
from crl_bench.io import atomic_write_text, write_jsonl
from crl_bench.schemas import (
    CharSpan,
    ExtractedLetter,
    ExtractionQuality,
    PageSpan,
    PageText,
    PdfRecord,
)

EXTRACTOR_VERSION = "letters-2"
PAGE_SEPARATOR = "\n\n"
MIN_USABLE_CHARS = 500
M0_USABLE_SHARE = 0.80

PageLoader = Callable[[PdfRecord], list[PageText]]


@dataclass(frozen=True, slots=True)
class LetterResult:
    letter: ExtractedLetter
    quality: ExtractionQuality
    raw_markers: int


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    results: list[LetterResult]
    manifest_path: Path
    extracted_path: Path
    report_path: Path
    m0_pass: bool


class MixedOcrEngineError(RuntimeError):
    """The pages feeding the letters were OCR'd by more than one engine."""


def join_pages(pages: list[PageText]) -> tuple[str, list[PageSpan]]:
    """Join normalized page texts; spans index the returned (normalized) text."""
    parts: list[str] = []
    spans: list[PageSpan] = []
    pos = 0
    for i, page in enumerate(pages):
        page_text = normalize_text(page.text)
        if i:
            pos += len(PAGE_SEPARATOR)
        spans.append(
            PageSpan(page_no=page.page_no, span=CharSpan(start=pos, end=pos + len(page_text)))
        )
        parts.append(page_text)
        pos += len(page_text)
    return PAGE_SEPARATOR.join(parts), spans


def build_letter(letter: Letter, pdf: PdfRecord | None, load_pages: PageLoader) -> LetterResult:
    """Canonical text, redactions and quality row for one included letter."""
    record = letter.record
    openfda_text = normalize_text(letter.text)
    openfda_chars = len(openfda_text)
    openfda_redactions = len(find_redactions(openfda_text))
    pages: list[PageText] = []
    if pdf is not None and len(pdf.letter_ids) == 1:
        pages = load_pages(pdf)
    if pages:
        text, spans = join_pages(pages)
        source = "pdf"
    else:
        text, spans, source = openfda_text, [], "openfda"
    redactions = find_redactions(text)
    # Recomputed on normalized page text with the current rules, not the stored page flag.
    redacted_pages: list[int] | None = None
    if source == "pdf":
        redacted_pages = [
            p.page_no
            for p, span in zip(pages, spans, strict=True)
            if is_fully_redacted(text[span.span.start : span.span.end])
        ]
    chars = len(text)
    usable = chars >= MIN_USABLE_CHARS and not (pages and len(redacted_pages or []) == len(pages))
    extracted = ExtractedLetter(
        letter_id=record.letter_id,
        text_source=source,  # type: ignore[arg-type]
        text=text,
        text_sha256=sha256_text(text),
        page_spans=spans,
        redactions=redactions,
        fully_redacted_pages=redacted_pages,
        extractor_version=EXTRACTOR_VERSION,
    )
    quality = ExtractionQuality(
        letter_id=record.letter_id,
        text_source=source,  # type: ignore[arg-type]
        text_sha256=extracted.text_sha256,
        chars=chars,
        openfda_chars=openfda_chars,
        pdf_chars=chars if source == "pdf" else None,
        redactions=len(redactions),
        openfda_redactions=openfda_redactions,
        ocr_pages=sum(p.method == "ocr" for p in pages),
        pages=len(pages) if source == "pdf" else None,
        fully_redacted_pages=None if redacted_pages is None else len(redacted_pages),
        usable=usable,
    )
    return LetterResult(extracted, quality, sum(1 for _ in MARKER_RE.finditer(text)))


def build_all(
    letters: list[Letter], pdfs: list[PdfRecord], load_pages: PageLoader
) -> list[LetterResult]:
    by_file = {(p.source_archive, p.file_name): p for p in pdfs}
    out = []
    for letter in letters:
        if letter.record.exclusion is not None:
            continue
        key = (letter.record.source_archive, letter.record.source_file_name)
        out.append(build_letter(letter, by_file.get(key), load_pages))
    return sorted(out, key=lambda r: r.quality.letter_id)


def _pct(num: int, den: int) -> str:
    return f"{100 * num / den:.1f}%" if den else "n/a"


def render_report(results: list[LetterResult]) -> tuple[str, bool]:
    quals = [r.quality for r in results]
    n = len(quals)
    usable = sum(q.usable for q in quals)
    m0 = n > 0 and usable / n >= M0_USABLE_SHARE
    by_source = Counter(q.text_source for q in quals)
    pdf_q = [q for q in quals if q.text_source == "pdf"]
    pages = sum(q.pages or 0 for q in pdf_q)
    ocr_pages = sum(q.ocr_pages for q in pdf_q)
    redacted_pages = sum(q.fully_redacted_pages or 0 for q in pdf_q)
    kept = sum(q.redactions for q in quals)
    suppressed = sum(r.raw_markers for r in results) - kept
    by_exemption = Counter(red.exemption for r in results for red in r.letter.redactions)
    ratios = sorted(
        (q.pdf_chars / q.openfda_chars, q.letter_id)
        for q in pdf_q
        if q.pdf_chars is not None and q.openfda_chars > 0
    )[:10]
    lines = [
        "# Extraction quality",
        "",
        "Aggregates and letter IDs only; no letter text. Generated by `crl-bench extract letters`.",
        "",
        f"Milestone M0 (usable >= {M0_USABLE_SHARE:.0%} of included letters): "
        f"**{'PASS' if m0 else 'FAIL'}** ({usable}/{n} = {_pct(usable, n)}).",
        "",
        "## Letters",
        f"- Included letters: {n}",
        f"- Text source pdf: {by_source['pdf']}",
        f"- Text source openfda: {by_source['openfda']} (fully redacted pages unknown)",
        f"- Usable: {usable} ({_pct(usable, n)}); unusable: {n - usable}",
        "",
        "## PDF pages (pdf-sourced letters)",
        f"- Pages: {pages}",
        f"- Pages using OCR text: {ocr_pages} ({_pct(ocr_pages, pages)})",
        f"- Fully redacted pages: {redacted_pages}",
        f"- Letters with at least one fully redacted page: "
        f"{sum((q.fully_redacted_pages or 0) > 0 for q in pdf_q)}",
        "",
        "## Redactions",
        f"- In canonical text: {kept}",
        f"- In openFDA text of the same letters: {sum(q.openfda_redactions for q in quals)}",
        f"- Statute-style matches suppressed in canonical text: {suppressed}",
        "- By exemption (canonical text): "
        + (", ".join(f"{k}: {v}" for k, v in sorted(by_exemption.items())) or "none"),
        "",
        "## Lowest pdf/openfda character ratio",
        "",
        "| letter_id | ratio |",
        "| --- | --- |",
        *[f"| {lid} | {ratio:.3f} |" for ratio, lid in ratios],
        "",
        "## Unusable letters",
        "",
        *([f"- {q.letter_id}" for q in quals if not q.usable] or ["None."]),
        "",
    ]
    return "\n".join(lines), m0


def extract_letters(
    raw_dir: Path,
    manifest_dir: Path,
    pages_dir: Path,
    interim_dir: Path,
    report_path: Path,
    letters_export: date,
) -> ExtractionResult:
    letters = load_letters(raw_dir / "openfda-crl" / letters_export.isoformat())
    pdfs = load_pdf_records(manifest_dir, letters_export)
    used: list[PageText] = []

    def load(rec: PdfRecord) -> list[PageText]:
        rows = load_pdf_pages(pages_dir, rec)
        used.extend(rows)
        return rows

    results = build_all(letters, pdfs, load)
    engines = sorted({p.ocr_engine for p in used if p.ocr_engine is not None})
    if len(engines) > 1:
        raise MixedOcrEngineError(
            f"pages used were OCR'd by more than one engine ({', '.join(engines)}); "
            "re-run `crl-bench extract pages` so one engine covers every PDF"
        )
    stamp = letters_export.isoformat()
    extracted_path = interim_dir / "letters" / stamp / "extracted.jsonl"
    manifest_path = manifest_dir / f"extraction-{stamp}.jsonl"
    meta_path = manifest_dir / f"extraction-{stamp}.meta.json"
    write_jsonl(extracted_path, [r.letter for r in results])
    write_jsonl(manifest_path, [r.quality for r in results])
    meta = build_meta(
        letters_export,
        pages_module.EXTRACTOR_VERSION,
        EXTRACTOR_VERSION,
        used,
        sha256_bytes(manifest_path.read_bytes()),
        tessdata_sha256(),
    )
    atomic_write_text(meta_path, meta.model_dump_json(indent=2) + "\n")
    report, m0 = render_report(results)
    atomic_write_text(report_path, report)
    return ExtractionResult(results, manifest_path, extracted_path, report_path, m0)
