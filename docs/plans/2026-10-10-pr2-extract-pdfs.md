# PR 2: PDF snapshot, page extraction, redaction spans, letter text

**Branch:** `feat/extract-pdfs`, stacked on `feat/ingest-openfda` (PR 1, not merged yet; rebase onto `main` after it merges)
**Spec:** `docs/BUILD_PLAN.md` (Week 1, sections 2 and 6), `protocols/decisions.md` (D-001..D-011)

## Context (measured by the controller on real data, 2026-10-10)
- openFDA ships two PDF archives: `https://download.open.fda.gov/approved_CRLs.zip` (≈179 MB,
  216 PDFs) and `https://download.open.fda.gov/unapproved_CRLs.zip` (≈73 MB, 148 PDFs). Every PDF
  basename matches exactly one `source_file_name` in the PR 1 manifest
  (`data/manifests/openfda-crl-2026-10-05.jsonl`), and every manifest name except the placeholder
  has a PDF. 61 approved PDFs contain more than one letter.
- **Neither text source is complete alone.** Over the 148 unapproved letters, the PDF text layer
  has 1,257 redaction markers vs 308 in openFDA's OCR text. But 132 of 148 PDFs have at least
  one page with <100 text-layer chars. Many of those are **fully redacted pages** (only a
  running header like `Page 5 — STN 125713 — Dr. Mohideen` plus `(b) (4)`). Some redactions are
  images, so the text layer omits the marker that openFDA's OCR has.
- Tesseract 5.5.3 is installed (`/opt/homebrew/bin/tesseract`). pypdfium2 renders at 300 dpi,
  and OCR takes ~0.3-0.4 s/page. **Tesseract misreads `(b) (4)` as `(D) (4)`.**
- `505(b)(2)` (a statutory pathway, not a redaction) appears 246 times in openFDA text.

## Global Constraints
- `make verify` must pass (ruff check, ruff format --check, mypy --strict, schema drift, pytest). CI has **no Tesseract and no network**.
- **License ruling (D-012):** use `pypdfium2` (Apache-2.0/BSD) for PDF text and rendering, and `pytesseract` + `pillow` for OCR. **PyMuPDF/fitz is forbidden** (AGPL). The only new runtime dependencies allowed are `pypdfium2`, `pytesseract`, and `pillow`. The only new dev dependency allowed is `reportlab` (to build synthetic fixture PDFs).
- No real letter text, and no real PDFs, in git or tests. Test fixtures are synthetic. Commit generated fixture PDFs together with the script that builds them.
- Raw PDFs and extracted text live under git-ignored `data/raw/` or `data/interim/`. Only text-free manifests, metas, and aggregate reports are committed.
- Downloads reuse `crl_bench.ingest.download.download` (https and host allowlist, atomic, hash-verified reuse). Frozen snapshots follow the PR 1 pattern: the meta pins the archive sha256 and the manifest sha256, and a run that would change the manifest refuses **before writing anything**. Factor the shared freeze logic out of `ingest/openfda.py` rather than copy it.
- Zip handling: never extract by member path. Write each PDF as `<member sha256>.pdf`. Cap each member at 100 MB and the archive total at 2 GB uncompressed. Count and report non-PDF members, never silently.
- Every extractor output records `extractor_version` (a module constant) and, for OCR, the Tesseract version string.
- Match existing style: frozen Pydantic models with `extra="forbid"` in `schemas.py`, typed errors, injected I/O (opener, OCR engine) so tests need no network or Tesseract.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Evidence rule:** every report must show command output proving each claimed file, test, or doc entry exists (for example `grep -n` or `ls`). Claims without evidence count as not done.

## Task 1: Redirect allowlist unit test (carried from PR 1)
Add tests to `tests/unit/test_download.py` for `CheckedRedirectHandler.redirect_request`, called directly with a fake `urllib.request.Request`, `HTTPMessage`, and an `io.BytesIO` fp:
(a) a redirect to `https://evil.example.com/x` raises `DownloadError`; (b) a redirect to `http://download.open.fda.gov/x` (downgrade) raises `DownloadError`; (c) a redirect to `https://download.open.fda.gov/y` returns a `Request` whose `full_url` is that URL. No network. No production code change unless a test exposes a bug.

## Task 2: Redaction span detection (pure function)
New `src/crl_bench/extract/__init__.py` and `src/crl_bench/extract/redaction.py`. New schema model in `schemas.py`:
`RedactionSpan(span: CharSpan, exemption: str /* e.g. "b4", "b6", "b7C" */, raw: str /* exact matched text */)`.
Functions:
- `find_redactions(text: str) -> list[RedactionSpan]`: FOIA exemption markers `(b)(N)` with N in 1-9 and an optional subpart `(A)`-`(F)` (e.g. `(b)(7)(C)`). Tolerate whitespace inside and between the parentheses, and these OCR variants of `b`: `b B D 6 h`. The `span` covers the marker exactly, as offsets into `text`.
  **Statute exclusion:** a marker is NOT a redaction when it is directly attached to a statute or section number. That means it is immediately preceded (allowing at most one space) by a token ending in a digit or a digit followed by a letter, e.g. `505(b)(2)`, `505 (b)(2)`, `351(a)` (not b anyway), `314.50(b)(4)`, `§ 601.2(b)(1)`. Ordinary words before a marker (`your (b) (4) facility`) do not exclude it.
- `is_fully_redacted(page_text: str) -> bool`: True when the page has ≥1 redaction marker, and after removing (i) all redaction markers and (ii) every line matching `(?i)^\s*page\s+\d+\b.*$` (running headers), fewer than 40 non-whitespace characters remain.
Tests (synthetic strings): the 5 statute cases above → no redaction; `(b) (4)`, `(b)(4)`, `( b ) ( 4 )`, `(D) (4)`, `(6) (4)`, `(b)(6)`, `(b)(7)(C)` → redactions with the correct exemption and exact offsets; a Hypothesis property: for any text, every returned span satisfies `text[span.start:span.end] == raw`, and spans are sorted and non-overlapping; `is_fully_redacted` true for `"Page 5 — STN 125713 — Dr. X\n(b) (4)\n"`, false for a normal paragraph containing `(b) (4)`, false for a page with no marker.

## Task 3: PDF archive snapshot
New `src/crl_bench/ingest/pdfs.py`, CLI `crl-bench ingest pdfs [--raw-dir data/raw] [--manifest-dir data/manifests] [--letters-export 2026-10-05]`. New schema models:
- `PdfRecord(file_name, source_archive: SourceArchive, member_sha256: Sha256, bytes: int>0, letter_ids: list[str] /* included AND excluded letters from the letters manifest with this source_file_name, sorted */)`
- `PdfSnapshotMeta(source: Literal["openfda_crl_pdfs"], letters_export_date: date, letters_manifest_sha256: Sha256, archives: list[PdfArchiveInfo], downloaded_at: datetime, record_count: int, manifest_sha256: Sha256)` with `PdfArchiveInfo(source_archive, url, archive_sha256, archive_bytes, member_count, non_pdf_members: int)`.
Behavior: download both archives with `download()` (reusing them on a frozen sha). For each `.pdf` member, read its bytes (within the caps), hash them, and write `data/raw/openfda-crl-pdfs/<archive>/<member sha256>.pdf` atomically, skipping files whose hash already matches. Map the member basename to letter_ids via the letters manifest. A PDF with no matching letter → `letter_ids=[]` and counted in the CLI summary. Duplicate basenames within an archive → `SnapshotError`. Manifest `data/manifests/openfda-crl-pdfs-<letters export>.jsonl`, rows sorted by `(source_archive, file_name)`, plus `.meta.json`. Frozen-manifest guard as in PR 1, via the shared helper.
Tests: in-memory zips with synthetic bytes through the fake opener (pattern in `tests/unit/test_openfda.py`): mapping including a multi-letter file; a zip with a nested path `a/../../evil.pdf` is stored only by sha (nothing written outside the raw dir); non-PDF members counted; oversize member → `SnapshotError`; idempotent re-run; frozen guard refuses before writing.
Then run it for real and record the counts (PDFs per archive, PDFs with >1 letter, PDFs with no letter, letters with no PDF) in the report.

## Task 4: Page-level extraction with OCR fallback
New `src/crl_bench/extract/pages.py`, CLI `crl-bench extract pages [--raw-dir data/raw] [--out-dir data/interim/pages] [--letters-export 2026-10-05]`. Add runtime deps `pypdfium2`, `pytesseract`, `pillow`. New schema model:
`PageText(pdf_sha256, page_no: int>=1, method: Literal["text_layer","ocr"], text: str, layer_chars: int, ocr_chars: int|None, image_area_ratio: float in [0,1], fully_redacted: bool, extractor_version: str, ocr_engine: str|None)`.
- `OcrEngine` Protocol: `name: str` (e.g. `"tesseract 5.5.3"`) and `def image_to_text(self, image: PIL.Image.Image) -> str`. `TesseractEngine` implements it via pytesseract, with the version from `pytesseract.get_tesseract_version()`. If Tesseract is missing, the CLI fails with a clear message (`brew install tesseract` / `apt-get install tesseract-ocr`).
- Per page: `layer_text` comes from pypdfium2 `get_textpage().get_text_range()`. `image_area_ratio` = union-approximate (sum, capped at 1) of image-object bounding boxes ÷ page area, via pypdfium2 page objects. **OCR the page when** `layer_chars < 200` (stripped) **or** `image_area_ratio >= 0.5`. Render at 300 dpi. Choose `method="ocr"` when `ocr_chars > 1.2 × layer_chars`, else `text_layer`. Keep both counts. `fully_redacted = is_fully_redacted(chosen text)`.
- Output: one JSONL per PDF at `<out-dir>/<archive>/<pdf sha256>.jsonl`, pages in order, written atomically. **Resumable:** skip a PDF whose output exists, has the same page count, and every row's `extractor_version` matches. The CLI prints PDFs done/skipped, pages, OCR pages, fully redacted pages, and elapsed time.
- Tests: synthetic fixture PDFs built by a committed script `tests/fixtures/make_pdfs.py` with reportlab (dev dep). A 2-page text PDF, a page that is a single full-page image of rendered text, and a page with only `Page 3 — STN 000000 — Dr. Test` + `(b) (4)`. Use a fake `OcrEngine` that returns fixed strings and records calls: the text page isn't OCR'd; the image page is OCR'd and `method=="ocr"`; the redacted page has `fully_redacted=True`; resume skips work (the fake engine isn't called again); a changed `extractor_version` re-extracts. One test marked `@pytest.mark.ocr`, skipped when `shutil.which("tesseract")` is None, runs real Tesseract on the image fixture and asserts a known word is found. Register the `ocr` marker in pyproject.
- Then run it for real on all PDFs and record the totals in the report.

## Task 5: Canonical letter text, quality report, M0
New `src/crl_bench/extract/letters.py`, CLI `crl-bench extract letters [--letters-export 2026-10-05]`. New schema models:
`PageSpan(page_no: int>=1, span: CharSpan)` and
`ExtractedLetter(letter_id, text_source: Literal["pdf","openfda"], text: str, text_sha256: Sha256, page_spans: list[PageSpan], redactions: list[RedactionSpan], fully_redacted_pages: list[int], extractor_version: str)`, plus a text-free
`ExtractionQuality(letter_id, text_source, chars: int, openfda_chars: int, pdf_chars: int|None, redactions: int, openfda_redactions: int, ocr_pages: int, pages: int|None, fully_redacted_pages: int, usable: bool)`.
**Canonical-text ruling (D-013):** for an included letter whose PDF maps to exactly one letter, text = the page texts joined with `"\n\n"`, `text_source="pdf"`, with `page_spans` giving each page's exact offsets. For letters in multi-letter PDFs, or with no PDF, `text_source="openfda"`, the openFDA text from `load_letters`, and `page_spans=[]` (page segmentation of multi-letter PDFs is future work). Redactions come from `find_redactions` on the canonical text. `usable` = `chars >= 500` and not every page fully redacted. Excluded letters are skipped.
Outputs: `data/interim/letters/<export>/extracted.jsonl` (git-ignored, contains text); committed `data/manifests/extraction-<export>.jsonl` (ExtractionQuality rows, no text, sorted by letter_id); committed `reports/extraction-quality.md` with aggregate numbers only (counts by text_source, usable %, OCR page share, fully redacted page counts, redaction totals by source and by exemption, the 10 letters with the lowest pdf/openfda char ratio by letter_id). **Milestone M0:** usable ≥ 80% of included letters, stated pass/fail in the report.
Tests: synthetic letters + page JSONL. Page offsets round-trip (`text[span.start:span.end] == page text`). A multi-letter PDF falls back to openfda. Redaction offsets index into the canonical text. `usable` boundary cases. No text field in quality rows.
Docs: append **D-012** (pypdfium2 + Tesseract instead of PyMuPDF/OCRmyPDF, with the AGPL reason; OCR trigger and choice thresholds; OCR variant tolerance; statute exclusion) and **D-013** (canonical-text rule, `usable` definition, real counts and the M0 result) to `protocols/decisions.md`. Add the three CLI commands to the README quickstart. Add `brew install tesseract` to the README requirements.
