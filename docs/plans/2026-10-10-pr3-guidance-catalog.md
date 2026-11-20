# PR 3: Regulatory source catalogs + reference resolver (the citation guardrail)

**Branch:** `feat/guidance-catalog`, stacked on `feat/extract-pdfs` (PR 2). **Spec:** `docs/BUILD_PLAN.md` §1 (citation states), §4 Week 2, proposal §3.4, §5.3 (nonexistent-citation rate), D-003, D-011..D-013.

## Context (measured by the controller, 2026-10-10)
- **FDA guidance catalog:** `https://www.fda.gov/files/api/datatables/static/search-for-guidance.json` (HTTP 200, ~363 KB, a list of 2,792 records: 2,382 Final, 410 Draft). The fields contain HTML snippets:
  - `title`: an `<a href="/regulatory-information/search-fda-guidance-documents/<slug>">Title</a>`
  - `field_associated_media_2`: `<a href="/media/<id>/download">PDF (… KB)…`, present for 2,239 records
  - `field_issue_datetime`: `MM/DD/YYYY`, empty for 17 records
  - `field_final_guidance_1`: `Final`/`Draft`
  - `field_docket_number`: an `<a …>FDA-YYYY-D-NNNN</a>` or empty
  - `field_center`, `field_issuing_office_taxonomy`, `field_communication_type`, `field_topics`, `changed`
  - The catalog lists **current** documents only. Withdrawn or superseded guidance is absent.
- **eCFR versioner API** (official, point-in-time):
  - `https://www.ecfr.gov/api/versioner/v1/titles.json` gives title 21 with `latest_amended_on`.
  - `…/structure/<YYYY-MM-DD>/title-21.json?part=314` gives the structure.
  - `…/full/<YYYY-MM-DD>/title-21.xml?part=314&section=314.110` gives section XML. It **requires an `Accept-Encoding: gzip` header**.
  - The controller fetched §314.110 as of 2019-01-29 and as of 2026-10-06 successfully.
- **ICH:** guideline PDFs are served from `https://database.ich.org/sites/default/files/<name>.pdf`. For example, `Q1A%28R2%29%20Guideline.pdf` returned HTTP 200 as application/pdf. The site `www.ich.org` is an Angular app backed by `https://admin.ich.org/api/v1/…`, with `nodes`, `menus`, `search`, and a basic-page endpoint. The bundles include `guideline`, `guideline_item`, and `accordion`. `GET /api/v1/nodes?bundle=guideline` returned `items: []`, so the catalog is probably in page paragraphs and not yet located. **ICH texts are copyrighted. Never commit them**, only the catalog metadata and hashes.
- **Letters cite** (canonical text, PR 2):
  - 25 distinct ICH codes. The most frequent are Q3B, Q3B(R2), Q1A(R2), M7, Q5A, Q1A, Q3C, E14, Q6B, Q3D.
  - 58 distinct `21 CFR` sections. The most frequent are 314.50 (584), 314.110 (319), 314.65 (305), 601.3 (232), 201.56, 601.14, 208.24, 314.102, 314.125.
  - About 540 mentions of "guidance for industry".
  - The source is `data/interim/letters/2026-10-05/extracted.jsonl` (git-ignored). `ExtractedLetter` has `letter_id`, `text`, `text_sha256`, and so on. The letter dates are in the PR 1 manifest.

## Global Constraints
- `make verify` must pass. CI has **no network**: every fetch goes through an injected opener with fake responses in tests.
- Downloads use `crl_bench.ingest.download` (https, allowlist, atomic, hash-verified). Extend `ALLOWED_HOSTS` with exactly `www.fda.gov`, `www.ecfr.gov`, `database.ich.org`, and `admin.ich.org`, plus tests for the new hosts and a still-refused look-alike such as `www.fda.gov.evil.com`. Requests send the existing User-Agent. Pace eCFR calls at ≥0.5 s apart and cache every response on disk, so that re-runs are offline.
- Frozen snapshots reuse `ingest/snapshot.py`: the meta pins source sha256s and the manifest sha256, and a run refuses before writing if anything changed.
- Committed artifacts are metadata only: catalogs (ids, titles, dates, status, URLs, hashes) and resolver outputs (reference kind, target id, status, char offsets into canonical text, and the **matched citation string ≤ 120 chars**). No guidance, ICH, or letter prose beyond the citation string itself. Raw downloads go under git-ignored `data/raw/`.
- **Citation status semantics (D-003), non-negotiable:**
  - `resolved`: exactly one catalog target matches.
  - `ambiguous`: more than one plausible target, all listed.
  - `unresolved`: no match. This is **never** evidence of hallucination, because catalogs are incomplete or current-only.
  - `verified_invalid`: only when the authority is a closed, dated set and the reference provably is not in it. That means a CFR part or section that the eCFR structure *as of the letter date* says does not exist, or an ICH code not in the frozen ICH catalog. **FDA guidance titles can never be `verified_invalid`.**
- No new runtime dependencies (stdlib + existing). Parse HTML snippets with `html.parser` / `re` and XML with `xml.etree.ElementTree` (fed only bytes from allowlisted hosts; no entity expansion of external DTDs).
- Follow the existing style: frozen Pydantic models with `extra="forbid"`, typed errors, Typer subcommands, atomic writes.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Evidence goes in by piping real command output (see the implementer instructions).

## Task 1: PR 2 carry-over + host allowlist
- `PageText.fully_redacted`: document it in its schema docstring as a *provisional flag computed on raw page text at extraction time*. Add a test proving that `extract letters` ignores it: flip the stored flag on synthetic page rows and assert that the letter's `fully_redacted_pages` and `usable` are unchanged.
- Extend `ALLOWED_HOSTS` as specified above, with tests.

## Task 2: FDA guidance catalog snapshot
- Add `crl-bench catalog fda-guidance` in `src/crl_bench/catalogs/fda_guidance.py`. It downloads the JSON (frozen by sha), parses each record into `GuidanceRecord(guidance_id /* the URL slug */, title /* HTML-unescaped, whitespace-collapsed */, status: Literal["final","draft"], issue_date: date | None, docket: str | None, center: str | None, office: str | None, communication_type: str | None, page_url, pdf_url: str | None /* absolute https://www.fda.gov/media/<id>/download */)`.
- Duplicate slugs raise `SnapshotError`. Records missing a title link are counted and reported, never silently dropped.
- Committed outputs: `data/manifests/catalog-fda-guidance-<fetch-date>.jsonl` + `.meta.json`. The fetch date is the date of the first freeze; re-runs reuse the frozen file.
- Tests use a synthetic JSON shaped exactly like the real fields above, including an HTML-entity title, an empty date, a missing media link, and a duplicate slug.
- Run it for real and record the counts.

## Task 3: eCFR point-in-time section store + ICH catalog
- **eCFR**, in `catalogs/ecfr.py`:
  - `EcfrClient` (injected opener, gzip `Accept-Encoding`, disk cache under `data/raw/ecfr/`, pacing).
  - `structure(date) -> set[str]`: the section ids that exist in parts 201, 210, 211, 312, 314, 320, 600, 601, 610 of title 21 *as of date*. The parts list is a module constant.
  - `section_text(date, section) -> CfrSection(section_id, as_of, heading, paragraphs: list[CfrParagraph(label like "(b)(1)", text)])`.
  - Point-in-time rule: query the eCFR **version date on or before** the letter date. Use the versioner `versions` endpoint, or clamp to the earliest available date and record the clamp.
  - Committed: `data/manifests/catalog-cfr-<export>.jsonl`, one row per (section_id, as_of) actually needed by letters, with heading and a sha256 of the section XML only.
- **ICH**, in `catalogs/ich.py`:
  - First, locate the official catalog. Try the admin API (basic-page endpoint for `quality-guidelines`, `efficacy-guidelines`, `safety-guidelines`, `multidisciplinary-guidelines`, plus `nodes` with `guideline_item`/`accordion`).
  - If that doesn't work, fall back to a committed seed list, `data/catalogs/ich-seed.yaml`, containing code, expected PDF filename, and title. Each entry is **verified** by downloading the PDF from `database.ich.org`, confirming `application/pdf`, extracting page-1 text with pypdfium2, and checking that the code and title appear. Entries that fail are kept in the catalog with `verified: false` and listed in the report.
  - `IchRecord(code /* normalized, e.g. "Q1A(R2)" */, family /* Q|E|S|M */, title, version, pdf_url, pdf_sha256, verified: bool)`.
  - The seed must include at least every ICH code cited by the letters (the controller's list above, the implementer recomputes it from canonical text) plus the Q1–Q14, E1–E20, S1–S12, M1–M15 series codes that the source actually lists. PDFs are downloaded to `data/raw/ich/` (git-ignored) and never committed.
- Tests: fake XML and JSON for the eCFR structure and section endpoints (point-in-time selection, a gzip header assertion, a cache hit means no network); ICH verification pass and fail with synthetic PDFs (reportlab fixtures as in PR 2); code normalization (`ICH Q3B(R2)`, `Q3B (R2)`, `q3b(r2)` → `Q3B(R2)`).

## Task 4: Reference extraction + resolver
- In `src/crl_bench/references/extract.py`, `find_references(text) -> list[RawReference(kind: Literal["cfr","ich","fda_guidance","statute"], span: CharSpan, raw: str ≤120)]`:
  - CFR: `21 CFR 314.50(d)(1)`, `21 C.F.R. § 314.110`, `§ 601.3`, and part-only `21 CFR 314`.
  - ICH: `ICH Q1A(R2)`, `ICH E9(R1)`, `ICH M7`, including OCR spacing.
  - Statute: `section 505(b)(2) of the FD&C Act`, `PHS Act section 351(a)`.
  - FDA guidance: a title following `guidance for industry`/`draft guidance`/`guidance entitled`, delimited by quotes, italics markers, or the next sentence boundary.
  - Spans index canonical text exactly.
- In `references/resolve.py`, `resolve(ref, letter_date, catalogs) -> ResolvedReference(ref, status: CitationStatus, targets: list[str], reason: str)`, following the D-003 semantics in the Global Constraints:
  - CFR uses `structure(letter_date)`: a section present means resolved; a section absent means verified_invalid. A paragraph label is checked against `section_text` when cached; otherwise the result is section-level resolved, with the reason saying so.
  - ICH: an exact normalized code means resolved; a code without revision when several revisions exist means ambiguous with all revisions; a code not in the catalog means verified_invalid only if the catalog's `verified` coverage includes its family, else unresolved.
  - FDA guidance: normalized title similarity via stdlib `difflib.SequenceMatcher` on casefolded, punctuation-stripped titles. ≥0.92 with a single best match means resolved; several matches ≥0.92 means ambiguous; anything else means unresolved. Prefer catalog entries with `issue_date ≤ letter_date` when breaking ties. **Never verified_invalid.**
  - Statutes: resolved only against a small committed table of FD&C/PHS Act sections used in CRLs (505, 505(b)(1), 505(b)(2), 505(j), 351(a), 351(k), 502, 501(a)(2)(B)). Anything else is unresolved.
  - The same resolver will later score model citations (PR 4), so its API takes a reference string plus a date and is independent of letters.
- Tests: synthetic texts for every pattern with exact offsets; each status per kind; a guidance title with minor punctuation or case differences resolves; a slightly wrong title stays unresolved, never invalid; a CFR section that only exists after the letter date is verified_invalid as of the letter date.

## Task 5: Letter reference inventory + report + decisions
- `crl-bench references letters [--export 2026-10-05]` runs `find_references` + `resolve` over all included letters (canonical text, PR 2) using the letter date (PR 1 manifest).
- Committed: `data/manifests/references-<export>.jsonl`, one row per reference: letter_id, kind, span, raw ≤120, status, targets, reason. Also `reports/reference-resolution.md` with aggregates only:
  - counts by kind × status
  - the top 30 most-cited resolved targets per kind (ids + titles from catalogs), which becomes the **seed list for the retrieval corpus** in the next PR
  - the unresolved guidance strings grouped and counted (≤120 chars each)
  - every verified_invalid with letter_id and reason (expected to be rare; each needs a human look)
- Deterministic: no timestamps; re-runs are byte-identical.
- Add **D-014** to `protocols/decisions.md`: the sources and their limits (the guidance catalog is current-only; eCFR is point-in-time; ICH is metadata-only for copyright), the status semantics as implemented, the similarity thresholds, and the real counts. Add the new commands to the README.
