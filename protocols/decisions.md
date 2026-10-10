# Decision Log

Dated amendments to the design in the midterm proposal (2026-09-25). Each entry links to
the original wording. The proposal is a submitted plan, not a formal preregistration.
**Amendments are frozen before any evaluation results are inspected. Later changes are
labeled exploratory.**

Format: `D-NNN · date · status (adopted / exploratory / reverted)`

---

### D-001 · 2026-10-06 · adopted: Second annotator is scheduled
Proposal §5.3 requires 20% double annotation and a second audit rater. Anish Indurthy is
the second annotator (full letters, blind, before adjudication) and second auditor.
Agreement is reported separately for extraction (span/boundary), classification (kappa
on matched items), and guidance mapping (document/section overlap).

### D-002 · 2026-10-06 · adopted: Remediation output restructured
Proposal Table 3 (T4: "three to seven steps"). Replaced with: explicit FDA requests →
actions (each tagged `fda_explicit` / `guidance_supported` / `model_inference`) →
assumptions → missing information → status (`supported`, `requires_sponsor_info`,
`requires_agency_clarification`, `abstain`). No fixed step count. Rationale: a fixed
count encourages padding and mixes FDA's requests with model inference.

### D-003 · 2026-10-06 · adopted: Citation resolution states
Proposal §5.3 "nonexistent citation rate". A reference counts as nonexistent only when
`verified_invalid`. `unresolved` (no catalog match) is reported separately, because an
incomplete catalog is not evidence of hallucination.

### D-004 · 2026-10-06 · adopted: H1 and H2 reporting
H1: identifier validity reported separately from relevance and support, because
retrieval conditions supply valid IDs. H2: reported as originally worded, plus per-item
disagreement against accuracy, since pass^3 < pass@1 follows from independence alone
(p = 0.8 → 0.512).

### D-005 · 2026-10-06 · adopted: H3 oracle controls; H4 framing
Oracle and retrieval conditions are matched on passage count, token budget, distractors,
and ordering. H4's approved vs. unapproved comparison is an *exposure proxy*, not a
contamination test.

### D-006 · 2026-10-06 · adopted: Application-family splits
Letters from the same application (resubmissions, duplicate copies) share a `family_id`.
Splits and the cluster bootstrap resample families, not individual letters.

### D-007 · 2026-10-06 · adopted: Verifier threshold development set
The MiniCheck threshold is tuned on a development set disjoint from the final 60-plan
audit (§5.3). Threshold-sensitivity curves are reported alongside it.

### D-008 · 2026-10-06 · adopted: Retrieval storage
Proposal Table 5 (PostgreSQL + pgvector, rank-bm25). Replaced with in-process `bm25s`
(true BM25) and BGE-M3 vectors saved as versioned artifacts, behind a `Retriever`
protocol. Rationale: a 100-200 document corpus, and clean-clone reproduction on a laptop.

### D-009 · 2026-10-06 · adopted: LettuceDetect moved to stretch
Proposal §3.6. MiniCheck is the only required verifier.

### D-010 · 2026-10-06 · exploratory: Request-coverage hypothesis
New, not in the proposal: *even with gold evidence, citation-supported plans omit
explicit FDA requests.* Measured as request coverage, support, and unsupported
specificity on atomic FDA requests annotated from each letter.

### D-011 · 2026-10-06 · adopted: openFDA snapshot, letter IDs, families
Snapshot source is the openFDA JSON export (`download.open.fda.gov/transparency/crl`), which
already contains OCR text, so Week 1 needs no PDF scraping. Snapshot: export 2026-10-05,
archive sha256 `184ea8e37ecf...`, 458 records. Only `data/manifests/*.jsonl` and `*.meta.json`
are committed; letter text stays in git-ignored `data/raw/`. Downloads are https-only on two
FDA hosts, including every redirect target.

Frozen snapshots: the meta records the archive sha256 and the sha256 of the exact manifest
bytes. A rebuild whose manifest differs (classification or ID change) fails before writing
anything; re-freezing is deliberate (delete the meta). `load_letters` re-reads
`letters.jsonl` and verifies each text against its recorded sha256.

Application numbers: raw values such as `BLA 761303/ORIGINAL 1` or `NDA 210854/S-05` are split
into a base (`BL` normalized to `BLA`) and a qualifier. `application_numbers` holds sorted
unique bases; `application_qualifiers` holds the full normalized values that carried one.
Letter ID: `crl-<first application, compacted>-<yyyymmdd>[-n]`, where "first application" is
the smallest base after sorting; `-n` disambiguates letters sharing application and date;
falls back to the file stem and `undated` when absent. A present but unparseable date is an
error. Families: connected components over shared bases.
`letter_id` and `family_id` are scoped to one export. Gold labels and splits must pin
`(export_date, letter_id, text_sha256)`; ingesting a second export needs a carry-forward ID
mapping (future work).

Exclusions are kept in the manifest with a reason:
- `placeholder`: file name does not end in `.pdf` and the text is empty.
- `no_text`: a `.pdf` record with empty text (none in this snapshot).
- `not_complete_response`: `letter_type` present and not COMPLETE RESPONSE (tentative
  approval, refusal to file, rescind, provisional determination). When `letter_type` is null
  (4 records) we use a **heuristic** on the first 2000 characters: a standalone
  `COMPLETE RESPONSE` line, or "application is (not) approvable" (pre-Aug-2008 approvable /
  not-approvable letters are the CRL equivalent). It can misclassify and was not verified
  letter by letter.
- `duplicate`: among otherwise included letters with identical text, the first by
  source_file_name then letter_id stays; others point to it via `duplicate_of`.

`company_name` is public openFDA metadata copied verbatim; it can contain an individual
applicant's name or non-company values.

Real counts: 458 records; 448 included; 10 excluded (8 `not_complete_response`,
1 `duplicate` crl-bla761215-20211217-2 of -1, 1 `placeholder` crl-underreviewforrelease-20260227,
0 `no_text`). 337 families over all records (85 with more than one letter); 335 over included
letters (82). 19 letters carry application qualifiers. The 4 null-type letters
(crl-nda021164-20020315, -20040623, -20071102, crl-nda022075-20080225) are all included, each
via "application is not approvable".


### D-012 · 2026-10-10 · adopted: PDF text extraction stack, OCR rules, redaction markers
Page text comes from pypdfium2 (text layer) with Tesseract via pytesseract as the OCR fallback,
instead of PyMuPDF and OCRmyPDF. Reason for the change: PyMuPDF is AGPL-3.0, which conflicts
with this repo's Apache-2.0 license. Tesseract is a system dependency (`brew install tesseract`
/ `apt-get install tesseract-ocr`).

- OCR trigger: a page is OCR'd at 300 dpi when its text layer has fewer than 200 non-space
  characters, or images cover at least 50% of the page area.
- OCR choice: OCR text replaces the layer text only when it has more than 1.2 times the
  layer's characters. Otherwise the layer text is kept.
- OCR variant tolerance: the marker `(b)` also matches the OCR misreads `(B)`, `(D)`, `(6)` and
  `(h)`, with whitespace allowed inside and between parentheses, e.g. `(6) (4)`.
- Statute exclusion: markers attached to a statute or section number (`505(b)(2)`,
  `314.125 (b)(2)`, `section 505 (b)(2)`) are not redactions. On openFDA text the rule kept 632
  and dropped 283 of 915 marker-like matches. Known miss (1): a real redaction glued to a letter
  and digit, "(R4(b) (4)", is read as a statute reference.
- A page is "fully redacted" when it has a marker and under 40 other non-space characters after
  removing markers and running page headers.
- Real counts (Task 4): 364 PDFs, 3417 pages, 982 pages OCR'd, 489 pages where OCR text was
  chosen, 40 fully redacted pages.

### D-013 · 2026-10-10 · adopted: Canonical letter text and the `usable` flag
Canonical text (`ExtractedLetter.text`) is the single string all offsets (annotation, pilot,
citations) index into.

- An included letter whose PDF maps to exactly one letter (`len(letter_ids) == 1`, counting
  included and excluded letters) uses the PDF page texts joined with a blank line (`"\n\n"`),
  `text_source="pdf"`, with exact per-page `page_spans`. Letters matched by
  `(source_archive, source_file_name)`.
- Letters in multi-letter PDFs, or with no PDF, use the openFDA text (`text_source="openfda"`,
  `page_spans=[]`). Page segmentation of multi-letter PDFs is future work.
- Redactions are `find_redactions` on the canonical text. Excluded letters are skipped.
- `usable` = at least 500 characters, and (for pdf letters) not every page fully redacted.
- Real counts, export 2026-10-05: 448 included letters; 301 pdf, 147 openfda; 448 usable
  (100.0%); 2361 pdf pages, 364 (15.4%) using OCR text; 40 fully redacted pages across 4
  letters; 2470 redactions in canonical text (b4: 2424, b6: 46) against 631 in the openFDA
  text of the same letters; 300 statute-style matches suppressed.
- **Milestone M0** (usable >= 80% of included letters): **PASS** (448/448).
- Offsets are valid only for `text_sha256` of the extracted row; any change to extraction bumps
  `extractor_version` and invalidates annotations keyed on old offsets.
- The text-free manifest `data/manifests/extraction-<export>.jsonl` and
  `reports/extraction-quality.md` are committed; `data/interim/letters/` is not.
