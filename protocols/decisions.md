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
  `314.125 (b)(2)`, `section 505 (b)(2)`) are not redactions. Rules: a page footer glued or
  spaced to the marker run (`Reference ID: 5359825(b) (4)`, `Reference ID: 4573859 46 971
  (b) (4)`) is never a statute. A marker glued to a number is a statute only for a dotted number
  or at most 4 digits (a 5+ digit run is an ID). A spaced bare 3-digit group is not a statute
  when another digit group precedes it (`46 971 (b) (4)`). Only exemption 7 takes a subpart
  `(A)`-`(F)`, and only on the same line.
- Measured on canonical text (448 included letters) after the footer fix: 2504 markers kept, 266
  suppressed as statutes (all 266 inspected by shape: `505 (b)(2)`, `314.125 (b)(n)`, other CFR
  parts). The footer fix recovered 34 markers in 34 letters (33 footer-glued, 1 through the bare
  3-digit rule); before it, 2470 kept and 300 suppressed. Remaining known misses: a real
  redaction glued to a letter and 1-4 digits, as in `(R4(b) (4)`, is still read as a statute
  (none found in canonical text). The earlier openFDA-text figures (632 kept, 283 dropped of 915 matches) were
  measured on openFDA text, not canonical text.
- A page is "fully redacted" when it has a marker and under 40 other non-space characters after
  removing markers and running page headers.
- Real counts (Task 4): 364 PDFs, 3417 pages, 982 pages OCR'd, 489 pages where OCR text was
  chosen, 40 fully redacted pages.
- Reproducibility: byte-for-byte reproduction of page text needs the same Tesseract version,
  traineddata, PDFium build and OS. All are recorded in `data/manifests/extraction-<export>.meta.json`
  (`ExtractionMeta`), and the page resume treats a PDF as stale when its OCR engine changed.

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
  letters; 2504 redactions in canonical text (b4: 2458, b6: 46) against 630 in the openFDA
  text of the same letters; 266 statute-style matches suppressed (see D-012). Fully redacted
  pages are counted over pdf letters only; for openfda-text letters they are unknown (`None`).
  Remediation: `MARKER_RE` no longer spans a blank line, and an OCR variant (D 6 h) no longer
  wraps to the next line, so a numbered list "(6)\n\n(7)" is not read as b7. A literal "(b)"
  may still wrap once ("(b) \n(4)", a PDF stamp broken by layout): a first cut that refused every
  line break dropped 39 such real b4 markers from the canonical text (2504 to 2465) and one
  wrapped "(b)\n(4)" from the openFDA text. Recomputed with `crl-bench extract letters` on the
  real data: canonical text unchanged (2504); openFDA text 631 to 630 (one letter's
  `openfda_redactions` 1 to 0; the id is left out, the docs never name a gold-sample letter); no
  other manifest row changed.
- **Milestone M0** (usable >= 80% of included letters): **PASS** (448/448).
- Normalization (`normalize_text`, extractor `letters-2`), applied per page before joining and
  to openFDA fallback text; raw page text in the page JSONL is untouched: CRLF then lone CR to
  LF; U+FFFE (PDFium hyphenation) removed with one following `\n`; C0 controls other than
  `\n` and `\t` to a space; private-use characters (U+E000-U+F8FF) to `•`; Unicode NFC.
  `page_spans` index the normalized, whitespace-stripped page text (`PageText.text` is stripped).
- **text_source is fully confounded with source_archive**: every openfda-text letter is in the
  approved archive. Cross-archive comparisons of redactions, length or OCR are partly
  text-source artefacts, so later sampling must stratify by `text_source`.
- **Redaction marker offsets do not locate the redacted content.** About 90% of markers in PDF
  text sit in the last 15% of their page so
  downstream code must use per-page counts and `fully_redacted`, not marker offsets.
- **The M0 usable gate is weak**: the shortest letter has 2683 characters (2692 before normalization) against the 500
  floor. A substantive-character gate (text excluding markers, headers and footers) is future
  work.
- Offsets are valid only for `text_sha256` of the extracted row; any change to extraction bumps
  `extractor_version` and invalidates annotations keyed on old offsets.
- The text-free manifest `data/manifests/extraction-<export>.jsonl` and
  `reports/extraction-quality.md` are committed; `data/interim/letters/` is not.
- **Note 2026-11-13 (review of PR #2): two known limitations, extraction left frozen.**
  (1) The 2026-10-29 `MARKER_RE` change was not accompanied by an `EXTRACTOR_VERSION` bump
  (`letters-2` / `pages-1` kept). Re-checked on all 3,417 cached pages and 448 letters: 0
  `fully_redacted` flags and 0 `text_sha256` differ, so the frozen extraction stands; a fresh clone
  rebuilds the page cache with current code. A future extractor change must bump the version.
  (2) Wrapped statute cites (a newline or extra space between a cite and `(b)(4)`, e.g.
  `314.125 \n(b)(2)`) are counted as redactions. Measured effect of a guarded fix: 1 of 448
  letters (`crl-nda022377-20090515`, b4 count 5 vs 4), no text change. Left as is to keep the
  frozen manifest; redaction counts are approximate. Documented by an xfail test. Related:
  Unicode spaces inside a marker are now matched (no effect on the real export).

### D-014 · 2026-10-10 · adopted: Regulatory catalogs, citation resolver and letter reference inventory
The resolver (`crl_bench.references.resolve`) is the benchmark's citation guardrail; D-003 statuses
(`resolved`, `ambiguous`, `unresolved`, `verified_invalid`) are implemented as below. `unresolved`
is never evidence of a bad citation.

**Sources.**
- **FDA guidance catalog**: 2,792 records (2,382 final, 410 draft), frozen 2026-10-10, **current-only**
  (withdrawn or superseded guidance is absent).
- **eCFR versioner**, point-in-time: title 21, parts 201, 208, 210, 211, 312, 314, 320, 600, 601, 610.
  History starts per part (2016-11-29 for 201, 208, 210, 211, 600, 601, 610; 2016-12-23 for 312, 314,
  320). A date before a part's own start is clamped to it and `exists` is `None` (unknown), never
  absent; a date after the catalog's fetch date (2026-10-10) is likewise clamped to it
  ("after catalog freeze"), so absence there is unresolved, never invalid. A section that existed
  at the history start still resolves when its date is clamped. eCFR lists `[Reserved]` sections as
  versions with `removed=false`; a version whose name contains "[Reserved]" counts as removed, and
  range ids such as `610.11-610.11a` are never sections. The CFR catalog has 1,309 (section, date)
  rows: 1,305 exist and 4 are unknown (the reserved 314.120 in 2002-2008 letters, clamped); 207 are
  clamped.
- **The eCFR history is committed and pinned**: the 10 versions files (public domain, about 164 KB)
  live in `data/catalogs/ecfr/versions-title-21-part-<p>.json`. `load_catalogs` reads them from
  there (no `data/raw` needed), hashes them and refuses unless they equal the CFR meta's
  `versions_sha256`; the inventory pins the sha of the history it actually loaded.
  `catalog cfr` writes no versions file (cache or committed copy) until its frozen checks pass.
- **ICH**: metadata and hashes only (copyright; PDFs stay in git-ignored `data/raw/`). 90 entries,
  84 verified (6 unverified: E20, E2B(R3), M4(R4), Q1(R2), Q3B(R1), Q3C(R5)), discovered via a live-verified seed list (the admin API did not expose the catalog).

**Status semantics as implemented (D-003 refinements).**
- CFR: titles other than 21 and parts outside the covered list are `unresolved`. A section absent
  from a covered part as of the letter date is `verified_invalid`; before the part's history, or
  with no letter date, it is `unresolved`. Paragraph labels are checked at section level only
  ("paragraph not checked").
- ICH is not a closed historical set: a superseded revision not in the catalog is `unresolved`;
  `verified_invalid` only for a base number beyond the family's catalog maximum + 5 (and the
  reference carries "ICH"); continuation-only codes ("ICH Q3D, M50") are never invalid;
  unverified entries are never targets. A bare code with several verified revisions is `ambiguous`.
  ICH resolution is not date-aware: a catalog code (e.g. E6(R3)) resolves for any letter date.
- FDA guidance is never `verified_invalid`. Statutes come from a small table (FD&C 505, 505(b)(1),
  505(b)(2), 505(j), 505-1, 502, 501(a)(2)(B); PHS 351(a), 351(k)); anything else is `unresolved`.
  Act matching: the section number must stand alone (no adjacent digit or hyphen; the hyphen form
  exists only for the table's own `505-1`); an FD&C target needs "FD&C", "FDCA", "Federal Food,
  Drug, and Cosmetic" or a bare "the Act" with no other Act named; a PHS target needs "PHS" or
  "Public Health Service"; any other named Act ("Clean Air Act", "Social Security Act") gives
  `unresolved` ("act not covered").
- Free-standing strings (`resolve_text`, `classify`): only a string that is, whole, a CFR or statute
  citation (the extractor's patterns, after stripping "See", markdown, quotes and a trailing stop)
  is routed to `cfr`/`statute`. Everything else, including guidance titles that mention "21 CFR ..."
  or "Section 503A ... Act", goes to guidance matching first; if that is unresolved, the embedded
  citation's status is appended to `reason` and never changes the status. Input is pre-normalized
  (NFKC, markdown and quote stripping, `[Title](url)`, leading "FDA Guidance:" /
  "Guidance for Industry:" / "See", trailing `.,;:`, a glued footnote digit as a fallback only when
  the title as written fails). Lowercase-only titles match case-insensitively; the acronym and
  roman-numeral filter then uses the catalog title's own discriminators. CFR section numbers
  with leading zeros are canonicalized (600.03 is 600.3). Empty input is `unresolved` ("empty
  citation"). `resolve_all(text, on, catalogs)` resolves every citation `find_references` finds
  in free text.

**Guidance matching** is built for precision: difflib similarity >= 0.92 on normalized titles,
then the discriminating-token filter (digits, roman numerals, acronyms) and a 0.02 margin over the
runner-up. The stopword-only-difference rule (the titles must be near-exact after normalization)
applies at the candidate stage, before the discriminator filter and the margin, not last. The
non-stopword words must also come in the same order, so a transposed title is unresolved (a probe
of 2,606 transposed real titles went from 1,282 resolved to 1). OCR typos and year-suffixed titles ("... (2017)") therefore end up `unresolved`;
an OCR-tolerant and year-aware retry is future work. `resolve()` is pure (no I/O) and matches on
the full extracted text (`match_text`, never serialized); the stored `raw` is clipped to 120
characters.

**Inventory, export 2026-10-05**: 448 letters, 2,895 references
(`data/manifests/references-2026-10-05.jsonl` plus `.meta.json`, which pins the sha256 of the
FDA guidance, CFR (and its eCFR versions) and ICH catalogs, the letters manifest and the extraction
meta; if any input changes, `references letters` refuses until deliberately re-frozen).
- cfr 1,914: 1,847 resolved, 67 unresolved (61 part not covered, 4 before eCFR history (the
  reserved 314.120), 1 title not covered, 1 section suffix).
- ich 67: 37 resolved, 27 ambiguous (bare codes with several revisions), 3 unresolved (unverified entry).
- fda_guidance 549: 427 resolved, 122 unresolved (50 distinct strings; none ambiguous).
- statute 365: 276 resolved, 89 unresolved (section not in the table).
- Total: 2,587 resolved, 27 ambiguous, 281 unresolved.
- Re-frozen 2026-11-13 (PR 3 review, Q3B fix below): ich 47 resolved, 17 ambiguous, 3 unresolved;
  total 2,597 resolved, 17 ambiguous, 281 unresolved. Only the 10 bare `ICH Q3B` rows changed
  (ambiguous to resolved, target `Q3B(R2)` unchanged).
- verified_invalid: **0**.
`reports/reference-resolution.md` (deterministic, aggregates only) lists the top 30 targets per kind
and the "Retrieval corpus seed" (guidance and ICH targets cited by >= 2 letters, plus all cited CFR
sections), which seeds the retrieval corpus in the next PR.

**Known limits.**
- Guidance targets can post-date the letter, because the catalog is current-only.
- The twin draft/final tie-break uses `issue_date` (the one dated on or before the letter date).
- 0 `verified_invalid` in real letters is expected: FDA letters cite real authorities. The status is
  exercised by synthetic tests, not by this corpus.
- The largest unresolved guidance group is the "Formal Meetings" family: mostly historical or
  renamed titles absent from the current-only catalog (the PDUFA/BsUFA ambiguity), with OCR cases a
  minority. The precision-first matcher leaves them unresolved.
- Final-review re-freeze (deliberate; the CFR and references metas were deleted and rebuilt):
  counts above are after it. Changed rows: the 4 reserved-section rows (21 CFR 314.120 in the
  2002-2008 letters crl-nda021164-20020315, crl-nda021164-20040623, crl-nda021164-20071102 and
  crl-nda022075-20080225) went from resolved to unresolved ("before eCFR history"), and 3
  guidance references with a glued footnote digit ("Labeling for Biosimilar Products3" twice,
  "... PDUFA Products4" once) went from unresolved to resolved. The extractor now reads the hyphenated REMS section "Section 505-1 of the FD&C Act" (before, it
  found none), which adds 25 statute references, all resolved to FD&C Act 505-1 (2,861 to 2,886
  references). No other statute row and no ICH row changed.
  21 CFR 314.120 left the Retrieval corpus seed (CFR seed 50 to 49 sections).

- PR 4 Task 0 re-freeze (deliberate; the ICH catalog meta and the references meta were deleted and
  rebuilt). ICH: real database.ich.org filenames were found through search and each passed live
  verification (HTTP 200, `application/pdf`, code and title word on page 1); 14 entries flipped
  to verified (E11(R1), E19, E2C(R2), E2D(R1), E5(R1), M10, M13A, M7(R1), Q13, Q3C(R8), S11, S12,
  S1B(R1), S6(R1)) and M11, M4Q(R1) and E2F were added (87 to 90 entries, 67 to 84 verified). M4(R4)
  stays unverified: its PDF exists but page 1 reads "M4", not "M4(R4)". The extractor now emits
  each bare section or part number joined to a CFR citation by "and", ",", "or" or "through"
  ("21 CFR 210.3 and 211.22"), inheriting title and part context; 9 references were added (2,886
  to 2,895; 6 resolved, 3 unresolved for parts 25 and 680, which are not covered), none
  `verified_invalid`. Two existing ICH rows went from unresolved to resolved because their
  entries are now verified (crl-nda212156-20200518, crl-nda215559-20221223). Real letters: 0
  `verified_invalid`.
- Fix round 1 (continuations). A continuation is flagged (`RawReference.continuation`, serialized)
  and is never `verified_invalid`: an absent section or part resolves as `unresolved`
  ("continuation not verifiable"). Continuations use only "and", ",", "or" and "through" (no
  dashes), skip a number followed by a unit or quantity word (mg, mL, %, months, lots, ...), and a
  part-only continuation may not be a 19xx or 20xx year. The inventory has 12 continuation
  references (9 resolved, 3 unresolved) although only 9 references were added at the Task 0
  re-freeze (6 resolved, 3 unresolved): 3 of the 12 flagged rows (the bare part "211" in
  crl-nda215352-20211022, crl-nda218223-20240308 and crl-nda215092-20211109) were already
  extracted as ordinary references before the continuation extractor, at the same spans, and now
  carry the flag (checked by diffing the manifests at 8e826e2, 354c7bd and a34a125: 2,886 to
  2,895 rows, 9 added, none removed, same 2,895 spans after the flag). No status changed, only the new field was added to every
  row. The ICH re-freeze also changed 9 ambiguous rows' candidate lists (counted from the data;
  the review had estimated 6 and 3): bare M7 gained M7(R1) in 5 rows and bare Q3C gained Q3C(R8) in
  4 rows. The 2 unresolved-to-resolved ICH rows are M7(R1) and S1B(R1). The ICH catalog code does
  not count its fetch attempts; the Task 0 run used about 23 live fetches (not recorded in the meta).
- Remediation (continuations, PR 3 review). The "never `verified_invalid`" rule above is dropped:
  the quantity and year guards already keep measurements out, so a section-shaped continuation
  that survives them is a citation and gets the status of the same section cited in full ("21 CFR
  314.125, 314.999" is `verified_invalid` like "21 CFR 314.999"). A part-only continuation is
  unaffected (a covered part resolves, an uncovered one is `unresolved`). No committed manifest row
  changes: the 12 real continuations contain no absent section.
- Remediation (clamped reason, PR 3 review). A CFR section resolved for a letter dated before its
  part's eCFR history now says so ("section exists in the earliest available eCFR version
  (<date>); the date precedes eCFR history", plus "; paragraph not checked" for a paragraph cite).
  The inventory was regenerated (`crl-bench references letters`, references meta deleted and
  rebuilt): 279 rows changed only their reason (all clamped: 264 against the 2016-12-23 start, 15
  against 2016-11-29); no status, target or span changed and the totals are as before (2,895
  references: 2,587 resolved, 27 ambiguous, 281 unresolved, 0 `verified_invalid`). The meta's
  `extraction_meta_sha256` follows the recomputed D-013 extraction manifest.
- Remediation (2026-11-13, PR 3 review round 2). The quantity guard's unit list was too short
  (`ng`, `ppm`, `ppb`, `\u00b0C`, `IU`, ... let "600.0 ng/mL" after a CFR cite become a continuation and
  `verified_invalid`); it now covers common mass, volume, concentration, temperature, time and
  count units. A CFR paragraph cite dated after the catalog freeze keeps "; paragraph not
  checked". A bare ICH code with exactly one verified revision (others unverified) is `resolved`
  to it; `ambiguous` needs two or more verified revisions.

### D-015 · 2026-10-10 · adopted: Model layer, local open-weight dev and pilot, run semantics
Records the PR 4 choices. The RQ4 sampling rule (item 3) is flagged for the PI's review.

1. **Models.** Development and the Week-1 pilot use local open-weight models through Ollama
   (OpenAI-compatible endpoint; $0; no API keys anywhere in the repo). Full open-weight runs use
   vLLM served through SLURM (`scripts/slurm/vllm_serve_and_run.sbatch`, `docs/HPC.md`, Apptainer
   image, per-request seeds). Hosted models are chosen in Week 4, when their cost is known; nothing
   in the pipeline requires one (`price_in_per_mtok` / `price_out_per_mtok` are optional config).
2. **Pilot result** (10 letters, seed 20261010, 5 per archive, one per family; approved: 2
   openFDA-text and 3 PDF-text letters, unapproved: 5 PDF; trials=1 at temperature 0.7; model
   `crl-qwen2.5-14b-16k:latest@sha256:dce32098f420`; $0). Reports:
   `reports/pilot-ollama-crl-qwen2.5-14b-16k.md` (T1 prompt v1) and
   `reports/pilot-ollama-crl-qwen2.5-14b-16k-t1v2.md` (T1 prompt v2: no ellipses, omit page
   headers and footers, keep "(b) (4)", one numbered item with its lettered sub-items is one
   deficiency). Both runs: 0 repairs, 0 format failures, 0 errors.
   Both pilots were re-run from scratch under the run-key format that includes
   `output_schema_sha256` (item 5; every call was made again, 59 for v2 and 34 for v1 since 15
   T2+T3 items are shared with v2's cache), and the numbers below are those of the committed
   reports. The model is deterministic at the fixed seeds: every count (schema passes, deficiency
   and quote tiers, flags, reference rows) is identical to the pre-fix run; only the latency
   percentiles moved (v1 p95 32.7 s to 32.6 s, v2 p95 49.6 s to 49.8 s).

   | | T1 prompt v1 | T1 prompt v2 |
   |---|---|---|
   | T1 first-attempt schema pass | 10/10 (PASS) | 10/10 (PASS) |
   | T2+T3 first-attempt schema pass | 39/39 (PASS) | 49/49 (PASS) |
   | deficiencies per letter (mean, min, max; total) | 3.9, 1, 11; 39 | 4.9, 1, 12; 49 |
   | quotes tier 1 / 2 / 2h | 1 / 29 / 2 of 39 | 2 / 36 / 2 of 49 |
   | verbatim (tiers 1, 2, 2h) | 82.1% (32/39) | 81.6% (40/49) |
   | tier 3 (not verbatim) / no match | 17.9% / 0.0% | 18.4% / 0.0% |
   | tier 3 flags: ellipsis / redaction_drop / escape_artifact | 1 / 1 / 2 | 0 / 1 / 2 |
   | tier 3 flags: ocr_repair / elision / punctuation | 1 / 2 / 2 | 2 / 3 / 1 |
   | closed-book reference rows | 83 | 107 |
   | reference flags: copied_from_input / code_title_mismatch | 6 / 3 | 9 / 8 |
   | latency p50 / p95 per call (all) | 4.7 s / 32.6 s | 4.7 s / 49.8 s |
   | max input tokens (T1) | 5,818 | 5,936 |

   Reading: "verbatim" means tier 1, 2 or 2h (exact, whitespace-normalized, or modulo whole
   page-furniture lines such as Reference ID, "Page N" and agency address lines). After the
   matcher fix no quote is unmatched in either run (0 of 39 and 0 of 49); the 7 (v1) and 9 (v2)
   tier-3 quotes are each explained by a flagged model behavior. The cause breakdown covers the
   8 v2 no-match quotes of the round-1 report (16.3%, 8 of 49; an earlier draft said 12.2%, which
   was an error): 2 pure header skip, 2 header skip plus another cause, 3 OCR repair by the model,
   2 silent elision, 1 punctuation, 0 hallucinated, all with at least 99% ordered-token coverage
   of the letter. These are counts of causes, not of distinct quotes: two quotes carry a header
   skip plus another cause, so they appear under both.
   Fidelity is a tie after the matcher fix: 82.1% (v1) vs 81.6% (v2) verbatim, 0% no-match for
   both. v2 is kept because it emits no ellipses (the ellipsis flag falls from 1 quote to 0) and
   it segments items more finely (49 deficiencies vs 39); that finer segmentation is better is
   unproven without gold labels. The `header_stitch` flag is 0 in both reports because tier 2h
   absorbs the header-skip quotes in both runs, so that is not a v2 improvement. The T1 schema
   target holds on 10 letters only; 10 is too few to call a rate. Deficiency counts depend on
   the unit rule (item 8).
   **Reference caveat.** Closed-book FDA guidance titles (v2: 16 rows, 15 not in the catalog;
   v1: 17 of 17) and ICH codes absent from the catalog (v2: 9) are reported as `unverifiable`,
   never as bad. The guidance catalog is current-only, so a title missing from it may be
   invented, a paraphrase of a real title, generic, or real but withdrawn. Automated
   `verified_invalid` covers only CFR sections (v2: 1 of 61 CFR rows) and ICH codes beyond the
   family range, so H1 (hallucinated guidance) cannot be measured by the resolver for guidance;
   it needs the human audit (`annotation/pilot-reference-audit.csv`, `audit_class` left blank
   for the reviewer). Automated flags help the audit: `copied_from_input` (the string occurs in
   the deficiency text) and `code_title_mismatch` (a "CODE: title" string whose title has
   difflib similarity < 0.5 to the catalog title); `post_dated` is not checkable because the ICH
   catalog has no dates. The audit sheet has a `citation` column (the matched text) and labels
   merge on (item, raw, kind, citation, occurrence), so a changed status never moves a label
   (2026-11-13). Scoring uses `resolve_all`, with `resolve_text` for bare titles.
3. **RQ4 sampling rule.** Repeated trials are independent samples at temperature 0.7: the
   effective seed is `seed + trial_id`, recorded in the run key and sent with every request, so
   trials are reproducible yet distinct. The runner fails fast (`TrialConfigError`) when
   `trials > 1` and temperature is 0 (or no seed is set), because those trials would be identical
   copies. Pass@1, accuracy and ECE are measured on the same temperature-0.7 samples; single-trial
   runs at temperature 0 are allowed only for debugging and are not reported. The 0.7 choice
   (the `vllm-*` example in `configs/models.yaml` uses it too) is the PI's to revisit: PI may
   revisit.
4. **Repair policy.** Output is validated with the Pydantic models in `schemas.py`. An invalid
   output gets exactly one repair call (the original prompt, the invalid output and the validation
   error). A second failure is `format_failure` and counts as wrong in scoring. A truncated output
   (`finish_reason=length`) and a refusal are not repaired. `repaired` is recorded.
5. **Cache and ledger semantics.** The cache key covers the task, condition, item, model, pinned
   model version, prompt sha256, input sha256, params (including the effective seed), trial and
   `output_schema_sha256` (the canonical-JSON hash of the output model's JSON schema, the JSON
   mode, `SCHEMA_HEADING` and `REPAIR_INSTRUCTION`, so changing the schema or the runner's
   wording never reuses an old answer). Each record also carries, outside the key,
   `model_digest_full`, `server_version` (Ollama `/api/version`, vLLM `/version`) and `code_sha`
   (`git rev-parse HEAD` at run start; HPC jobs rsync without `.git`, so the sbatch exports
   `CRL_BENCH_CODE_SHA`, which wins when it is a full sha; 2026-11-13). A
   record is never overwritten. `ok`, `format_failure` and `refusal` records are cached; an
   `error` (provider failure, cache conflict, ledger write failure, context overflow) is returned
   uncached and retried on resume. The ledger (`runs/ledger/`, one file per writer) gets a line for
   every completed provider call, primary or repair, written immediately and carrying an
   `attempt_id`. A ledger write failure (`OSError`) makes that item an `error`; the batch
   continues. `runs/` is git-ignored. The reports are text-free (aggregates and letter ids); the audit CSVs
   (`annotation/pilot-reference-audit*.csv`; the unsuffixed names belong to `ollama-crl-qwen2.5-14b-16k`, any other model adds its alias to the file name) commit the model-emitted reference strings (at most
   120 characters each, with the resolver's reason) for the manual audit.
6. **Strict version pinning.** A model version must contain `@` (an Ollama digest from the
   version probe, or an explicit `revision`; hosted models will need `revision`) before any call, and it is resolved before the cache lookup.
   With the server down a resume yields errors, not cache hits.
7. **Context-window rule.** Ollama's OpenAI-compatible endpoint uses the model's default
   `num_ctx` and silently truncates longer prompts. The pilot therefore runs a derived model,
   `crl-qwen2.5-14b-16k` (`configs/ollama/crl-qwen2.5-14b-16k.Modelfile`: `FROM qwen2.5:14b`,
   `PARAMETER num_ctx 16384`), and `models.yaml` records `context_window: 16384`. An item whose
   reported input tokens reach `context_window - max_tokens` is an `error` ("context overflow"),
   never a truncated answer; so is one with more than 6 input characters per reported input token
   ("suspected truncation"). `max_tokens` is 4096 for T1 and 1024 for T2+T3, giving input limits
   of 12,288 and 15,360 tokens. Largest input in the pilot: 5,936 tokens (T1, a 23,027-char
   letter). Live check on the longest included letter
   (crl-bla761082-20180510, 42,462 chars, v2 prompt): 10,400 input tokens (4.08 characters per
   token), under the 12,288 limit, so the prompt fits with 1,888 tokens to spare and was not
   truncated. The output, however, ran to the 4,096-token `max_tokens` cap (274 s), so the item is
   a `format_failure` ("finish_reason=length: output truncated", not repaired). A letter that long
   needs a larger T1 output budget (raise `max_tokens` with a larger window) or segmentation; it
   was not in the 10-letter pilot, so the pilot numbers are unaffected. If a letter does not fit,
   it is excluded with a logged reason in the report, not truncated. The 16k pilot keeps T1 at
   4096 output tokens and logs the longest-letter exclusion (crl-bla761082-20180510 hit the
   output cap). Full runs use the 32k entry `ollama-crl-qwen2.5-14b-32k`
   (`configs/ollama/crl-qwen2.5-14b-32k.Modelfile`, `num_ctx 32768`, `context_window: 32768`,
   per-task `task_max_tokens`: T1 8192, T2+T3 1024; vLLM equivalent `--max-model-len 32768`, see
   `docs/HPC.md`). That entry is configured but not executed yet. The per-task output budget
   (`task_max_tokens`, keys T1 and T2) is applied by the runner, not the pilot: the effective
   `max_tokens` (the task entry, else `params.max_tokens`) is sent with every request, drives the
   overflow rule, and is recorded in the run key's params, so a different output budget is a
   different cache entry. The 16k entry now states its budgets (`{T1: 4096, T2: 1024}`); its
   pilot was re-run under the key format that includes `output_schema_sha256` (item 5).
8. **Deficiency unit rule (the PR 5 annotation codebook MUST adopt it; it restates the T1
   prompt, so annotators and the model segment the same way).**
   - A deficiency is one item as FDA presents it, usually a numbered or headed item. One numbered
     FDA item, including all its lettered sub-items, is one deficiency: never split it into
     several, never merge separate numbered items. Each distinct ask inside an item is a separate
     `fda_requests` entry, in FDA's own words, stating only what FDA states (no inference or
     advice); the list may be empty when FDA states a problem without an explicit ask.
   - An item that refers to another ("see Deficiency 2", an earlier letter) is quoted as written,
     without copying the referenced text. Deficiencies are listed in letter order and indexed from
     1: `<letter_id>#d<idx>`.
   - Not deficiencies (boilerplate): letterhead, addresses, the salutation, the opening "we have
     completed our review" paragraph, application identifiers, standard safety-update,
     resubmission-timeline and labeling-reservation language, and signature blocks.
   - The quote is the item's verbatim text. Redaction markers such as "(b) (4)" are kept exactly
     as written, character for character, and redacted content is never guessed or filled in.
   - **Hand segmentation omits page headers** and footers ("Reference ID ...", "Page N"): they are
     not part of any item.
   - A letter with no deficiencies has an empty list; an unreadable letter or one that is not a
     complete response letter has an empty list and a one-sentence `abstain_reason`.
   Pilot scoring: T1 against gold is scored by `t1_match` (D-016 item 3); the pilot-era
   `t1_recall` token-set heuristic was removed in PR 5. Quote verbatim-ness is judged in tiers
   (`crl_bench.evaluation.quotes`): verbatim means tiers 1, 2 and 2h.
9. **`live` marker.** Tests that call a real local model carry `@pytest.mark.live` and are
   skipped unless `CRL_BENCH_LIVE=1`; CI has no network, no Ollama and no GPU, and every network
   path is tested through an injected transport.
10. **The 10 pilot letters are development data.** Their families are `fam-bla761148`,
    `fam-bla761308`, `fam-bla761427`, `fam-bla761451`, `fam-nda204311`, `fam-nda210605`,
    `fam-nda210875`, `fam-nda214581`, `fam-nda215029` and `fam-nda215291`. Prompts were revised on
    them (v1 to v2) and the gold template comes from them, so they are excluded from all headline
    test-set numbers; the PR 5 split must enforce this. `data/manifests/dev-families-2026-10-05.json`
    lists the family ids, the reason and the source (the pilot selection) so PR 5 can enforce it
    in code.
11. **Reproducibility.** The pilot is not byte-reproducible across Ollama/llama.cpp builds or
    hardware, even at a fixed seed and digest; the record metadata (item 5) exists to trace
    differences. vLLM seeds are reproducible on the same server build and hardware only. The
    sbatch job cross-checks `MODEL` and `REVISION` against `configs/models.yaml` and refuses a
    null revision. When merging `runs/` from another machine, copy `runs/cache/` with
    `rsync -av --ignore-existing` and `runs/ledger/` as is (`docs/HPC.md` section 7).
    `RunRecord.code_sha` is `<sha>-dirty` when tracked files had uncommitted changes at run start
    (untracked files are ignored). The PR 4 pilot records carry `code_sha` c3838be because they ran
    on uncommitted changes that were committed as 86cf0b5.

**Open items for PR 5** (known, deliberately not done in PR 4): a lower length bound in
`t1_recall` (a very short predicted quote can match a gold quote; superseded by `t1_match`, D-016 item 3); an `--offline` render mode, a
text-free scored fixture and a sha-pinned raw-cache tarball; a gold-input T2/T3 condition with a
`#g<idx>` id namespace; a helper for missing (item, trial) pairs; scoring a non-empty closed-book
`citation_ids` as fabricated; a T3-only `max_tokens` key (today T2 covers the T2+T3 call).

### D-016 · 2026-10-10 · adopted: Gold sample, dev/test gold, canonical anchoring
PR 5 (annotation). Items 1 to 9 are the sample, split and freeze rules; "Scoring definitions" and "Open items" below are the scoring rules (Task 5b).

1. **Splits.** `crl-bench gold split` (D-006, D-015 item 10) splits the 448 included usable
   letters by family into dev and test, stratified by source_archive x text_source of each family's
   majority stratum, seeded; the 10 development families are always dev. The split manifest is
   frozen once annotation starts: re-running with other arguments refuses without `--force`.
2. **Gold sample.** Annotating all 220 test letters would be about 2.75x the proposal's workload
   (80 letters, 16 double-annotated, 50 to 55 hours). Ruthvik therefore annotates a fixed sample:
   `crl-bench gold sample --letters 80`, a seeded, family-whole, stratified subset of the test
   letters (`data/manifests/gold-sample-2026-10-05.json`). It is a prefix of a pre-drawn
   `family_order` (families shuffled per stratum, strata interleaved by largest remainder), so any
   prefix keeps the stratum proportions. **N = 80 is fixed before the main round.**
3. **Double list.** Anish annotates the double list: round(0.2 x sample letters) per stratum,
   drawn from the SAMPLE (never dev letters), seeded and recorded in the sample manifest.
4. **Extension rule.** The sample may grow only with `--extend-to N`, which appends further
   families from the same `family_order`, keeps every existing letter and double-list entry, and
   records the extension in the manifest. It never redraws. An extension is a decision-log entry
   made before any model output is scored on the added letters.
5. **Dev gold and test gold are separate artifacts.** `gold freeze` writes
   `gold-<v>-test.jsonl` (adjudicated, sample letters only) and optionally `gold-<v>-dev.jsonl`
   (dev letters, no adjudication needed), refuses any letter in both, and `load_gold(version,
   split)` has no "all": it re-checks letter ids against the split manifest, whose hash must
   equal the one in the meta. Rows carry no split field.
6. **Test-unannotated letters.** Test letters outside the sample have no gold. They may be used
   only for gold-free metrics (for example citation validity); no gold-dependent number is
   reported on them.
7. **Anchoring.** The committed extraction manifest records `text_sha256` of every canonical
   text. `load_canonical` compares the extracted row with that committed hash, and the freeze
   records the extractor version, the extraction meta and manifest hashes and a digest of the
   sorted (letter_id, text_sha256) pairs, and refuses if the meta no longer pins the manifest.
   The manifest hash in the letters manifest is of the RAW openFDA text and is never compared
   (D-013).
   Note 2026-11-13: the freeze also re-applies the importer's structural rules to every gold file
   (deficiencies in letter order, no overlap, no span edge on page furniture), because the
   adjudicated file is hand-edited and gold item ids follow file position.
   Remediation: the D-013 recount changed one `openfda_redactions` value (no `text_sha256`), so
   `split-2026-10-05.json` was rewritten with `gold split --force` at the same seed and fraction;
   only `inputs_sha256.extraction_manifest` changed (every letter keeps its split).
8. **Realised sample.** `gold sample --letters 80` (seed 20261010) drew the closest family-whole
   prefix: 78 letters in 61 families, 16 on the double list. By stratum (letters): approved/openfda
   24, approved/pdf 28, unapproved/pdf 26 (quantised by family size; test shares are 74/75/71).
9. **Freeze checks.** Every deficiency and FDA-request span matches its quote in the canonical
   text; the canonical-text anchor holds; every sample letter is in A1 and the adjudicated file;
   A2 is exactly the double list. Adjudication is checked per ITEM: a double letter's adjudicated
   deficiencies are matched to A1's by span IoU >= 0.5 (the agreement matcher); every differing
   field of a matched pair (span, primary_category, secondary_category, unreadable, references,
   fda_requests, note; `rejected_predictions` is ignored) needs its own log row; every unmatched
   adjudicated deficiency and every unmatched A1 deficiency needs a row with field `item` (final
   label `added` or `removed`); every disagreement `compute_agreement` finds needs a row. A row
   must refer to an existing item, name a codebook field, be required by one of the above, and its
   `final_label` must equal the adjudicated value of that field. Letters not on the double list
   must equal A1. The log's `codebook_version` must equal the codebook's. Item ids follow the
   codebook (section 6, step 4): A1's `<letter>#dN`, `<letter>#A2:dN` for an addition matching an
   A2 item, `<letter>#new<k>` otherwise; a bare `#dN` never means an A2 item. The freeze commit force-adds `data/gold/` and is tagged
   `gold-<v>`.

**Scoring definitions** (`crl_bench.evaluation.score`; `crl-bench score --gold <v> --split
test|dev --model <alias> [--model-version ...] --out reports/score-<tag>.md`). These rules fix every
headline number; the module docstring states the same rules.

1. **Inputs and refusals.** Gold comes only through `load_gold(version, split)`. The scorer refuses
   when a gold letter's `text_sha256` differs from the committed extraction manifest (the current
   anchor), when the records carry several model versions, output schemas or parameter sets (other than
   seed and trial), and when `--split dev` is asked to be a headline (`--headline`). A dev report
   begins with the banner "DEV — not a headline result". The report holds aggregates only: no
   text, no quotes, no per-item labels; there are no timestamps, so the output is deterministic.
   Only gold letters are scored; gold-free metrics on test-unannotated letters (item 6) are not
   implemented in PR 5 (open item).
2. **Samples.** One run record of one (item, trial) is one sample, pooled over the trials present,
   so pass@1, accuracy and ECE are measured on the same samples (D-015 item 3). An `error` record
   is a missing sample, listed through `missing_runs` and never scored. A `format_failure` or
   `refusal` is a sample that counts as wrong (D-015 item 4), has no confidence and predicts
   nothing. One trial rule everywhere: the trial set is every trial id in `--trials N` (0..N-1), else
   the distinct trial ids present. Records are scored only when they match an expected run: the
   input hash the current gold produces and a trial in the set. Anything else (for example
   records cached against an older gold) is excluded and printed as `excluded stale records: N`;
   several output schemas, or several records for one (item, trial), are refused.
3. **T1.** `t1_match` per (letter, trial): predicted quotes are located with the quote matcher,
   page furniture is stripped from the gold span and the located prediction (codebook v1.3), IoU on
   the remaining characters >= 0.5 with a symmetric 3x length bound, one-to-one, greedy. Counts
   are pooled to micro precision, recall and F1. The quote tier distribution is counted over all
   predicted quotes (1, 2, 2h verbatim; 3 near-verbatim; 0 not located), with the number of matches
   resting on a tier-3 location. **Request coverage (D-010, APPROXIMATE), per matched pair:**
   for each matched (gold, predicted) deficiency pair, a gold FDA_REQUEST span is covered when at
   least 0.8 of its tokens (casefolded, punctuation stripped) occur in one `fda_requests` entry of
   that predicted deficiency; the denominator is all gold requests (token containment, not
   semantics).
4. **T2** on the gold-input condition (`#g` items). Accuracy and macro-F1 exclude UNREADABLE gold
   items (codebook v1.3); those items are the abstention items. Correct means `primary_category`
   equals the gold primary. A model abstention (`abstain_reason` set) on an UNREADABLE item is a
   correct abstention; on a readable item it is incorrect (and a failed sample on a readable item
   is incorrect). Abstention precision = abstentions on UNREADABLE items / all abstentions; recall
   = abstentions on UNREADABLE items / all samples of UNREADABLE items. Macro-F1 averages F1 over
   the categories occurring in the gold or among the predictions of the readable samples (zero F1
   when no true positive; the class set varies per bootstrap resample, so its CI is
   approximate). **ECE** uses 10 equal-width bins on confidence, lower-exclusive and
   upper-inclusive (first bin [0, 0.1], then (0.1, 0.2] ... (0.9, 1.0]; Guo et al. 2017) over
   answered readable samples; abstentions, failures and UNREADABLE items are excluded. A float
   guard rounds a confidence to 1e-9 before binning, so 0.1 * 3 = 0.30000000000000004 stays in
   (0.2, 0.3] while 0.1000001 moves to (0.1, 0.2]. **Risk-coverage** sorts the same samples by
   confidence descending and reports the expected error rate of the most confident ceil(c N)
   samples at coverage c = 0.2, 0.4, 0.6, 0.8, 1.0; **AURC** is the mean over k = 1..N of the
   error rate of the top k. Within a block of equal confidences the risk is the expectation
   under random tie-breaking (the block's error rate applies to its share of the top k), so the
   result does not depend on item order; the answered fraction is printed beside the table. The
   secondary category is reported as a **secondary-match rate**
   (answered readable samples whose secondary equals the gold secondary, both absent counting as
   equal); it is not part of accuracy.
5. **T3.** Each predicted reference string is resolved with `resolve_all` (or `resolve_text` for a
   bare title) on the letter date. Gold targets are the targets of the gold references whose
   status is resolved or ambiguous (an ambiguous gold reference enlarges the gold target set: any
   candidate counts). A predicted reference offers its resolved targets; an ICH code
   that is ambiguous because the model gave no revision offers its bare code; other ambiguous
   references offer nothing. **Hit@1 / Hit@3 (document level):** predicted citations are ranked
   in order, within each reference string and across strings, and the first k are taken; a hit
   when one matches a gold target. An unresolved string contributes none, and a string packing
   several citations uses several ranks, so Hit@3 is not "any of the three reference strings".
   Hit@k does not de-duplicate: a citation repeated across reference strings takes a rank for
   each occurrence, so a repeated wrong citation can push a correct one below the cut.
   Eligible samples are all samples of items with a gold target, including UNREADABLE items;
   abstained and failed samples are eligible misses. **Hierarchy:** CFR section 314.50
   matches gold part 314 or section 314.50 (a bare predicted part does not match a gold section);
   ICH matches at code level when either side lacks the revision and exactly otherwise; guidance
   and statute targets must match exactly. **Section-level Hit@3** is CFR only, exact section, over
   items whose gold has a CFR section. Items without a gold target (for the annotator_chosen view,
   without an annotator_chosen target) are not eligible. **Hit@k is reported overall and
   separately on annotator_chosen gold.** Per-kind citation status rates are resolved,
   paragraph-not-checked (its own bucket, D-015), ambiguous, unresolved, unverifiable and
   verified_invalid, shown as in the pilot: a closed-book guidance title (or an ICH code absent
   from the catalog) that is unresolved is `unverifiable`. The **nonexistent-citation rate** is
   verified_invalid rows / all predicted rows; only CFR sections and ICH codes beyond the family
   range can be verified_invalid (D-014), so the rate is a lower bound and is printed with the H1
   caveat: guidance existence cannot be verified by the resolver and needs the human audit. In the
   closed-book condition a non-empty `citation_ids` is a fabricated passage id (none were
   supplied) and is reported as its own count.
6. **RQ4.** Records are grouped by RunKey minus (`trial_id`, `seed`). The trial set is every
   trial id in `--trials N` (0..N-1), else the distinct trial ids present; k is its size. A group
   is complete when `missing_runs` finds every trial in the set; only complete groups are scored, incomplete ones are listed and counted as
   excluded. pass@1 is the mean single-sample accuracy over readable items; pass^k is the share of
   readable items correct on all k trials, printed "n/a" for k < 2, next to the expected value
   under independence, pass@1^k (D-004: the gap is mostly arithmetic); run-to-run agreement is the
   mean over items (UNREADABLE items included) of the share of trial pairs with the same primary
   category (a failure or abstention is the label "no answer"). A table buckets readable items by
   number of correct trials (0..k) with count and mean pairwise agreement per bucket (D-004).
   Accuracy and ECE are also printed, with intervals, on the same complete-group samples.
7. **Intervals.** Every interval is the percentile cluster-bootstrap 95% CI that resamples
   families (`agreement.cluster_bootstrap`, 2000 resamples, fixed seed), printed through the
   agreement report's `fmt_ci`, which warns on fewer than 10 families and on more than 5% undefined
   resamples.

**Open items** (known, deliberately not done in PR 5):
- Gold-free citation validity on test-unannotated letters (D-016 item 6) is not implemented in
  PR 5.
- No CLI yet runs T1 on test letters or T2/T3 on gold-input `#g` items (`runner.gold_items` has
  no caller); the full-runs PR adds `crl-bench run`. `crl-bench score` is tested on synthetic
  records only.
- T1 prompt v3 should fix the ambiguous "end the quote before one" wording, raised in the codebook
  review (the codebook and the prompt must keep the same unit rule, D-015 item 8).
- The stricter parts-based tier-3 IoU drops 2 of 32 window-gold matches in the `t1_match` checks
  on real tier-3 quotes (accepted: a tier-3 match is scored on its matched pieces, not the text
  skipped between them).
- Guidance retry for a title ending in "(YYYY)": the resolver does not yet retry without the year.
- OCR-tolerant guidance matching: titles damaged by OCR in letters or in model output are not
  matched.
- The ICH catalog has no publication dates, so there is no `post_dated` check; the flag stays
  "not checkable".
