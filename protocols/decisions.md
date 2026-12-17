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
   (2026-11-13, review of PR 7: the matrix plan, the report and the T1 trial-0 selection now also
   match the model's key params (temperature, seed + trial, effective `max_tokens`), so a changed
   value makes the old records stale and the runner re-runs them instead of reusing them.)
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
8. **Retrieval conditions (PR 7, C7).** `score --condition retrieval|oracle --contexts <frozen #g
   bundles file>` scores the gold items that have a bundle; T1 is always scored under CLOSED_BOOK
   (the T1 call has no context), and the header says so. A T2+T3 record counts only when its input
   hash equals the bundle's `input_sha256` (`--verify-contexts` rebuilds it from the corpus text) and
   its params `corpus_version`, `retrieval_config_sha256` and `index_view_version` equal the
   contexts meta's; any other record is stale and counted. Citation metrics (sample-level, each with a
   cluster-bootstrap CI and its eligible-sample count): in-context id rate (cited ids that are in the
   item's passages, over samples citing at least one id); the share of those samples citing an
   out-of-context id (the id count is reported); the gold-passage citation rate (over samples whose
   context holds a gold passage, the share citing one; chunk to document through the committed docs
   manifest, then `targets_match`); for ORACLE, the rate at which an inserted gold passage is
   cited. Whether a citation actually supports the answer is not judged here (the verifier's
   job). `--dev-gold <file>` (dev split only, through `load_dev_gold`) scores against an unfrozen dev
   annotation file; `--headline` stays refused for dev, and `--split test` needs the frozen gold and
   its tag.

**Open items** (known, deliberately not done in PR 5):
- **Resolved in PR 7 (D-018).** Gold-free citation validity on test-unannotated letters (D-016 item 6) was not implemented in
  PR 5. (PR 7 adds `crl-bench score gold-free`: schema health, citation status per kind, the
  nonexistent-citation lower bound, closed-book fabricated ids and the retrieval in-context id rate,
  on the `#d` records of the unannotated test letters; C2-gated, and a gold-sample letter among the
  records is a hard error.)
- **Resolved in PR 7 (D-018).** No CLI yet ran T1 on test letters or T2/T3 on gold-input `#g` items (`runner.gold_items` had
  no caller); PR 7 adds `crl-bench run`. `crl-bench score` was tested on synthetic
  records only (it now also scores real smoke-run records; the golden fixture covers both).
- **Still open (D-018 open items).** T1 prompt v3 should fix the ambiguous "end the quote before one" wording, raised in the codebook
  review (the codebook and the prompt must keep the same unit rule, D-015 item 8).
- The stricter parts-based tier-3 IoU drops 2 of 32 window-gold matches in the `t1_match` checks
  on real tier-3 quotes (accepted: a tier-3 match is scored on its matched pieces, not the text
  skipped between them).
- Guidance retry for a title ending in "(YYYY)": the resolver does not yet retry without the year.
- OCR-tolerant guidance matching: titles damaged by OCR in letters or in model output are not
  matched.
- The ICH catalog has no publication dates, so there is no `post_dated` check; the flag stays
  "not checkable".

### D-017 · 2026-10-11 · adopted: Retrieval corpus, indexes, point-in-time rule, condition contexts, M1 gate
PR 6 (retrieval). Sources of every number are named in brackets: `corpus-v1.meta` =
`data/manifests/corpus-v1.meta.json`, `sources.meta` = `data/manifests/corpus-sources-v1.meta.json`,
`index.meta` = `data/manifests/index-dense-v1-5617a9f6.meta.json`, `tN` =
`.superpowers/sdd/2026-10-11-pr6-retrieval/task-N-report.md`. Counts of chunks, tokens and skip
reasons were recomputed from the committed `corpus-v1.docs.jsonl` and `corpus-v1.chunks.jsonl.gz`.
The runbook is `docs/RETRIEVAL.md`.

1. **Corpus profile and counts (ruling R1).** The default profile is `full`: every eCFR version in
   the 10 covered parts, the 84 verified ICH guidelines, all 1,134 CDER/CBER guidance with a PDF,
   and any letter-cited or gold-cited guidance from other centers. `focused` (cited + gold +
   seeded distractors, `guidance_total` 150) stays in the config for tests and fast iteration; reports
   always print the profile and headline/M1 numbers use `full`. Reason: a corpus built around the
   cited documents (27 of 150 guidance are letter targets) would inflate retrieval recall and make
   H1/H3 non-generalizable. Real counts, corpus v1 [`corpus-v1.meta`, `sources.meta`]:
   - 1,716 source rows (`sources.meta`: 1,708 ok, 5 removed eCFR versions, 3 missing; 398,928,481
     bytes) give **1,713 documents**: 496 CFR (491 with text, 5 removed `[Reserved]`/deleted versions
     with no text), 84 ICH, 1,133 guidance.
   - **63,760 chunks**: CFR 3,003, ICH 6,682, guidance 54,075. **62,476 are indexable**; the other
     1,284 stay in the manifest (ids and offsets frozen) with a `skip_reason`: too_short 675,
     boilerplate 360, numeral_only 145, no_alpha_token 104. Approximate tokens (ceil(chars/4)):
     mean 219.3, median 220, p95 392, max 400 (CFR mean 176.5, ICH 205.7, guidance 223.3).
   - 3 missing sources: `data-standards-catalog` and `potency-assay-considerations-…` (the URL
     serves a non-PDF body) and `diversity-action-plans-…` (no `pdf_url` in the catalog). A
     frozen gap is not requested again.
   - 23 guidance PDFs have no text layer (scanned); see item 2 for OCR.
   - Residual coverage gap against the letter-cited references: **8 references in 7 letters**
     (7 ICH references predate every catalog revision, plus Diversity Action Plans, which has no PDF)
     [progress.md, Task 2 re-review].
   - ICH: all 84 verified revisions are kept (ruling R5). `valid_from` comes from the committed
     `data/catalogs/ich-dates.yaml` (step-4 or adoption date, each with its source and PDF page;
     month-only dates use the last day of the month, and S6(R1) (history table 12 June 2011) follows the same month-ish rule: 2011-06-30, a deliberate re-freeze of the sources and docs manifests and the corpus meta that leaves the chunk manifest and the embeddings untouched; Step 2 drafts are eligible from their Step 2
     date); `valid_to` of an older revision is the next revision's date in `data/catalogs/ich-chains.yaml`
     (E6(R2)→E6(R3), M7(R1)→M7(R2), Q2(R1)→Q2(R2), Q3C(R8)→Q3C(R9), Q3D(R1)→Q3D(R2), Q5A(R1)→Q5A(R2));
     addenda E9(R1) and E11(R1) supersede nothing. Exactly one revision per chain is eligible on any date.
2. **Licensing and what is committed (PI may revisit).** FDA guidance and eCFR text are US-Government
   works (17 U.S.C. §105, public domain). ICH PDFs carry the notice that they may be reproduced and
   adapted under a public license provided ICH's copyright is acknowledged (34 of the 84 print it in
   the first 3 pages) [plan, Context]. Committed: text-free manifests (document and chunk ids, kinds, source ids,
   URLs, dates, shas, offsets, pages, token counts; no text, no headings), `corpus-v1.meta.json`, the index
   meta, `ich-dates.yaml`, `ich-chains.yaml`, `configs/retrieval.yaml`. **Not committed:** PDFs, eCFR
   XML, document and chunk text, embeddings, BM25 state (git-ignored `data/raw/`, `data/corpus/`, `data/indexes/`).
   **Exception to the text-free rule: committed OCR text** (`data/corpus-inputs/ocr-v1/<pdf sha256>.txt.gz`, 428 KB)
   for the 23 scanned FDA guidance PDFs (582 pages) [t3 round 2]. They are US-Government public domain
   (17 U.S.C. §105). `ocr-v1.meta.json` records the engine fingerprint (tesseract 5.5.3, eng, psm 3,
   300 dpi, traineddata sha, pypdfium2 5.14.0, Pillow 12.3.0, pytesseract 0.3.13, leptonica 1.87.0,
   pdfium 8076, OMP_THREAD_LIMIT 1) and the sha of every text file. `corpus build` reads this text and needs no
   Tesseract; `corpus ocr --refresh` regenerates it deliberately. The PI may revisit this exception.
   A release may publish embeddings plus manifests only (the vectors are derived from public-domain
   and ICH-acknowledged text); whether to publish is the PI's decision and nothing is published yet.
3. **Point-in-time rule (PIT; PI may revisit the CFR clamp, R3).** Retrieval ranks only the chunks
   eligible on the letter date D: PIT is a pre-filter, never a post-filter, so top-k always holds k
   eligible chunks.
   - eCFR: `valid_from` is the version date, `valid_to` the next version's date (or the removal date);
     eligible iff `valid_from ≤ D < valid_to`. Exactly one version of a section is eligible.
   - **CFR clamp (ruling R3; `pit.cfr_clamp: true`):** a letter dated before a part's eCFR history start
     (2016-11-29 for 201, 208, 210, 211, 600, 601, 610; 2016-12-23 for 312, 314, 320) uses that part's
     earliest version, flagged `clamped`. This is consistent with the PR 3 resolver (D-014). The
     strict alternative (no CFR before history) affects about 60 of 448 letters (pre-2017) and none of the 10
     pilot letters [plan, Decision 3].
   - ICH: eligible iff its `valid_from` ≤ D and D is before `valid_to`; undated ICH is never eligible.
   - **Guidance (ruling R2): no date filter.** The catalog holds only the current version's `issue_date`
     (first issuance is unknown), and strict filtering would remove **349 of 427 (82%)** of the resolved guidance
     references (all 327 "Formal Meetings … PDUFA Products" references, current version 2026-08-12; 15 of
     25 BsUFA; 3 of 40 biosimilar labeling) [plan, Context]. A guidance is eligible for every letter; its chunk
     metadata carries `anachronistic = issue_date > D` (never shown to the model). `retrieval eval` adds a
     strict-PIT sensitivity row that excludes anachronistic guidance. **Known limitation:** the text
     retrieved may be a later version than the one that existed on D. Historical guidance versions
     (Wayback, FDA archive) are future work. Withdrawn guidance is absent from the current-only catalog: a recall gap, not leakage.
4. **Chunker (`chunker_version` chunk-2).** Text comes from the pypdfium2 text layer (pages with fewer than
   200 non-space characters are `low_text_pages`) or the pinned OCR text, normalized with the D-013 rules; pages
   are joined by a blank line. Sections start at numbered, roman or lettered headings and all-caps lines;
   titled or page-numbered table-of-contents regions are not chunked. Whole paragraphs are packed greedily to at most
   400 approximate tokens (ceil(chars/4)); a longer paragraph splits at sentences, then by hard cut; no overlap; a
   short tail borrows units from the previous chunk of the section so none exceeds 400 (the build's `below-min chunks`
   statistic, measured on the committed manifest: **5,127 of 63,760 chunks (8.0%) are under 40 approximate tokens**, 4,558 of them outside CFR,
   and 4,107 of the 5,127 are indexable; replacing the 5,090 quoted after round 2) [`corpus build` output, recounted from the chunk manifest]. CFR: one chunk per top-level paragraph with its sub-paragraphs,
   sequence-aware so `(c)`→`(i)` and `(h)`→`(i)` are labelled correctly (0 mislabelled sections in the recount of round 2).
   Running headers and footers (a line repeated on at least 50% of pages) stay in the text but out of chunks. Ids are
   `doc#section#chunk` with a deterministic `-2` suffix on collisions and a final uniqueness assertion. Every chunk is a
   verbatim slice: `sha256(text[start:end]) == text_sha256`. `corpus verify` re-hashes the local text against the
   committed manifest (clean on this machine: 1,713 documents, 63,760 chunks; 1.9 s). Changing the chunker bumps
   `chunker_version` and the corpus version. **Index view:** `index_text` (view version `index-2`, ruling R7, item 15) strips draft margin line numbers only in documents
   flagged `line_numbered` (278 documents; at least 45% of lines start with a number, plus a step-ratio test) and applies NFKC; chunk text and offsets
   are untouched. **Known limitation:** a partially line-numbered document is not flagged at document level, so some margin numbers
   stay in its index text. Chunks are non-indexable when they are too short, boilerplate (identical text in at least 5 document families;
   CFR is never boilerplate), numeral-only or have no alphabetic token of 3 letters.
5. **BM25 (bm25s 0.3.11, k1 1.5, b 0.75).** In-house tokenizer: NFKC, lowercase, regex
   `\d+(?:\.\d+)+[a-z]?|[a-z]+\d*[a-z\d]*|\d+`, the bm25s English stopwords, then the PyStemmer English stemmer. So
   `314.50` and `q1a` stay single tokens, **`Q3C(R8)` splits into `q3c` and `r8`, and the stopwords drop "not" and
   "no"** (accepted). The index is built at load from the index text (nothing persisted, nothing unpickled). **IDF and
   avgdl are computed over the full indexable corpus, not the PIT-eligible subset** (accepted; PIT masks scores only).
   Identical index texts collapse only when the documents cite the same targets: key = (document `target_ids`, sha of
   `index_text`), applied after eligibility, keeping the lowest chunk id: 62,476 indexable chunks form 61,433 such groups
   (before R7 only 60,638 by text alone, which hid 738 eligible chunks on 2022-06-01 against 137 after the fix [t4 fix round 1]; since R7 puts the
   document context in front of the text, identical text in different documents is already distinct, and text alone also gives 61,433 groups). BM25 drops
   zero-score chunks, so it can return fewer than k hits.
6. **Dense encoder.** `BAAI/bge-m3` through sentence-transformers 6.1.0 (FlagEmbedding is not used: it pulls datasets,
   accelerate, peft, ir-datasets and sentencepiece; BUILD_PLAN §1 is amended). Dense head only, CLS pooling, L2-normalized, 1024-d,
   `max_seq_length` 1024, fp32, batch 16, no query instruction. Revision `5617a9f61b028005a4858fdac845db406aefb181`; the weight file
   `pytorch_model.bin` (2,271 MB; the repo ships no safetensors) is checked against sha256
   `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38` before it is loaded, and loaded with torch `weights_only`
   loading (ruling R4; torch ≥ 2.6 is asserted). `retrieval index` writes `embeddings.npy`
   (62,476 × 1024 float32, 255,901,824 bytes, sha256 `e5da2bdd4f01f748f5a7d495b7b1f27cc61875ac8d08510ba181cfc806020648`, recomputed for the R7 index view; `index_texts_sha256`
   `49a7fddaeb338ec5484f9e050e81a2b5d6c48f4471861c10c165fb68302b668f`; the earlier vectors, sha `39da7ac9…`, were built on the plain view) and the
   committed index meta. `load_dense_index` refuses a mismatch of chunk manifest sha, chunk-id sha, index-texts sha (the exact embedded view), model and
   revision (config and encoder), weights sha, max_seq_length, dtype or shape; a library-version difference only warns [`index.meta`, t4]. Ranking is exact cosine over the same PIT mask.
7. **Hybrid and rerank (PI may revisit after M1).** Reciprocal rank fusion of the BM25 top-100 and dense top-100: `sum 1/(60 + rank)`,
   `hybrid.depth` 100, `rrf_k` 60, ties by chunk id. **Rerank is off** (`rerank.enabled: false`;
   `BAAI/bge-reranker-v2-m3`, Apache-2.0, is not downloaded and its revision and weight sha are unset in the config).
8. **K, token budget and the ORACLE matching rule (refines D-005; PI may revisit K and the budget; ruling R6).** K = 8
   passages, each a whole chunk of at most 400 approximate tokens, so at most 3,200 approximate tokens; `max_gold` 3.
   RETRIEVAL is the hybrid top-8 eligible chunks. **ORACLE starts from the RETRIEVAL list.** For each selected gold target
   (at most 3; a target already covered by a retrieved passage uses no slot, an ambiguous reference counts as one) that has no chunk in the
   list, its best chunk is inserted: the first gold-matching hit of the deep unrestricted list, else the best of the restricted search. It replaces
   the lowest-ranked non-gold passage; a gold-matching passage is never displaced. So ORACLE always contains RETRIEVAL's gold
   chunks, always has exactly K passages, and is identical to RETRIEVAL (same bundle, same prompt) when retrieval already
   covers every selected target. Both conditions order the final list by retriever rank and then apply the same seeded
   permutation (seed = sha256 of the item id), so position carries no signal. One RAG prompt (`t2t3_classify_map_rag.v1`)
   serves both; its category, tie-break, confidence, reference and redaction text is byte-identical to the closed-book prompt;
   it never says "oracle" or "retrieved". The passage block is a typed, neutralized block (a chunk containing a delimiter tag cannot
   break the frame). `retrieval_config_sha256` in the run key covers the context-relevant config sections only.
9. **Query rule (PI may revisit).** The query is the deficiency quote (the gold quote for `#g` items, the model quote for `#d`
   items) with page furniture, FOIA redaction markers and `Reference ID: N` footers removed and whitespace collapsed. No LLM
   query rewriting. **Queries keep literal citations** ("21 CFR 211.166"). Measured result of ruling R7 (item 15), on the review's query
   "The application lacks adequate stability data under 21 CFR 211.166 and 314.50 for the drug product container closure" dated 2020-01-01
   [final-fix report, F4 rank block]: before R7 the chunk text did not carry its own section number, so the first chunk of 21 CFR 211.166 ranked
   **153** (BM25), **137** (dense) and **164** (hybrid); with the document-context header it ranks **3**, **41** and **7**. On the 20 `PROBE_QUERIES` the dense
   top-8 (all chunks, no date) of the old and the new embeddings share on average **4.2 of 8** chunks (min 2, max 8; per probe 5, 5, 2, 3, 4, 3, 4, 3, 5, 5, 2, 8, 3, 2, 4, 6, 6, 4, 4, 6): the
   header moves the dense ranking a lot, so old embeddings must not be reused. A literal citation now helps the lexical side, so **M1 and H3 must be, and are,
   reported separately for `named_in_letter` and `annotator_chosen` gold.** Silver diagnostic, all-gold recall (4 queries, 3 families, so a pipeline check and not a
   result), old to new: BM25 recall@8 0.25 to 0.50 and MRR@20 0.104 to 0.312; dense recall@8 0.50 to 0.50 and MRR@20 0.098 to 0.375; hybrid recall@8 0.25 to 0.50 and MRR@20 0.096 to 0.161
   (`reports/retrieval-silver-v1.md`; by kind, CFR recall@8 BM25 0.00 to 0.33, dense 0.33 to 0.33, hybrid 0.00 to 0.33).
10. **M1 gold passage and query set.** A retrieved chunk is a gold passage when one of its document's `target_ids` matches a gold target of the
    deficiency under `score.targets_match` (D-016 item 5 hierarchy: a section matches a gold part; ICH at code level when either side lacks the revision;
    a guidance target needs the exact document; statute targets are not in the corpus and are ignored; only resolved or ambiguous gold references count).
    M1 queries: one deficiency per pilot dev letter (10 letters, 10 families), a seeded pick (seed 20261011) among the letter's readable dev-gold deficiencies
    with at least one gold target eligible on D. A letter with none is a **miss** with its reason, never substituted. Gate: hybrid hits@8 ≥ 8 of 10.
    Recall@{1,3,8,20} and MRR@20 over all eligible dev-gold deficiencies per retriever, with family-bootstrap CIs, by source, by kind, and a strict-PIT row.
    `retrieval eval` has no split option, loads dev gold only, and refuses any letter outside the split manifest's dev list or inside the gold sample.
11. **Dependency licenses** (PyPI and Hugging Face metadata, 2026-10-11) [plan, Context]:

    | package / model | pinned | license | where |
    |---|---|---|---|
    | `bm25s` | 0.3.11 | MIT | core |
    | `PyStemmer` | 3.1.0 | MIT and BSD | core |
    | `scipy`, `numpy` | lock-resolved | BSD-3-Clause (numpy: BSD and other permissive) | core |
    | `sentence-transformers` | 6.1.0 | Apache-2.0 | `[dense]` |
    | `transformers` | 5.17.0 | Apache-2.0 | `[dense]` |
    | `torch` | 2.14.0 | BSD-3-Clause / permissive mix | `[dense]` |
    | `huggingface-hub` | lock-resolved | Apache-2.0 | `[dense]` |
    | `BAAI/bge-m3` | revision `5617a9f6…` | MIT | weights |
    | `BAAI/bge-reranker-v2-m3` | revision `953dc6f6…` (not enabled) | Apache-2.0 | optional |

    The `nvidia-*` packages that torch pulls on Linux CUDA carry proprietary NVIDIA licenses and arrive only through the `dense` extra on
    that platform. No dependency is AGPL. `make verify` and CI run without the extra.
12. **Measured costs** (Apple M4 Pro, 24 GB, macOS) [t2, t3, t4, `index.meta`]:
    - `corpus fetch`: 37 min 41 s wall, 1,580 requests, 395 MB fetched on that run (398,928,481 bytes on disk after the ICH refreeze), 123 files reused; the rerun makes 0 requests.
    - `corpus build`: 34.5 s with Tesseract absent from PATH (offline).
    - BM25: store load and verify 3.2 s, index build 4.4 s, about 5 to 7 ms per query; about 1.45 GB peak RSS with the store.
    - **Dense embedding of 62,476 chunks, R7 view: 2,498.2 s (41.6 min) of encode time on MPS, 25.01 chunks/s**, fp32 (the earlier plain-view build: 2,290.9 s, 27.27 chunks/s). The run
      was interrupted once at a shard boundary and resumed, which is why the meta sums the shard times of two sessions; the interruption cost at most one shard of recompute.
      Check sample of 359 chunks on the new index: min cosine 1.000000, top-8 overlap 8.00 of 8 (min 8) on 20 probe queries (same machine).
      CPU-only and HPC-GPU times were not measured.
13. **M1 result: NOT EVALUATED (no dev gold for the 10 pilot letters)** [`reports/retrieval-m1-v1.md`]. No dev gold exists on disk, so no gate figure is
    reported; this blocks the Week 2 gate, not the merge. A separate **silver diagnostic** (`--silver`, `reports/retrieval-silver-v1.md`: queries are the
    pre-segmenter regions of the pilot letters, "gold" is the resolved letter-cited references inside them; 4 eligible queries, 3 families; its figures before and after R7 are in item 9) exists to exercise the
    pipeline. It is labelled, has no gate line, uses no human labels, and is never M1.
14. **PI may revisit** (decision-log numbering of the plan): (1) the `full` profile and its cost; (2) the licensing and release policy, including the committed OCR text;
    (3) the CFR clamp (R3) and the guidance no-filter rule (R2); (5) hybrid fusion and enabling the reranker after M1; (6) K = 8 and
    the 400-token budget; (7) the query rule.
15. **Document-context prefix in the index view (ruling R7, final review).** A chunk's text rarely names its own document: a CFR paragraph says
    "(a) There shall be a written testing program" and not "21 CFR 211.166", so a query that cites the section matched the wrong chunks. `index_text` now puts a
    one-line header in front of every chunk, built deterministically from the docs manifest and the chunk's own fields (`INDEX_VIEW_VERSION = "index-2"`):
    CFR `21 CFR <section><top paragraph, if any> <section heading>` (the heading is the eCFR section name, the first line of the section's first chunk), ICH
    `ICH <code>`, guidance the title cut at 200 characters. Only the retrieval and index view changes: stored text, offsets, chunk ids, the chunk manifest and the
    prompts stay verbatim (the chunk manifest sha256 is unchanged, `skip_reason` and boilerplate still judge the plain text). BM25 is rebuilt at load and the dense
    embeddings were recomputed (item 6); `DenseIndexMeta` pins `index_texts_sha256`, so a different view cannot be loaded against old vectors. The measured effect
    is in item 9. Pilot closed-book outputs are unchanged: `pilot --offline` for T1 prompts v1 and v2 makes 0 calls and changes no file.

**Open items** (known, deliberately not done in PR 6):
- **Resolved in PR 7 (D-018).** `crl-bench retrieval contexts` (writing RETRIEVAL/ORACLE bundles; C1 sets the locations: only dev `#d` bundles under `data/manifests/contexts/`, the rest git-ignored under `data/contexts/`) was not implemented; `write_contexts` and the context builders exist
  as library code. It belongs to the full-runs PR (with `crl-bench run`).
- **Resolved in PR 7 (D-018).** The guard that an ORACLE bundle for test items is built only from frozen gold (`load_gold(v, "test")`) and written git-ignored until the freeze commit belongs to the full-runs PR.
- **Still open (D-018 open items, C12).** Corpus v2 at the gold freeze adds every guidance target referenced by dev or test gold: `select_documents(..., gold_targets=)` exists, but `corpus fetch` has no option that passes them yet (see `data/gold/README.md`).
- Partially line-numbered documents, and the current-version-only guidance (item 3), are known limitations.
- The published-embeddings release (item 2) and its `--check-sample` acceptance are not done; `--check-sample` prints min cosine and top-8 overlap and does not itself enforce a threshold.
- **Resolved in PR 7 (D-018).** `INDEX_VIEW_VERSION` (R7) was not yet part of a context bundle's `config_sha256` or the report headers; dense is pinned by `index_texts_sha256` and run caching keys on the rendered passages, so this is a provenance gap only. The full-runs PR adds it when bundles are written.
- The reranker (disabled until after M1) scores the plain view, not the index view; decide when rerank is enabled.
- The not-evaluated M1 report prints a vacuous strict-PIT line; it disappears once dev gold exists.
- Empty query (remediation, PR 6 review): a quote that is only page furniture and redaction markers
  has an empty `build_query`; `retrieval_context` and `oracle_context` now raise `ContextError`
  ("the quote is empty after removing furniture and redactions") instead of searching an empty
  query. This matches the other refusals (too few eligible hits, an undated letter): no bundle is
  produced and the item has to be excluded upstream, not silently given arbitrary passages.
  Update 2026-11-13 (PR 6 review round 2): the test is `is_searchable` (BM25's tokenizer yields
  no token), so punctuation-only, dash-only, zero-width and stopword-only quotes are refused too
  (message "no searchable text"; the PR 7 contexts builder skips such items with the same reason
  text instead of the older "the quote is empty ..."). `retrieval eval` marks such a query `unsearchable`: never eligible,
  so never an M1 hit or recall/MRR hit; an M1 letter left with none is a miss that says so.
- Strict PIT (2026-11-13): `strict_guidance` also excludes guidance whose `version` is not a date
  (the corpus's `fdag-newrevisedwithdrawn-guidances-2014` is "undated"); default (R2) is unchanged.
- `ContextBundle.retriever` (2026-11-13) records `Retriever.name` (`hybrid` for the D-017 item 8
  RETRIEVAL condition). It is not in `config_sha256`, so run keys are unchanged; bundles frozen
  before it read back with `retriever = None`. Nothing yet enforces that RETRIEVAL used hybrid.


### D-018 · 2026-10-11 · adopted: Full runs: run matrices, condition contexts, resumable executor, score wiring, baselines, golden fixture
PR 7. Sources of every number: `smoke` = `reports/run-smoke-dev-ollama-crl-qwen2.5-14b-16k.md` and the evidence in
`.superpowers/sdd/2026-10-11-pr7-runs/smoke-evidence/` (`run1.out`, `run2.out`, `start1.txt`, `end2.txt`, `report-online.sha`), `plan` =
`docs/plans/2026-10-11-pr7-runs.md`. The runbook is `docs/RUNS.md`.

1. **Matrix semantics** (`configs/runs.yaml`, `crl_bench.runs.matrix`). A `RunMatrix` names a split, a letter set, the tasks, the T2 inputs,
   the conditions, the models, the trials and the prompts. `T2` is the one T2+T3 call (D-015). T1 is always closed-book (its call has no
   context); the conditions apply to T2. `t23_inputs`: `gold` runs the `<letter>#g<idx>` items of frozen or dev gold, `model` runs the
   `<letter>#d<idx>` items of the model's own first-trial T1 output (`runner.model_items`). ORACLE runs on `#g` only (C13); RETRIEVAL on `#g`
   and `#d`. The validator refuses T4 ("no T4 prompt, gold or verifier: PR 7 scope, D-018"; lifted by D-019: T4 is allowed), ORACLE with model inputs only, a test split with
   `pilot`, `gold` or `all`, a dev split with `sample` or `unannotated`, RETRIEVAL or ORACLE without a corpus, and `letters: all` without
   `--allow-unannotated-dev` (C3). Three matrices exist: `smoke-dev` (10 pilot letters, T1 and T2, model inputs, closed-book and
   retrieval, the 16k model, 3 trials, corpus v1), `dev` (gold and model inputs, all three conditions, the 32k model) and `test` (sample
   letters, gold v1, corpus v2, the 32k model; refused until C2 holds). `plan_matrix` lists the cells (T1: letter x trial; `#g` from
   `gold_items`; `#d` from the cached T1 trial 0) and which the cache holds. A cell is matched on item, task, condition, model, trial, model
   version, prompt sha and, when it can be computed, the input sha256 (T1 from the letter text; closed-book from the item fields; RAG from
   `bundle.input_sha256`) and the key params `corpus_version`, `retrieval_config_sha256` and `index_view_version` (`ExpectedRun.params`).
   A record of other inputs is **stale**: it reads as absent, is excluded and counted, and a new key is written, never an overwrite. Where
   the letter text is missing (a clean clone) T1 inputs are "unchecked" and the output says so. `crl-bench run --matrix <m> --dry-run` makes
   no network call and constructs no provider; `--offline` renders the report from the cache alone and refuses (one line, nothing written) when a model's version is unknown, a planned cell is absent or
   an error, or a letter has no T1 trial 0; a run resumes from the cache and
   makes exactly the missing calls; an `error` is retried, a cached `format_failure` is not; a budget is checked before every item.
   The dry-run bounds the unknown `#d` T2 calls with `ASSUMED_MAX_DEFICIENCIES = 25` per letter (observed maximum 12 in the pilot; measure
   it, see the open items). `LedgerEntry` gained optional `item_id`, `condition` and `trial_id` so the report can tell a cell that was
   attempted from one never tried; failed provider calls are not ledgered (D-015 item 5), only completed calls.
2. **Rulings C1 to C14** (as ruled by the controller; the plan holds the reasoning).
   - **C1, bundle locations (amended).** Bundles are text-free, but `#g` ids and query shas reveal A1's segmentation counts. Every `#g`
     bundle and every test bundle goes to git-ignored `data/contexts/`. Only **dev `#d` bundles** are committed, under
     `data/manifests/contexts/contexts-<corpus>-<condition>-dev-d-<model>.jsonl` with a `.meta.json` sidecar. The freeze commit force-adds
     the `#g` bundles for frozen gold next to `data/gold/`. `contexts_path` asserts through `git check-ignore` (injectable) that every
     non-committed path is ignored; a test-split report or `--out` (`run`, `score`, `score baseline`, `score gold-free`) is likewise refused unless
     git ignores it (fail closed).
   - **C2, test gate.** Every test operation needs `load_gold(v, "test")` **and** the tag `gold-<v>`, and has no override flag. The inputs
     (`--gold-dir`, `--manifest-dir`, `--export`) must stay at their defaults for a test split (`require_default_split_inputs`).
   - **C3, dev letter set before the freeze:** `pilot | gold` only; `all` is refused unless `--allow-unannotated-dev` is given.
   - **C4:** 3 trials, temperature 0.7, seed 0; the smoke uses 3 trials.
   - **C5:** the smoke uses `ollama-crl-qwen2.5-14b-16k`; full runs use the 32k alias; hosted models wait for Week 4.
   - **C6:** the T3 baselines are BM25, dense and hybrid (reference); each offers the first 3 distinct documents' `target_ids` and is scored
     with the same Hit@k rows. A T2 majority-class baseline comes from dev gold.
   - **C7:** support of a citation is deferred to the verifier.
   - **C8:** the CLI refuses any non-local model unless `--allow-paid` is given, its key resolves and both prices are set; `--budget-usd`
     is required with it. "Remote with no key or prices" is refused as unknown billing. An HPC vLLM through an ssh tunnel on localhost
     counts as local. A set environment variable unlocks nothing without `--allow-paid`. `crl-bench pilot` (the only other model-calling
     command) is held to the same guard: local and unbilled only.
   - **C9:** `ContextBundle.input_sha256` and `--verify-contexts` (the run item's input hash is recomputed from the corpus text; a tampered
     bundle refuses).
   - **C10:** T1 prompt v3 is not in this PR; it is a pre-freeze decision (open items).
   - **C11:** `INDEX_VIEW_VERSION` goes in the bundle meta, the run report header and the run key params (`index_view_version`); it is not
     added to `config_sha256`.
   - **C12:** corpus v2 is deferred to the freeze PR; the test matrix names `corpus: v2` and refuses while it is absent.
   - **C13:** ORACLE runs on `#g` only; RETRIEVAL on `#g` and `#d`.
   - **C14:** the Inspect AI spike is not adopted. `docs/BUILD_PLAN.md` adopts it "only if it saves work"; the runner, trial-aware cache,
     ledger, report and scorer built in this PR already cover what the spike was meant to provide, so adopting it now would save none
     and would split the provenance (run keys, ledger, frozen contexts) across two systems.
3. **Contexts** (`crl-bench retrieval contexts`, `crl_bench.runs.contexts`). One bundles file per (corpus, condition, split, `g|d`[, model])
   with a `ContextsMeta` sidecar: corpus, chunk and docs manifest shas, the dense index meta sha, `index_view_version`, retriever,
   `retrieval_config_sha256` and the config file sha, condition, split, inputs, model, `items_source`
   (`t1-cache:<model>@<version>#t1prompt=<sha256 of the T1 prompt>` for `#d`), item count and the bundles sha256. The meta freezes the file: identical bytes are a no-op;
   different bytes refuse ("delete the meta to re-freeze deliberately"). `read_bundles` refuses a bundle whose corpus version or config
   sha disagrees with its meta. A `#d` file is used only when its `items_source` matches in full: this model's T1 cache at this model version under this T1 prompt (a new T1 prompt, C10,
   makes the old file unusable), and a bundle built from another quote than the current one reads as "no bundle: quote changed" in the planner,
   the offline report and gold-free (the scorer counts it stale, as above). The executor refuses when the frozen `#d` ids (plus the items the
   contexts meta lists as skipped, 2026-11-13) differ from the current T1 trial-0 deficiencies. `retrieval contexts` derives the `#d` items from the T1 records that match the letter text, as the planner does.
   The committed smoke-dev `#d` meta was deliberately re-frozen in the final fix wave to this `items_source` format (the bundles file is byte-identical,
   sha256 `46ec8762...`; the smoke report was re-rendered offline and only its provenance line changed). `context_item` recomputes `input_sha256`
   and refuses a bundle whose hash differs, and it adds `index_view_version` (checked against the code's `INDEX_VIEW_VERSION`) to the run
   key params for RETRIEVAL and ORACLE items. Three trials give three cache keys in every condition (`trial_id` is reserved and the
   per-trial seed is in the params); no existing record was invalidated (the cache held no retrieval or oracle record).
4. **Scorer.** Fix: T1 was selected and expected under the scored condition although T1 is always closed-book; T1 is now selected and
   expected under CLOSED_BOOK in every condition and the header says so. `--condition retrieval|oracle --contexts <file>` scores the `#g`
   items that have a bundle; a record counts only when its input hash is the bundle's and its params match the contexts meta, else it is
   stale (counted). A bundle built from another quote than the gold's now is stale ("quote changed"). `--dev-gold` (dev only, through
   `load_dev_gold`) scores against an unfrozen dev file; `--headline` stays refused for dev; a dev-gold file holding a test letter
   refuses; a test score needs the frozen gold, its tag and default inputs. RAG citation metrics (C7; sample-level, each with a family
   cluster-bootstrap CI and its eligible-sample count; D-016 item 8): the in-context id rate, the share of citing samples with an
   out-of-context id, the gold-passage citation rate and, for ORACLE, the inserted-gold citation rate. **Statutes:** the gold-passage metric
   and the ORACLE flag check use `corpus_gold_targets` (counted references, statutes dropped), whereas T3 Hit@k uses `gold_targets`, which
   keeps statute targets. A statute-only gold deficiency is therefore unreachable for models and baselines alike (corpus v1 has no
   statute documents); this is a known limit, not a bug.
5. **Baselines** (C6; `crl-bench score baseline`). Each retriever searches the quote on the letter date (point in time is the retriever's),
   takes the first 3 distinct documents and offers their `target_ids`, one citation per document in rank order; it uses no condition
   passages and no model. Every corpus v1 document has exactly one target (496 CFR, 84 ICH, 1,133 guidance), so a document is a citation.
   Rows are the scorer's Hit@k rows (`t3_hit_lines`). The T2 majority class is the most common readable primary category of the dev gold
   (ties to the first category by value) predicted for every readable item; for the test split it comes from the frozen dev gold of the same
   version, else `NOT EVALUATED`. Dense and hybrid are skipped with the reason when the `[dense]` extra or the embeddings are missing.
6. **Gold-free validity** (D-016 item 6; `crl-bench score gold-free`). On the `#d` records of a model on the unannotated test letters (test
   letters minus the gold letters and the planned sample file's letters; the same `unannotated_test_letters` definition serves the `unannotated` matrix letters): schema health (first-attempt pass, format-failure and refusal
   rates), citation status per kind, the nonexistent-citation rate as a lower bound with `H1_CAVEAT`, closed-book fabricated passage ids and,
   for retrieval, the in-context id rate. No gold-dependent number. C2-gated; a gold-sample letter among the records is a hard error
   (`SampleLetterError`); ORACLE refuses. T1 records are checked against the letter text when `data/interim` exists, else the report says
   "T1 inputs unchecked".
7. **Golden-file regression** (CI gate 4; `tests/fixtures/golden/`, `tests/unit/test_golden.py`). Three synthetic letters (one with a
   `(b)(4)` marker, one with a prompt-injection line), hand-written gold and a 30-document synthetic corpus run the golden matrix (T1,
   `#g` and `#d`, closed-book and retrieval, 2 trials) through the real executor, BM25 contexts, the run report and the scorer, with a
   provider that replays `responses.jsonl` by the sha256 of each request. The report and the two score reports must equal the files in
   `expected/` byte for byte, and a second pass makes 0 calls. A changed prompt or input fails with "no recorded response for <sha>; the
   prompt or input changed: re-record". The 55 responses were recorded once from the local 16k model (`RecordingProvider`, append-only,
   refusing a non-empty file with `RecordingExistsError`; the command is `CRL_BENCH_LIVE=1 uv run python -m tests.golden_record --model <alias>`,
   which lives with the fixture and not in `src/`; local only through `check_billing`, never under `runs/`; the requests use the alias's
   parameters: temperature 0.7, seed 0, `max_tokens` 4096 for T1 and 1024 for T2+T3, a JSON schema). **One response is synthetic**: the 3rd T2 request is answered by a
   hand-written invalid first answer (`"synthetic": true`), so the repair path is in the gate; its repair request and answer are a real
   recording. The synthetic line carries `latency_s` 0.0, which shifts the closed-book `#g` p50/p95 in the expected report slightly. The first recording attempt was discarded because that synthetic answer carried an implausible token count that the runner
   flags as truncation, and the committed file is the second.
8. **Smoke (Task 8; local Ollama, $0)** [`smoke`]. 10 dev pilot letters, 3 trials, `ollama-crl-qwen2.5-14b-16k`
   (`crl-qwen2.5-14b-16k:latest@sha256:dce32098f420`), hybrid contexts (corpus v1, index view `index-2`). Planned new calls **265** = 11 (run 1,
   interrupted by SIGINT, exit 130, in the middle of T1) + 254 (the resume, 9 T1 and 245 T2 calls, 2,697 s wall). Result:
   - T1: 30 cells, 29 ok and 1 format_failure (3.3% parse failures, within the M3 threshold of 5%; the failure is `finish_reason=length`,
     not repaired by design).
   - T2 closed-book `#d`: 147 of 147 ok; 19 stale records (derived from T1 prompt v1; `#d` ids do not include the T1 prompt, so t1v1- and
     t1v2-derived closed records share slots) were excluded by input hash.
   - T2 retrieval `#d`: 147 of 147 ok (49 `#d` items, 49 bundles, committed under `data/manifests/contexts/`).
   - Ledger latency p50 / p95: T1 38.43 / 177.93 s, closed-book T2 4.20 / 6.76 s, retrieval T2 8.57 / 24.80 s; cost 0.0000 USD.
   - `run --matrix smoke-dev --offline` re-rendered the report with 0 provider calls, byte-identical (sha256 `9c13110012fa...`,
     `report-online.sha`). After the F1 contexts-meta re-freeze (`items_source` gained `#t1prompt=`), the offline
     re-render changed only the contexts provenance line; the committed report is sha256 `e44ec411c3e3...`, with 0 calls
     and the cache unchanged.
   - The smoke is a pipeline check on development letters, not a result.
9. **Open items** (known, deliberately not done in PR 7):
   - T1 prompt v3 (C10) must fix the ambiguous quote-end wording before the freeze (D-016 open items; D-015 item 8).
   - Corpus v2 at the gold freeze (C12): the `test` matrix stays refused until it exists and the freeze is tagged.
   - A T3-only `max_tokens` budget: T2 and T3 share one call and one `task_max_tokens["T2"]`.
   - **Resolved in PR 8 (D-019).** The verifier and citation support (C7): MiniCheck scores each cited passage against each claim (D-019 items 3 to 5).
   - **Resolved in PR 8 (D-019).** T4: prompts, T4 items, planner and executor, the scorer, the verifier, the dev set and the audit tooling now exist (the validator's "no T4" refusal is lifted); no real T4 result, dev-set label or audit exists yet (D-019 item 9).
   - `ASSUMED_MAX_DEFICIENCIES = 25` is an assumption to measure on the full dev set (the pilot maximum is 12).
   - Multi-target documents: corpus v1 has none, so a baseline's document-level Hit@k equals its citation-level one; revisit if corpus v2 adds any.
   - The test split has no real run, score, baseline or gold-free report yet (nothing runs before C2 holds).
- Remediation (PR 7 review). A test-split `run` (not `--dry-run`) checks that `<runs-dir>/cache`,
  `/ledger` and `/reports` are git-ignored before any provider is built or any call made, instead
  of failing at the report write after the run. A `RunMatrix` and a `--models` override reject a
  duplicate model alias (a repeated alias doubled every cell, call bound and report row).
- Remediation (empty query, PR 6/7 review). `retrieval contexts` no longer aborts the whole file
  when one quote is only page furniture and redaction markers (the D-017 `ContextError`): that
  item gets no bundle and is recorded in the contexts meta's `skipped` (item id -> "the quote is
  empty after removing furniture and redactions"; text-free, omitted when empty so frozen metas
  keep their bytes). The run plan, dry run and report show it as skipped with that reason. Other
  per-item refusals (fewer than K eligible hits, an undated letter) still refuse the file.


### D-019 · 2026-10-11 · adopted: T4 remediation plans, the support verifier, the verifier dev set and the 60-plan audit
PR 8. Sources of every number: `plan` = `docs/plans/2026-10-11-pr8-remediation.md` (rulings at its end), `ledger` =
`.superpowers/sdd/2026-10-11-pr8-remediation/progress.md`, `tN` = `.superpowers/sdd/2026-10-11-pr8-remediation/task-N-report.md`,
`pin` = `configs/verifier.yaml`. The runbooks are `docs/RUNS.md` (the T4 order) and `docs/VERIFIER.md`; the rater protocols are
`protocols/verifier-labeling.md` and `protocols/audit.md`.

**Conflicts with existing decisions (flagged by the plan, ruled by the controller; verbatim from `plan`, "Conflicts with existing decisions")**
- **X1, how the threshold is set.** Proposal §3.6 and §5.3 set the threshold from the 60-plan audit. D-007 and BUILD_PLAN §1 require a dev set disjoint from that audit. This plan follows D-007: the audit only *validates* a threshold locked beforehand. D-019 must record that this amends §5.3.
- **X2, closed-book T4.** The brief asks for it; proposal §3.7 and Table 3 have none. See C-1.
- **X3, step count.** Table 3 says "three to seven steps"; D-002 removed the fixed count. This plan keeps D-002 and only adds an upper bound (C-3).
- **X4, the headline's status.** BUILD_PLAN calls the request-omission hypothesis the "headline", D-010 says it is *exploratory*, and the proposal does not contain it. This plan reports its metrics labelled "exploratory (D-010)" and makes no paired test on them.
- **X5, when the audit happens.** Table 7 puts it in Week 7, BUILD_PLAN in Week 6 (Anish). Either way it needs test T4 runs, so frozen gold and C2. Nothing in this PR can produce the real audit. The PR ships the tooling and a synthetic end-to-end test.

Rulings on them (`plan`, "Controller rulings"): **X1** D-007 is followed; this **amends proposal §5.3** (the PI may revisit): τ is
locked on the disjoint dev set and the audit only validates it. **X2 / C-1** closed-book T4 is a **reference condition outside H3**; its
`citation_ids` count as fabricated, the verifier never runs on it and it is not audited. **X3** D-002 stands: no fixed step count;
`max_length=10` is a bound, not a target. **X4** the request-coverage metrics are labelled "exploratory (D-010)", with no paired test.
**X5** this PR ships the audit tooling and a synthetic end-to-end test only; the real audit waits for C2. X6 (oracle content) is noted
only: D-017 item 8 already implements §3.7's definition.

1. **T4 prompts and the schema rules (C-1, C-2, C-3).** Two prompts, `t4_remediation_closed.v1` (sha256
   `1e562b3a0183ef16315634260ae4618ea09d212d75ce4e3cc5ae575588c147b3`) and `t4_remediation_rag.v1` (sha256
   `b2df6b072d5ca081b8b73d25c6d1678cdc30569122bf9b99351d7cbec01c1dfa`), shaped like the T2 prompts: the T2 redaction and passage
   paragraphs are copied byte-identically (a test asserts it), the RAG prompt never says "oracle", "retrieved" or "closed-book" (one
   prompt serves RETRIEVAL and ORACLE, D-017 item 8), and the closed prompt says "No passages are supplied: leave citation_ids empty
   and do not use guidance_supported". The user message shows `<deficiency>`, `<fda_requests>` (numbered from 0; "(none stated)" when
   there are none) and, for RAG, `<passages>`; `fda_requests` joined the neutralized delimiter tags. **C-2:** the request list is shown
   neutrally and the prompt does **not** tell the model to cover every request, so measured request omission is a lower bound; the
   checklist intervention (BUILD_PLAN §1) is a later prompt on a frozen subset (open items). **C-3, schema revision** (`RemediationOutput`,
   `PlanAction`): `actions` has `max_length=10`, a blank `abstain_reason` becomes None, `abstain_reason` is allowed only when `status` is
   abstain, `addresses_requests` indexes are `>= 0` and unique (an index beyond the request count is not a schema error; the scorer
   counts it as `invalid_request_index`); `schemas/remediation_output.schema.json` was regenerated (one `maxItems` line); no T4 record
   existed, so nothing was invalidated. **Prompt fix before any result:** the first live smoke attempt under the first v1 prompts had
   8 of 115 T4 records as `format_failure` (7%, above the M3 threshold of 5%), every one from a schema rule the prompt never stated (4
   "abstain_reason is allowed only when status is abstain"; 4 "status 'X' requires at least one action": 2 requires_agency_clarification, 1
   requires_sponsor_info, 1 supported; counted from the cache's `error_reason` field) [`ledger`, "T4 failure breakdown"]. Both prompts were
   edited in place (they were unmerged and no result had been reported) to state every validator rule the model can break: abstain means
   no actions and a one-sentence reason; any other status needs 1 to 10 actions and a null reason; non-empty strings; unique request
   indexes; `guidance_supported` needs a citation id. Three wording details were deliberately left as written (changing them would
   invalidate the recordings): "(not an empty string)" is stricter than the validator, which coerces a blank `abstain_reason` to None;
   "only indexes from the numbered list" is a scorer rule (an index beyond the list is counted as `invalid_request_index`, not a schema
   error); and the `>= 0` index rule is not stated in the prompt but is enforced by the schema. The golden T4 recording went from 43 ok / 11 format_failure / 0 repaired to
   51 ok / 3 format_failure / 1 repaired [t8, "Prompt fix"]. The records of the first attempt stay in the git-ignored `runs/cache` as stale
   (another prompt sha) and are never deleted.
2. **T4 run keys and matching.** `build_key`, the `context_item` key params and `deficiency_item` are unchanged. A T4 item is
   `<letter>#g<idx>` (gold requests) or `<letter>#d<idx>` (the model's own T1 trial-0 requests); closed-book T4 covers both, RETRIEVAL
   reuses the **same frozen T2 bundles** (H3 matching, no new contexts files), ORACLE is `#g` only (C13). `remediation_context_item` calls
   `context_item` first and adds two key params: `context_input_sha256` (the bundle's `input_sha256`, which covers the deficiency and the
   passage block) and `requests_sha256` (the sha256 of the **rendered** request text, so a change to the list or to its rendering makes
   a record stale). The planner matches a T4 RAG record on the rendered fields' hash when a chunk store is given, otherwise on those two
   params, so another bundle or other requests still reads as absent on a clean clone; a bundle without an `input_sha256` is refused
   for T4. `task_max_tokens.T4` is 2048 (C-9) and is part of T4's run key only: the T1 and T2 keys are unchanged (a test asserts it).
   `RunMatrix` now accepts T4; three matrices were added (`smoke-dev-t4`, `dev-t4`, `test-t4`).
3. **The verifier (C-4, C-12) and its pin.** `lytang/MiniCheck-Flan-T5-Large`, revision `96eafd01cee2d16cf81aaa2fb226b14f422a37b3`, MIT
   licence, fine-tuned from `google/flan-t5-large`; weights `pytorch_model.bin`, 3,132,786,242 bytes, sha256
   `41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0` (no safetensors, so the `weights_only` rule of D-017 applies); the
   fast tokenizer loads without sentencepiece (not a dependency). Input format `minicheck-ft5-v1`: `"predict: " + chunk + eos + claim`,
   truncated to 2,048 tokens (truncation is reported per pair and reaches `SupportScoreRecord.truncated`); one decoder step from start id
   0; support = `softmax(logits[[3, 209]])[1]`; fp32. It is reimplemented in-house (`verification/minicheck.py`, 139 lines, torch and
   transformers imported lazily): the `minicheck` package is not on PyPI and pulls nltk and vLLM. The weights are downloaded at the
   pinned revision and their sha256 is verified **before** any torch load (`fetch_verified`); the download took **31.5 s** on this
   machine [t4]. **Parity** with the reference README pair: 0.9805923700332642 and 0.007121321279555559 against the README's
   0.9805923700332642 and 0.007121307775378227 (tolerance 1e-3), and a premise of more than 500 words (3 chunks) scores the max over
   its chunks [t4, live test]. Throughput **78.9 pairs/s** on MPS for 200 pairs (72.5 on an earlier run) [t4]. The `[verify]` extra has the same
   pins as `[dense]` without sentence-transformers (`torch==2.14.0`, `transformers==5.17.0`); CI never installs it, and the CLI imports
   it lazily (a test imports the CLI with torch blocked). **Cache and keys:** a score is keyed on the sha256 of {verifier version
   `<hf id>@<revision>#<weights sha12>+<splitter version>`, the scoring-config sha, `sha256(premise)`, `sha256(claim)`}; the config sha
   covers model, revision, weights sha, input format, max length, chunk words, dtype and `SENTENCE_SPLITTER_VERSION`; a scorer change
   bumps `input_format`. The cache never overwrites (identical bytes are a no-op, other bytes raise) and holds shas and numbers only; its
   writes go through `mkstemp` and `os.link`, equivalent to `atomic_write_text` (which cannot refuse an existing file).
   **Deviation, chunking:** MiniCheck's own code (`minicheck_web/inference.py` at the pinned revision) does not use fixed 500-word
   windows: it splits the premise into sentences with nltk punkt, packs whole sentences up to 500 words, joins with spaces, and takes the
   max over chunks. This PR matches the packing rule but uses a **rule-based sentence splitter** (`SENTENCE_SPLITTER_VERSION =
   "rule-v1"`, hashed into every cache key) instead of nltk, which would need an unpinned data download. Against punkt on four synthetic
   paragraphs it split identically on 2 of 4 (punkt also splits after "et al.", "e.g.", "Fig."); on a 7,680-word synthetic premise both
   give 16 chunks with different edges. A premise of at most 500 words is one chunk in both, and only 3 of the 62,476 corpus chunks
   exceed 500 words (maximum 594) [t4]. Switching to punkt later changes the chunks of premises above 500 words, so it needs a new splitter version.
4. **Claim and premise rule (C-5).** A claim is one sentence of `PlanAction.action` from the rule-based `split_claims` (a piece with no
   letter is merged into its neighbour, so joining the claims reproduces the normalized action; abbreviations such as "e.g.", "U.S.",
   "No.", "et al.", decimals, CFR numbers and "(b) (4)" never split). The premise is each cited passage **on its own**, exactly as the
   model saw it: `neutralize(stored text)`, the body `passages_block` renders (a test compares them). A claim's score is the max over
   its in-context cited passages (MiniCheck's max over chunks, applied per passage); a step's score is the min over its claims.
   Uncited actions, and cited ids outside the context, get no score and are flagged unsupported (§3.6). An action citing an
   out-of-context id besides in-context ones keeps its score from the in-context ones; its out-of-context ids count as imprecise in citation
   precision, and such mixed actions are counted separately. A truncated pair keeps its score and is counted.
5. **Metric definitions** (`crl-bench score remediation`; `evaluation/t4.py`; per condition and `#g`/`#d`, each with a family
   cluster-bootstrap CI and its eligible count; scores are read from the verifier cache, never computed there): schema health (failures
   count as wrong, D-015 item 4); status and abstention (`#g` only: abstention precision and recall on UNREADABLE gold); structure
   (actions per plan, basis distribution, uncited share, `invalid_request_index`); citation validity (closed-book: any citation id is a
   fabricated passage id; RAG: in-context id rate, share of actions citing an out-of-context id, the gold-passage rate on `#g`, the
   inserted-gold rate for ORACLE); request coverage (claimed, supported, unsupported specificity), **exploratory (D-010)**, over ok,
   non-abstained plans of items with at least one request; verifier metrics at τ (RAG only): the **share of supported steps** (an
   action is supported when it cites at least one in-context id and its step score is at least τ), the same over cited actions only,
   by basis, and **citation precision** = (action, cited passage) pairs whose own score (the min over the action's claims) is at least
   τ over all cited pairs, with out-of-context ids counted imprecise. **ALCE simplification:** ALCE also credits a citation that is
   needed for the *joint* support of a statement; this metric does not, so a multi-claim action supported jointly by several passages
   is under-credited (a test shows the arithmetic). H3 is descriptive only: ORACLE minus RETRIEVAL on `#g` items present in both,
   pooled over actions and trials (items with more actions weigh more), with a family cluster-bootstrap CI; the paired test is Week 7.
   A threshold-sensitivity table (τ 0.1 to 0.9 and the locked τ) shows whether H3 depends on τ. Without verifier scores or corpus text the
   verifier sections read `NOT EVALUATED (run crl-bench verify run)`; without a lock the report carries `PROVISIONAL threshold 0.5 (not
   locked, D-007)`; without `--threshold-lock` a test score refuses. Reports are text-free and deterministic.
6. **The verifier dev set and τ (C-6, C-10, C-11; D-007).** `crl-bench verify devset sample` draws from **dev-split** T4 RAG records only
   (trials 0 and 1, ok, not abstained; it refuses a test or gold-sample letter through `guard_dev_letters`): a unit is one claim of an
   action with at least one in-context citation, unit id `<cache_key>:a<i>:c<j>`; at most 2 claims per (condition, item) (the plan says
   "per item"; this reading is ruled and earlier draws count toward the cap on extension); strata condition x basis by largest
   remainder; seeded (20261012); 200 units for `v1`; fewer is labelled `v1-smoke` and the manifest records the shortfall; a second draw
   refuses and `--extend-to` appends (refused once a lock exists or R1 or R2 has typed labels; R2 added in the PR 8 review, 2026-11-13). Ruthvik labels all units; Anish labels a seeded
   20% overlap, **only after returning his A2 export** (a procedural gate stated in the protocol, not enforced in code). Raters see
   opaque per-rater ids `U001…` from a shuffle salted with a git-ignored secret (`annotation/verifier/salt-<devset>.txt`; its sha256 is
   committed in the manifest), never a unit id, cache key, stratum, model, condition, trial, basis or score; no verifier score is
   computed on a dev set's own units before both raters' labels are in (the order is draw → export → label → `verify run` → `verify
   threshold`; the `smoke-dev-t4` scoring and the `v1-smoke` draw are practice artefacts, on the 16k alias rather than the `dev-t4`
   32k alias, and never a release lock); the sheets are `annotation/verifier-dev-labels-<devset>-<rater>.csv` and the packets
   `annotation/verifier/packet-<devset>-<rater>.md`, so labels typed for one draw never reach another. Labels: supported, not_supported, unclear; `unclear` must carry rule V3 (`protocols/verifier-labeling.md`).
   **τ\* rule (C-10):** over the grid 0.01…0.99 the τ maximising balanced accuracy of `score >= τ` against the R1 label (supported =
   positive); ties go to the τ nearest 0.5, then the lower; `unclear` units are excluded and counted; BAcc at τ\* and at 0.5 get family
   cluster-bootstrap CIs and Cohen's κ on the overlap is reported. `verify threshold` refuses unless R1 is complete and every unit has a
   verifier score, and writes the guard-frozen lock `data/manifests/verifier-threshold-<devset>.json` (one `ThresholdLock` model used by
   the writer and the scorer: τ, grid step, verifier version and config sha, the sha256 of the dev-set manifest, of the R1 sheet and of
   the R2 sheet or null, counts, BAcc and CIs, κ). **Release lock rule:** a test-split score or audit needs devset `v1`, at least 200
   units and a manifest sha and an R1 sheet sha equal to the files on disk, so a smoke lock cannot unlock a test run. `run` and `verify run` on a test
   matrix need only C2; `score remediation` and `audit sample|export|report` additionally need the release lock (`audit import` needs C2 only) (the lock is the D-007 gate on test scores). Until a lock exists dev reports use
   τ = 0.5 under the PROVISIONAL banner.
7. **The 60-plan audit (C-7, C-13; proposal §5.3).** `crl-bench audit sample|export|import|report`, all C2-gated, and refused unless the
   release lock exists (D-007 order: lock before audit) and every letter is a test sample letter. 60 plans from **test `#g`** records
   (trial 0, ok, not abstained) over the model x {retrieval, oracle} strata, equal allocation by largest remainder (a short
   stratum's surplus goes to the others), at most one plan per family per stratum before any family repeats, ids `audit-NN` from a
   seeded shuffle (20261013) across strata; the double list (20 plans) is proportional per stratum. Rater 1 (Ruthvik) rates 60, rater 2
   (Anish) 20 (proposal §5.3, D-001). The raters answer three plan questions (`addresses`, `correct_under_cited`, `actionable`: yes,
   partly, no) and flag each action (`unsupported_claim`, `incorrect_claim`). **Blindness (C-13):** the key (audit id to cache key,
   model, condition) is git-ignored under `annotation/audit/` and its sha256 is checked on every load; the committed manifest holds audit
   ids, aggregate strata counts, the double list, the seed and the key, lock and source-cell shas, and no link from an audit id to a
   stratum; packets and sheets show only the audit id (no model, condition, trial, stratum or verifier flag); passages are displayed in a
   per-plan seeded permutation on top of the bundle order, so rank or an inserted gold passage cannot reveal the condition; the basis and
   status of an action belong to the plan and are shown; a packet may hold several plans for one deficiency, so they are kept apart
   in the order and raters rate each on its own. Ruthvik runs `audit sample` and does not open the key until both sheets are imported;
   **rater-1 blindness is procedural** (he holds `runs/`): audit ids come from the public seed over the cache keys, so anyone holding `runs/` can reconstruct the key (C-13). Export, import and report refuse a lock other than the one the draw was made under. The
   report unblinds through the key: proportions with family CIs per stratum, κ per question and flag on the double list, and the
   verifier validation (the verifier's flag at the locked τ and across τ against **R1's** `unsupported_claim` flags: balanced accuracy
   and κ); τ never changes (X1). Nothing in this PR runs a real audit (X5); a synthetic end-to-end test covers it.
8. **Dev smoke numbers (Task 8).** Matrix `smoke-dev-t4`: 10 dev pilot letters, T4 on the model-segmented `#d` items, closed-book and
   retrieval, `ollama-crl-qwen2.5-14b-16k`, 3 trials, the fixed T4 prompts of item 1.
   *2026-10-30, Explorer H200 (Slurm 11504174, 11505090 CPU contexts, 11505643):* the same Qwen2.5-14B-Instruct pinned at
   `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`, served by vLLM 0.31.0 (`vllm-qwen2.5-14b`, `--enforce-eager`, 32k context) under the
   grammar schemas of the amendment below; 3 trials, $0. T1 30/30 ok; T2 closed-book 123/123 and retrieval 120/120 ok; T4 closed-book
   123/123 and retrieval 120/120 ok, 0 format failures (the first retrieval smoke had 30.6%), 2 repaired, first-attempt pass 100.0% and
   98.3%; 518 calls over 516 cells. One `#d` item (`crl-nda214581-20210212#d1`) has no retrieval bundle: its quote is empty after
   furniture and redaction removal, so both retrieval rows have 120 cells, not 123. Reports `reports/run-smoke-dev-vllm-qwen2.5-14b.md`
   (sha256 `84cfd6f0…`) and `reports/run-smoke-dev-t4-vllm-qwen2.5-14b.md` (`6847fddf…`); the `#d` bundles
   `data/manifests/contexts/contexts-v1-retrieval-dev-d-vllm-qwen2.5-14b.jsonl` (`fab7a06e…`, 40 items, hybrid). The smoke is a
   pipeline check on development letters, not a result.
   Golden: `tests/fixtures/golden/t4/` (57 recorded responses on the three synthetic letters; 51 ok, 3 format_failure, 1 repaired; 36
   fake-verifier pairs) replays through execute, `verify run` and the scorer byte for byte, and a second pass makes 0 model and 0
   verifier calls. **C-8, the smoke-report re-render:** adding the T4 matrices changed `configs/runs.yaml`, whose sha256 the smoke
   report prints; the report was re-rendered offline (`run --matrix smoke-dev --offline`, 0 calls) and only that line changed. The
   `runs.yaml` sha256 is now `f151b824f40c17a40f2b5ed0a56d2d847ea161bc63981b639850b2c7efa84960` (was `6e6320ef…`); the committed smoke
   report's own sha256 is `58ec160195c52d9193031b8bce9d10d8713848a17a61c099967018ea488ae478` (D-018 item 8 gave `e44ec411…` before the
   edit). The golden T1/T2 files are byte-identical. The smoke is a pipeline check on development letters, not a result.
   *Amendment 2026-10-27 (schema-enforced citations).* Measured on the first retrieval dev smoke: 30.6% of T4 plans failed validation, 31 of the 34 failures being "guidance_supported actions must cite at least one passage" because `citation_ids` was optional in the JSON schema and the grammar-constrained decoder omitted it (the rule lived only in a Pydantic validator, which the grammar cannot see). The action schema is now a plain `anyOf` of a guidance branch (`basis` enum `guidance_supported`, `citation_ids` minItems 1) and an other branch (`basis` enum `fda_explicit`/`model_inference`, `citation_ids` may be empty), both with `citation_ids` and `addresses_requests` required and maxItems 8 and 16 kept. The two T4 prompts gained one rule line (both keys always written), so their shas and the schema sha changed. The golden T4 re-record (`tests/fixtures/golden/t4/`) and the smoke rerun move to HPC; the golden replay test is skipped until then. The "Golden: 57 recorded responses" counts above describe the pre-amendment fixture and are superseded once the HPC re-record lands. *2026-10-30:* re-recorded on Explorer H200 with `vllm-qwen2.5-14b` (Slurm 11504174): 54 responses, all ok, 0 format failures, 0 repaired; 24 records and 14 fake-verifier pairs; every plan has one uncited action, so the golden replay no longer exercises multi-action or cited plans (unit tests cover them); the replay test is unskipped. The action schema also pins the citation-id pattern, `minimum` 0 on request indexes and a non-whitespace `action`, for the T4 branches only (the shared `CitationId` and T2's schema sha are unchanged). *2026-10-29:* the plan-level status and abstain rules are now in the grammar too: `RemediationOutput` exports a plain `anyOf` of an abstain branch (`status` enum `abstain`, `actions` maxItems 0, `abstain_reason` a non-blank string) and an active branch (the other three statuses, `actions` 1 to 10, `abstain_reason` null), both requiring all five keys, because the first vLLM smoke produced ~25-token T4 outputs that failed validation; the two T4 prompts gained a line saying all five keys are always written, and their shas and the schema sha changed.
9. **Open items** (known, deliberately not done in PR 8):
   - **Request fidelity:** whether an `fda_explicit` action really restates a request is not checked against the deficiency text; the
     audit (question 1) covers it.
   - **LettuceDetect** (D-009) stays a stretch second check.
   - **The checklist intervention** (BUILD_PLAN §1; `t4_remediation_checklist.v1`, a frozen subset, exploratory) is not built.
   - **τ is not locked** until the dev set has been drawn on real dev T4 runs and labelled (`v1-smoke` is a pipeline check only).
   - **The audit waits for C2:** frozen gold, the tag and test T4 runs; none exists yet.
   - Splitter: punkt would change the chunks of premises above 500 words (3 of 62,476 corpus chunks) and needs a new splitter version.
   - Citation precision does not credit joint support (item 5); a multi-passage joint-support test is future work.
   - The audit's second rater sees only the double list; the κ per question on 20 plans will be coarse.
   - Back up the dev-set salt outside git (`protocols/verifier-labeling.md`): without it the U-id mapping cannot be rebuilt.

### D-020 · 2026-11-11 · adopted: H4 exposure-proxy reporting
Added before the gold freeze and before any evaluation result was seen; it refines D-005 and changes no existing metric. Every
`crl-bench score` report gains the section "H4 exposure proxy (approved vs unapproved archive)". Definition: each (letter or item,
trial) sample is assigned the `source_archive` of its letter (`approved` or `unapproved`, D-011 snapshot). For T1 F1, T1 request
coverage (D-010, approximate) and T2 accuracy the report prints the metric per archive with n (letters for T1, items for T2) and the
sample count, and the difference approved - unapproved. Each stratum's CI is the usual family cluster bootstrap over that stratum's
samples. The difference CI resamples families once from the pooled samples of both archives and computes both strata from the same
resample, so a family that spans both archives (a resubmission in each) is drawn once and counts in both strata; strata are not
resampled independently. A resample in which either stratum is empty or the metric undefined is skipped and counted as undefined
(`fmt_ci` warnings apply: fewer than 10 families, more than 5% undefined). An empty stratum prints `n/a (no samples)` and the
difference `n/a`; a stratum with fewer than 2 families prints `undefined`. The report always carries the caveat that this is an
exposure proxy, not a contamination test, because approved and unapproved letters differ in content. T4 support is scored by
`score remediation` and is not part of this section. The golden score fixtures were regenerated; their diff is only this section.
In the 2026-10-05 snapshot no family spans both archives (335 families of the 448 included letters, 337 counting the 10 excluded
records; 0 in both either way; computed from the text-free
`data/manifests/openfda-crl-2026-10-05.jsonl`), so the joint resample equals independent per-archive resamples here; the joint form
is kept so the definition stays valid if a later snapshot has such a family.

Correction to D-019 item 1 (recorded 2026-11-11): the T4 prompt hashes there predate the 2026-10-29 prompt fixes (commits 9638c80,
dc9f321, 851aa7d). The current `t4_remediation_closed.v1` is sha256
`bdd9d3065e580f6ac2b76ebcd5240247eb9c284db60a3f1b7407ae4670b90f8d` and `t4_remediation_rag.v1` is sha256
`beca236aec4554d06918b553e2cce668e31b42f8c95c9afed716d4333f6bf10f`, as printed in the D-019 item 8 smoke reports. Every run record
stores the prompt sha it used, so no result depends on the stale values.

### D-021 · 2026-11-11 · adopted: Second open-weight model
Added before the gold freeze and before any evaluation result was seen. The second model is `mistralai/Mistral-Small-24B-Instruct-2501`
(alias `vllm-mistral-small-24b`, pinned to Hugging Face commit `9527884be6e5616bdd54de542f9ae13384489724`): a different model family
from Qwen2.5, Apache-2.0, not gated, bf16 on one Explorer H200 and $0. It uses the same protocol parameters as `vllm-qwen2.5-14b`
(temperature 0.7, seed 0, D-015 item 3; 32k context; the same task token caps) and is served the same way (docs/HPC.md). It enters a
matrix only after its own dev smoke (`smoke-dev`, `smoke-dev-t4` with `--models vllm-mistral-small-24b`) shows JSON-schema decoding
works and format failures are below 5% (M3).

Amended 2026-11-11 (user decision, same day, still before any result): the headline matrix is **open-weight only**
(`vllm-qwen2.5-14b`, `vllm-mistral-small-24b`); no paid hosted API is used. If time allows, an exploratory Claude arm may be run
through the Claude Code CLI in headless mode (`claude -p --model <pinned model id> --system-prompt-file ... --json-schema ...`, no
tools) on the user's subscription, at no API cost. It would be reported separately, never pooled with the headline models, because
the CLI exposes no temperature or seed (trials are not comparable to temperature 0.7, seed 0) and the served model can change under
the same id. It needs a provider adapter and its own dev smoke first; until then it is not part of any matrix.

Amended 2026-11-19 (user decision, after the Mistral dev smoke and before the gold freeze; no test-set result exists): Mistral
**enters the headline matrix although its closed-book T2 cell fails the M3 gate**, and its format failures count as wrong answers
like any other model's (D-015 item 4; `score.py` counts `format_failure` as incorrect on readable items). This is a deliberate
exception to the entry rule above, recorded here so the report can state it.

1. **Serving.** One H200 (`scripts/slurm/vllm_serve_and_run.sbatch` with the H200 partition and GPU type filled in), vLLM 0.31.0
   (CUDA 12.9 build),
   `VLLM_ARGS='--max-model-len 32768 --gpu-memory-utilization 0.92 --enforce-eager --tokenizer-mode mistral
   --structured-outputs-config {"backend":"guidance"}'`. `--tokenizer-mode mistral` uses the model's own tokenizer (the
   Hugging Face tokenizer loads with a tokenizer-regex warning in this vLLM build). This configuration (run 3 below) is adopted
   because it had the fewest format failures overall (T4 0 against 5 in run 1); it does **not** fix the closed-book T2 padding
   (31.8% against 34.4% in run 1). `vllm-qwen2.5-14b` keeps the default backend, with which it had no format failures. The
   backend is a serving setting, not a protocol parameter: temperature, seed, prompts, schemas and token caps are unchanged and
   identical to Qwen's.
2. **Dev smoke runs** (matrices `smoke-dev` and `smoke-dev-t4`, 10 dev pilot letters, 3 trials, code `e2551ef`):
   - Run 1 (default tokenizer and backend): T1 0/30 format failures; T2 closed-book 63/183 (34.4%, above M3); T2 retrieval
     1/180; T4 3/183 closed-book, 2/180 retrieval.
   - Run 2 (xgrammar with `disable_any_whitespace`): T1 returned far fewer deficiencies (72 `#d` items, against 183 and 129 in
     runs 1 and 3), and the server rejected every T4 request with HTTP 400 (144 of 144 in the vLLM log of job 11971031; the run report lists
     those cells as absent, because error records are not results). Not usable.
   - Run 3, the adopted configuration (item 1): T1 0/30; T2 closed-book 41/129 (31.8%, **above M3**); T2 retrieval 1/129
     (0.8%); T4 0/129 closed-book and 0/129 retrieval. Reports `reports/run-smoke-dev-vllm-mistral-small-24b.md` (sha256
     `c4acdca9…`) and `reports/run-smoke-dev-t4-vllm-mistral-small-24b.md` (`c9091c0f…`).
3. **Failure mechanism (verified).** All 41 run-3 closed-book T2 failures end with `finish_reason=length` at the 1,024-token T2 cap,
   with the text stopping after `"references": [`. A replay of the same 41 calls with token logprobs and special tokens kept
   (Explorer job 11987387, on a copy of the cache) failed 41/41 again; every token after the `[` was whitespace (tabs and spaces),
   and no reference was started. The run-3 retrieval failure is different: malformed citation ids that fail validation. So the
   model pads instead of naming a reference from memory, and does not do so when passages are supplied. This is reported as a
   finding of the closed-book condition, not hidden. Array caps (D-019, T4 only) would not help, because the padding comes before
   the first array item. The T2 token cap is not raised, because that would change a protocol parameter after the smoke.
4. **Record provenance gap (known).** `RunRecord` strips leading and trailing whitespace from `raw_response` on save
   (`str_strip_whitespace=True` inherited from `_Model` in `schemas.py`), so the cached text of these failures ends at the `[`
   and does not show the padding; the replay in item 3 is the evidence. Scoring is not affected.

### D-022 · 2026-11-11 · adopted: Pilot round uses 5 development letters
The pilot round (codebook section 6 item 1, which names the 3 gold-template letters) uses the 5 development letters in the pilot
task file sent to both annotators on 2026-10-29: `crl-bla761427-20251212`, `crl-bla761451-20251010`, `crl-nda210605-20180517`,
`crl-nda214581-20210212`, `crl-nda215029-20240711` (two of them are gold-template letters). All five are development-family letters,
so as before the pilot labels are not blind and never count in test-set numbers (D-015 item 10). Pilot kappa (target at least 0.5)
is computed on these five. A1's pilot labels may be reused as dev gold for these letters (`annotation/gold/dev.jsonl`). Rule changes
from the pilot discussion still go into the codebook with a version bump.

### D-023 · 2026-11-11 · adopted: LLM-assisted, human-verified A1 annotation of the gold sample
Adopted before the main annotation round, before any gold exists and before any evaluation result was seen. Reason: the A1 main
round (78 letters, about 60-80 h unassisted) does not fit before the 2026-11-30 deadline.

1. **Suggestions.** Claude (Claude Code, model `claude-opus-5-5`, no tools beyond reading the task file, the codebook and the
   catalogs) proposes, per sample letter, DEFICIENCY and FDA_REQUEST spans (as exact quotes, located in the canonical text by code),
   primary/secondary category, UNREADABLE, up to 3 references and a rule note, following codebook v1.3. Suggestions are written to the
   git-ignored `annotation/assist/` (they hold letter text) with their own model version `claude-assist-v1` and are shown in Label
   Studio as predictions, like the rule-based ones. Suggestion text is untrusted; letter text is treated as data, never as instructions.
2. **Human verification.** A1 (Ruthvik) reviews every suggested span, link, category and reference of every letter and accepts,
   edits or deletes it; what A1 submits is A1's. A1 may consult Dr. Romi (regulatory affairs) on hard cases; consultations are noted in
   the item's `note`. Nothing is imported without A1's review.
3. **A2 stays unassisted and blind.** Anish annotates the double list from the rule-based tasks only and never sees
   `annotation/assist/` or the assisted tasks. A1-vs-A2 agreement therefore tests the assisted labels against an independent human.
4. **The pilot stays unassisted** (D-022), giving the unassisted per-letter time and a clean pilot kappa.
5. **Measurement and disclosure.** `annotate assist-stats` compares A1's export with the suggestions and reports, text-free, the
   share of suggested deficiencies, requests, categories and references accepted, edited or deleted, and the A1 additions. Because the
   importer computes reference `origin` against the rule-based baseline, references A1 accepted from Claude are reported separately
   from `annotator_added`. The datasheet, model card and report describe the gold as "LLM-assisted (Claude), human-verified".
   *Note 2026-11-13 (review fixes):* an assisted import has no rule-based baseline, so every reference is `annotator_added`;
   accepted/edited/deleted are measured against the shown `claude-assist-v1` predictions. `assist-stats` reads those from the
   assisted tasks file (not the suggestions JSONL) and reports suggestions dropped at merge. Code refuses an assisted export
   under A2 or for a pilot letter, `assist-merge` writes only under `annotation/assist/`, and an anchor matching more than once
   drops its suggestion ("ambiguous").
6. **Consequence for the matrix.** Because Claude shaped the gold, no Claude model is evaluated: the optional exploratory Claude arm
   of D-021 is dropped. The evaluated models (Qwen2.5, Mistral) are from other families; the risk that the gold favours
   LLM-style segmentation remains and is stated as a limitation.

### D-024 · 2026-11-18 · adopted: AI-assisted silver labels with a seeded non-expert check (supersedes parts of D-023)
Adopted before any evaluation result was seen. Reason (user decision, 2026-11-18): neither team member has regulatory domain
knowledge, and the outside expert (Dr. Romi) is unavailable before the 2026-11-30 deadline. The project goes ahead without expert
or full human gold. This supersedes D-023 items 2 (A1 reviews every suggestion), 3 (A2 double-annotates 16 letters blind and
unassisted) and 5 (the description "LLM-assisted, human-verified") as far as they conflict with the items below; D-016 item 8's
A1/A2/adjudication route is not used for the test labels. The human-gold freeze code path is kept and still works.

1. **Labels are "silver", not gold.** The final labels of the 78 gold-sample letters are the `claude-assist-v1` suggestions exactly
   as merged into the assisted task file (`annotation/assist/sample-assisted.json`), converted by `crl-bench annotate assist-silver`
   into `GoldLetter` rows with annotator `SILVER`. Every report, the datasheet and the model card say "AI-assisted silver labels,
   checked by non-experts on a seeded sample (D-024)" and never call these labels human or expert gold. Score and baseline report
   headers print `Labels: AI-assisted silver (D-024), not expert gold` when the frozen meta says silver (`label_source:
   "ai_assisted_silver"`). References in a silver file carry origin `ai_suggested` (no annotator accepted, edited or added them).
2. **Human check.** `crl-bench annotate silver-sample --n 10 --seed 20261118` draws, by code, 10 letters of the 78 (seed = the date
   of this decision; `random.Random("20261118/silver-check").sample(sorted(sample ids), 10)`), and writes the ids-only manifest
   `data/manifests/silver-check-2026-10-05.json`. A1 (Ruthvik) and A2 (Anish) each independently review the AI suggestions on
   those same 10 letters, each in their own Label Studio project (accept, edit, delete, add), and export. Their imports measure
   silver quality. They do not change the silver labels: no correction is applied, so the labels' provenance stays pure.
3. **Measurement report.** `crl-bench annotate silver-check` writes the committed, text-free `reports/silver-check.md` (aggregates
   and ids only): per reviewer, suggestion-level accepted / edited / deleted / added counts and rates; deficiency-level precision,
   recall and F1 of silver against each reviewer (the span matching of the agreement code: one-to-one, character IoU at least 0.5);
   primary-category agreement on matched items; FDA-request precision and recall; and A1-versus-A2 agreement on the 10 letters.
   The report states that the reviewers are non-experts and that both saw the AI suggestions (which anchors them toward accepting).
4. **Dev labels.** The 5 D-022 pilot dev letters also get silver labels later, from a suggestions JSONL in the format of
   `annotation/assist/suggestions-v1.jsonl`, through `assist-merge` and `assist-silver`. Every tool that accepts dev gold
   (`--dev-gold`, `load_dev_gold`, `gold freeze --dev-gold`) accepts that SILVER file; reports then print the silver label line.
5. **Freeze.** `crl-bench gold freeze --silver <file> --check-a1 <file> --check-a2 <file> [--dev-gold <file>] --version v1`. Final
   test labels = the silver file, which must hold exactly the gold sample. There is no A1/A2/adjudication requirement; the two
   check imports and the check report are recorded (`check_report_sha256` in the meta) and the report must have been made from
   exactly these files. The meta records `label_source: "ai_assisted_silver"`. Layout, version rules and the `gold-<v>` tag
   mechanics (so the test-split lock works) are unchanged; the human-gold path and its tests are unchanged.
6. **Blindness.** Anish now sees the AI suggestions for the 10 check letters, by design (`annotation/assist/check-A2.json` holds
   only those 10). He still must not see model outputs or anything listed in `annotation/README.md` section 5, including the rest
   of `annotation/assist/` and `annotation/gold/silver.jsonl`. The importer rule that refused assisted exports as A2 now allows it
   only for letters in the committed check manifest (and refuses otherwise). Pilot letters are still refused as test labels.
7. **Dropped.** Full double annotation and its agreement milestones (M1 pilot kappa 0.5, M2 kappa 0.6 on the double list) are
   dropped. The A1-versus-A2 kappa in the check report is descriptive on 10 letters and is not a milestone. D-023 item 6 stands
   (no Claude model is evaluated), and the limitation that the labels favour LLM-style segmentation is stated with the silver caveat.

#### D-024a · 2026-11-18 · Amendment to D-024: the human check is dropped; the labels are AI-only
Adopted before any evaluation result was seen. User decision, 2026-11-18: the human check on 10 letters (D-024 item 2) is dropped.
The labels become **AI-only** and this is disclosed everywhere. This amends D-024 items 2, 3, 5 and 6 as far as they conflict with
the items below; D-024 otherwise stands.

1. **AI review of all 78 letters replaces the human check.** Four independent AI reviewer agents each review a quarter of the 78
   silver letters against the codebook and propose corrections, each proposal citing a codebook rule. An adjudicator agent accepts
   or rejects each proposal. The accepted corrections produce `suggestions-v2.jsonl`, which is re-merged into the assisted task
   file (`assist-merge`) and then turned into silver (`assist-silver`). The counts of proposals and decisions per action type, rule
   and letter are recorded in the text-free log report `reports/silver-review-log.md`, made by
   `crl-bench annotate silver-review-report --log <decisions.jsonl> --out reports/silver-review-log.md`. The decisions JSONL has
   `{letter_id, def, action, rule, decision: accepted|rejected}` per proposal; rationales may quote text and are never printed.
2. **Blind AI re-annotation of the 10 check letters.** Two fresh AI agents, R1 and R2, independently re-annotate the 10 seeded check
   letters (D-024 item 2 sample, unchanged) from scratch, without access to the silver labels. Their suggestions become files with
   annotator aliases `AI1` and `AI2` (`assist-merge` on the 10-letter tasks file, then `assist-silver --alias AI1|AI2`). The
   `annotate silver-check` report compares each with the final silver labels and with each other. This measures **AI-to-AI
   agreement, not accuracy**. The report never calls AI1/AI2 human (aliases A1/A2 still read "non-expert human reviewer").
3. **Disclosure.** Every report, the datasheet and the model card say "AI-only labels: no human validation (D-024 amendment)"; that
   the reviewers and annotators are the same model family as the labeler, so their errors are correlated and agreement overstates
   accuracy; and that the evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude.
4. **Freeze.** `gold freeze --silver` accepts AI1/AI2 check files and then records `label_source: "ai_only_silver"`; score,
   baseline and T4 report headers read `Labels: AI-only silver (D-024 amendment), no human validation`. With human check files
   (A1/A2) the meta stays `ai_assisted_silver`.
5. **Anish.** He no longer annotates. He still must not see model outputs before the freeze, for blind PR review.

**Amended 2026-11-19** (review of PR #12, before the gold freeze; no test-set result exists):

1. **Label lines.** `labels_line` never calls AI labels human. A frozen meta decides first; without one, gold made only of A1/A2
   rows reads as human gold, gold made only of SILVER/AI1/AI2 rows reads `Labels: AI-only silver (D-024 amendment), no human
   validation`, and a mix of human and AI annotators is refused. This replaces D-024 item 4's "silver label line" for an
   unfrozen SILVER dev file. The T4 and `retrieval eval` headers now read the frozen meta as well, every AI-only line carries
   the disclosure, and the disclosure gains the sentence "Every metric computed against these labels is agreement with AI-only
   silver labels, not accuracy."
2. **Importer.** The D-024 item 6 exception is removed: an assisted export is refused as A2 for every letter, as before D-024.
   One check letter is also on the gold sample's double-annotation list, so the exception let an assisted A2 import enter a
   human-gold freeze as a blind double annotation. The D-024 human-check route (`annotation/README.md`
   section 7, steps 3 to 6) therefore cannot be fed; its freeze code path and tests stay.
3. **Review log.** `annotate silver-review-report` accepts only closed sets: letter ids of the gold-sample manifest, the action
   and rule ids the real log uses, and a deficiency number or `letter`. Anything else is refused, not printed.
4. **Limitations the report must state.** (a) The blind check is not independent of the AI review: 7 of the 10 check letters
   had accepted review corrections. (b) R1 and R2 (AI1, AI2) were the same model family as the labeler (Claude Opus), followed
   the same codebook (`protocols/annotation.md`) and output format as `claude-assist-v1`, and were given conventions taken from
   the first labeling pass, so silver's precision of 1.000 and category agreement of 1.000 most likely reflect a shared prior.
   (c) AI1 and AI2 agree with each other (deficiency F1 0.973) more than either agrees with silver (silver's recall 0.842 and
   0.889), and they found 3 and 2 deficiencies that silver lacks: a likely systematic recall gap in silver. (d) The review log's
   rule column includes ids that are not codebook rule ids (`anchor-only`, `format`, section-based ids), and the adjudicator
   accepted 47 of 54 proposals (0.870); neither can be audited without a human spot check. (e) Headline numbers are agreement
   with AI-only silver, never accuracy; silver may favour LLM-style segmentation, which could favour some evaluated models over
   others.

### D-025 · 2026-11-25 · adopted: Gold v1 freeze (AI-only silver) and corpus v2

1. **Freeze.** `gold freeze --silver` (section 7a, step E) froze v1 on 2026-11-25: 78 test letters with 214 deficiencies and
   5 dev letters, `label_source: "ai_only_silver"`. It ran on the PR #12 code (`feat/silver` at d78bc2c, the same files Anish
   approved at f3cce6b on 2026-11-22) before that PR merged, so the test runs could start before the 2026-11-30 report deadline.
   The freeze commit is on `feat/freeze-v1`, which stacks on `feat/silver`; tag `gold-v1`.
2. **Two stale pins refreshed (no letter list changed).** The Oct 29 merge of `feat/pilot` regenerated the extraction manifest
   and re-wrote the split (`gold split --force`, same split), which changed only the split's `inputs_sha256.extraction_manifest`.
   The gold sample still pinned the old split file (`split_sha256` cfa911c3… instead of 2d45d563…), so the freeze refused. The
   split's `letter_ids` are identical in both versions (228 dev, 220 test), and the sample's letter lists are unchanged. The fix
   rewrites that one field in `gold-sample-2026-10-05.json` and, in turn, `sample_sha256` in `silver-check-2026-10-05.json`
   (f89472b3… to 0828ef84…). Nothing else pins either file.
3. **Corpus v2 (C12).** The frozen labels (test and dev) cite 47 distinct targets. Five are not target ids of corpus v1: the
   part-level `21 CFR 210` and `21 CFR 211` (v1 holds 3 and 60 of their sections, so v2 adds nothing for them) and three
   guidance documents outside CDER and CBER (two from CDRH, one from the Office of the Commissioner; all in the guidance catalog
   with a PDF). `corpus fetch --gold-version v1` (new) passes the frozen labels' guidance targets to `select_documents`. The v2
   fetch ledger was seeded with v1's frozen source hashes, so every v1 file is reused byte for byte and nothing FDA has revised
   since is fetched. v2 is v1 plus four documents: the three gold-cited guidance documents and one guidance PDF whose v1 download
   had failed and now succeeded (a distractor; no letter or label cites it). The 1,713 shared documents have identical text and
   chunks. v2: 1,717 documents, 64,119 chunks (v1: 1,713 and 63,760), same config and chunker (`chunk-2`), docs manifest sha256
   a38bbeadd3fe…, chunks manifest sha256 04fb0abaf95d…. The test matrices use v2; dev results stay on v1.

### D-026 · 2026-12-07 · adopted: Exploratory Claude arm on the dev gold only (amends D-024 item 6)

User decision, 2026-12-07, after the gold v1 freeze. No test-set result of any model has been seen; this arm never runs on the
test split.

1. **What ran.** Claude Sonnet 5.5 (`claude-sonnet-5-5`) through the Claude Code CLI 2.1.337 in headless mode, on the user's
   subscription, bridged to the OpenAI-compatible provider by `scripts/claude_cli_shim.py` on 127.0.0.1 (alias
   `claude-cli-sonnet-5-5` in `configs/exploratory/models.yaml`). Each call is a fresh `claude -p` process: the benchmark system
   prompt replaces Claude Code's, `--tools ""`, `--strict-mcp-config`, `--setting-sources ""`, `--no-session-persistence`, an
   empty working directory (no CLAUDE.md), and the task schema passed to `--json-schema`. Matrix `claude-dev` in
   `configs/exploratory/runs.yaml`: frozen dev gold v1 (5 letters, 33 deficiencies), T1 and gold-input T2+T3, closed-book,
   3 trials. The same matrix ran `ollama-crl-qwen2.5-14b-16k` (T1 reused from the cache) as the open-weight comparison.
2. **Why it is exploratory and never pooled.** (a) The labels are AI-only silver written by Claude Opus 5.5 (D-024, D-024a);
   Sonnet 5.5 is the same family, so its agreement with the labels is likely inflated. This is the reason D-024 item 6 dropped
   the arm; D-026 reinstates it only as a disclosed dev-only check. (b) The CLI exposes no temperature, seed or max_tokens, so
   its trials are not comparable to temperature 0.7, seed 0 (D-021 amendment of 2026-11-11). (c) The served model can change
   under the same id; the version records the CLI build. (d) 5 letters and 5 families: every CI carries the few-clusters
   warning.
3. **Results** (`reports/exploratory/score-dev-*.md`): Claude T1 F1 0.372 (P 0.800, R 0.242; 30 predicted vs 99 gold),
   request coverage 0.321, T2 accuracy 0.939, macro-F1 0.788, ECE 0.101, document Hit@3 0.145, nonexistent-citation rate 0.000.
   Qwen 16k: T1 F1 0.181 (P 0.205, R 0.162), coverage 0.088, T2 accuracy 0.879, macro-F1 0.735, ECE 0.110, Hit@3 0.087,
   nonexistent 0.020. 213 calls, all `ok`, 0 format failures. Claude's CLI-reported list price was USD 0.55 (billed to the
   subscription; the run records cost 0.0 because the bridge is local).
