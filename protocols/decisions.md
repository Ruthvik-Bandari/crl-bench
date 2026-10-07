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
are committed; letter text stays in git-ignored `data/raw/`. A frozen export is never silently
reclassified: if rebuilt counts differ from the frozen meta, ingest fails.

Letter ID: `crl-<first application, compacted>-<yyyymmdd>[-n]`; `-n` disambiguates letters
sharing application and date; falls back to the file stem and `undated` when absent.
Families: connected components over shared application numbers (`BL` normalized to `BLA`).

Exclusions are kept in the manifest with a reason:
- `placeholder`: file name does not end in `.pdf` and the text is empty.
- `no_text`: a `.pdf` record with empty text (none in this snapshot).
- `not_complete_response`: `letter_type` is present and not COMPLETE RESPONSE (tentative
  approval, refusal to file, rescind, provisional determination). When `letter_type` is null
  (4 records) we use a **heuristic**: the first 2000 characters of text must match
  `COMPLETE RESPONSE`, `NOT APPROVABLE`, or `APPROVABLE` (case-insensitive). Approvable and
  not-approvable letters are the pre-Aug-2008 equivalent of CRLs and appear in this dataset.
  It can misclassify; the four null-type letters were not individually verified beyond the match.

Real counts: 449 included, 9 excluded (8 `not_complete_response`, 1 `placeholder`, 0 `no_text`).
339 families over all records (84 with more than one letter); 337 over included letters (82).
Null-type letters, all included by the heuristic: crl-nda021164-20020315, crl-nda021164-20040623,
crl-nda021164-20071102, crl-nda022075-20080225. No null-type letter is excluded; the
placeholder is crl-underreviewforrelease-20260227. (The first draft heuristic searched the
whole text for "complete response" only and wrongly excluded two of the four.)
