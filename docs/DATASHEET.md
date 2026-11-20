# Datasheet for CRL-Bench

Format: Gebru et al., "Datasheets for Datasets" (2021). Every number below comes from a committed
file; the path follows it. A value that depends on the gold set, which is not frozen yet, reads
`TBD at gold freeze (D-016)`. Decision ids refer to [`protocols/decisions.md`](../protocols/decisions.md).

## 1. Motivation

**Why was the dataset created?** To measure how well language-model pipelines read FDA Complete
Response Letters (CRLs): extract each deficiency, classify it, map it to governing FDA/ICH/CFR
guidance, and draft a remediation plan whose citations a verifier can check. Source: `README.md`.

**Who made it, and who funds it?** Ruthvik Nath Bandari and Anish Indurthy, as a Northeastern
University course project (AAI 6665). No external funder is recorded in the repository.
Source: `README.md`, `pyproject.toml`.

**What gap does it fill?** CRLs were published in bulk by FDA through openFDA, but no public
labelled set exists for deficiency extraction, citation validity and request coverage on them.
This is our reading of the gap, not a literature survey; the survey belongs in the paper.

## 2. Composition

**What are the instances?** Four kinds:

| Instance | What it is | Committed? |
|---|---|---|
| Letter | One CRL, as canonical text plus metadata | Manifest rows only (no text) |
| Gold deficiency | Annotated span, FDA requests, categories, references | After freeze only (see section 5) |
| Guidance document | FDA guidance, ICH guideline or eCFR section, chunked | Manifests; text rebuilt from upstream |
| Run record | One model call on one item and trial | No (git-ignored `runs/`) |

**Letters (openFDA snapshot, export 2026-10-05).**

| Quantity | Value | Source |
|---|---|---|
| Records in the openFDA export | 458 | `data/manifests/openfda-crl-2026-10-05.meta.json` |
| Included letters | 448 | same file; D-011 |
| Excluded | 10 (8 `not_complete_response`, 1 `duplicate`, 1 `placeholder`) | D-011 |
| PDFs in the two archives | 364 (216 approved, 148 unapproved) | `data/manifests/openfda-crl-pdfs-2026-10-05.meta.json` |
| Application families (included letters) | 335; 82 hold more than one letter | D-011; `data/manifests/split-2026-10-05.json` |
| Letters by stratum (archive / text source) | approved/openfda 147, approved/pdf 153, unapproved/pdf 148 | `data/manifests/split-2026-10-05.json` |
| Usable letters | 448 of 448 (floor: 500 characters; weak gate, see D-013) | D-013 |
| PDF pages | 2,361 for the single-letter PDFs, 364 (15.4%) with OCR text | D-013 |
| Redaction markers in canonical text | 2,504 (b4: 2,458, b6: 46) | D-013 |

Approved and unapproved are FDA's own archive labels (the two openFDA zip files). Every
openfda-text letter is in the approved archive, so text source and archive are confounded (D-013).

**Splits.** By application family (D-006). Dev: 228 letters. Test: 220 letters.
Source: `data/manifests/split-2026-10-05.json` (counts); D-016 item 1.

**Gold annotation sample.** A seeded, family-whole sample of test letters: 78 letters in 61
families; 16 letters on the double-annotation list (about 20%). Source:
`data/manifests/gold-sample-2026-10-05.json`; D-016 item 8.

| Gold quantity | Value |
|---|---|
| Deficiency items | TBD at gold freeze (D-016) |
| FDA-request spans | TBD at gold freeze (D-016) |
| Items per primary category (11 categories) | TBD at gold freeze (D-016) |
| Unreadable items | TBD at gold freeze (D-016) |
| Dev gold items | TBD at gold freeze (D-016) |

Test letters outside the sample have no gold. They are used only for gold-free metrics (D-016
item 6).

**Guidance corpus (v1).** Source: `data/manifests/corpus-v1.meta.json`, `corpus-sources-v1.meta.json`; D-017 item 1.

| Quantity | Value |
|---|---|
| Documents | 1,713 (496 CFR, 84 ICH, 1,133 FDA guidance) |
| Chunks | 63,760 (62,476 indexable) |
| Source rows (URL + sha256) | 1,716 |
| Sources that could not be fetched as PDF | 3 (listed in `corpus-v1.meta.json`, `missing`) |
| FDA guidance catalog (current only, fetched 2026-10-10) | 2,792 records: 2,382 final, 410 draft (`catalog-fda-guidance-2026-10-10.meta.json`) |
| ICH catalog | 90 records, 84 verified (`catalog-ich-2026-10-10.meta.json`) |
| eCFR catalog | 1,309 section-date records; 53 sections cited by letters (`catalog-cfr-2026-10-05.meta.json`) |
| Scanned FDA guidance PDFs with committed OCR text | 23 (582 pages) (`data/corpus-inputs/ocr-v1.meta.json`; D-017) |

**Is anything missing?** Yes. The snapshot is what FDA published; it is not all CRLs ever issued.
Some letters are partly redacted (FDA marks them `(b)(4)` and `(b)(6)`). 40 pages in 4 letters are
fully redacted (D-013). Letters in multi-letter PDFs, and letters with no PDF, use the openFDA
text and have no page spans (D-013).

**Is there confidential data?** Letters are public, but redacted by FDA. We never fill a redaction.
`company_name` is public openFDA metadata copied verbatim and can hold an individual applicant's
name (D-011).

## 3. Collection process

- **Letters.** Downloaded over https from `download.open.fda.gov` (JSON export and the two PDF
  archives). Each archive's sha256 and byte count is in the `.meta.json` files above. Downloads are
  limited to two FDA hosts, redirects included (D-011).
- **Guidance.** Fetched from `www.fda.gov`, `database.ich.org` and `www.ecfr.gov`. The FDA catalog
  holds current guidance only, so older guidance a letter cites can be `unverifiable` (D-014). eCFR
  text is point-in-time with a committed version history (D-014, D-017).
- **Time frame.** Export date 2026-10-05; PDFs downloaded 2026-10-10; catalogs fetched 2026-10-05
  to 2026-10-10. Letter dates span years; we do not state a range here because no committed
  summary gives one.
- **Consent.** None collected. The letters are US-Government publications. Sponsors did not
  consent to this study; FDA applied its own redactions before release.

## 4. Preprocessing

| Step | What happens | Source |
|---|---|---|
| Text extraction | pypdfium2 text layer; Tesseract 5.5.3 OCR when the layer has under 200 non-space characters or images cover at least 50% of the page. OCR text replaces layer text only if it has more than 1.2 times the characters | D-012; `extraction-2026-10-05.meta.json` |
| Redaction spans | `(b)(4)` and `(b)(6)` markers are found and preserved as spans. They are never filled, guessed or removed. Statute citations such as `505(b)(2)` are not markers | D-012, D-013 |
| Canonical text | One string per letter; all offsets (annotation, citations, quotes) index into it. Normalization: line endings, control characters, Unicode NFC | D-013 |
| `usable` flag | At least 500 characters and not every page fully redacted | D-013 |
| Anchoring | `text_sha256` of every canonical text is committed; gold pins `(export_date, letter_id, text_sha256)` | D-011, D-016 item 7 |
| Guidance | Section-aware chunks (`chunk-2`), at most about 400 approximate tokens; OCR text for 23 scanned PDFs | D-017 |

Raw page text is kept untouched next to the normalized text (D-013). OCR reproduction byte for byte
needs the same Tesseract, traineddata, PDFium and OS; these are recorded in the extraction meta.

## 5. Labeling

**Codebook.** `protocols/annotation.md`, version 1.3. One deficiency is one numbered FDA item with
its sub-items. Fields: exact deficiency span, linked FDA-request spans, an UNREADABLE flag, a
primary category (one of 11), an optional secondary category, up to 3 references, a note.

**Label provenance (D-024, amended by D-024a).** The test labels are **AI-only silver labels with no human validation**.
They started as the `claude-assist-v1` suggestions (Claude, following codebook v1.3), not human or expert gold: neither
annotator has regulatory expertise and no expert was available before the deadline. D-024 planned a check in which two
non-experts (A1 and A2) would review the suggestions on a seeded sample of 10 of the 78 letters. **That check never took place:
D-024a dropped it, and no human reviewed any label.** `reports/silver-check.md` reports AI-to-AI agreement, not validation. The
Annotators table and the process, agreement and adjudication paragraphs below describe the superseded D-001/D-016 plan; full
double annotation, kappa milestones and adjudication were dropped.

**Amendment (D-024a, 2026-11-18): the labels are AI-only.** The human check on 10 letters was dropped. **AI-only labels: no human
validation (D-024 amendment).** Four independent AI reviewer agents each reviewed a quarter of the 78 letters against the codebook
and proposed corrections; an adjudicator agent accepted or rejected each (`reports/silver-review-log.md`, counts only), and the
accepted corrections produced the final silver. Two fresh AI agents re-annotated the 10 check letters blind to the silver labels;
`reports/silver-check.md` reports AI-to-AI agreement, not accuracy. The reviewers and annotators are the same model family as
the labeler, so their errors are correlated and agreement overstates accuracy. The evaluated models (Qwen2.5-14B,
Mistral-Small-24B) are not Claude. Frozen meta: `label_source: "ai_only_silver"`.

**Limits of the AI check (review of PR #12, 2026-11-19).** The blind check is not independent of the AI review: 7 of the 10
check letters had already been corrected by review agents of the same model family. The blind annotators (AI1, AI2) were the
same model family as the labeler (Claude Opus), followed the same codebook and output format as `claude-assist-v1`, and were
given conventions taken from the first labeling pass, so a shared prior most likely explains silver's precision of 1.000 and
category agreement of 1.000 against both. AI1 and AI2 agree with each other (deficiency F1 0.973) more than either agrees with
silver (silver's recall 0.842 and 0.889), and they found 3 and 2 deficiencies that silver lacks, which points to a systematic
recall gap in silver rather than noise. The review log's rule column includes ids that are not codebook rule ids
(`anchor-only`, `format` and section-based ids such as `S2-request`), and the adjudicator accepted 47 of 54 proposals (0.870);
neither can be audited without a human spot check. Silver may favour LLM-style segmentation, which could favour some evaluated
models over others. Every score against these labels is agreement with AI-only silver labels, not accuracy.

**Annotators.**

| Role | Person | Scope |
|---|---|---|
| A1 | Ruthvik Nath Bandari | Annotates the whole gold sample |
| A2 | Anish Indurthy | Blind second annotator on the double list (16 letters, 20% of the sample) |
| Adjudicator | Independent adjudicator (to be named); never A1 or A2 | Decides items the annotators cannot settle |

Source: `protocols/annotation.md` sections 5 and 6; D-001; D-016.

**Process.** A pilot round on the 5 development-family letters (D-022), not blind, never counted in test
numbers. Main round: A1 on the sample, A2 on the double list, each blind to the other. Disagreements
are listed by the agreement tool and resolved by discussion citing a codebook rule, then by the
adjudicator. Every change from A1 has a row in `annotation/adjudication-log.csv`. Pre-adjudication
files are kept and used for agreement. Gold is frozen and tagged `gold-v1` before any model output
is scored against it; after the tag, changes need a decision-log entry.

**Agreement.** Reported separately (D-001): extraction (span and boundary, matched at character
IoU of at least 0.5), classification (Cohen's kappa on matched deficiencies' primary category),
guidance references (overlap). Targets: kappa at least 0.5 on the pilot, at least 0.6 on the full
double set. Source: `protocols/annotation.md` section 5; `docs/BUILD_PLAN.md`.

| Metric | Value |
|---|---|
| Extraction agreement (span/boundary) | TBD at gold freeze (D-016) |
| Classification kappa (matched items) | TBD at gold freeze (D-016) |
| Reference overlap | TBD at gold freeze (D-016) |
| Items adjudicated | TBD at gold freeze (D-016) |

**Rule-based predictions.** Label Studio shows rule-based pre-segmentation proposals (195 for the
sample, `gold-sample-2026-10-05.json`), not model output.

**Verifier labels.** A separate human-labelled set, for fitting the support-verifier threshold,
and a 60-plan blind audit. Rater rules: `protocols/verifier-labeling.md`, `protocols/audit.md`;
D-019. Sizes: TBD at gold freeze (D-016) and after the real T4 runs.

## 6. Uses

**Intended.** Comparing models and retrieval conditions on deficiency extraction, classification,
guidance mapping, citation validity, support and request coverage; studying approved versus
unapproved exposure as a proxy (H4, not a contamination test, D-005).

**Out of scope.**

- Regulatory advice. Outputs derived from this data are drafts for qualified reviewers.
- Claims of expert-validated correctness. The labels come from two student annotators and an
  adjudicator; no regulatory-affairs expert review is claimed (`docs/BUILD_PLAN.md`, section 6).
- Predicting whether FDA will approve an application.
- Estimating open-world discovery of guidance: the corpus was frozen knowing which guidance the
  letters cite (`docs/BUILD_PLAN.md`, section 1).
- Training a model on gold labels and then reporting test results. The gold is for evaluation.
- Any use that identifies or targets an individual applicant.

**Known limits.** One FDA snapshot; letters mostly from recent years may overlap model training
data; the approved/unapproved labels reflect FDA's archives, not our judgement; the FDA guidance
catalog is current-only; gold covers a sample of 78 letters, not all 220 test letters.

## 7. Distribution

| Artifact | Where | Terms |
|---|---|---|
| Letter text | Not in git. Rebuild with `crl-bench ingest openfda`, `ingest pdfs`, `extract pages`, `extract letters` | FDA records |
| Letter manifests (sha256, source URL, ids, families, exclusions) | `data/manifests/` | Apache-2.0 repository |
| Gold labels | `data/gold/` after the freeze, force-added and tagged. They contain exact letter quotes, so releasing them is a decision to make at the freeze | See open item below |
| OCR text of 23 scanned FDA guidance PDFs | `data/corpus-inputs/` | US-Government work |
| ICH guidelines | Not redistributed; scripts and hashes only | ICH terms |
| Code | This repository | Apache-2.0 (`LICENSE`) |

**Status of FDA records.** The repository treats FDA documents as US-Government works, not
protected by copyright in the United States (17 U.S.C. section 105), and relies on that for the
23 OCR texts (D-017). That reasoning covers FDA-authored text. The openFDA export and each
letter may contain third-party material, and FDA states its own terms on its website. We have not
obtained legal advice. Check FDA's current terms before redistributing letter text.

**Open item.** Whether to publish gold quotes (letter text) with the release is not decided in the
committed files. Until it is, gold stays out of git (`data/gold/README.md`).

**Export controls, third-party restrictions.** None known to us.

## 8. Maintenance

- **Owners.** Ruthvik Nath Bandari and Anish Indurthy. Contact: through the repository's issues.
- **Versioning.** Snapshots are frozen by sha256; `letter_id` and `family_id` are scoped to one
  export. A second export needs a carry-forward id mapping (D-011, future work). Gold versions are
  never overwritten (`data/gold/README.md`). Upstream drift fails the sha check by design and needs
  a deliberate re-freeze with a decision-log entry (`README.md`).
- **Errata.** Label changes after the freeze are versioned commits with a reason, recorded in
  `protocols/decisions.md`.
- **Known defects.** Redaction offsets do not locate redacted content; about 90% of markers sit in
  the last 15% of a page (D-013). The 500-character usable gate is weak (D-013). Four letters with
  null `letter_type` were classified by a heuristic (D-011).
- **Retention.** No plan beyond the repository's life. No deprecation policy is committed.
