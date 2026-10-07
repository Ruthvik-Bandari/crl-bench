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
