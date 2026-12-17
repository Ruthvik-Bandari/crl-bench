> **DEV — not a headline result**

# Score report: recorded on gold dev file gold.jsonl (dev)

Aggregates only: no letter text, no quotes, no per-item labels. All CIs are percentile cluster-bootstrap 95% intervals that resample families (D-016, Scoring definitions).

## Setup

- gold: dev file gold.jsonl, split `dev`; not a headline result
- Labels: human gold (A1/A2, adjudicated; D-016)
- model: `recorded` @ `recorded@sha256:57b7c0d85d859c034747532e6747a3f8222d00a283648298dbb02bf82a8f57e3`; condition `retrieval` (T1 is always scored closed-book: the T1 call has no context)
- T1 prompt: `t1_extraction.v2` (sha256 72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4)
- T2+T3 prompt: `t2t3_classify_map_rag.v1` (sha256 988895769c333451dd650c2f13cd146839e15dbcef26f57c82c3f6bf9b6a78d9)
- letters export 2026-10-05; canonical-text anchor digest 76ff28e5794d5b16fcdbd817d1abfbeacc739a20c95f9df24ea166411572b66c
- gold letters 3, families 3, deficiencies 6 (0 UNREADABLE)
- letters without a letter date: 0 (CFR section existence is unverifiable)
- expected samples (2 trial(s); T1 per letter, T2+T3 per gold item): 18; missing 0 (absent 0, error 0); missing samples are not scored
- excluded stale records: 0
- contexts: retrieval, corpus v1, retriever bm25, index view index-2, bundles sha256 d5e8567c63656b124d7bd75088f88e7b80c102fb139830f4a714fa67b9bac0bc
- retrieval config sha256 b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7; chunk manifest 74e12d77803b62cb4fa0c100e95b1803b97463e35ed07d48bbb9480cc7d9fad0
- stale bundles, quote changed since they were built (not scored): 0
- gold items without a frozen bundle (not scored): 0; input hashes taken from the bundles (not re-verified)

## T1 extraction (RQ1)

Predicted quotes are matched to gold spans one-to-one (IoU >= 0.5 on furniture-free characters, symmetric 3x length bound); 6 (letter, trial) samples.

- micro precision: 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- micro recall: 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- micro F1: 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- counts: gold 12, predicted 12, matched 12
- predicted-quote tiers (1 exact, 2 whitespace, 2h modulo page furniture are verbatim; 3 near-verbatim; 0 not located): 1 11, 2 0, 2h 0, 3 1, 0 0 of 12; verbatim 0.917
- matches resting on a tier-3 location: 1
- D-010 request coverage (APPROXIMATE: per matched pair, token containment >= 0.8 against that predicted deficiency's fda_requests; denominator all gold requests): undefined; 95% CI undefined (no defined resamples of 50) ⚠ few clusters (3 families): CI unreliable
  - gold FDA_REQUEST spans 0, covered 0

## T2 classification, gold-input items (RQ2)

12 samples (12 on readable items; 0 on UNREADABLE items, excluded from accuracy and macro-F1 and used as abstention items).

- accuracy: 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- macro-F1: 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
  - the macro-F1 class set (categories in gold or predictions) varies per bootstrap resample, so its CI is approximate
- ECE (10 equal-width bins; answered readable samples): 0.021; 95% CI [0.002, 0.037] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- abstentions: 0 (on UNREADABLE items 0); abstention precision undefined, recall undefined
- failed samples (format_failure or refusal), counted incorrect on readable items: 0
- secondary-match rate (answered readable samples; not part of accuracy): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- risk-coverage over 12 answered readable samples (answered fraction 1.000 of 12 readable samples; expected error rate of the most confident fraction, ties averaged over random tie-breaking):

| coverage | error |
|---|---|
| 0.2 | 0.000 |
| 0.4 | 0.000 |
| 0.6 | 0.000 |
| 0.8 | 0.000 |
| 1.0 | 0.000 |

- AURC: 0.000; 95% CI [0.000, 0.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable

## H4 exposure proxy (approved vs unapproved archive)

Caveat (D-005, D-020): this is an exposure proxy, not a contamination test. Approved and unapproved letters differ in content (e.g. deficiency mix, sponsor, length), so a gap does not show that the model saw either archive.
n counts letters (T1) or items (T2); samples are (letter or item, trial). Difference = approved - unapproved; its CI is a family cluster bootstrap in which both strata are computed from the same family resample. A stratum with fewer than 2 families has no CI (shown as undefined); T4 support is scored by `score remediation`, not here.

| metric | approved | unapproved | approved - unapproved |
|---|---|---|---|
| T1 F1 | n = 3 (6 samples): 1.000, 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable | n/a (no samples) | n/a (a stratum is empty or the metric is undefined there) |
| T1 request coverage (approx.) | n = 3 (6 samples): undefined, 95% CI undefined (no defined resamples of 50) ⚠ few clusters (3 families): CI unreliable | n/a (no samples) | n/a (a stratum is empty or the metric is undefined there) |
| T2 accuracy | n = 6 (12 samples): 1.000, 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable | n/a (no samples) | n/a (a stratum is empty or the metric is undefined there) |

## T3 guidance mapping (RQ3)

12 samples; references resolved on each letter's date.
Hit@k ranks resolved citations in order, within each reference string and across strings, and takes the first k citations; an unresolved string contributes none. So Hit@3 is not "any of the (at most 3) reference strings": a string that packs several citations uses several ranks, and a citation repeated across strings is not de-duplicated (each occurrence takes a rank). Eligible samples include UNREADABLE items, abstained and failed samples (eligible misses).

- document-level Hit@1 (eligible samples 8): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- document-level Hit@3 (eligible samples 8): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- CFR section-level Hit@3 (eligible samples 6): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- annotator_chosen only, document-level Hit@1 (eligible samples 0): undefined; 95% CI undefined (no defined resamples of 50) ⚠ few clusters (3 families): CI unreliable
- annotator_chosen only, document-level Hit@3 (eligible samples 0): undefined; 95% CI undefined (no defined resamples of 50) ⚠ few clusters (3 families): CI unreliable
- annotator_chosen only, CFR section-level Hit@3 (eligible samples 0): undefined; 95% CI undefined (no defined resamples of 50) ⚠ few clusters (3 families): CI unreliable

Citation status of predicted rows (a string can give several rows; guidance and ICH codes absent from the catalog are "unverifiable"; CFR "paragraph not checked" is its own column):

| kind | resolved | paragraph not checked | ambiguous | unresolved | unverifiable | verified_invalid | rows |
|---|---|---|---|---|---|---|---|
| cfr | 9 | 0 | 0 | 2 | 0 | 0 | 11 |
| ich | 6 | 0 | 0 | 0 | 0 | 0 | 6 |
| fda_guidance | 0 | 0 | 0 | 0 | 4 | 0 | 4 |
| statute | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- nonexistent-citation rate (verified_invalid / all predicted rows): 0.000; 95% CI [0.000, 0.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- H1 caveat: only CFR sections and ICH codes beyond the catalog's family range can be verified_invalid. The guidance catalog is current-only, so a guidance title the resolver cannot find is `unverifiable` (it may be invented, a paraphrase, generic, or withdrawn); guidance existence needs the human audit. This rate is therefore a lower bound on nonexistent citations and is not a measure of guidance hallucination.

## Retrieval citations (C7)

12 samples; 12 cite at least one passage id. Support of a citation is not judged here (deferred to the verifier).

- in-context id rate (cited ids in the supplied passages; eligible samples 12): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- samples citing an out-of-context id (eligible samples 12; 0 out-of-context ids in all): 0.000; 95% CI [0.000, 0.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- gold-passage citation rate (samples whose context holds a gold passage: eligible samples 8; share citing one): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable

## RQ4 reliability

6 groups (items); 6 complete with k = 2 trial(s); 0 incomplete groups excluded.

- pass@1 (mean single-trial accuracy): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- pass^2 (share of readable items correct on all 2 trials): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- expected p^2 under independence (pass@1^2): 1.000; D-004: the gap between observed and expected is mostly arithmetic
- run-to-run agreement (mean pairwise primary_category agreement): 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
- accuracy and ECE on the same 12 complete-group samples:
  - accuracy: 1.000; 95% CI [1.000, 1.000] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable
  - ECE: 0.021; 95% CI [0.002, 0.037] (50 of 50 resamples defined) ⚠ few clusters (3 families): CI unreliable

Items by number of correct trials (readable items; mean pairwise agreement of primary_category within the bucket; D-004 per-item disagreement against accuracy):

| correct trials | items | mean pairwise agreement |
|---|---|---|
| 0 of 2 | 0 | n/a |
| 1 of 2 | 0 | n/a |
| 2 of 2 | 6 | 1.000 |

