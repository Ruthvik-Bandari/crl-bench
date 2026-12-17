> **DEV — not a headline result**

# Score report: vllm-mistral-small-24b on gold v1 (dev)

Aggregates only: no letter text, no quotes, no per-item labels. All CIs are percentile cluster-bootstrap 95% intervals that resample families (D-016, Scoring definitions).

## Setup

- gold: v1, split `dev`; not a headline result
- Labels: AI-only silver (D-024 amendment), no human validation
- AI-only labels: no human validation (D-024 amendment). The reviewers and annotators are the same model family as the labeler, so their errors are correlated and agreement overstates accuracy. The evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude. Every metric computed against these labels is agreement with AI-only silver labels, not accuracy.
- model: `vllm-mistral-small-24b` @ `mistralai/Mistral-Small-24B-Instruct-2501@9527884be6e5616bdd54de542f9ae13384489724`; condition `closed_book` (T1 is always scored closed-book: the T1 call has no context)
- T1 prompt: `t1_extraction.v2` (sha256 72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4)
- T2+T3 prompt: `t2t3_classify_map_closed.v1` (sha256 5eeaf7d2e700fa299f74c5f53759ccc0b88a0e8e29aa1c9cbba185bfa8ebd6a2)
- letters export 2026-10-05; canonical-text anchor digest 88587f4351be84fcacce0f811449aeb99e1d57d1d6bff1fba5ac61127e32602a
- gold letters 5, families 5, deficiencies 33 (0 UNREADABLE)
- letters without a letter date: 0 (CFR section existence is unverifiable)
- expected samples (3 trial(s); T1 per letter, T2+T3 per gold item): 114; missing 0 (absent 0, error 0); missing samples are not scored
- excluded stale records: 0

## T1 extraction (RQ1)

Predicted quotes are matched to gold spans one-to-one (IoU >= 0.5 on furniture-free characters, symmetric 3x length bound); 15 (letter, trial) samples.

- micro precision: 0.324; 95% CI [0.071, 0.444] (2000 of 2000 resamples defined) ⚠ few clusters (5 families): CI unreliable
- micro recall: 0.242; 95% CI [0.183, 0.811] (1999 of 2000 resamples defined) ⚠ few clusters (5 families): CI unreliable
- micro F1: 0.277; 95% CI [0.118, 0.393] (1999 of 2000 resamples defined) ⚠ few clusters (5 families): CI unreliable
- counts: gold 99, predicted 74, matched 24
- predicted-quote tiers (1 exact, 2 whitespace, 2h modulo page furniture are verbatim; 3 near-verbatim; 0 not located): 1 3, 2 49, 2h 3, 3 19, 0 0 of 74; verbatim 0.743
- matches resting on a tier-3 location: 3
- D-010 request coverage (APPROXIMATE: per matched pair, token containment >= 0.8 against that predicted deficiency's fda_requests; denominator all gold requests): 0.258; 95% CI [0.167, 0.648] (1999 of 2000 resamples defined) ⚠ few clusters (5 families): CI unreliable
  - gold FDA_REQUEST spans 159, covered 41

## T2 classification, gold-input items (RQ2)

99 samples (99 on readable items; 0 on UNREADABLE items, excluded from accuracy and macro-F1 and used as abstention items).

- accuracy: 0.566; 95% CI [0.523, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- macro-F1: 0.713; 95% CI [0.538, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
  - the macro-F1 class set (categories in gold or predictions) varies per bootstrap resample, so its CI is approximate
- ECE (10 equal-width bins; answered readable samples): 0.046; 95% CI [0.042, 0.075] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- abstentions: 0 (on UNREADABLE items 0); abstention precision undefined, recall undefined
- failed samples (format_failure or refusal), counted incorrect on readable items: 37
- secondary-match rate (answered readable samples; not part of accuracy): 0.919; 95% CI [0.833, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- risk-coverage over 62 answered readable samples (answered fraction 0.626 of 99 readable samples; expected error rate of the most confident fraction, ties averaged over random tie-breaking):

| coverage | error |
|---|---|
| 0.2 | 0.128 |
| 0.4 | 0.107 |
| 0.6 | 0.099 |
| 0.8 | 0.095 |
| 1.0 | 0.097 |

- AURC: 0.111; 95% CI [0.000, 0.124] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable

## H4 exposure proxy (approved vs unapproved archive)

Caveat (D-005, D-020): this is an exposure proxy, not a contamination test. Approved and unapproved letters differ in content (e.g. deficiency mix, sponsor, length), so a gap does not show that the model saw either archive.
n counts letters (T1) or items (T2); samples are (letter or item, trial). Difference = approved - unapproved; its CI is a family cluster bootstrap in which both strata are computed from the same family resample. A stratum with fewer than 2 families has no CI (shown as undefined); T4 support is scored by `score remediation`, not here.

| metric | approved | unapproved | approved - unapproved |
|---|---|---|---|
| T1 F1 | n = 2 (6 samples): 0.282, 95% CI [0.276, 0.316] (2000 of 2000 resamples defined) ⚠ few clusters (2 families): CI unreliable | n = 3 (9 samples): 0.258, 95% CI [0.000, 0.533] (1926 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable | 0.024, 95% CI [-0.254, 0.316] (1697 of 2000 resamples defined) ⚠ few clusters (5 families): CI unreliable ⚠ 15% resamples undefined — CI conditional/unreliable |
| T1 request coverage (approx.) | n = 2 (6 samples): 0.189, 95% CI [0.175, 0.500] (2000 of 2000 resamples defined) ⚠ few clusters (2 families): CI unreliable | n = 3 (9 samples): 0.593, 95% CI [0.000, 0.667] (1926 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable | -0.403, 95% CI [-0.492, 0.500] (1697 of 2000 resamples defined) ⚠ few clusters (5 families): CI unreliable ⚠ 15% resamples undefined — CI conditional/unreliable |
| T2 accuracy | n = 30 (90 samples): 0.533, 95% CI [0.517, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (2 families): CI unreliable | n = 3 (9 samples): 0.889, 95% CI [0.833, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (2 families): CI unreliable | -0.356, 95% CI [-0.483, 0.167] (1765 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable ⚠ 12% resamples undefined — CI conditional/unreliable |

## T3 guidance mapping (RQ3)

99 samples; references resolved on each letter's date.
Hit@k ranks resolved citations in order, within each reference string and across strings, and takes the first k citations; an unresolved string contributes none. So Hit@3 is not "any of the (at most 3) reference strings": a string that packs several citations uses several ranks, and a citation repeated across strings is not de-duplicated (each occurrence takes a rank). Eligible samples include UNREADABLE items, abstained and failed samples (eligible misses).

- document-level Hit@1 (eligible samples 69): 0.029; 95% CI [0.000, 0.032] (1990 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- document-level Hit@3 (eligible samples 69): 0.029; 95% CI [0.000, 0.032] (1990 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- CFR section-level Hit@3 (eligible samples 3): 0.333; 95% CI [0.333, 0.333] (1415 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable ⚠ 29% resamples undefined — CI conditional/unreliable
- annotator_chosen only, document-level Hit@1 (eligible samples 66): 0.000; 95% CI [0.000, 0.000] (1990 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- annotator_chosen only, document-level Hit@3 (eligible samples 66): 0.000; 95% CI [0.000, 0.000] (1990 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- annotator_chosen only, CFR section-level Hit@3 (eligible samples 0): undefined; 95% CI undefined (no defined resamples of 2000) ⚠ few clusters (4 families): CI unreliable

Citation status of predicted rows (a string can give several rows; guidance and ICH codes absent from the catalog are "unverifiable"; CFR "paragraph not checked" is its own column):

| kind | resolved | paragraph not checked | ambiguous | unresolved | unverifiable | verified_invalid | rows |
|---|---|---|---|---|---|---|---|
| cfr | 43 | 4 | 0 | 4 | 0 | 10 | 61 |
| ich | 31 | 0 | 0 | 0 | 2 | 0 | 33 |
| fda_guidance | 4 | 0 | 0 | 0 | 12 | 0 | 16 |
| statute | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- nonexistent-citation rate (verified_invalid / all predicted rows): 0.091; 95% CI [0.000, 0.115] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- H1 caveat: only CFR sections and ICH codes beyond the catalog's family range can be verified_invalid. The guidance catalog is current-only, so a guidance title the resolver cannot find is `unverifiable` (it may be invented, a paraphrase, generic, or withdrawn); guidance existence needs the human audit. This rate is therefore a lower bound on nonexistent citations and is not a measure of guidance hallucination.
- closed-book fabricated passage ids (non-empty citation_ids; no passages were supplied): 0 references in 0 samples, 0 ids

## RQ4 reliability

33 groups (items); 33 complete with k = 3 trial(s); 0 incomplete groups excluded.

- pass@1 (mean single-trial accuracy): 0.566; 95% CI [0.523, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- pass^3 (share of readable items correct on all 3 trials): 0.182; 95% CI [0.114, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- expected p^3 under independence (pass@1^3): 0.181; D-004: the gap between observed and expected is mostly arithmetic
- run-to-run agreement (mean pairwise primary_category agreement): 0.485; 95% CI [0.443, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
- accuracy and ECE on the same 99 complete-group samples:
  - accuracy: 0.566; 95% CI [0.523, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable
  - ECE: 0.046; 95% CI [0.042, 0.075] (2000 of 2000 resamples defined) ⚠ few clusters (4 families): CI unreliable

Items by number of correct trials (readable items; mean pairwise agreement of primary_category within the bucket; D-004 per-item disagreement against accuracy):

| correct trials | items | mean pairwise agreement |
|---|---|---|
| 0 of 3 | 4 | 0.667 |
| 1 of 3 | 8 | 0.292 |
| 2 of 3 | 15 | 0.333 |
| 3 of 3 | 6 | 1.000 |

