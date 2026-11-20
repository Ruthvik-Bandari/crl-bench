# Pilot report: ollama-crl-qwen2.5-14b-16k

Aggregates and letter ids only; no letter text and no model text. Deterministic given the
cached runs (no timestamps, stable ordering).

## Setup

- model alias: `ollama-crl-qwen2.5-14b-16k`; served model: `crl-qwen2.5-14b-16k:latest`
- model_version: `crl-qwen2.5-14b-16k:latest@sha256:dce32098f420`
- temperature 0.7, seed 0 (effective seed = seed + trial_id), trials 1
- letters export 2026-10-05; selection seed 20261010; 10 letters
- max_tokens: T1 4096, T2+T3 1024; context window 16384
- prompt `t1_extraction.v2` sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt `t2t3_classify_map_closed.v1` sha256 `5eeaf7d2e700fa299f74c5f53759ccc0b88a0e8e29aa1c9cbba185bfa8ebd6a2`
- cost: local model, no hosted API keys

## Schema validity (first attempt)

Denominator: completed records (ok, format_failure, refusal); errors are listed apart. A
first-attempt pass is status ok without the repair call. Target: 95%.

| task | records | first-attempt pass | vs 95% | repaired | format failures | refusals | errors |
|---|---|---|---|---|---|---|---|
| T1 extraction | 10 | 100.0% (10/10) | PASS | 0.0% (0/10) | 0 | 0 | 0 |
| T2+T3 closed-book | 49 | 100.0% (49/49) | PASS | 0.0% (0/49) | 0 | 0 | 0 |

Non-clean outcomes by reason:

none

## Letters

| letter_id | archive | text_source | chars | pages | T1 status | deficiencies | tier 1 | tier 2 | tier 2h | tier 3 | no match | max input tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| crl-bla761148-20210803 | approved | pdf | 7471 | 6 | ok | 6 | 1 | 5 | 0 | 0 | 0 | 2245 |
| crl-bla761308-20260709 | unapproved | pdf | 6524 | 5 | ok | 5 | 0 | 4 | 1 | 0 | 0 | 2057 |
| crl-bla761427-20251212 | unapproved | pdf | 7926 | 5 | ok | 3 | 0 | 3 | 0 | 0 | 0 | 2557 |
| crl-bla761451-20251010 | unapproved | pdf | 4185 | 4 | ok | 3 | 0 | 1 | 0 | 2 | 0 | 1532 |
| crl-nda204311-20190806 | approved | openfda | 5831 | - | ok | 4 | 0 | 3 | 0 | 1 | 0 | 2021 |
| crl-nda210605-20180517 | approved | openfda | 23027 | - | ok | 8 | 0 | 5 | 0 | 3 | 0 | 5936 |
| crl-nda210875-20190129 | approved | pdf | 16224 | 8 | ok | 4 | 0 | 3 | 0 | 1 | 0 | 4304 |
| crl-nda214581-20210212 | approved | pdf | 7143 | 6 | ok | 3 | 0 | 2 | 0 | 1 | 0 | 2230 |
| crl-nda215029-20240711 | unapproved | pdf | 6358 | 6 | ok | 12 | 1 | 9 | 1 | 1 | 0 | 2018 |
| crl-nda215291-20240117 | unapproved | pdf | 7869 | 5 | ok | 1 | 0 | 1 | 0 | 0 | 0 | 2308 |

- deficiencies per letter (trial 0, letters with a valid T1): mean 4.90, median 4.00, min 1.00, max 12.00
- letters with zero deficiencies: 0; with an abstain_reason: 0
- pages per letter (PDF-sourced letters, 8 of 10): mean 5.6, median 5.5, min 4.0, max 8.0

## Extraction quality: verbatim quotes

Each quote is matched against the letter text in tiers: 1 exact substring; 2 equal after
whitespace normalization; 2h equal after whole page-furniture lines (Reference ID,
application
number, Page N, agency name and address, www.fda.gov, footnote URL lines) are deleted from
both letter and quote (the span is mapped back to the original text and may contain such
lines); 3 not verbatim but explained by a flagged model behavior; no match.
**Verbatim means tier 1, 2 or 2h** (one contiguous span of the letter, up to whitespace and
page furniture). Tier 3 flags: ellipsis (text skipped with an ellipsis the letter lacks),
header_stitch (a page header or footer inline), redaction_drop (a FOIA marker dropped),
escape_artifact (a literal backslash-n), and, when at least 95% of the quote's tokens occur
in order within one letter window: ocr_repair (words changed), elision (letter text
silently skipped), punctuation (only punctuation differs).

- quotes: 49
- tier 1 exact: 4.1% (2/49)
- tier 2 whitespace-normalized: 73.5% (36/49)
- tier 2h modulo page furniture: 4.1% (2/49)
- **verbatim (tiers 1, 2, 2h): 81.6% (40/49)**
- tier 3 (not verbatim): 18.4% (9/49)
- no match: 0.0% (0/49)
- flags on tier 3 and no-match quotes (a quote can carry several): ellipsis 0, header_stitch 0, redaction_drop 1, escape_artifact 2, ocr_repair 2, elision 3, punctuation 1

## T2+T3 closed-book

- deficiencies classified: 49 (49 valid outputs across 1 trial(s))
- abstentions (abstain_reason set): 1
- with a secondary category: 2
- confidence: mean 0.967, median 1.000, min 0.200, max 1.000; <= 0.2: 1

| primary category | count |
|---|---|
| labeling | 18 |
| clinical_safety | 10 |
| clinical_efficacy | 4 |
| facility_inspections | 4 |
| study_conduct_data_integrity | 4 |
| device_human_factors | 3 |
| product_quality | 2 |
| regulatory_administrative | 2 |
| clinical_pharmacology_biopharmaceutics | 1 |
| nonclinical | 1 |

## References (model-produced, resolved on each letter's date)

- reference strings emitted: 107; citation rows: 107 (a string can give zero or several rows; these are row counts, not counts of references that resolved). 10 rows come from `resolve_text`, used when `resolve_all` finds no citation in a bare title.
- CFR "paragraph not checked" (the section exists, its paragraph was not verified) is its own column, not part of `resolved`.
- `unverifiable`: a closed-book FDA guidance title, or an ICH code, that is not in the catalog. The guidance catalog is current-only and the model is closed-book, so such a string may be invented, a paraphrase of a real title, generic, or real but withdrawn; only the human audit (`annotation/pilot-reference-audit.csv`) can tell. Automated `verified_invalid` covers only CFR sections and ICH codes beyond the family range.

| kind | resolved | resolved, paragraph not checked (CFR) | ambiguous | unresolved | unverifiable | verified_invalid | rows |
|---|---|---|---|---|---|---|---|
| cfr | 53 | 4 | 0 | 3 | 0 | 1 | 61 |
| ich | 21 | 0 | 0 | 0 | 9 | 0 | 30 |
| fda_guidance | 1 | 0 | 0 | 0 | 15 | 0 | 16 |
| statute | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Automated flags (rows; a flag does not decide validity):

- copied_from_input: 9 (the reference string occurs in the deficiency text given to the model)
- code_title_mismatch: 8 (a "CODE: title" string whose title has difflib similarity < 0.5 to the catalog title)
- post_dated: not checkable; the ICH catalog records no publication dates

`resolved` means only that the identifier exists on the letter date, not that it is relevant or correct; `code_title_mismatch` and `copied_from_input` rows sit inside `resolved`. H1 (retrieval lowers nonexistent citations) can be tested automatically only for CFR; ICH and guidance require the manual audit.

## Cost, latency, tokens

- ledgered calls for these runs: 59 (primary 59, repair 0)
- percentiles use linear interpolation between order statistics
- latency per call: p50 4.7s, p95 49.8s
  - T1: 10 calls, p50 40.8s, p95 120.4s
  - T2+T3: 49 calls, p50 4.4s, p95 6.6s
- total tokens: input 66141, output 13928
- cost: $0.00
- max input tokens, T1: 5936 against the limit 12288 (window 16384 - max_tokens 4096)
- max input tokens, T2+T3: 1088 against the limit 15360 (window 16384 - max_tokens 1024)

## Verdict

- T1 first-attempt schema pass: PASS (0 errors excluded)
- T2+T3 first-attempt schema pass: PASS (0 errors excluded)
