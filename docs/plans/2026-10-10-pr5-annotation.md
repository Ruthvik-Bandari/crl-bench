# PR 5: Annotation codebook, gold-set tooling, agreement, and scoring

**Branch:** `feat/annotation`, stacked on `feat/pilot` (PR 4). **Spec:** `docs/BUILD_PLAN.md` §1 (agreement, splits), §4 Week 2–4, proposal §3.3, §5.2–5.3; `protocols/decisions.md` D-001..D-015 (esp. D-001 agreement, D-002 output, D-003 citation states, D-006 family splits, D-013 limits, D-015 deficiency unit, dev families, open items).

## Context
- Canonical letters: `data/interim/letters/2026-10-05/extracted.jsonl` (`ExtractedLetter`: letter_id, text, text_sha256, page_spans, redactions, fully_redacted_pages). Quality manifest marks `usable`, `text_source`.
- Letter-cited references (silver labels): `data/manifests/references-2026-10-05.jsonl` (resolved targets per letter span).
- Dev families (excluded from headline test numbers): `data/manifests/dev-families-2026-10-05.json` (PR 4 F6).
- Pilot runs in `runs/cache` (T1 v1/v2, T2+T3); quote matcher `crl_bench.evaluation.quotes` (tiers 1/2/2h/3 + flags); `crl_bench.evaluation.pilot.t1_recall` (to be hardened here).
- Annotators: Ruthvik (primary) and Anish (second annotator on a random 20% of letters, blind). Label Studio is the annotation UI (proposal Table 5) — but it is **not** a project dependency; this PR produces its config and import/export files only.

## Global Constraints
- `make verify` green; no network in CI; no Label Studio runtime dependency (config XML + JSON only).
- Gold data is the product of humans: code never auto-fills a gold label. Pre-segmentation and silver references are shown as **predictions** in Label Studio, never imported as annotations.
- Every gold span is validated against the letter's `text_sha256` and exact offsets (`text[start:end]`), and fails loudly on mismatch.
- The D-015 deficiency unit and category glosses are binding; the codebook quotes them verbatim from D-015/the T2+T3 prompt (test enforces no drift).
- Dev families never enter the test split; splits are by `family_id` (D-006).
- Committed artifacts: codebook, configs, schemas, split manifests, agreement and scoring reports (aggregates only), gold annotations **only after freeze** (they are short spans of public FDA letters + labels; allowed). Raw Label Studio exports with annotator metadata stay git-ignored until anonymized (annotator → A1/A2).
- Commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; evidence piped into reports.

## Task 0: Provenance carry-over (from PR 4 final review)
`RunRecord.code_sha`: when the working tree has uncommitted changes (`git status --porcelain` non-empty, ignoring git-ignored paths), record `<sha>-dirty`; add a test with a temp git repo. D-015 item 11: add one line that the PR 4 pilot records carry `code_sha` c3838be because they ran on uncommitted changes that were committed as 86cf0b5.

## Task 1: Annotation codebook (`protocols/annotation.md`)
Written guidelines per proposal §5.3: what a deficiency is (D-015 unit rule verbatim), boilerplate list, splitting/merging rules, cross-references, redaction-unreadable items (mark `unreadable` → abstention test items), category definitions (the 11 glosses + tie-break verbatim), up to 3 governing references with `named_in_letter` vs `annotator_chosen`, FDA requests as spans, page headers omitted, adjudication procedure, blind double-annotation of 20% (seeded selection, stratified by archive × text_source, excluding dev families), freeze rule (no model outputs seen before freeze). Test: codebook's unit rule and category glosses equal D-015 / prompt text.

## Task 2: Rule-based pre-segmenter + Label Studio import/export
- `crl_bench/annotation/presegment.py`: proposes candidate deficiency spans from numbered items and discipline headings (proposal §3.3); exact offsets; never ground truth. Measure on the 3 gold-template letters once filled (report recall later).
- `annotation/labelstudio/config.xml`: span labels (DEFICIENCY, FDA_REQUEST, UNREADABLE), per-deficiency choices (primary/secondary category), text area for references with a `named_in_letter` toggle, relation from FDA_REQUEST → DEFICIENCY.
- `crl-bench annotate export-tasks --letters <ids|split>`: Label Studio tasks JSON with text, letter_id, text_sha256, and predictions (pre-segmenter spans; silver references from the inventory); git-ignored output.
- `crl-bench annotate import <labelstudio.json> --annotator-alias A1|A2 --out <path>`: parse into typed `GoldLetter`/`GoldDeficiency` (span, quote, category, secondary, references[≤3] with resolver status via `resolve_all`, fda_request spans, unreadable, annotator alias) with sha/offset validation; anonymize annotators.

## Task 3: Agreement metrics
`crl_bench/evaluation/agreement.py`: extraction agreement (one-to-one span matching by character IoU ≥ 0.5; precision/recall/F1 between annotators), Cohen's kappa on matched deficiencies' primary category with cluster bootstrap CI (resample families), guidance-reference agreement (per-deficiency Jaccard of resolved targets), confusion matrix. `crl-bench annotate agreement A1.json A2.json` → `reports/agreement-<date>.md`. Milestone checks M1 (pilot kappa ≥ 0.5) and M2 (≥ 0.6) reported PASS/FAIL. Tests with synthetic annotations incl. known kappa values.

## Task 4: Splits + gold freeze
`crl-bench gold split`: family-level split of included usable letters into dev/test (dev families forced to dev; seeded; stratified by archive × text_source); `data/manifests/split-2026-10-05.json`. `crl-bench gold freeze`: validates all gold files, writes `data/gold/gold-<version>.jsonl` + meta (sha, annotator aliases, counts, adjudication status), refuses if any test-split letter lacks adjudication; git tag instruction in docs.

## Task 5: Scoring + PR 4 open items
- Harden `t1_recall` → `t1_match(gold, pred)`: one-to-one assignment using the quote matcher tiers + character IoU, symmetric length bound (pred ≥ gold/3 and ≤ 3× gold), returns precision/recall/F1 (PR 4 I7).
- Gold-input T2/T3 condition: item ids `<letter_id>#g<idx>` from gold deficiencies (distinct from model-segmented `#d<idx>`).
- Scoring for T2: accuracy, macro-F1, ECE (10 bins) + risk-coverage; abstention handled per D-002; T3: Hit@1/Hit@3 doc-level vs gold references, section-level Hit@3 for CFR, citation status rates per kind; closed-book non-empty `citation_ids` scored as fabricated.
- `missing_runs(expected_grid, cache)` helper for §6 "missing runs".
- `--offline` report render (model_version from cached records) + text-free scored fixture `data/fixtures/pilot-scored-<date>.jsonl` (RunKey, status, confidence, categories, abstain flag, quote tier/flags/offsets, reference rows) so every pilot table recomputes on a clean clone; document raw-cache tarball publication (sha-pinned) for §6.
- D-016: codebook, agreement method, split, freeze, scoring definitions.
