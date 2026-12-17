# Model card: the CRL-Bench assistant pipeline

Format: Mitchell et al., "Model Cards for Model Reporting" (2019). This card describes a
**system**: prompts, retrieval and a verifier around third-party language models. Nothing is
trained or fine-tuned here. Numbers come from committed files (path given). A result that does not
exist yet reads `TBD after full runs`. Decision ids refer to [`protocols/decisions.md`](../protocols/decisions.md).

> Outputs are drafts for qualified regulatory reviewers, not regulatory advice.

## 1. Model details

**What it is.** A four-task pipeline over one FDA Complete Response Letter (CRL):

| Task | Output | Prompt |
|---|---|---|
| T1 | Deficiencies extracted from the letter, as exact quotes | `prompts/t1_extraction.v2.md` |
| T2 + T3 | Category and guidance references per deficiency (one call) | `prompts/t2t3_classify_map_{closed,rag}.v1.md` |
| T4 | Remediation plan: actions tagged `fda_explicit`, `guidance_supported` or `model_inference`; assumptions; missing information; status | `prompts/t4_remediation_{closed,rag}.v1.md` |
| Verifier | Flags cited actions the cited passage does not support | `configs/verifier.yaml` |

Prompts are versioned files. The sha256 of each prompt is stored on every run record and printed in
every run report. Schemas for the model JSON are generated from Pydantic models in `schemas/`.

**Language models evaluated** (`configs/models.yaml`). All open-weight, run locally or on a
university cluster; no hosted model is configured.

| Alias | Model | Pin | Context |
|---|---|---|---|
| `vllm-qwen2.5-14b` | Qwen/Qwen2.5-14B-Instruct, bf16, vLLM | HF revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | 32,768 |
| `vllm-mistral-small-24b` | mistralai/Mistral-Small-24B-Instruct-2501, bf16, vLLM (D-021) | HF revision `9527884be6e5616bdd54de542f9ae13384489724` | 32,768 |
| `ollama-crl-qwen2.5-14b-16k` | qwen2.5:14b, derived Modelfile (16k) | Ollama digest `dce32098f420` (README) | 16,384 |
| `ollama-crl-qwen2.5-14b-32k` | same, 32k | Ollama digest, probed at run time | 32,768 |
| `ollama-qwen2.5-14b`, `ollama-llama3.1-8b` | qwen2.5:14b, llama3.1:8b | Ollama digest, probed at run time | model default |

Sampling: temperature 0.7, seed 0; effective seed is seed plus trial id; 3 trials per item
(`configs/models.yaml`, `configs/runs.yaml`). A model version must be pinned before any call; the
version string is stored on every record. The headline matrix is open-weight only: `vllm-qwen2.5-14b` and `vllm-mistral-small-24b` (D-021, amended). Mistral's dev smoke ran on 2026-11-18: JSON-schema decoding works and T1, T2 with retrieval and T4 are below the 5% format-failure gate, but closed-book T2 is above it (31.8%: the model pads with whitespace after `"references": [` until the token cap). By user decision Mistral stays in the headline matrix and those failures count as wrong answers (D-021, amended 2026-11-19). It is served with `--tokenizer-mode mistral` and the `guidance` structured-output backend; Qwen uses vLLM's default backend.

**Retrieval stack** (`configs/retrieval.yaml`; D-017).

| Part | Setting |
|---|---|
| Lexical | `bm25s`, k1 1.5, b 0.75, English stemmer and stopwords |
| Dense | BAAI/bge-m3, revision `5617a9f61b028005a4858fdac845db406aefb181`, exact search over NumPy vectors |
| Hybrid | Reciprocal-rank fusion (rrf_k 60, depth 100) of BM25 and dense |
| Reranker | BAAI/bge-reranker-v2-m3 is configured, `enabled: false` |
| Context | K = 8 whole chunks, at most about 400 approximate tokens each (D-017 item 8) |
| Corpus | v1: 1,713 documents, 63,760 chunks (`data/manifests/corpus-v1.meta.json`) |

**Support verifier** (`configs/verifier.yaml`; D-019 item 3). `lytang/MiniCheck-Flan-T5-Large`
(MIT), revision `96eafd01cee2d16cf81aaa2fb226b14f422a37b3`, weights sha256
`41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0`, checked before loading. It is
reimplemented in-house with a rule-based sentence splitter, not nltk (D-019 item 3, a stated
deviation). The decision threshold is fitted on a human-labelled dev set disjoint from the
audit: `TBD after full runs` (a provisional 0.5 is used until the lock exists, `docs/VERIFIER.md`).

**Conditions.**

| Condition | What the model sees |
|---|---|
| Closed book | The deficiency only. A reference condition, outside H3 (D-019, C-1) |
| Retrieval | Hybrid top-8 passages |
| Oracle | Retrieval's list with gold-target chunks inserted, matched on passage count, budget and ordering (D-005, D-017 item 8) |

**Version, license, contact.** Code `0.1.0`, Apache-2.0 (`pyproject.toml`, `LICENSE`). Third-party
models keep their own licenses (Qwen2.5-14B-Instruct, Mistral-Small-24B-Instruct-2501 (Apache-2.0), BGE-M3, MiniCheck: check each). Questions: the
repository's issues. Authors: Ruthvik Nath Bandari, Anish Indurthy.

## 2. Intended use

**Primary.** A research benchmark: compare models and conditions on reading CRLs and citing
guidance, with citations a reviewer can check. Secondary: a draft issue-and-evidence matrix for a
qualified regulatory reviewer who reads the source letter.

**Out of scope.**

- Regulatory advice, or any decision to submit, withhold or change an application without expert review.
- Private or unpublished submissions. The system was built and tested on public CRLs only; privacy
  and security work for private data is out of scope (`docs/BUILD_PLAN.md`, section 2).
- Predicting FDA's decisions.
- Any claim that a plan is correct because the verifier marked it supported. The verifier checks
  whether a cited passage supports a claim; it does not check regulatory correctness.

## 3. Factors

- **Approved versus unapproved archive.** FDA's two letter archives. Used as an *exposure proxy*
  (H4), not a contamination test, because the two sets differ in content (D-005).
- **Text source.** PDF text versus openFDA text; confounded with the approved archive (D-013), so
  results are stratified by it.
- **Application type** (NDA or BLA) and **deficiency category** (11 values, `protocols/annotation.md`).
- **Input kind.** Gold deficiencies (`#g`) versus the model's own segmentation (`#d`).
- **Redaction and OCR damage.** Items flagged UNREADABLE are reported separately.
- **Letter length.** The longest letter needs about 10.4k input tokens (`configs/models.yaml`).

Not measured: sponsor size, therapeutic area, review division, letter year. Add them only as
exploratory, labelled factors.

## 4. Metrics

Definitions live in the docs; none is redefined here.

| Metric | Definition | Source |
|---|---|---|
| T1 extraction | Quotes located in the letter, matched one-to-one to gold by character IoU of at least 0.5 (length bound 3x each way); precision, recall | `README.md`, codebook E4 |
| Classification | Primary-category accuracy and kappa on matched items | `protocols/annotation.md` |
| Citation resolution | `resolved`, `ambiguous`, `unresolved`, `verified_invalid`; only `verified_invalid` counts as nonexistent (D-003). Validity reported apart from relevance and support (D-004) | `docs/BUILD_PLAN.md` |
| Consistency (H2) | Per-item disagreement across 3 trials against accuracy; pass^3 with the independence baseline (D-004) | D-004 |
| Calibration | Stated confidence versus correctness | `docs/BUILD_PLAN.md` |
| Plan schema health | Share of T4 outputs that validate; M3 threshold: format failures under 5% | `docs/RUNS.md` |
| Support | Share of actions supported at threshold tau (step score is the min over claims; claim score the max over cited passages) | `docs/VERIFIER.md` |
| Citation precision | Cited (action, passage) pairs with own score at least tau, over all cited pairs | `docs/VERIFIER.md` |
| Request coverage | Share of gold FDA requests a plan addresses. Exploratory (D-010), no paired test | D-019 |

Confidence intervals: cluster bootstrap over application families (D-006).

## 5. Evaluation data

- **Labels (D-024):** AI-assisted silver, not expert gold. D-024 planned a non-expert check on a seeded sample of 10 letters;
  D-024a dropped it, so no human checked any label.
- **Labels (D-024a amendment, 2026-11-18):** AI-only labels: no human validation (D-024 amendment). The human check was dropped
  and replaced by a multi-agent AI review of all 78 letters and a blind AI re-annotation of 10 (AI-to-AI agreement, not
  accuracy). The reviewers and annotators are the same model family as the labeler, so their errors are correlated and agreement
  overstates accuracy. The evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude.
- **Test:** the gold sample, 78 letters in 61 families from the 220 test letters
  (`data/manifests/gold-sample-2026-10-05.json`); gold items `TBD at gold freeze (D-016)`. Gold-free
  metrics (such as citation validity) may use all 220 test letters (D-016 item 6).
- **Dev:** 228 letters (`split-2026-10-05.json`), used for prompts, thresholds and smoke runs.
- **Guidance corpus:** frozen before evaluation and built from public sources. It was curated with
  knowledge of the letters, so it does not measure open-world discovery.
- **Datasheet:** [`docs/DATASHEET.md`](DATASHEET.md).

No test-split operation runs before the frozen gold and its git tag exist (`docs/RUNS.md`).

## 6. Training data

None. We did not train or fine-tune any model. The underlying models were trained by others on data
we cannot inspect. **Contamination caveat:** the letters are public on the web, so a model may have
seen some of them. H4 compares approved with unapproved letters as an exposure proxy only. A model
that does well on the benchmark may have memorised letters. We do not rule it out.

## 7. Quantitative analyses

**Final results: `TBD after full runs`** (H1 to H4, request coverage, audit).

| Analysis | Result |
|---|---|
| Extraction, classification, mapping on test gold | TBD after full runs |
| Citation validity, closed book versus retrieval versus oracle (H1, H3) | TBD after full runs |
| Consistency (H2) | TBD after full runs |
| Approved versus unapproved (H4) | TBD after full runs |
| T4 support, citation precision, request coverage | TBD after full runs |
| Verifier threshold and 60-plan audit agreement | TBD after full runs |
| Breakdown by category, application type, text source | TBD after full runs |

**Dev smoke runs (pipeline checks, not results).** 10 development letters, 3 trials, $0. The
reports carry the banner "DEV - not a headline result". Source: `reports/run-smoke-dev-vllm-qwen2.5-14b.md`,
`reports/run-smoke-dev-t4-vllm-qwen2.5-14b.md`; D-019 item 8. Model: `vllm-qwen2.5-14b` on one H200.

| Task | Condition | Cells | ok | format_failure | First-attempt pass |
|---|---|---|---|---|---|
| T1 | closed book | 30 | 30 | 0 | 100.0% (30/30) |
| T2 | closed book | 123 | 123 | 0 | 100.0% (123/123) |
| T2 | retrieval | 120 | 120 | 0 | 100.0% (120/120) |
| T4 | closed book | 123 | 123 | 0 | 100.0% (123/123) |
| T4 | retrieval | 120 | 120 | 0 | 98.3% (118/120; 2 repaired) |

The retrieval rows have 120 cells because one item has an empty quote after removing page furniture
and redactions, so no bundle exists. A first retrieval T4 attempt under earlier prompts had 30.6%
format failures; the prompts were then changed before any result was reported (D-019 items 1 and 8).

An earlier smoke on a local Ollama model (`reports/run-smoke-dev-ollama-crl-qwen2.5-14b-16k.md`)
had T1 29 ok and 1 format_failure of 30 (96.7% first-attempt pass); T2 147 of 147 ok in both
conditions. These numbers say the pipeline runs and parses. They say nothing about quality.

## 8. Ethical considerations

- **Misuse as advice.** A fluent, cited plan can look authoritative. Every output is a draft; a
  qualified reviewer must read the letter and the cited passages.
- **Unsupported specificity.** Models can state concrete actions the letter and guidance do not
  support. The verifier and the `model_inference` tag exist to expose this; neither guarantees it.
- **Redactions.** The system must never infer or fill redacted content. Redaction markers are
  preserved (D-012). Do not use outputs to identify what FDA redacted.
- **Third-party data.** Letters name sponsors and products. They are public, but the study did not
  have sponsors' consent. Applicant names in metadata can be individuals (D-011).
- **Prompt injection.** Letter text is untrusted input. Fixtures test letter text that tries to
  change instructions (`docs/BUILD_PLAN.md`, section 2). The defence is tested, not proven.
- **Fairness.** No people are the subject. The risk is uneven performance by sponsor type, product
  class or letter format; none of that is measured yet.
- **Compute.** Runs use university GPUs; cost is $0 in dollars and not tallied in energy.

## 9. Caveats and recommendations

- Support by MiniCheck is not correctness. Its threshold is fitted on a small human-labelled set;
  the audit only validates it (D-019 X1).
- Closed-book T4 is a reference condition, and its citations count as fabricated (D-019 C-1).
- Request-coverage numbers are a lower bound: the prompt does not tell the model to cover every request (D-019 C-2).
- The pilot is not byte-reproducible across Ollama builds or hardware, even with the same digest
  and seed (`README.md`). Each record stores digest, server version and code commit.
- Guidance catalogs are current-only; older cited guidance may be `unverifiable`, not wrong (D-003, D-014).
- Results depend on one letter snapshot, one corpus version and a handful of open-weight models.
  Do not extend them to other models or later letters without a new run.
- The BUILD_PLAN "no claim of expert-validated correctness" rule holds. The test labels are **AI-only silver labels
  (D-024, D-024a)**: Claude's suggestions after an AI-only review, not human or expert gold. D-024 planned for two non-experts
  to check 10 of the 78 letters; D-024a dropped that check, and `reports/silver-check.md` is AI-to-AI agreement, not
  validation. Every score is agreement with AI-only silver labels, not accuracy. The labels may favour LLM-style
  segmentation, which could favour some evaluated models over others, and no Claude model is evaluated (D-023 item 6).
- **AI-only labels: no human validation (D-024 amendment).** The non-expert human check was dropped (D-024a); the labels were
  reviewed only by AI agents of the labeler's own model family, whose errors are correlated with the labeler's, so agreement
  figures overstate accuracy. The evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude.
- The AI check is not independent of the labels: 7 of the 10 check letters had already been corrected by same-family review
  agents, and the blind annotators shared the labeler's codebook, output format and model family. They agree with each other
  more than with silver and each found deficiencies silver lacks, which points to a recall gap in silver (`docs/DATASHEET.md`,
  "Limits of the AI check").
