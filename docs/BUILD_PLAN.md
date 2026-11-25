# CRL-Bench: Build Plan

**Repo:** `crl-bench` · **Python package:** `crl_bench` · **Research artifact:** CRL-Bench
**Team:** Ruthvik (all implementation and fixes) · Anish (PR verification, 2nd annotator, 2nd auditor, clean-clone reproduction)
**Source:** `Gen-AI Report-1.pdf` (proposal, 2026-09-25), plus a 2-round Claude Opus 5.5 vs GPT-6 Astra debate (`debate/`).

---

## 1. What the debate settled

| Topic | Decision | Why |
|---|---|---|
| Name | `crl-bench` now, no product brand yet | Matches the graded proposal and the future paper. Branding is worth nothing until a buyer exists. |
| Anish's role | **Scheduled** 2nd annotator (20% of letters, full letters, blind) + 2nd auditor, not just a PR reviewer | Without him, kappa and audit agreement are impossible and the gold set has no credibility. |
| Agreement | Report 3 separately: extraction (span/boundary), classification (kappa on matched items), guidance (doc/section overlap) | Kappa alone doesn't show that annotators found the *same* deficiencies. |
| Storage | **No DB server.** `bm25s` (real BM25) + BGE-M3 vectors in NumPy (exact search) saved as versioned artifacts. Parquet/JSONL for runs. `Retriever` protocol so Postgres/pgvector can be added later. | ~10-30k chunks. Anish has to reproduce on his laptop. Postgres FTS ≠ BM25. |
| Cache | Content-addressed, key includes **`trial_id`** | Otherwise the 3 repeated samples collapse into 1. |
| Verifier | MiniCheck only. LettuceDetect → stretch. Threshold tuned on a dev set **disjoint** from the final audit | Avoids leaking the audit into the threshold. |
| Output schema | Finding → explicit FDA request(s) → supporting passages → proposed action → assumptions → missing information → status (`supported` / `requires_sponsor_info` / `requires_agency_clarification` / `abstain`). **Drop the forced 3-7 steps.** | A fixed step count encourages padding. Separates what FDA asked from what the model inferred. |
| Citation states | `resolved` / `ambiguous` / `unresolved` / `verified_invalid` | A missing catalog match is not proof of a hallucination. |
| H1 | Report identifier validity separately from relevance and support | RAG mechanically picks valid IDs, so H1 partly measures the output constraint. |
| H2 | Reframe as per-item disagreement vs. accuracy | pass^3 < pass@1 follows from arithmetic (p=0.8 → 0.512). |
| H3 oracle | Match passage count, token budget, distractors, ordering | Otherwise the oracle gain could just come from how the passages are presented. |
| H4 | Call it an *exposure proxy*, not a contamination test | Approved and unapproved letters differ in content. |
| Splits/bootstrap | By **application family** (resubmissions and duplicates stay together) | Related letters leak across splits. |
| Proposal drift | Keep T1-T4 / H1-H4 IDs. Dated amendments in `protocols/decisions.md`. **Freeze amendments before seeing eval results.** Later changes = exploratory | Honest, and reviewers can trace every change. |
| Corpus | Freeze before evaluation. State that it was curated from the test letters | It doesn't estimate open-world discovery. |

**Headline research hypothesis (new, the publishable angle):**
> *Even with gold evidence, citation-supported remediation plans omit explicit FDA requests.*

Annotate atomic FDA requests from each letter. Score **coverage**, **support**, and **unsupported specificity** separately. Compare RAG vs. oracle on matched deficiencies, plus a request-checklist intervention on a frozen subset. This splits retrieval failure from generation omission. Don't assume the gap exists; measure it.

---

## 2. Engineering standard ("production-grade" = engineering quality, not enterprise features)

**In scope:** strict typing, invariant tests, offline CI, reproducible artifacts, structured logging, typed errors, resumable jobs, cost ledger, prompt-injection defenses (letter text is untrusted input).
**Out of scope:** auth, multi-tenancy, SSO, SOC 2, handling private submissions.

### Stack
- Python 3.12, `uv`, a single package (no workspace)
- Pydantic v2 = single source of truth. Every LLM JSON schema is generated from these models.
- PyMuPDF + OCRmyPDF. Keep **page coordinates, raw text, normalized text, redaction spans**. Offsets must survive cleaning.
- `bm25s`, BGE-M3 (sentence-transformers; FlagEmbedding not used, D-017), `bge-reranker-v2-m3`
- Providers: a thin in-house `Provider` protocol over the official SDKs + vLLM's OpenAI-compatible endpoint. Keeps provider-specific usage, errors, metadata. No LiteLLM.
- Inspect AI: **1-day spike in Week 3**, adopted only if it saves work
- Typer CLI first. A thin FastAPI only after the pipeline is stable (Week 7+).
- Label Studio, after a pilot that round-trips PDF spans
- pandas/NumPy/SciPy for analysis. DuckDB is optional.
- Docker as primary, Apptainer wrapper only for the cluster

### CI gates (GitHub Actions, no network)
1. `ruff check` + `ruff format --check`
2. `mypy --strict src/`
3. `pytest`: priority tests, not a coverage number:
   - citation resolution (every cited ID → exact doc#section#chunk)
   - quote → source offset round-trip (Hypothesis property test)
   - redaction markers preserved, never filled
   - trial isolation in the cache, resume without overwriting
   - retry/timeout/schema-repair paths, with mocked transport. Provider *parsing* and usage accounting still tested.
   - scorer correctness on hand-computed fixtures
   - prompt-injection fixtures (letter text trying to change instructions)
4. Golden-file regression on 3 fixture letters with recorded model responses
5. Schema-drift check (committed JSON schemas == generated)

---

## 3. Repo layout

```text
crl-bench/
  pyproject.toml  uv.lock  Dockerfile  Makefile  README.md
  src/crl_bench/
    schemas.py            # Pydantic: Letter, Page, Span, Finding, FdaRequest, Passage, Citation, Plan, RunRecord
    ingest/               # download (openFDA), hash, extract, OCR fallback, clean, pre-segment
    annotation/           # Label Studio config, import/export, agreement metrics
    corpus/               # guidance fetch (FDA/ICH/eCFR), section chunking, manifests
    retrieval/            # Retriever protocol, bm25s, dense, hybrid+rerank
    providers/            # Provider protocol, openai/anthropic/google/vllm, cache, cost ledger
    pipeline/             # T1 extract, T2+T3 classify+map, T4 plan; stage artifacts
    verification/         # claims splitter, Verifier protocol + FakeVerifier, score cache (support.py), MiniCheck adapter (extra),
                          # dev set (devset*.py); the 60-plan audit is in evaluation/audit*.py (PR 8, D-019)
    evaluation/           # metrics, bootstrap (family-level), calibration, exposure probes
    cli.py  api.py
  prompts/                # versioned templates; content hash stored on every output
  configs/                # models.yaml, conditions.yaml, retrieval.yaml
  protocols/              # annotation.md, evaluation.md, decisions.md (dated amendments)
  data/manifests/         # sha256 + source URL + pub date + download date (raw docs NOT in git)
  tests/{unit,integration,fixtures}/
  scripts/                # download, build index, run matrix
  reports/
  .github/workflows/ci.yml
```

---

## 4. Eight-week plan

Start date: Wed 2026-10-07. **Check this against the real Module 7 deadline.**

| Wk | Ruthvik (build) | Anish (verify) | Exit gate |
|---|---|---|---|
| 1 | Repo + CI skeleton, schemas, openFDA download + hashing, extraction with provenance, 10-letter pilot, 1 hosted + 1 open-model smoke run, **prove GPU access** | Clean-clone setup works. Blind-annotate pilot letters. Check extracted text against PDF pages | M0: ≥8/10 letters usable. Measured annotation time and cost per call |
| 2 | Annotation guidelines v1 (incl. atomic FDA requests), taxonomy, family-level splits, scoring spec, guidance corpus + BM25/dense index. **Freeze protocol** | Blind pilot annotation, disagreement log | M1: pilot kappa ≥0.5, gold passage in top-8 for ≥8/10 queries |
| 3 | Main annotation. Providers + trial-aware cache + resumable runner. Inspect AI spike. End-to-end smoke | Independent annotation of assigned letters + PR checks | ~100 gold deficiencies, pipeline runs E2E |
| 4 | Finish annotation, adjudicate, **freeze gold + corpus**, keyword and embedding baselines | Finish double annotation, verify manifests and split integrity | M2: ≥150 items, kappa ≥0.6, or declare the fallback |
| 5 | Pin model versions, open-weight runs (vLLM/SLURM), start hosted runs, verifier dev set | Re-run selected jobs, check trial independence and missing outputs | Results pass integrity checks |
| 6 | Finish runs, **lock verifier threshold**, exposure probes if time allows | Blind final audit (randomized, model identity hidden) + overlap set | M3: matrix complete, parse failures <5% |
| 7 | Metrics, paired tests on H1-H4 + headline, family-level bootstrap CIs, error coding (~100), CLI demo, thin API | Recompute numbers, trace sample claims back to evidence | Tables reproducible from stored outputs |
| 8 | Report, datasheet, model card, slides, release | **Clean-clone reproduction on his laptop** | M4: definition of done |

**Fallback order:** UI → LettuceDetect → multi-turn → elaborate probes → model count → dataset size. **Never cut the oracle condition.** Get instructor sign-off on scope changes.

**Parallel business track (≈1 hr/week):** 5-10 interviews with regulatory consultancies and RA professionals (Northeastern RA program, RAPS). Ask them to walk through their last CRL, the reviewer hours it took, the tools they use, and who approves purchases.

---

## 5. PR workflow

- Branches `feat/…`, `fix/…`, `exp/…`. Squash-merge to protected `main`. CI must be green.
- PR template: **what changed · evidence · repro command · protocol impact (yes/no)**.
- Anish checks out the branch, runs `make verify` (lint + types + tests + fixture pipeline), and reports bugs as issues with input ID, expected vs. actual, and command.
- Ruthvik fixes. Anish re-checks before approving. Small PRs (<400 lines), reviewed daily so they don't pile up.
- Gold-label changes are versioned commits with a reason. Model outputs never silently drive label fixes.
- Notebooks are exploration only. Scoring lives in `src/`.

## 6. Definition of done

- A clean clone recomputes every reported table from released artifacts.
- Every result records snapshot, code SHA, prompt hash, model version, trial_id, retrieval config, verifier version.
- Every citation resolves to an exact location. Every quote maps back to source offsets.
- Interrupted runs resume without collapsing trials or overwriting.
- The report includes agreement, exclusions, missing runs, refusals, format failures, and CIs.
- No claim of expert-validated correctness beyond the review actually done.

## 7. Market: honest status

There's a plausible workflow problem, but the market is **not demonstrated**. The most credible first buyer is a **regulatory consultancy** that handles many clients' agency feedback. A single sponsor with one CRL won't use it often. The wedge: *agency feedback → reviewable issue-and-evidence matrix with source links, missing-info flags, owner routing, and a draft response outline.* Pricing to test, not assume: a $2-5k fixed pilot, then $500-1.5k per reviewer per month. The real value later needs private submission data, which brings security and compliance work that is out of scope here. The research result and a paid pilot are separate gates; don't treat either as evidence for the other.
