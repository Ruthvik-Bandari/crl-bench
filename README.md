# CRL-Bench

[![CI](https://github.com/Ruthvik-Bandari/crl-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Ruthvik-Bandari/crl-bench/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Data: openFDA](https://img.shields.io/badge/data-openFDA-0b7285.svg)

**A citation-grounded benchmark for AI models reading FDA Complete Response Letters (CRLs).**

When FDA cannot approve a drug or biologic application, it sends a Complete Response Letter
listing every deficiency the sponsor must resolve. FDA now publishes these letters through
openFDA. CRL-Bench tests whether language models can read them the way a regulatory reviewer
would, and checks every answer in code.

> Outputs are drafts for qualified regulatory reviewers, not regulatory advice.

## Tasks

| Task | The model must | Scored by |
|---|---|---|
| **T1 Extract** | Find each deficiency and quote the explicit FDA requests in it | Span-matched precision, recall, F1 against the answer key |
| **T2 Classify** | Assign one of 11 review disciplines (CMC, clinical safety, facility, labeling, ...) | Accuracy, macro-F1, calibration (ECE) |
| **T3 Cite** | Name the governing FDA guidance, ICH guideline or 21 CFR section | Hit@1 and Hit@3; citations to nonexistent documents are counted |
| **T4 Plan** | Draft a remediation plan where every action cites a retrieved passage | Request coverage; a verifier flags actions the cited passage does not support |

T2 to T4 run closed-book and with retrieved guidance passages, so the benchmark also measures
how well a model uses sources.

## Architecture

```mermaid
flowchart LR
  subgraph Data
    A[openFDA CRL snapshot<br/>448 letters] --> B[Extraction<br/>pypdfium2 + Tesseract OCR<br/>FOIA redactions preserved]
    C[FDA guidance, ICH, eCFR<br/>catalogs] --> D[Corpus v2<br/>1,717 documents<br/>64,119 chunks]
  end
  D --> E[Retrieval<br/>BM25 + BGE-M3 dense<br/>hybrid RRF, point-in-time CFR]
  B --> F[Runner<br/>pinned prompts, seeds, schemas<br/>content-addressed cache]
  E --> F
  M[Models<br/>vLLM, Ollama, hosted APIs] <--> F
  F --> G[Checks<br/>JSON schema, citation resolver,<br/>support verifier]
  G --> H[Scoring vs frozen answer key<br/>family-cluster bootstrap CIs]
  H --> I[Reports and demo]
```

- **Reproducible by construction:** every model answer is cached with its model version, prompt
  hash and schema hash, so scores replay without calling a model. Paid APIs need an explicit flag
  and a budget cap.
- **Leakage controls:** letters are split by application family (172 dev, 163 test families),
  and the test split stays locked until its answer key is frozen and tagged.
- **Tested:** `make verify` runs ruff, strict mypy, a schema-drift check and the unit and
  golden-record tests (1,603 passing at release).

## Early results (development letters)

Four models on the 5 development letters (33 deficiencies, 3 trials each). These are early
numbers: the answer key was drafted with AI assistance and is under expert review, and
intervals are wide with 5 letters.

| Measure | Claude Sonnet 5.5 | Qwen 2.5 14B (Ollama) | Qwen 2.5 14B (vLLM) | Mistral Small 24B (vLLM) |
|---|---|---|---|---|
| T1 F1 | 0.372 | 0.181 | 0.137 | 0.277 |
| T1 recall | 0.242 | 0.162 | 0.111 | 0.242 |
| T2 accuracy, closed-book | 0.939 | 0.879 | 0.909 | 0.566 |
| T2 accuracy, with passages | 0.939 | 0.960 | 0.949 | 0.919 |
| T3 Hit@3, closed-book | 0.145 | 0.087 | 0.087 | 0.029 |
| T3 Hit@3, with passages | 0.797 | 0.159 | 0.217 | 0.377 |
| Answers in the required format | 100% | 99.8% | 100% | 91.0% |

Source reports: [`reports/exploratory/`](reports/exploratory/). Mistral's closed-book T2 score
reflects answers that broke the required format (37 of 99), which count as wrong.

## Answer key availability

The development answer key (`data/gold/v1/gold-v1-dev.jsonl`) is public so the demo and scoring
run end to end. The **test answer key is withheld** to keep it out of model training data; its
SHA-256 is recorded in `data/gold/v1/gold-v1.meta.json` so results can be verified. Researchers
who want to score a model on the test split can open an issue.

## Quickstart
Requires [uv](https://docs.astral.sh/uv/), Python 3.12, and Tesseract (`brew install tesseract` / `apt-get install tesseract-ocr`).

```bash
git clone https://github.com/Ruthvik-Bandari/crl-bench.git && cd crl-bench
make setup     # locked env + pre-commit hooks
make verify    # lint, strict types, schema drift, tests (what CI runs)
uv run crl-bench --help
uv run crl-bench ingest openfda   # snapshot the openFDA CRL export (text stays out of git)
uv run crl-bench ingest pdfs      # snapshot the openFDA CRL PDF archives
uv run crl-bench extract pages    # per-page text from PDFs, OCR where needed
uv run crl-bench extract letters  # canonical letter text, quality manifest and report
uv run crl-bench catalog fda-guidance  # freeze FDA's current-only guidance catalog
uv run crl-bench catalog cfr           # eCFR point-in-time existence of the cited CFR sections
uv run crl-bench catalog ich           # verified ICH guideline catalog (metadata and hashes only)
uv run crl-bench references letters    # resolve every citation in every letter; write the inventory and report
uv run crl-bench pilot --model ollama-crl-qwen2.5-14b-16k   # Week-1 pilot (needs Ollama; see below)
uv run crl-bench corpus fetch          # retrieval corpus sources, sha-pinned (about 38 min, 399 MB)
uv run crl-bench corpus build          # chunk offline (about 35 s) and freeze the manifests
uv run crl-bench corpus verify         # re-hash local chunk text against the committed manifest
uv run --extra dense crl-bench retrieval index   # BGE-M3 embeddings (about 38 min on Apple-silicon MPS)
# maintainer only, after dev gold exists (it reads dev letters and gold; Anish does not run it)
uv run crl-bench retrieval eval --retrievers bm25 --letters pilot --out /tmp/retrieval-m1-bm25.md
```

The retrieval corpus, indexes and the Anish runbook are in [`docs/RETRIEVAL.md`](docs/RETRIEVAL.md);
the decisions are D-017 in [`protocols/decisions.md`](protocols/decisions.md).

## Reproducibility

### Docker (CPU only, no data, no secrets)

```bash
docker build -t crl-bench:dev .
docker run --rm crl-bench:dev                  # crl-bench --help
docker run --rm crl-bench:dev make verify      # lint, strict types, schema drift, tests (offline)
```

Build from a git clone, not a `git archive` export: the code-sha and `git check-ignore` tests need `.git`.
The image has no Tesseract, no torch and no letter text, and runs as a non-root user. For the dense
or verifier extras, run `uv sync --locked --extra dense` (or `--extra verify`) in a derived image;
for OCR, add `tesseract-ocr` with apt. Mount data and runs as volumes
(`-v "$PWD/data:/app/data" -v "$PWD/runs:/app/runs"`, with `--user "$(id -u)"` if permissions differ).
Never pass API keys at build time. The datasheet is [`docs/DATASHEET.md`](docs/DATASHEET.md) and the
model card [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Ideas beyond the course scope are in
[`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md).
`make verify` and the citation resolver (`load_catalogs` + `resolve_all`, with a `resolve_text`
fallback for bare titles, which PR 4 scores model output with) work on a clean clone: they read only committed files (`data/manifests/`,
`data/catalogs/`, including the eCFR history in `data/catalogs/ecfr/`) and never touch the network.
The git-ignored `data/raw/` and `data/interim/` are rebuilt from upstream. Like `data/`, the git-ignored `runs/` (response cache, per-writer cost ledger) is relative to the working directory, so run commands from the repo root.

| command | clean clone | needs network | needs `data/interim` letters (PR 2 pipeline) |
| --- | --- | --- | --- |
| `make verify`, `crl-bench schemas check` | works offline | no | no |
| `load_catalogs` / `resolve_text` / `resolve_all` | works offline | no | no |
| `references letters` | no (needs the letters) | no | yes |
| `ingest openfda`, `ingest pdfs` | no | yes (openFDA archives) | no |
| `extract pages`, `extract letters` | no (needs `data/raw` PDFs and Tesseract) | no | produces them |
| `catalog fda-guidance` | needs network | yes (reuses `data/raw` if its sha matches) | no |
| `catalog ich` | needs network | yes (ICH PDFs; reuses `data/raw` if its sha matches) | yes |
| `catalog cfr` | needs network | yes (eCFR; reuses `data/raw/ecfr` if cached) | yes |
| `pilot` | no (needs Ollama, the same model digest and PR 2 `data/interim`); `make verify` works on a clean clone | no (local Ollama only) | yes |

### Retrieval corpus and indexes (PR 6)

Corpus text, chunk text, embeddings and the raw downloads are git-ignored; a clean clone rebuilds
them from upstream. Committed: text-free manifests, `data/manifests/corpus-v1.meta.json`, the dense
index meta, and (the one text exception, US-Government public domain) the OCR text of 23 scanned FDA
guidance PDFs in `data/corpus-inputs/`.

| command | clean clone | needs network | needs extra | cost on an M4 Pro (measured) |
| --- | --- | --- | --- | --- |
| `corpus fetch` | no | yes (www.fda.gov, www.ecfr.gov; ICH reused from `data/raw` if its sha matches) | no | about 38 min, 399 MB, 1,580 requests; a rerun makes 0 |
| `corpus build`, `corpus verify` | after fetch | no | no (no Tesseract: OCR text is committed) | build about 35 s, verify about 2 s |
| `retrieval index` | after build | first run only (2.3 GB model, pinned revision and sha) | `[dense]` | about 38 min on MPS; CPU-only not measured (expect 1 to 2 h); HPC GPU not measured |
| `retrieval index --check-sample N` | after build + embeddings | model on first use | `[dense]` | not timed |
| `retrieval eval --retrievers bm25` | after build + dev gold | no | no | BM25 built at load, about 5 s |
| `retrieval eval` (dense, hybrid) | after index or published embeddings | no | `[dense]` (query encoding) | not timed |
| `retrieval contexts --matrix <name>` (PR 7) | after build (+ embeddings for hybrid/dense; BM25 needs none) | no | `[dense]` for dense/hybrid | smoke: 49 `#d` items in about 15 s (hybrid) |

`retrieval eval` without dev gold prints `M1: NOT EVALUATED` and exits 0. `retrieval contexts` (PR 7, D-018) freezes the
per-item passages a run uses (see "Full runs" below). Install the extra with
`uv sync --locked --extra dense`; `make verify` and CI run without it. A pilot re-run is not byte-reproducible across Ollama/llama.cpp builds or hardware, even with the
same model digest and seed; each run record stores the full digest, the server version and the
code commit so a difference can be traced. A warm-cache re-render is byte-identical.

Upstream sources drift (FDA's guidance list changes, eCFR gets amended), and every catalog is
frozen by a sha256 in its `.meta.json`. Re-fetching a catalog can therefore fail its frozen-sha
check **by design**: the command stops before writing anything, and the fix is a deliberate
re-freeze (delete the meta, rebuild, review the changed rows, record it in `protocols/decisions.md`),
never an overwrite. A missing input prints one line naming the command that produces it.

## Running models (trials, seeds, pinning)

- Trials are independent samples: the effective seed is `params.seed + trial_id`, recorded in the
  run key and sent with each request. Configs need `temperature > 0` and a seed for `trials > 1`
  (`run_batch` refuses otherwise).
- HPC / local Ollama: start the server with `OLLAMA_NUM_PARALLEL=1` so seeded sampling is
  reproducible.
- A model version must be pinned (`name@sha256:...` from the digest probe, or an explicit
  `revision`; hosted models need `revision`) before any call. Version resolution happens before the cache lookup, so resuming with the server down
  yields `error` records rather than cache hits; errors are not cached and are retried on resume.

## Pilot (local model, $0)

The Week-1 pilot runs T1 on 10 letters (5 per archive, seed 20261010) and closed-book T2+T3 on
every extracted deficiency, then writes a text-free report (`reports/pilot-<model>.md`) and the
selection (`data/manifests/pilot-selection-<export>.json`).

```bash
ollama pull qwen2.5:14b
# Ollama's OpenAI endpoint silently truncates prompts to the model's default num_ctx, so run
# the pilot on a derived 16k-context model (the Modelfile is committed):
ollama create crl-qwen2.5-14b-16k -f configs/ollama/crl-qwen2.5-14b-16k.Modelfile
ollama list    # verify: qwen2.5:14b is 7cdf5a0187d5, crl-qwen2.5-14b-16k is dce32098f420
OLLAMA_NUM_PARALLEL=1 ollama serve        # one request at a time keeps seeded sampling reproducible
uv run crl-bench pilot --model ollama-crl-qwen2.5-14b-16k   # resumes from runs/ if interrupted
uv run crl-bench pilot export-template     # annotation/pilot-gold-template.csv for hand-segmentation
```

Closed-book references are scored with `resolve_all` (with a `resolve_text` fallback for bare
titles); guidance titles absent from the current-only catalog are reported as `unverifiable`, and
`annotation/pilot-reference-audit.csv` is the sheet for classifying them by hand (that name is
the default model's; any other `--model` writes `annotation/pilot-reference-audit-<model>.csv`, so
it never overwrites another model's labels, and a re-run that cannot match a labelled row refuses). The T1 prompt is
selectable (`--t1-prompt t1_extraction.v1`; default v2); v1 and v2 reports sit side by side.

Re-running with a warm cache makes no model calls and rewrites a byte-identical report. Score
cached runs against frozen gold with `crl-bench score --gold v1 --split test --model <alias> --out
reports/score-<tag>.md` (see `annotation/README.md` section 6; T1 uses `t1_match`: quotes are
located in the letter, matched one-to-one by character IoU >= 0.5 with a 3x length bound each way,
page furniture ignored, per codebook E4). `crl-bench run` (below) runs T1 and the T2/T3 items for a
named matrix. Tests that call
a real model carry `@pytest.mark.live` and run only with `CRL_BENCH_LIVE=1`.

### Reproduce the pilot tables on a clean clone (no Ollama, no letter text)

Every pilot run writes a text-free scored fixture next to its report:
`data/fixtures/pilot-scored-<model>-t1v<N>.jsonl` (one row per run record: the run key fields,
status, confidence, categories, abstain flag, the T1 quote tier, flags and character offsets,
and the reference rows with `raw` cut to 120 characters; no letter text, no quotes, no model
prose). Both fixtures are committed. A clean clone recomputes every table with:

```bash
uv sync --locked
uv run crl-bench pilot report-from-fixture \
    data/fixtures/pilot-scored-ollama-crl-qwen2.5-14b-16k-t1v2.jsonl \
    | diff - reports/pilot-ollama-crl-qwen2.5-14b-16k-t1v2.md      # no output: byte-identical
```

`tests/unit/test_pilot_scored.py` runs this against both committed fixtures in CI. With the raw
cache and letter text in place, `crl-bench pilot --offline [--t1-prompt ...]` renders the same
report and rewrites the fixture from cached records alone (model_version comes from the records,
no provider is contacted; it refuses and names the missing items if the cache is incomplete).
`crl-bench runs missing --pilot data/manifests/pilot-selection-<export>.json --model <alias>
[--t1-prompt ...]` lists expected (item, trial) runs with no usable cached record, counts them by
reason (`absent`, `error`) and writes `runs/missing-<model>-t1vN.csv` (git-ignored). The raw cache
is not in git; see "Publishing the raw cache" in [`docs/HPC.md`](docs/HPC.md).

### Full runs (PR 7, D-018, [`docs/RUNS.md`](docs/RUNS.md))

A run is a named matrix in `configs/runs.yaml` (`smoke-dev`, `dev`, `test`). Nothing below touches the
network except a model call, and nothing runs on the test split before the gold is frozen and tagged.

```bash
uv run crl-bench run --matrix smoke-dev --dry-run          # plan only: no network, no provider; works on a clean clone
uv run crl-bench retrieval contexts --matrix smoke-dev --condition retrieval   # freeze the passages (BM25/hybrid)
uv run crl-bench run --matrix smoke-dev                    # run (local Ollama); resumes from runs/cache
uv run crl-bench run --matrix smoke-dev --offline          # re-render the report from the cache: 0 calls (refuses an incomplete cache)
uv run crl-bench score --split dev --dev-gold <file> --model <alias> --out reports/score-dev-<alias>.md
uv run crl-bench score baseline --split dev --dev-gold <file> --out reports/baselines-v1-dev.md
uv run crl-bench score gold-free --gold v1 --model <alias> --out runs/reports/gold-free-<alias>.md   # test gate
```

A billed model is refused unless `--allow-paid` and `--budget-usd` are given and its key and prices
are set. The smoke on the 10 dev pilot letters (3 trials, the 16k Ollama model, $0) is recorded in
D-018; its text-free report is `reports/run-smoke-dev-ollama-crl-qwen2.5-14b-16k.md`. The same smoke and the
T4 smoke on Explorer H200 with vLLM (`--models vllm-qwen2.5-14b`, see [`docs/HPC.md`](docs/HPC.md)) are recorded in
D-019 item 8: `reports/run-smoke-dev-vllm-qwen2.5-14b.md` and `reports/run-smoke-dev-t4-vllm-qwen2.5-14b.md`. The golden-file
regression (`tests/fixtures/golden/`, synthetic letters, recorded responses) runs in `make verify`.

### T4 remediation plans, the verifier and the audit (PR 8, D-019, [`docs/VERIFIER.md`](docs/VERIFIER.md))

```bash
uv run crl-bench run --matrix smoke-dev-t4 --dry-run     # T4 cells: closed-book and retrieval, #d items after T1 trial 0
uv run crl-bench verify pin                              # the pinned verifier: model, revision, weights sha256, size (no download)
uv sync --extra verify                                   # torch + transformers for MiniCheck; CI never installs it
uv run crl-bench verify run --matrix smoke-dev-t4        # counts only
uv run crl-bench score remediation --matrix smoke-dev-t4 --model <alias>   # PROVISIONAL threshold until the dev set is labelled
```

T4 plans are scored without gold plans: schema health, structure, citation validity, request coverage (exploratory, D-010) and, with the
verifier, the share of supported steps and citation precision. The verifier threshold is fitted on a human-labelled dev set
(`verify devset`, `verify threshold`) and only validated by the 60-plan audit (`audit`), which needs the frozen test gold.

### T2/T3 item ids

T2+T3 items are one per deficiency: `<letter_id>#d<idx>` for deficiencies the model segmented
(T1 output, 1-based in model order) and `<letter_id>#g<idx>` for frozen gold deficiencies (the
gold-input condition, 1-based in gold order; `crl_bench.runs.runner.gold_items`). Both get the
same item fields (`deficiency_text` = the quote), and the two namespaces never overlap. (The
annotation and adjudication files use `<letter_id>#d<idx>` for gold items; those are annotation
ids, not run item ids.)

Full open-weight runs on the university cluster use vLLM through SLURM:
[`docs/HPC.md`](docs/HPC.md) and `scripts/slurm/vllm_serve_and_run.sbatch`.

## Demo

Replay one letter's cached pipeline outputs: each deficiency with its quote and page/offset, its
category, and its remediation plan, every citation resolved to its guidance `doc#section` (with the
chunk text when `data/corpus` exists locally, else "text not available locally"). Read-only: no
model call, no network. Only dev letters are shown; any other letter is refused until the git tag
`gold-v1` exists.

```bash
# markdown to stdout, or a self-contained HTML page (inline CSS, all text escaped)
uv run crl-bench demo show <letter_id> --model vllm-qwen2.5-14b
uv run crl-bench demo show <letter_id> --model vllm-qwen2.5-14b --html --out demo.html
# defaults: --matrix smoke-dev --matrix smoke-dev-t4, --condition retrieval, --trial 0

# thin read-only API on 127.0.0.1 (optional extra): /health, /letters, /letters/{id}, /letters/{id}/view
uv run --extra api crl-bench demo serve --port 8765 --model vllm-qwen2.5-14b
curl -s localhost:8765/letters
```

Point `--runs-dir`, `--manifest-dir`, `--interim-dir`, `--corpus-dir` and `--contexts-dir` at another
checkout's data when the cache lives there. The API has no authentication: keep it local.

## Layout
```
src/crl_bench/   schemas (source of truth), hashing, CLI; verification/ (claims, MiniCheck, dev set), evaluation/ (scorers, audit)
schemas/         generated JSON schemas for LLM outputs (CI checks for drift)
protocols/       annotation + evaluation protocols, dated decision log
prompts/         versioned prompt templates (hash stored on every output)
configs/         model, condition, retrieval configs
data/manifests/  provenance (sha256, URL, dates). Raw documents never go in git
tests/           unit, integration, recorded fixtures (no network in CI)
```

## Contributing
Branch from `main` (`feat/…`, `fix/…`, `exp/…`), open a PR with the template, and keep
`make verify` green. Changes that affect annotation, metrics, data, or hypotheses need an
entry in `protocols/decisions.md`.

## Data and licensing
FDA documents are U.S. government works. ICH guidelines are **not** redistributed: this
repo ships download scripts and hashes only. The one text exception is the OCR text of 23 scanned FDA
guidance PDFs under `data/corpus-inputs/` (public domain, 17 U.S.C. §105; D-017 item 2).

Code is licensed under [Apache-2.0](LICENSE).

Letter text and FDA guidance are U.S. government works in the public domain. The development
answer key is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Copyright 2026 Ruthvik Nath Bandari. See [NOTICE](NOTICE).

## Citation

If you use CRL-Bench, please cite it with the metadata in [`CITATION.cff`](CITATION.cff).

## Authors

Ruthvik Nath Bandari (design and implementation) and Anish Indurthy (verification and
annotation), Northeastern University.
