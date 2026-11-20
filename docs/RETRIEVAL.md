# Retrieval runbook (PR 6)

How to rebuild and check the retrieval corpus and indexes on a laptop. The decisions behind every
number are D-017 in [`protocols/decisions.md`](../protocols/decisions.md). Every command below is
checked against `crl-bench <command> --help`. Costs are marked **measured** (Apple M4 Pro, 24 GB,
macOS; sources in D-017 item 12) or **not measured**.

## What is committed and what you rebuild

| committed (text-free) | rebuilt locally (git-ignored) |
|---|---|
| `data/manifests/corpus-sources-v1.*` (1,716 source rows: URL and sha256 of every PDF or eCFR section) | `data/raw/` (PDFs, eCFR XML; 399 MB) |
| `data/manifests/corpus-v1.docs.jsonl`, `corpus-v1.chunks.jsonl.gz`, `corpus-v1.meta.json` (ids, offsets, shas, no text) | `data/corpus/v1/` (document and chunk text) |
| `data/manifests/index-dense-v1-5617a9f6.meta.json` (model, revision, weight sha, embedding sha) | `data/indexes/v1/dense-bge-m3-5617a9f6/embeddings.npy` (255.9 MB) |
| `data/catalogs/ich-dates.yaml`, `ich-chains.yaml`, `configs/retrieval.yaml` | BM25 state (none: built in memory at load, about 5 s) |
| `data/corpus-inputs/ocr-v1/` (OCR text of 23 scanned FDA guidance PDFs, public domain) | |

## Steps and costs

### 1. Environment
```bash
uv sync --locked          # core install: no torch, no model. Minutes.
make verify               # lint, strict types, schema drift, tests (what CI runs)
```
`make verify` works without the dense extra and without any network.

### 2. Fetch the sources (network)
```bash
uv run crl-bench corpus fetch
```
- **Measured:** 37 min 41 s, 1,580 requests, about 395 MB (the manifest records 398,928,481 bytes), with 123 files already cached.
  Pacing is 1.0 s between FDA/ICH requests and 0.5 s for eCFR. It is resumable: rerun after an interruption and it continues.
  A rerun with everything present makes 0 requests.
- It prints the three known gaps: two guidance whose URL serves a non-PDF body and Diversity Action Plans, which has no PDF.
- It stops, writing nothing, if an upstream file no longer matches its pinned sha256 (exit 1) or on a retryable failure (429, 5xx, network; exit 2, rerun).
  A changed upstream file is a deliberate re-freeze (`--refreeze`, then review and a decision-log entry), never an overwrite.
- ICH PDFs in `data/raw/ich/` from the PR 3 catalog are reused when their sha matches.

### 3. Build and verify the corpus (offline)
```bash
uv run crl-bench corpus build
uv run crl-bench corpus verify
```
- **Measured:** build 34.5 s with no Tesseract on PATH (the OCR text for the 23 scanned PDFs is committed); verify about 2 s.
- `corpus verify` must print `clean: 1713 documents, 63760 chunks match`. Any mismatch means your PDF text differs from the frozen one
  (most likely another pypdfium2 wheel: use the locked environment). `corpus build` also refuses a rebuild that drifts from the committed manifest.
- `uv run crl-bench corpus ocr` lists the scanned PDFs; `--refresh` re-runs Tesseract and rewrites the committed OCR text. You never need it.

### 4. BM25 evaluation (offline, no extra)
```bash
uv run crl-bench retrieval eval --retrievers bm25 --letters pilot --out /tmp/retrieval-m1-bm25.md
```
- BM25 builds at load (**measured**: 3.2 s store load and 4.4 s index; the whole command ran in under 1 s when there is no dev gold).
- With no dev gold it prints `M1: NOT EVALUATED (no dev gold for 10 pilot letters)` and exits 0. A given but missing gold path is an error.
  With dev gold, use `--gold v1` (frozen dev split) or `--dev-gold annotation/gold/dev.jsonl`. There is no split option and test gold is never read.
- Without `--out` the report is written to `reports/retrieval-m1-v1.md` (`reports/retrieval-silver-v1.md` with `--silver`), which are committed files; point `--out` at a scratch path as above.

### 5. Dense index: option A, recompute (needs the extra)
```bash
uv sync --locked --extra dense                    # adds torch, transformers, sentence-transformers
uv run crl-bench retrieval index                  # --device auto|cpu|mps|cuda
```
- Downloads BGE-M3 (`pytorch_model.bin`, 2.3 GB) at the pinned revision and refuses unless its sha256 equals the one in `configs/retrieval.yaml`.
- Embeds the 62,476 indexable chunks. **Measured:** 41.6 min of encode time on MPS (25.01 chunks/s; the committed meta sums two resumed sessions). The first build, on the plain view before ruling R7, took 38.2 min. **Not measured:** CPU only (expect 1 to 2 h, an estimate) and an HPC GPU.
- The embedded text is the index view with the document-context header (R7, D-017 item 15); the meta pins its sha256 (`index_texts_sha256`) and a load refuses a different view.
- Resumable: an interrupted run continues from `data/indexes/v1/dense-bge-m3-5617a9f6/shards`.
- It writes `embeddings.npy` and `data/manifests/index-dense-v1-5617a9f6.meta.json`. Compare the printed embedding sha256 with the committed meta
  (`e5da2bdd4f01f748f5a7d495b7b1f27cc61875ac8d08510ba181cfc806020648`). Do not expect an identical hash on other hardware (below); do not commit your meta if it differs, and tell Ruthvik.

**HPC template (not run).** The vLLM job in [`docs/HPC.md`](HPC.md) serves a model; for embeddings a plain GPU job is enough. Fill the site values as in HPC.md section 1:
```bash
#!/bin/bash
#SBATCH --partition=<PARTITION>
#SBATCH --gres=gpu:<GPU_TYPE>:1
#SBATCH --time=<TIME>
#SBATCH --mem=<MEM>
cd <REPO_DIR>
uv run --frozen --extra dense crl-bench retrieval index --device cuda
```
Install on the login node first (`uv sync --locked --extra dense`), copy `data/raw/` and `data/corpus/` or rebuild them, then rsync `data/indexes/` back.

### 6. Dense index: option B, check a published embeddings file
A release asset is not published yet (the PI decides, D-017 item 2). When one exists:
1. Put `embeddings.npy` at `data/indexes/v1/dense-bge-m3-5617a9f6/embeddings.npy` (255.9 MB; its sha256 is pinned in the committed index meta).
2. Run:
   ```bash
   uv run crl-bench retrieval index --check-sample 200
   ```
   It refuses (exit 1) if the embeddings do not match the meta, the chunk ids or the corpus manifest. Otherwise it re-encodes 200 seeded chunks
   plus the probe queries' own top-8 chunks (359 in total on the R7 index) and prints `min cosine` and the `top-8 overlap over 20 probes`.
3. Accept the file when min cosine is at least 0.999 and the top-8 overlap is full on at least 19 of 20 probes. **The command prints these numbers and does not enforce the thresholds**: read them yourself.
   **Measured on the build machine (359 chunks, after R7):** min cosine 1.000000, overlap 8.00 of 8 on every probe. Cross-hardware behavior is not measured.
- Ranking across hardware is approximate: fp32 results differ slightly between MPS, CUDA and CPU, and that can swap near-tied chunks.
  What is reproducible exactly is the corpus (`corpus verify`) and the BM25 ranking; the dense ranking is reproducible up to such near-ties.

### 7. Dense and hybrid evaluation
```bash
uv run crl-bench retrieval eval --gold v1 --letters pilot --out /tmp/retrieval-m1.md      # bm25, dense, hybrid
```
Needs the `[dense]` extra (to encode queries) and the embeddings. Without them dense and hybrid are listed as skipped and the gate reads `NOT EVALUATED`.
`retrieval eval` has no split option and refuses any letter outside the dev split.

### 8. Condition contexts (`retrieval contexts`, PR 7, D-018)
```bash
uv run crl-bench retrieval contexts --matrix smoke-dev --condition retrieval          # #d bundles of the matrix's model
uv run crl-bench retrieval contexts --items dev-gold:<path> --condition oracle --retriever bm25   # #g bundles from a dev gold file
```
It writes the passages of each item (text-free) and a `.meta.json` with the corpus, chunk and docs manifest shas, the dense index meta sha,
`index_view_version`, the retriever, `retrieval_config_sha256` and the config file sha, the items' source and the bundles sha256. The meta
freezes the file: a rerun with the same inputs is a no-op, anything else refuses ("delete the meta to re-freeze deliberately"). Each bundle
carries `input_sha256`, the hash of what the run will send (the quote plus the passage block), so a run refuses a bundle whose hash differs
and the scorer counts a record made from other passages as stale.

- Locations (C1): only **dev `#d`** bundles are committed, in `data/manifests/contexts/`; every `#g` and every test bundle is written
  under the git-ignored `data/contexts/`, and the command asserts through `git check-ignore` that it is ignored before writing.
- ORACLE is built on `#g` items only; a `--model` with ORACLE refuses. Test needs the frozen gold and its tag, and default inputs.
- BM25 needs no extra; dense and hybrid need `[dense]` and the embeddings (one line naming `uv sync --extra dense` otherwise).
- A `#d` file is tied to the T1 cache it was made from (`items_source` = model, version and the T1 prompt sha256); after T1 or its prompt changes,
  rebuild it (delete the meta first). A bundle built from another quote than the current one reads as "no bundle: quote changed".

## How Anish verifies PR 6

He needs: `uv sync --locked`, Tesseract is not needed for this PR, and disk for the corpus (measured: about 400 MB of raw sources and 143 MB of corpus text; the dense extra adds torch, the 2.3 GB model and a 256 MB embeddings file).
1. `make verify` (offline, no extra). Must be green.
2. Optionally, after `corpus fetch` (about 38 min) and `corpus build`: `uv run crl-bench corpus verify`, which must report 0 mismatches
   (`clean: 1713 documents, 63760 chunks match`). This proves his rebuild is byte-identical to the frozen chunks.
3. Optionally the dense check in section 6, once a release exists.

### Blindness: what he may and may not open
`protocols/annotation.md` section 6 step 3 and `annotation/README.md` section 5 say Anish must **not open `reports/`**, `annotation/pilot-reference-audit*.csv` or `runs/` before the freeze tag.
This PR adds two files under `reports/`: `reports/retrieval-m1-v1.md` and `reports/retrieval-silver-v1.md`. **Both are off limits to Anish before the freeze tag.** The silver report is
derived only from model-free, letter-cited references of the 10 development pilot letters and contains no model output, but the rule is about the directory, so it is not allowed.
Also, `retrieval eval` reads dev gold and letter text and writes into `reports/`: Anish does not run it before the freeze. Everything in steps 1 to 3 above reads only committed manifests
and public sources, none of which holds labels or model outputs, so those steps are allowed.
