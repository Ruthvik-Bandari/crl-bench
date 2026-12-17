# Run report: full-dev-t4 / ollama-crl-qwen2.5-14b-16k

**DEV — not a headline result**

## Provenance

- matrix `full-dev-t4` (dev), file sha256 `a4d021560bf4f868ed5f10a391cadd25cab3aaa2ba15c0760e5c6d066d7ccbbc`; trials 3
- model `ollama-crl-qwen2.5-14b-16k`, version `crl-qwen2.5-14b-16k:latest@sha256:dce32098f420`; temperature 0.7, seed 0
- model digests: `dce32098f4207814f526a6e90da023ac2daa9993470d9b728e53575f99ba4d25`
- server versions: `0.40.13`
- code shas: `898d8218c20390591a6578a7bb46e016f77915cf-dirty`
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T4_closed sha256 `bdd9d3065e580f6ac2b76ebcd5240247eb9c284db60a3f1b7407ae4670b90f8d`
- prompt T4_rag sha256 `beca236aec4554d06918b553e2cce668e31b42f8c95c9afed716d4333f6bf10f`
- T4 RAG inputs checked by bundle and request hash (no corpus text here)
- corpus v1; retriever hybrid
- index view: index-2
- retrieval config sha256: `b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7`
- contexts retrieval/g: bundles sha256 `fe8a8a3a2bd58b2e61e40e528f02d3a8219fa052b182d9caad1b0672fc5cbdda`, 33 items, source gold:v1:dev

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4 | closed_book | #g (gold) | 99 | 99 | 0 | 0 | 0 | 0 | 0 | 100.0% (99/99) | 0.0% (0/99) | within |
| T4 | retrieval | #g (gold) | 99 | 99 | 0 | 0 | 0 | 0 | 2 | 98.0% (97/99) | 0.0% (0/99) | within |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T4 | closed_book | #g (gold) | 99 | 69915 | 20223 | 7.27 | 19.10 | 0.0000 |
| T4 | retrieval | #g (gold) | 101 | 296862 | 27910 | 15.95 | 37.31 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
