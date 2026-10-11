# Run report: smoke-dev / ollama-crl-qwen2.5-14b-16k

**DEV — not a headline result**

## Provenance

- matrix `smoke-dev` (dev), file sha256 `6e6320efa0b62a8868da1de80da2f78c571ffe71c84f56dbc3414d30b0410031`; trials 3
- model `ollama-crl-qwen2.5-14b-16k`, version `crl-qwen2.5-14b-16k:latest@sha256:dce32098f420`; temperature 0.7, seed 0
- model digests: `dce32098f4207814f526a6e90da023ac2daa9993470d9b728e53575f99ba4d25`
- server versions: `0.40.0`, `0.40.2`
- code shas: `86be32f9fc16b9087b0313ee0734fcb9566e3032`, `c3838bea67d429b13b3329aeb45096aaed002ff5`, `d522c782d49b22cae2639e27ae8cbeaa35beed91`
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T2_closed sha256 `5eeaf7d2e700fa299f74c5f53759ccc0b88a0e8e29aa1c9cbba185bfa8ebd6a2`
- prompt T2_rag sha256 `988895769c333451dd650c2f13cd146839e15dbcef26f57c82c3f6bf9b6a78d9`
- corpus v1; retriever hybrid
- index view: index-2
- retrieval config sha256: `b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7`
- contexts retrieval/d: bundles sha256 `46ec8762f6a1f75d57f7432c91c4776fd25f5d2bbb0fbbee4b82a318ba056147`, 49 items, source t1-cache:ollama-crl-qwen2.5-14b-16k@crl-qwen2.5-14b-16k:latest@sha256:dce32098f420#t1prompt=72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 30 | 29 | 1 | 0 | 0 | 0 | 0 | 96.7% (29/30) | 3.3% (1/30) | within |
| T2 | closed_book | #d (model) | 147 | 147 | 0 | 0 | 0 | 19 | 0 | 100.0% (147/147) | 0.0% (0/147) | within |
| T2 | retrieval | #d (model) | 147 | 147 | 0 | 0 | 0 | 0 | 0 | 100.0% (147/147) | 0.0% (0/147) | within |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 30 | 81624 | 30166 | 38.43 | 177.93 | 0.0000 |
| T2 | closed_book | #d (model) | 147 | 116799 | 13918 | 4.20 | 6.76 | 0.0000 |
| T2 | retrieval | #d (model) | 147 | 442443 | 25718 | 8.57 | 24.80 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
