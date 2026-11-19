# Run report: smoke-dev / vllm-mistral-small-24b

**DEV — not a headline result**

## Provenance

- matrix `smoke-dev` (dev), file sha256 `f151b824f40c17a40f2b5ed0a56d2d847ea161bc63981b639850b2c7efa84960`; trials 3
- model `vllm-mistral-small-24b`, version `mistralai/Mistral-Small-24B-Instruct-2501@9527884be6e5616bdd54de542f9ae13384489724`; temperature 0.7, seed 0
- model digests: none recorded
- server versions: `0.31.0`
- code shas: `e2551efd755d6bac455bd9d8ec119fa17d778281`
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T2_closed sha256 `5eeaf7d2e700fa299f74c5f53759ccc0b88a0e8e29aa1c9cbba185bfa8ebd6a2`
- prompt T2_rag sha256 `988895769c333451dd650c2f13cd146839e15dbcef26f57c82c3f6bf9b6a78d9`
- corpus v1; retriever hybrid
- index view: index-2
- retrieval config sha256: `b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7`
- contexts retrieval/d: bundles sha256 `69e1bed22b4fafe84b7be105392329da6e61ea537a5d0a0a7a70833b8e6b2a03`, 43 items, source t1-cache:vllm-mistral-small-24b@mistralai/Mistral-Small-24B-Instruct-2501@9527884be6e5616bdd54de542f9ae13384489724#t1prompt=72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 30 | 30 | 0 | 0 | 0 | 0 | 0 | 100.0% (30/30) | 0.0% (0/30) | within |
| T2 | closed_book | #d (model) | 129 | 88 | 41 | 0 | 0 | 0 | 1 | 67.4% (87/129) | 31.8% (41/129) | ABOVE |
| T2 | retrieval | #d (model) | 129 | 128 | 1 | 0 | 0 | 0 | 2 | 97.7% (126/129) | 0.8% (1/129) | within |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 30 | 84891 | 39480 | 11.98 | 76.48 | 0.0000 |
| T2 | closed_book | #d (model) | 130 | 109906 | 50582 | 1.62 | 14.01 | 0.0000 |
| T2 | retrieval | #d (model) | 132 | 423749 | 24842 | 2.46 | 4.27 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
