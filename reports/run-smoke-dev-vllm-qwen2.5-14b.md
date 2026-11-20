# Run report: smoke-dev / vllm-qwen2.5-14b

**DEV — not a headline result**

## Provenance

- matrix `smoke-dev` (dev), file sha256 `f151b824f40c17a40f2b5ed0a56d2d847ea161bc63981b639850b2c7efa84960`; trials 3
- model `vllm-qwen2.5-14b`, version `Qwen/Qwen2.5-14B-Instruct@cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`; temperature 0.7, seed 0
- model digests: none recorded
- server versions: `0.31.0`
- code shas: none recorded
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T2_closed sha256 `5eeaf7d2e700fa299f74c5f53759ccc0b88a0e8e29aa1c9cbba185bfa8ebd6a2`
- prompt T2_rag sha256 `988895769c333451dd650c2f13cd146839e15dbcef26f57c82c3f6bf9b6a78d9`
- corpus v1; retriever hybrid
- index view: index-2
- retrieval config sha256: `b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7`
- contexts retrieval/d: bundles sha256 `fab7a06e77579f0798e6cf3b93b7840264bb020b770df1b1165fb7d16ec1e653`, 40 items, source t1-cache:vllm-qwen2.5-14b@Qwen/Qwen2.5-14B-Instruct@cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8#t1prompt=72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4, 1 items without a bundle

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 30 | 30 | 0 | 0 | 0 | 0 | 0 | 100.0% (30/30) | 0.0% (0/30) | within |
| T2 | closed_book | #d (model) | 123 | 123 | 0 | 0 | 0 | 0 | 0 | 100.0% (123/123) | 0.0% (0/123) | within |
| T2 | retrieval | #d (model) | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 100.0% (120/120) | 0.0% (0/120) | within |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 30 | 81624 | 18514 | 9.40 | 19.41 | 0.0000 |
| T2 | closed_book | #d (model) | 123 | 94368 | 11406 | 1.34 | 1.97 | 0.0000 |
| T2 | retrieval | #d (model) | 120 | 349626 | 22355 | 2.73 | 3.86 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
- skipped 1 items: retrieval: no bundle: the quote is empty after removing furniture and redactions
