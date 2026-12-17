# Run report: full-dev / ollama-crl-qwen2.5-14b-16k

**DEV — not a headline result**

## Provenance

- matrix `full-dev` (dev), file sha256 `a4d021560bf4f868ed5f10a391cadd25cab3aaa2ba15c0760e5c6d066d7ccbbc`; trials 3
- model `ollama-crl-qwen2.5-14b-16k`, version `crl-qwen2.5-14b-16k:latest@sha256:dce32098f420`; temperature 0.7, seed 0
- model digests: `dce32098f4207814f526a6e90da023ac2daa9993470d9b728e53575f99ba4d25`
- server versions: `0.40.0`, `0.40.13`, `0.40.2`
- code shas: `86be32f9fc16b9087b0313ee0734fcb9566e3032`, `898d8218c20390591a6578a7bb46e016f77915cf-dirty`, `915f30f12a3119481d8f5dec6070e00f424daede`, `c3838bea67d429b13b3329aeb45096aaed002ff5`, `d522c782d49b22cae2639e27ae8cbeaa35beed91`
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T2_closed sha256 `5eeaf7d2e700fa299f74c5f53759ccc0b88a0e8e29aa1c9cbba185bfa8ebd6a2`
- prompt T2_rag sha256 `988895769c333451dd650c2f13cd146839e15dbcef26f57c82c3f6bf9b6a78d9`
- corpus v1; retriever hybrid
- index view: index-2
- retrieval config sha256: `b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7`
- contexts retrieval/g: bundles sha256 `fe8a8a3a2bd58b2e61e40e528f02d3a8219fa052b182d9caad1b0672fc5cbdda`, 33 items, source gold:v1:dev

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 15 | 14 | 1 | 0 | 0 | 0 | 0 | 93.3% (14/15) | 6.7% (1/15) | ABOVE |
| T2 | closed_book | #g (gold) | 99 | 99 | 0 | 0 | 0 | 0 | 0 | 100.0% (99/99) | 0.0% (0/99) | within |
| T2 | retrieval | #g (gold) | 99 | 99 | 0 | 0 | 0 | 0 | 0 | 100.0% (99/99) | 0.0% (0/99) | within |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 15 | 42819 | 18539 | 37.16 | 194.98 | 0.0000 |
| T2 | closed_book | #g (gold) | 99 | 80589 | 8689 | 4.03 | 6.31 | 0.0000 |
| T2 | retrieval | #g (gold) | 99 | 300681 | 17321 | 9.14 | 25.51 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
