# Run report: golden / recorded

**DEV — not a headline result**

## Provenance

- matrix `golden` (dev), file sha256 `a8644862b69802b7dbc743f09bcd3138b4aa84f9357ea49510aff3777427dac6`; trials 2
- model `recorded`, version `recorded@sha256:57b7c0d85d859c034747532e6747a3f8222d00a283648298dbb02bf82a8f57e3`; temperature 0.7, seed 0
- model digests: none recorded
- server versions: none recorded
- code shas: `golden`
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T2_closed sha256 `5eeaf7d2e700fa299f74c5f53759ccc0b88a0e8e29aa1c9cbba185bfa8ebd6a2`
- prompt T2_rag sha256 `988895769c333451dd650c2f13cd146839e15dbcef26f57c82c3f6bf9b6a78d9`
- corpus v1; retriever bm25
- index view: index-2
- retrieval config sha256: `b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7`
- contexts retrieval/d: bundles sha256 `de7199ee1189541811daa3bfdb5a0104f9c601e771db89f316f604872c80507d`, 6 items, source t1-cache:recorded@recorded@sha256:57b7c0d85d859c034747532e6747a3f8222d00a283648298dbb02bf82a8f57e3#t1prompt=72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4
- contexts retrieval/g: bundles sha256 `d5e8567c63656b124d7bd75088f88e7b80c102fb139830f4a714fa67b9bac0bc`, 6 items, source dev-gold:gold.jsonl

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 100.0% (6/6) | 0.0% (0/6) | within |
| T2 | closed_book | #d (model) | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 100.0% (12/12) | 0.0% (0/12) | within |
| T2 | closed_book | #g (gold) | 12 | 12 | 0 | 0 | 0 | 0 | 1 | 91.7% (11/12) | 0.0% (0/12) | within |
| T2 | retrieval | #d (model) | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 100.0% (12/12) | 0.0% (0/12) | within |
| T2 | retrieval | #g (gold) | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 100.0% (12/12) | 0.0% (0/12) | within |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 6 | 3910 | 915 | 6.21 | 12.61 | 0.0000 |
| T2 | closed_book | #d (model) | 12 | 8648 | 758 | 2.74 | 4.05 | 0.0000 |
| T2 | closed_book | #g (gold) | 13 | 9616 | 746 | 2.72 | 4.50 | 0.0000 |
| T2 | retrieval | #d (model) | 12 | 17154 | 1017 | 6.81 | 9.10 | 0.0000 |
| T2 | retrieval | #g (gold) | 12 | 17190 | 1211 | 6.58 | 10.28 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
