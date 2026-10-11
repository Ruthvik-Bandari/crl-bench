# Run report: golden-t4 / recorded

**DEV — not a headline result**

## Provenance

- matrix `golden-t4` (dev), file sha256 `a8644862b69802b7dbc743f09bcd3138b4aa84f9357ea49510aff3777427dac6`; trials 2
- model `recorded`, version `recorded@sha256:398cb4fa200cdc7e86b69bedfa2bb31757432562ece730479795a744aafff988`; temperature 0.7, seed 0
- model digests: none recorded
- server versions: none recorded
- code shas: `golden`
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T4_closed sha256 `914d8a4b290d66619bec49a78a492fcfcdac8ba9bfc82c3d8806bbb0d9e3dec2`
- prompt T4_rag sha256 `5f67bfec419315b3fdeb5109d0f51ba2f01680585aed27b07151e720f6e9980c`
- T4 RAG inputs checked by bundle and request hash (no corpus text here)
- corpus v1; retriever bm25
- index view: index-2
- retrieval config sha256: `b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7`
- contexts retrieval/d: bundles sha256 `c83fa56150795964375885891f21c25dfebc94656b1a4e90b685db0b2a828b36`, 6 items, source t1-cache:recorded@recorded@sha256:398cb4fa200cdc7e86b69bedfa2bb31757432562ece730479795a744aafff988#t1prompt=72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4
- contexts retrieval/g: bundles sha256 `4f47daaf9ac82372c6277452ac1a2dac4460f84160a165a90741229aafc43798`, 6 items, source dev-gold:gold.jsonl

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 100.0% (6/6) | 0.0% (0/6) | within |
| T4 | closed_book | #d (model) | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 100.0% (12/12) | 0.0% (0/12) | within |
| T4 | closed_book | #g (gold) | 12 | 11 | 1 | 0 | 0 | 0 | 0 | 91.7% (11/12) | 8.3% (1/12) | ABOVE |
| T4 | retrieval | #d (model) | 12 | 8 | 4 | 0 | 0 | 0 | 0 | 66.7% (8/12) | 33.3% (4/12) | ABOVE |
| T4 | retrieval | #g (gold) | 12 | 6 | 6 | 0 | 0 | 0 | 0 | 50.0% (6/12) | 50.0% (6/12) | ABOVE |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 6 | 3910 | 915 | 7.30 | 16.43 | 0.0000 |
| T4 | closed_book | #d (model) | 12 | 4794 | 2241 | 15.16 | 28.70 | 0.0000 |
| T4 | closed_book | #g (gold) | 13 | 5293 | 2678 | 22.50 | 29.40 | 0.0000 |
| T4 | retrieval | #d (model) | 16 | 18194 | 2860 | 21.22 | 31.78 | 0.0000 |
| T4 | retrieval | #g (gold) | 16 | 17765 | 5997 | 22.12 | 103.42 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
