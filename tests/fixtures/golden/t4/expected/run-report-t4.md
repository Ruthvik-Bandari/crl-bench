# Run report: golden-t4 / recorded

**DEV — not a headline result**

## Provenance

- matrix `golden-t4` (dev), file sha256 `a8644862b69802b7dbc743f09bcd3138b4aa84f9357ea49510aff3777427dac6`; trials 2
- model `recorded`, version `recorded@sha256:381be19fc0b498704557d7fe26d350bbc1b9a3a0d069291a57f6045473c0f978`; temperature 0.7, seed 0
- model digests: none recorded
- server versions: none recorded
- code shas: `golden`
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T4_closed sha256 `bdd9d3065e580f6ac2b76ebcd5240247eb9c284db60a3f1b7407ae4670b90f8d`
- prompt T4_rag sha256 `beca236aec4554d06918b553e2cce668e31b42f8c95c9afed716d4333f6bf10f`
- T4 RAG inputs checked by bundle and request hash (no corpus text here)
- corpus v1; retriever bm25
- index view: index-2
- retrieval config sha256: `b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7`
- contexts retrieval/d: bundles sha256 `21c2446b48ba0b1e8f797629486d495a1f0621a86b6034e38e28afa878befd18`, 6 items, source t1-cache:recorded@recorded@sha256:381be19fc0b498704557d7fe26d350bbc1b9a3a0d069291a57f6045473c0f978#t1prompt=72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4
- contexts retrieval/g: bundles sha256 `4f47daaf9ac82372c6277452ac1a2dac4460f84160a165a90741229aafc43798`, 6 items, source dev-gold:gold.jsonl

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 100.0% (6/6) | 0.0% (0/6) | within |
| T4 | closed_book | #d (model) | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 100.0% (12/12) | 0.0% (0/12) | within |
| T4 | closed_book | #g (gold) | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 100.0% (12/12) | 0.0% (0/12) | within |
| T4 | retrieval | #d (model) | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 100.0% (12/12) | 0.0% (0/12) | within |
| T4 | retrieval | #g (gold) | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 100.0% (12/12) | 0.0% (0/12) | within |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 6 | 3910 | 927 | 2.23 | 4.36 | 0.0000 |
| T4 | closed_book | #d (model) | 12 | 6906 | 1285 | 1.57 | 1.91 | 0.0000 |
| T4 | closed_book | #g (gold) | 12 | 6848 | 1444 | 1.80 | 2.26 | 0.0000 |
| T4 | retrieval | #d (model) | 12 | 15256 | 1471 | 1.70 | 2.24 | 0.0000 |
| T4 | retrieval | #g (gold) | 12 | 15198 | 1772 | 2.15 | 2.68 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
