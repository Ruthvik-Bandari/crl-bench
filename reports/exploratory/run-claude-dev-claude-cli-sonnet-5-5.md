# Run report: claude-dev / claude-cli-sonnet-5-5

**DEV — not a headline result**

## Provenance

- matrix `claude-dev` (dev), file sha256 `c7abbe64ff98ef56d3c85050912f9dd2acb5b26b615677e4cd739ba9f358e26d`; trials 3
- model `claude-cli-sonnet-5-5`, version `claude-sonnet-5-5@claude-cli-2.1.337`; temperature 0.7, seed 0
- model digests: none recorded
- server versions: `claude-cli 2.1.337 (Claude Code)`
- code shas: `915f30f12a3119481d8f5dec6070e00f424daede`
- prompt T1 sha256 `72b698cf8d8d7173643012a5df4ff4f80d3f2e7b999160fd766bc52be36dd5f4`
- prompt T2_closed sha256 `5eeaf7d2e700fa299f74c5f53759ccc0b88a0e8e29aa1c9cbba185bfa8ebd6a2`
- prompt T2_rag sha256 `988895769c333451dd650c2f13cd146839e15dbcef26f57c82c3f6bf9b6a78d9`
- corpus v1; retriever hybrid
- index view: n/a
- retrieval config sha256: n/a

## Outcomes per task, condition and input kind

First-attempt pass is status ok without the repair call, over completed records (ok, format_failure, refusal). Parse-failure rate is format_failure over completed, against the M3 threshold of 5%. Stale records (made from other inputs than the current ones) are excluded and counted.

| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale (excluded) | repaired | first-attempt pass | parse failures | M3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 15 | 15 | 0 | 0 | 0 | 0 | 0 | 100.0% (15/15) | 0.0% (0/15) | within |
| T2 | closed_book | #g (gold) | 99 | 99 | 0 | 0 | 0 | 0 | 0 | 100.0% (99/99) | 0.0% (0/99) | within |

Missing cells by reason:

none

## Calls, latency and cost (ledger)

| task | condition | inputs | calls | input tokens | output tokens | latency p50 s | latency p95 s | cost USD |
|---|---|---|---|---|---|---|---|---|
| T1 | closed_book | letters | 15 | 85248 | 13470 | 5.32 | 13.30 | 0.0000 |
| T2 | closed_book | #g (gold) | 99 | 299675 | 17153 | 2.58 | 3.33 | 0.0000 |

## Pending and skipped

- pending #d: 0 letters have no T1 trial 0 yet
