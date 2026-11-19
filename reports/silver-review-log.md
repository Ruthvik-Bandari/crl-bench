# Silver review log (D-024 amendment)

Labels: AI-only silver (D-024 amendment), no human validation.

**AI-only labels: no human validation (D-024 amendment). The reviewers and annotators are the same model family as the labeler, so their errors are correlated and agreement overstates accuracy. The evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude. Every metric computed against these labels is agreement with AI-only silver labels, not accuracy.**

Process: four independent AI reviewer agents each reviewed a quarter of the 78 silver letters against the codebook and proposed corrections, each with a codebook rule. An adjudicator agent accepted or rejected every proposal. The accepted corrections produce `suggestions-v2.jsonl`, which is re-merged into the assisted task file and turned into silver. This is AI review of AI labels, not human validation.

Text-free: letter ids, rule ids, action types and counts only. Rationales are not read or printed.

- decisions log sha256: `313e1d68ccf2cb404c607794f76d14df438a9f3736e7ddb72e3831601e0e24bb`
- proposals: 54; accepted 47; rejected 7; accept rate 0.870
- letters with at least one proposal: 32

## By action type

| action | proposals | accepted | rejected | accept rate |
|---|---|---|---|---|
| consistency | 18 | 18 | 0 | 1.000 |
| delete | 8 | 8 | 0 | 1.000 |
| edit_category | 1 | 1 | 0 | 1.000 |
| edit_flags | 2 | 2 | 0 | 1.000 |
| edit_refs | 3 | 1 | 2 | 0.333 |
| edit_requests | 10 | 9 | 1 | 0.900 |
| edit_span | 12 | 8 | 4 | 0.667 |

## By codebook rule

| rule | proposals | accepted | rejected | accept rate |
|---|---|---|---|---|
| E5 | 1 | 1 | 0 | 1.000 |
| E5-E7-Q1 | 2 | 1 | 1 | 0.500 |
| E9 | 1 | 1 | 0 | 1.000 |
| E9-S1 | 5 | 5 | 0 | 1.000 |
| S1-boilerplate-Q4 | 9 | 4 | 5 | 0.444 |
| S2-deficiency-E7 | 1 | 0 | 1 | 0.000 |
| S2-references | 1 | 1 | 0 | 1.000 |
| S2-request | 6 | 6 | 0 | 1.000 |
| S2-request-Q2 | 2 | 2 | 0 | 1.000 |
| S2-request-Q3 | 15 | 15 | 0 | 1.000 |
| S3 | 1 | 1 | 0 | 1.000 |
| anchor-only | 8 | 8 | 0 | 1.000 |
| format | 2 | 2 | 0 | 1.000 |

## By letter

| letter | proposals | accepted | rejected | accept rate |
|---|---|---|---|---|
| crl-bla761027-20250626 | 1 | 1 | 0 | 1.000 |
| crl-bla761039-20170609 | 1 | 1 | 0 | 1.000 |
| crl-bla761133-20191217 | 1 | 1 | 0 | 1.000 |
| crl-bla761271-20241205 | 3 | 2 | 1 | 0.667 |
| crl-bla761271-20251209 | 1 | 1 | 0 | 1.000 |
| crl-bla761312-20230728 | 2 | 2 | 0 | 1.000 |
| crl-bla761400-20240820 | 1 | 1 | 0 | 1.000 |
| crl-bla761403-20260226 | 1 | 1 | 0 | 1.000 |
| crl-bla761433-20241213 | 3 | 1 | 2 | 0.333 |
| crl-bla761435-20251124 | 2 | 2 | 0 | 1.000 |
| crl-nda201110-20161123 | 1 | 1 | 0 | 1.000 |
| crl-nda201848-20130912 | 4 | 4 | 0 | 1.000 |
| crl-nda202860-20130628 | 1 | 1 | 0 | 1.000 |
| crl-nda202860-20190123 | 1 | 1 | 0 | 1.000 |
| crl-nda205920-20161223 | 2 | 1 | 1 | 0.500 |
| crl-nda208193-20180625 | 1 | 1 | 0 | 1.000 |
| crl-nda208574-20160601 | 2 | 2 | 0 | 1.000 |
| crl-nda208574-20191104 | 1 | 1 | 0 | 1.000 |
| crl-nda209128-20171011 | 2 | 2 | 0 | 1.000 |
| crl-nda209471-20171222 | 2 | 2 | 0 | 1.000 |
| crl-nda209471-20201106 | 5 | 5 | 0 | 1.000 |
| crl-nda212937-20200810 | 1 | 1 | 0 | 1.000 |
| crl-nda213218-20200110 | 4 | 1 | 3 | 0.250 |
| crl-nda214429-20201112 | 1 | 1 | 0 | 1.000 |
| crl-nda215344-20220606 | 1 | 1 | 0 | 1.000 |
| crl-nda217644-20260604 | 1 | 1 | 0 | 1.000 |
| crl-nda217711-20250827 | 1 | 1 | 0 | 1.000 |
| crl-nda218317-20240524 | 2 | 2 | 0 | 1.000 |
| crl-nda218317-20251021 | 1 | 1 | 0 | 1.000 |
| crl-nda218600-20260610 | 1 | 1 | 0 | 1.000 |
| crl-nda218762-20241205 | 2 | 2 | 0 | 1.000 |
| crl-nda220184-20251222 | 1 | 1 | 0 | 1.000 |
