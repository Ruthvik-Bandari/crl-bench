# Silver label check: AI-to-AI agreement (D-024 amendment)

Labels: AI-only silver (D-024 amendment), no human validation. The silver labels are the final AI labels (after the multi-agent review). This report measures them; it changes none.

**AI-only labels: no human validation (D-024 amendment). The reviewers and annotators are the same model family as the labeler, so their errors are correlated and agreement overstates accuracy. The evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude. Every metric computed against these labels is agreement with AI-only silver labels, not accuracy.**

**The annotators are AI reviewers.** AI1 and AI2 are fresh AI agents that re-annotated the check letters independently from scratch, without access to the silver labels. This measures AI-to-AI agreement, not accuracy: no human and no expert checked any label.

Text-free: letter ids, counts and rates only. Spans match one-to-one at character IoU >= 0.5 (the agreement code of D-001).

## Inputs

- check sample: 10 letters: crl-bla125806-20240614, crl-bla761219-20211124, crl-bla761271-20241205, crl-nda205920-20161223, crl-nda208193-20180625, crl-nda208574-20160601, crl-nda208574-20191104, crl-nda208742-20170710, crl-nda214429-20201112, crl-nda215344-20220606
- sha256 AI1 check: `990ec110d4432dc7d599e1c9abc2fb43e5dabb80ca2a00b592d335a557e28719`
- sha256 AI2 check: `9d1c16fb8228f84efcc68e0d0dc9d50d1e759cf47188280d3d60be1b419327ea`
- sha256 silver: `67047c74ce2c74627ee0130ee03e2bf37c4b598c0de5de0da109d1d739fdbb0b`

## How each AI reviewer's labels compare with silver

`accepted`: identical to silver in span, categories, UNREADABLE, references and request spans. `edited`: matched but different. `deleted`: in silver, not found by the reviewer. `added`: the reviewer's own, not in silver. The reviewers were blind, so these counts are agreement, not review actions. Rates divide by the silver items, except `added per final item`, which divides by the reviewer's final items.

### AI1

| unit | suggested | accepted | edited | deleted | added | accepted rate | edited rate | deleted rate | added per final item |
|---|---|---|---|---|---|---|---|---|---|
| deficiencies | 16 | 11 | 5 | 0 | 3 | 0.688 | 0.312 | 0.000 | 0.158 |
| FDA requests | 26 | 17 | 8 | 1 | 10 | 0.654 | 0.308 | 0.038 | 0.286 |

| letter | def. suggested | accepted | edited | deleted | added |
|---|---|---|---|---|---|
| crl-bla125806-20240614 | 0 | 0 | 0 | 0 | 1 |
| crl-bla761219-20211124 | 1 | 1 | 0 | 0 | 0 |
| crl-bla761271-20241205 | 1 | 0 | 1 | 0 | 1 |
| crl-nda205920-20161223 | 1 | 0 | 1 | 0 | 0 |
| crl-nda208193-20180625 | 1 | 0 | 1 | 0 | 1 |
| crl-nda208574-20160601 | 7 | 5 | 2 | 0 | 0 |
| crl-nda208574-20191104 | 2 | 2 | 0 | 0 | 0 |
| crl-nda208742-20170710 | 1 | 1 | 0 | 0 | 0 |
| crl-nda214429-20201112 | 1 | 1 | 0 | 0 | 0 |
| crl-nda215344-20220606 | 1 | 1 | 0 | 0 | 0 |

### AI2

| unit | suggested | accepted | edited | deleted | added | accepted rate | edited rate | deleted rate | added per final item |
|---|---|---|---|---|---|---|---|---|---|
| deficiencies | 16 | 11 | 5 | 0 | 2 | 0.688 | 0.312 | 0.000 | 0.111 |
| FDA requests | 26 | 15 | 7 | 4 | 9 | 0.577 | 0.269 | 0.154 | 0.290 |

| letter | def. suggested | accepted | edited | deleted | added |
|---|---|---|---|---|---|
| crl-bla125806-20240614 | 0 | 0 | 0 | 0 | 0 |
| crl-bla761219-20211124 | 1 | 1 | 0 | 0 | 0 |
| crl-bla761271-20241205 | 1 | 0 | 1 | 0 | 1 |
| crl-nda205920-20161223 | 1 | 0 | 1 | 0 | 0 |
| crl-nda208193-20180625 | 1 | 0 | 1 | 0 | 1 |
| crl-nda208574-20160601 | 7 | 5 | 2 | 0 | 0 |
| crl-nda208574-20191104 | 2 | 2 | 0 | 0 | 0 |
| crl-nda208742-20170710 | 1 | 1 | 0 | 0 | 0 |
| crl-nda214429-20201112 | 1 | 1 | 0 | 0 | 0 |
| crl-nda215344-20220606 | 1 | 1 | 0 | 0 | 0 |

## Agreement of silver with each AI annotator

### Silver against AI1

- Deficiency level, AI1 as the reference: silver items 16, AI1 items 19, matched 16. Precision 1.000, recall 0.842, F1 0.914.
- Primary category on matched items: 16 compared (UNREADABLE pairs excluded: 0); raw agreement 1.000.
- FDA requests inside matched deficiencies, AI1 as the reference: silver 26, AI1 35, matched 25. Precision 0.962, recall 0.714, F1 0.820.

### Silver against AI2

- Deficiency level, AI2 as the reference: silver items 16, AI2 items 18, matched 16. Precision 1.000, recall 0.889, F1 0.941.
- Primary category on matched items: 16 compared (UNREADABLE pairs excluded: 0); raw agreement 1.000.
- FDA requests inside matched deficiencies, AI2 as the reference: silver 26, AI2 31, matched 22. Precision 0.846, recall 0.710, F1 0.772.

## AI1 against AI2 on the check sample

Both are blind AI annotators of the same model family, so their errors are correlated. This is AI-to-AI agreement, not accuracy.

- Deficiency level: AI1 items 19, AI2 items 18, matched 18; AI2 against AI1: precision 1.000, recall 0.947, F1 0.973.
- Primary category on matched items: 16 compared (UNREADABLE pairs excluded: 2); raw agreement 1.000; Cohen's kappa 1.000.
- FDA requests inside matched deficiencies: AI1 35, AI2 31, matched 26; F1 0.788.

## Caveats

- AI-only labels: no human validation (D-024 amendment).
- The reviewers and annotators are the same model family as the labeler, so their errors are correlated and agreement overstates accuracy.
- The evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude.
- The sample is 10 letters. Rates are descriptive; no confidence interval is claimed and no threshold is tested.
- Full double annotation and its agreement milestones (M1 pilot kappa, M2 kappa on the double list) are dropped (D-024 item 7). The kappa above is descriptive only.
- The check changes no silver label: no correction is applied (D-024 item 2).
