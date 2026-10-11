# Retrieval silver diagnostic - corpus v1

**DEV — not a headline result**

**SILVER DIAGNOSTIC. This is not M1.** The references are letter-cited and resolved automatically, the queries are the pre-segmented letter regions that cite them (they usually contain the literal citation), and no human gold is involved. It shows retrieval behavior only; it must never be read as the gate.

**SILVER DIAGNOSTIC (not M1): letter-cited references, no human gold**

## Inputs

- corpus: version v1, profile full
- chunk manifest sha256: 2249ce155c50fd676dfd5066f7459e1b936aea8b2d03dab51630b69648f9d0ee
- docs manifest sha256: 26916fbc7f108425ab02c219c66f734151689202274b45144a7e73c67e47319c
- retrieval config sha256 (file): de8493521fdd5c0739428696bd3f05629f57e0514c2458ce9319968761175e63
- retrieval config sha256 (context sections): b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7
- gold: SILVER: letter-cited resolved references of the pilot letters (not gold)
- index: bm25: built at load over 62476 chunks (k1 1.5, b 0.75)
- index: dense: BAAI/bge-m3 revision 5617a9f6, embeddings sha256 39da7ac9046c22c24264ec55ff8eb2c3adc779755ac56d06feba7acef0213114, shape [62476, 1024], built under config sha256 de8493521fdd5c0739428696bd3f05629f57e0514c2458ce9319968761175e63
- index warnings: none

## Retriever: bm25

| subset | queries | families | recall@1 | recall@3 | recall@8 | recall@20 | MRR@20 |
|---|---|---|---|---|---|---|---|
| all gold | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.104 [0.00, 0.33] ⚠ |
| source: named_in_letter | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.104 [0.00, 0.33] ⚠ |
| kind: cfr | 3 | 2 | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.028 [0.00, 0.04] ⚠ |
| kind: fda_guidance | 1 | 1 | 0.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 0.333 ⚠ |
| strict PIT (guidance issued after D excluded) | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.161 [0.00, 0.50] ⚠ |

95% CIs are family-cluster bootstraps; ⚠ marks fewer than 10 families (unreliable).
CI detail, recall@8: [0.000, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable
CI detail, MRR@20: [0.000, 0.333] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable

## Retriever: dense

| subset | queries | families | recall@1 | recall@3 | recall@8 | recall@20 | MRR@20 |
|---|---|---|---|---|---|---|---|
| all gold | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.098 [0.00, 0.25] ⚠ |
| source: named_in_letter | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.098 [0.00, 0.25] ⚠ |
| kind: cfr | 3 | 2 | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.048 [0.00, 0.07] ⚠ |
| kind: fda_guidance | 1 | 1 | 0.000 ⚠ | 0.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 0.250 ⚠ |
| strict PIT (guidance issued after D excluded) | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.175 [0.00, 0.50] ⚠ |

95% CIs are family-cluster bootstraps; ⚠ marks fewer than 10 families (unreliable).
CI detail, recall@8: [0.000, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable
CI detail, MRR@20: [0.000, 0.250] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable

## Retriever: hybrid

| subset | queries | families | recall@1 | recall@3 | recall@8 | recall@20 | MRR@20 |
|---|---|---|---|---|---|---|---|
| all gold | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.096 [0.00, 0.33] ⚠ |
| source: named_in_letter | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.096 [0.00, 0.33] ⚠ |
| kind: cfr | 3 | 2 | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.017 [0.00, 0.03] ⚠ |
| kind: fda_guidance | 1 | 1 | 0.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 0.333 ⚠ |
| strict PIT (guidance issued after D excluded) | 4 | 3 | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.275 [0.00, 1.00] ⚠ |

95% CIs are family-cluster bootstraps; ⚠ marks fewer than 10 families (unreliable).
CI detail, recall@8: [0.000, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable
CI detail, MRR@20: [0.000, 0.333] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable

## Point-in-time exclusions

None.
