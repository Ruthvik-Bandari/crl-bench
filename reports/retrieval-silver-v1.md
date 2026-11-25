# Retrieval silver diagnostic - corpus v1

**DEV — not a headline result**

**SILVER DIAGNOSTIC. This is not M1.** The references are letter-cited and resolved automatically, the queries are the pre-segmented letter regions that cite them (they usually contain the literal citation), and no human gold is involved. It shows retrieval behavior only; it must never be read as the gate.

**SILVER DIAGNOSTIC (not M1): letter-cited references, no human gold**

## Inputs

- corpus: version v1, profile full
- chunk manifest sha256: 2249ce155c50fd676dfd5066f7459e1b936aea8b2d03dab51630b69648f9d0ee
- docs manifest sha256: 8722edbb272c6ade949768316290feeff0cd16e7763e0b5df749dbfae033cbdc
- retrieval config sha256 (file): 3c3287b4e2d7c0ae0164fa9f2c6f4f7931df8ac889a7a399b7a752ea8db99e9f
- retrieval config sha256 (context sections): b34fbb5644b42490d874923bf84c440cab845581bf78b363343a89bb1c7e21d7
- gold: SILVER: letter-cited resolved references of the pilot letters (not gold)
- index: bm25: built at load over 62476 chunks (k1 1.5, b 0.75)
- index: dense: BAAI/bge-m3 revision 5617a9f6, embeddings sha256 e5da2bdd4f01f748f5a7d495b7b1f27cc61875ac8d08510ba181cfc806020648, shape [62476, 1024], built under config sha256 3c3287b4e2d7c0ae0164fa9f2c6f4f7931df8ac889a7a399b7a752ea8db99e9f
- index warnings: none

## Retriever: bm25

| subset | queries | families | recall@1 | recall@3 | recall@8 | recall@20 | MRR@20 |
|---|---|---|---|---|---|---|---|
| all gold | 4 | 3 | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.312 [0.00, 1.00] ⚠ |
| source: named_in_letter | 4 | 3 | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.312 [0.00, 1.00] ⚠ |
| kind: cfr | 3 | 2 | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.083 [0.00, 0.12] ⚠ |
| kind: fda_guidance | 1 | 1 | 1.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ |
| strict PIT (guidance issued after D excluded) | 4 | 3 | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.750 [0.00, 1.00] ⚠ | 0.346 [0.00, 1.00] ⚠ |

95% CIs are family-cluster bootstraps; ⚠ marks fewer than 10 families (unreliable).
CI detail, recall@8: [0.000, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable
CI detail, MRR@20: [0.000, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable

## Retriever: dense

| subset | queries | families | recall@1 | recall@3 | recall@8 | recall@20 | MRR@20 |
|---|---|---|---|---|---|---|---|
| all gold | 4 | 3 | 0.250 [0.00, 0.50] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.375 [0.00, 0.50] ⚠ |
| source: named_in_letter | 4 | 3 | 0.250 [0.00, 0.50] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.375 [0.00, 0.50] ⚠ |
| kind: cfr | 3 | 2 | 0.333 [0.00, 0.50] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.333 [0.00, 0.50] ⚠ |
| kind: fda_guidance | 1 | 1 | 0.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 0.500 ⚠ |
| strict PIT (guidance issued after D excluded) | 4 | 3 | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ |

95% CIs are family-cluster bootstraps; ⚠ marks fewer than 10 families (unreliable).
CI detail, recall@8: [0.000, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable
CI detail, MRR@20: [0.000, 0.500] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable

## Retriever: hybrid

| subset | queries | families | recall@1 | recall@3 | recall@8 | recall@20 | MRR@20 |
|---|---|---|---|---|---|---|---|
| all gold | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.161 [0.00, 0.50] ⚠ |
| source: named_in_letter | 4 | 3 | 0.000 [0.00, 0.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.161 [0.00, 0.50] ⚠ |
| kind: cfr | 3 | 2 | 0.000 [0.00, 0.00] ⚠ | 0.000 [0.00, 0.00] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.333 [0.00, 0.50] ⚠ | 0.048 [0.00, 0.07] ⚠ |
| kind: fda_guidance | 1 | 1 | 0.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 1.000 ⚠ | 0.500 ⚠ |
| strict PIT (guidance issued after D excluded) | 4 | 3 | 0.250 [0.00, 1.00] ⚠ | 0.250 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.500 [0.00, 1.00] ⚠ | 0.300 [0.00, 1.00] ⚠ |

95% CIs are family-cluster bootstraps; ⚠ marks fewer than 10 families (unreliable).
CI detail, recall@8: [0.000, 1.000] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable
CI detail, MRR@20: [0.000, 0.500] (2000 of 2000 resamples defined) ⚠ few clusters (3 families): CI unreliable

## Point-in-time exclusions

None.

Strict-PIT row: 0 eligible queries dropped (every gold chunk is guidance issued after the letter date).
