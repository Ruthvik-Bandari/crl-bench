# data/gold

Frozen gold sets, written by `crl-bench gold freeze` (see `protocols/annotation.md` section 6 and
D-016). The gold labels hold exact quotes from the letters, so this directory is git-ignored
(except this file) until a freeze.

Produced by the full command below (every path is an annotator or adjudication file under
`annotation/gold/`, git-ignored; the main-round runbook is `annotation/README.md` section 6):

```bash
uv run crl-bench gold freeze --a1 annotation/gold/A1.jsonl --a2 annotation/gold/A2.jsonl \
    --adjudicated annotation/gold/adjudicated.jsonl \
    --adjudication-log annotation/adjudication-log.csv \
    --dev-gold annotation/gold/dev.jsonl --version v1      # --dev-gold is optional
```

Layout after that freeze (one directory, published by a single rename):

- `v1/gold-v1-test.jsonl` adjudicated gold for the gold sample (test split only)
- `v1/gold-v1-dev.jsonl` dev-split gold, present when `--dev-gold` was given (never mixed with test)
- `v1/gold-v1.meta.json` input and output hashes, sample and split hashes, canonical-text anchor,
  counts, annotator aliases, codebook version, adjudication counts
- `v1/pre-adjudication/A1.jsonl`, `A2.jsonl` copies of the annotators' own files, used for agreement

Load with `load_gold("v1", "test")` or `load_gold("v1", "dev")`; there is no combined view.

The freeze commit force-adds the files: `git add -f data/gold/v1/`. Then tag it: `git tag gold-v1` (the
command prints this; it never tags itself). After the tag, nothing here changes without a
decision-log entry in `protocols/decisions.md`. A version is never overwritten.

## Corpus v2 at the freeze (retrieval)

The retrieval corpus v1 (`data/manifests/corpus-v1.*`, D-017) is built before any gold exists. Under the `full` profile it already
holds every CDER/CBER guidance with a PDF plus the letter-cited guidance from other centers. At the freeze, a guidance
target that dev or test gold references and that v1 lacks (for example another center's guidance that no letter cites) must be added as
corpus v2. `select_documents(..., gold_targets=)` supports this in library code, but `corpus fetch` has no option that passes gold targets
yet: wiring it is a step of the freeze, followed by `corpus fetch --version v2`, `corpus build --version v2`, `retrieval index --version v2`, and a decision-log
entry with the new corpus sha. Corpus building never reads `data/gold/`. An ORACLE bundle for test items may be built only from
frozen gold (`load_gold(v, "test")`) and stays git-ignored until the freeze commit (D-017 open items).
