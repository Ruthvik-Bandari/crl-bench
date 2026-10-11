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
