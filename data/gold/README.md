# data/gold

Frozen gold sets, written by `crl-bench gold freeze` (see `protocols/annotation.md` section 6 and
D-016). The gold labels hold exact quotes from the letters, so this directory is git-ignored
(except this file) until a freeze.

Layout after `crl-bench gold freeze --version v1`:

- `gold-v1-test.jsonl` adjudicated gold for the gold sample (test split only)
- `gold-v1-dev.jsonl` dev-split gold, present when `--dev-gold` was given (never mixed with test)
- `gold-v1.meta.json` input and output hashes, sample and split hashes, canonical-text anchor,
  counts, annotator aliases, codebook version, adjudication counts
- `pre-adjudication/v1/A1.jsonl`, `A2.jsonl` copies of the annotators' own files, used for agreement

Load with `load_gold("v1", "test")` or `load_gold("v1", "dev")`; there is no combined view.

The freeze commit force-adds the files: `git add -f data/gold/gold-v1-*.jsonl
data/gold/gold-v1.meta.json data/gold/pre-adjudication/v1/`. Then tag it: `git tag gold-v1` (the
command prints this; it never tags itself). After the tag, nothing here changes without a
decision-log entry in `protocols/decisions.md`. A version is never overwritten.
