# data/gold

Frozen gold sets, written by `crl-bench gold freeze` (see `protocols/annotation.md` section 6).
Letter text never lives here, but the gold labels hold exact quotes from the letters, so this
directory is git-ignored (except this file) until a freeze.

Layout after `crl-bench gold freeze --version v1`:

- `gold-v1.jsonl` adjudicated test-split gold letters (one `GoldLetter` per line)
- `gold-v1.meta.json` input hashes, counts, annotator aliases, codebook version, adjudication counts
- `pre-adjudication/v1/A1.jsonl`, `A2.jsonl` copies of the annotators' own files, used for agreement

The freeze commit force-adds these files (`git add -f data/gold/gold-v1.jsonl
data/gold/gold-v1.meta.json data/gold/pre-adjudication/v1/`). Then tag it:
`git tag gold-v1` (the command prints this; it never tags itself). After the tag, nothing here
changes without a decision-log entry in `protocols/decisions.md`. A version is never overwritten.
