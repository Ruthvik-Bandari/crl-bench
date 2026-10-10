# CRL-Bench

A citation-grounded assistant and benchmark for FDA **Complete Response Letters** (CRLs).

Given a CRL, the pipeline extracts each deficiency and the explicit FDA requests in it,
classifies it, maps it to the governing FDA/ICH/CFR guidance, and drafts a remediation
plan. Every guidance-backed action cites a passage, and a verifier flags actions the
cited passage does not support. The benchmark compares models on extraction,
citation support, request coverage, consistency, and calibration, using real FDA letters.

> Outputs are drafts for qualified regulatory reviewers, not regulatory advice.

## Status
Week 1 of 8. See [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md) and the amendment log
[`protocols/decisions.md`](protocols/decisions.md).

## Quickstart
Requires [uv](https://docs.astral.sh/uv/), Python 3.12, and Tesseract (`brew install tesseract` / `apt-get install tesseract-ocr`).

```bash
git clone https://github.com/Ruthvik-Bandari/crl-bench.git && cd crl-bench
make setup     # locked env + pre-commit hooks
make verify    # lint, strict types, schema drift, tests (what CI runs)
uv run crl-bench --help
uv run crl-bench ingest openfda   # snapshot the openFDA CRL export (text stays out of git)
uv run crl-bench ingest pdfs      # snapshot the openFDA CRL PDF archives
uv run crl-bench extract pages    # per-page text from PDFs, OCR where needed
uv run crl-bench extract letters  # canonical letter text, quality manifest and report
uv run crl-bench catalog fda-guidance  # freeze FDA's current-only guidance catalog
uv run crl-bench catalog cfr           # eCFR point-in-time existence of the cited CFR sections
uv run crl-bench catalog ich           # verified ICH guideline catalog (metadata and hashes only)
uv run crl-bench references letters    # resolve every citation in every letter; write the inventory and report
```

## Layout
```
src/crl_bench/   schemas (source of truth), hashing, CLI; pipeline stages land here
schemas/         generated JSON schemas for LLM outputs (CI checks for drift)
protocols/       annotation + evaluation protocols, dated decision log
prompts/         versioned prompt templates (hash stored on every output)
configs/         model, condition, retrieval configs
data/manifests/  provenance (sha256, URL, dates). Raw documents never go in git
tests/           unit, integration, recorded fixtures (no network in CI)
```

## Contributing
Branch from `main` (`feat/…`, `fix/…`, `exp/…`), open a PR with the template, and keep
`make verify` green. Changes that affect annotation, metrics, data, or hypotheses need an
entry in `protocols/decisions.md`.

## Data and licensing
FDA documents are U.S. government works. ICH guidelines are **not** redistributed: this
repo ships download scripts and hashes only.

Code is licensed under [Apache-2.0](LICENSE).

Authors: Ruthvik Nath Bandari, Anish Indurthy (Northeastern University, AAI 6665).
