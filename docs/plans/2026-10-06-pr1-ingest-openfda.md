# PR 1: openFDA CRL ingest

**Branch:** `feat/ingest-openfda` · **Spec:** `docs/BUILD_PLAN.md` (Week 1) and `protocols/decisions.md`

## Context
A draft implementation already exists on the branch (uncommitted):
`src/crl_bench/ingest/{__init__,download,openfda}.py`, `src/crl_bench/io.py`, the `ingest openfda`
CLI command in `src/crl_bench/cli.py`, the `LetterRecord`/`SnapshotMeta`/`ExclusionReason`
schema changes in `src/crl_bench/schemas.py`, and tests `tests/unit/test_download.py`,
`tests/unit/test_openfda.py`. mypy and pytest (54 tests) pass; `ruff check` reports 4 errors.

Real-data facts (openFDA export 2026-10-05, 458 records: 309 Approved, 149 Unapproved):
one PDF can hold several letters; two letters share file name *and* date; keys can be absent
(not null); `BL` is an alias of `BLA`; non-CRL letter types exist (TENTATIVE APPROVAL, REFUSAL
TO FILE, RESCIND COMPLETE RESPONSE, PROVISIONAL DETERMINATION); one "Under Review for Release"
placeholder has no text; 86 applications have >1 letter; a letter can list up to 4 applications.

## Global Constraints
- `make verify` must pass (ruff check, ruff format --check, mypy --strict, schema drift, pytest).
- No network in tests. Real downloads only via the CLI.
- Downloads: https only, hosts `api.fda.gov` and `download.open.fda.gov` only; atomic writes;
  an existing archive is reused only when its sha256 matches the frozen snapshot meta.
- Letter text never goes into git. Only `data/manifests/*.jsonl` and `*.meta.json` are committed.
- A frozen export date is never silently overwritten with different bytes.
- No new runtime dependencies (stdlib + pydantic + typer only).
- Match existing code style; no `# type: ignore` without a specific error code and reason.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Task 1: Finish, verify on real data, and commit the ingest
1. Fix the 4 `ruff check` errors (line length etc.) without disabling rules; run `uv run ruff format .`.
2. Add `.superpowers/` to `.gitignore`.
3. Run the real ingest: `uv run crl-bench ingest openfda`. Expect export 2026-10-05 (or newer),
   458 records (or the current count). Confirm:
   - every `letter_id` in the manifest is unique;
   - manifest rows contain no `text` field;
   - `data/raw/openfda-crl/<date>/letters.jsonl` exists and is git-ignored;
   - running the command a second time leaves the manifest and meta files byte-identical.
   Record the included/excluded counts, the exclusion breakdown by reason, the family count,
   and the number of multi-letter families in the report.
4. If real data exposes a bug or an unhandled quirk, fix it in code AND add a unit test that
   reproduces it with a synthetic record (never real letter text in tests).
5. Append decision `D-011` to `protocols/decisions.md`: snapshot source is the openFDA JSON
   export (which already contains OCR text); letter ID scheme
   `crl-<first application, compacted>-<yyyymmdd>[-n]`; families are connected components over
   shared application numbers; exclusion reasons; include the real counts from step 3.
6. Update `README.md` Quickstart with the ingest command, one line.
7. `make verify` green. Commit code, tests, manifest, meta, decisions, README, and this plan
   (one or two commits).
