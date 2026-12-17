# Runs: from the freeze to the scores

The decisions are in `protocols/decisions.md` D-018 (with D-015, D-016 and D-017). This page is the
operating order. Every command and flag below is in `crl-bench <command> --help`.

## The order of a full run

Nothing touches the test split before step 1 is done: every test operation needs the frozen gold
(`load_gold(v, "test")`) **and** the git tag `gold-<v>`, with `--gold-dir`, `--manifest-dir` and
`--export` at their defaults. There is no override.

1. **Freeze** the gold (`annotation/README.md`, "Freeze"): `crl-bench gold freeze ...`, commit, `git tag gold-v1`.
   Before it, only the dev matrices run (`smoke-dev`, `dev`), on pilot letters or on a dev gold file.
2. **Corpus v2** at the freeze: every guidance target of dev or test gold is added (`data/gold/README.md`, D-017 open items). The
   `test` matrix names `corpus: v2` and refuses while it is absent. Rebuild the index (`crl-bench retrieval index`).
3. **Contexts.** Freeze the passages each item will be shown:

   ```bash
   uv run crl-bench retrieval contexts --matrix dev --condition retrieval
   uv run crl-bench retrieval contexts --matrix dev --condition oracle     # #g items only
   ```

   The `#d` bundles depend on the model's own T1 output, so build them after the T1 phase of that model (a run does T1 first, then
   needs the `#d` bundles; run it twice, or run T1 first). Only dev `#d` bundles are committed; every `#g` and test bundle stays
   in git-ignored `data/contexts/` (C1). A frozen file is never overwritten; to rebuild one deliberately, delete its `.meta.json`.
4. **Dry-run.** `uv run crl-bench run --matrix <name> --dry-run` (see "Reading the dry-run" below). No network, no provider.
5. **Run.** `uv run crl-bench run --matrix <name>`. The model must be local, or `--allow-paid --budget-usd <X>` with its key and
   prices set. The report is `reports/run-<matrix>-<model>.md` (a test matrix writes to git-ignored `runs/reports/`).
   `uv run crl-bench run --matrix <name> --offline` re-renders it from the cache with 0 calls; it refuses (one line, nothing
   written) when the cache is incomplete: an unknown model version, an absent or error cell, or a letter without T1 trial 0.
6. **Score.** Dev: `crl-bench score --split dev --dev-gold <file> --model <alias> --out reports/score-dev-<alias>.md`, with
   `--condition retrieval|oracle --contexts data/contexts/contexts-v1-<condition>-dev-g.jsonl` for the RAG conditions (add
   `--verify-contexts` to rebuild every bundle's input hash from the corpus text). Baselines:
   `crl-bench score baseline --split dev --dev-gold <file> --out reports/baselines-v1-dev.md`. Test (after the freeze):
   `--gold v1 --split test`; and `crl-bench score gold-free --gold v1 --model <alias> --out runs/reports/gold-free-<alias>.md`
   for the unannotated test letters.
   Every score report has a section "H4 exposure proxy (approved vs unapproved archive)" (D-020): T1 F1, T1 request coverage and T2
   accuracy per `source_archive`, with the approved - unapproved difference and a joint family-bootstrap CI. It is an exposure proxy,
   not a contamination test (D-005); an empty stratum prints `n/a`. T4 support is not in it (`score remediation`).

## T4 (remediation plans, PR 8, D-019)

T4 runs after the T2 phase of the same model, in the same order: **T2 contexts → T4 run → `verify run` → score**.

1. The T4 RETRIEVAL cells reuse the frozen T2 bundles (`retrieval contexts` as above; there are no new contexts files). ORACLE is `#g` only.
   `#d` T4 cells exist only after the model's T1 trial 0 (the matrix `smoke-dev-t4` has no T1 task: run `smoke-dev` first).
2. `uv run crl-bench run --matrix smoke-dev-t4 --dry-run`, then `run --matrix smoke-dev-t4` (local Ollama, $0; the 16k alias has
   `task_max_tokens.T4: 2048`), then `--offline`. The matrices are `smoke-dev-t4`, `dev-t4` and `test-t4` (a test matrix needs C2: the
   frozen gold and its tag). The report is `reports/run-<matrix>-<model>.md`; it prints the T4 prompt shas and, without a chunk store,
   "T4 RAG inputs checked by bundle and request hash".
3. `uv run crl-bench verify run --matrix smoke-dev-t4` (needs `uv sync --extra verify`; prints counts only, never a score).
4. `uv run crl-bench score remediation --matrix smoke-dev-t4 --model <alias>` writes `reports/score-t4-<matrix>-<model>.md` (dev; carries the
   PROVISIONAL threshold banner until a lock exists). On a test matrix `run` and `verify run` need C2; `score remediation` and `audit sample|export|report`
   additionally need the release threshold lock (`audit import` needs C2 only) (devset `v1`, `--threshold-lock`), and a test report goes to git-ignored `runs/reports/`.
   **For the dev matrix that feeds the verifier dev set the order differs** (no dev score before both raters have labelled): T4 run →
   `verify devset sample` → `verify devset export` → label (R1 all, R2 the overlap) and `verify devset import` → `verify run` →
   `verify threshold` → `score remediation` (`docs/VERIFIER.md`). The `smoke-dev-t4` steps above are a practice pipeline check.
5. The dev set, the threshold lock and the audit: `docs/VERIFIER.md`.

## Resuming a run

The cache (`runs/cache`) is keyed by model, version, prompt, input and trial; a run asks it first and makes only the missing calls.
Interrupt a run (ctrl-C) and start the same command again: it makes exactly the remaining calls and ends with items x trials distinct
records. An `error` (server down, context overflow, a suspected truncation) is not cached and is retried; a cached `format_failure`
or `refusal` is a completed run and is not retried. A T1 `error` from the 16k model's context limit stays missing and is listed in the
report; the letter is never truncated to fit. Resume with the server down and you get `error`s, not cache hits (the version is
pinned before the lookup). The smoke run is the worked example: 265 planned calls = 11 (interrupted at SIGINT, exit 130, mid-T1) +
254 (the resume), D-018 item 8.

## Merging HPC results

Run the job with `scripts/slurm/vllm_serve_and_run.sbatch` (`docs/HPC.md`), e.g.
`CMD='uv run crl-bench run --matrix dev --models <ALIAS>'`. It works in a scratch copy; bring the results back with:

```bash
rsync -av --ignore-existing <LOGIN_HOST>:<SCRATCH>/work/<JOBID>/runs/cache/ runs/cache/
rsync -av <LOGIN_HOST>:<SCRATCH>/work/<JOBID>/runs/ledger/ runs/ledger/
```

`--ignore-existing` matters: records are content-addressed and never overwritten, so a different record at an existing key is a
nondeterminism bug that must surface, not be replaced. The ledger is one file per writer, so a plain copy is safe. The cluster needs
the frozen contexts (`data/contexts/`, `data/manifests/contexts/`), the gold or dev-gold file and `data/interim` letter text to run;
copy them in (they are git-ignored or not in the repository). Then `crl-bench run --matrix <name> --offline` locally: a warm cache
makes no calls.

## Reading the dry-run

```
matrix smoke-dev (dev, trials 3); model versions:
  <alias>: <name>@sha256:<digest>            # "unknown": no cached T1 record, so every cell reads as absent
task  condition     model  cells cached missing max_calls max_cost_usd
T1    closed_book   <alias> 30 21 9 (absent 9, error 0) 18 0.00
```

- **cells**: items x trials the matrix wants; **cached**: cells with a usable record (version, prompt, input and, for retrieval,
  corpus/config/index-view params all match); **missing**: the rest, as `absent` (never run, or a stale record of other inputs) or
  `error`; **max_calls**: 2 per missing cell (the call plus one repair); **max_cost_usd**: 0.00 for a local model, `unbounded` for a
  priced model with no `context_window`.
- `T1 inputs unchecked`: there is no `data/interim` letter text, so T1 cells match on item, version and prompt only.
- `pending #d: <alias>: N letters have no T1 trial 0 yet`: their `#d` items do not exist until T1 runs, so they are not in the cell
  counts; the next line bounds their T2 calls with `ASSUMED_MAX_DEFICIENCIES` = 25 per letter (an assumption; the pilot maximum is 12).
- `skipped N items: <condition> <alias>: no bundle: run crl-bench retrieval contexts --matrix <name>`: freeze the contexts first.
- `billing <alias>: local | PAID`: a PAID model is refused by a real run without `--allow-paid`.

## How Anish verifies PR 7 (blindness-safe)

He reads only committed code, committed manifests and the synthetic golden fixtures. He does **not** open `reports/`, `runs/`,
`data/contexts/`, `annotation/pilot-reference-audit*.csv` or any audit file, and does **not** run `crl-bench retrieval contexts`,
`crl-bench run` without `--dry-run`, or any `crl-bench score` command.

1. `make verify` in a fresh clone (`uv sync --locked` first). It runs offline, without the `[dense]` extra, and includes the
   golden-file test. The fixtures in `tests/fixtures/golden/` (three invented letters, hand-written gold, a synthetic corpus, recorded
   responses, expected reports) are synthetic, so he may open them.
2. `uv run crl-bench run --matrix smoke-dev --dry-run --runs-dir "$(mktemp -d)"`: every cell is absent, the version is `unknown`,
   `billing ... local`, exit 0. It reads committed manifests only and writes nothing.
3. Paid-guard refusals, with a temporary models file:

   ```bash
   T=$(mktemp -d); cat > "$T/models.yaml" <<'YAML'
   hosted-x:
     provider: openai_compatible
     base_url: https://api.example.invalid/v1
     model: some-model
     api_key_env: SOME_API_KEY
     params: {temperature: 0.7, max_tokens: 4096, seed: 0}
     price_in_per_mtok: 1.0
     price_out_per_mtok: 2.0
     supports_json_schema: true
     revision: abc
   YAML
   uv run crl-bench run --matrix smoke-dev --models hosted-x --models-path "$T/models.yaml" --dry-run --runs-dir "$(mktemp -d)" | tail -1
   uv run pytest tests/unit/test_provider_guard.py -q
   ```

   The first prints `billing hosted-x: PAID`. The unit tests show the refusals: a hosted URL, a set `api_key_env` or a price is
   refused without `--allow-paid`; `--allow-paid` without the key or without both prices or a budget is refused; a set environment
   variable unlocks nothing; the error text never contains the variable's value.
4. `uv run crl-bench run --matrix test --dry-run --runs-dir "$(mktemp -d)"` must refuse (exit 1, one line: the frozen gold does not
   load and no test-split operation runs before the freeze, C2). After the freeze it needs the tag `gold-v1` as well.

## How Anish verifies PR 8 (blindness-safe)

He reads only committed code, committed manifests and the synthetic golden fixtures. Before the freeze tag he does **not** open
`annotation/verifier/`, `annotation/audit/`, `runs/verifier/`, `reports/score-t4-*`, `reports/verifier-threshold-*` or `reports/run-*`,
and does **not** run `crl-bench verify run`, `crl-bench verify devset export`, `crl-bench score remediation` on dev, or `crl-bench run`
without `--dry-run`.

1. `make verify` in a fresh clone (`uv sync --locked` first). It includes the T4 golden test; `tests/fixtures/golden/t4/` is synthetic and
   may be opened.
2. `uv run crl-bench run --matrix smoke-dev-t4 --dry-run --runs-dir "$(mktemp -d)"`: no T4 cell exists yet (no cached T1), the pending
   letters are listed, `billing ... local`, exit 0.
3. These must refuse (exit 1, one line: C2 or no lock): `uv run crl-bench run --matrix test-t4 --dry-run`,
   `uv run crl-bench audit sample --matrix test-t4` and `uv run crl-bench score remediation --matrix test-t4 --model ollama-crl-qwen2.5-14b-32k`.
4. `uv run crl-bench verify pin` prints the pinned model, revision, weights sha256 and size. Optionally, with `uv sync --extra verify`,
   `CRL_BENCH_LIVE=1 uv run pytest tests/unit/test_minicheck_live.py` (it uses the synthetic README pair: 0.98059 and 0.00712).
5. Optionally `uv sync --locked` and `make verify` again, to confirm the extra did not leak into CI.

For the dev-set packet he receives only `packet-<devset>-R2.md`, after returning his A2 export; for the audit, only `annotation/audit/packet-R2.md`
(never the key), and he returns his sheets before any audit report is made.

## Exploratory Claude arm (D-026)

Dev gold only, never the test split, never pooled with the headline models. Needs the Claude Code CLI logged in.

```bash
python scripts/claude_cli_shim.py --model claude-sonnet-5-5 --port 18930 &      # local bridge to `claude -p`
uv run crl-bench run --matrix claude-dev --matrix-path configs/exploratory/runs.yaml \
    --models-path configs/exploratory/models.yaml --reports-dir reports/exploratory
uv run crl-bench score --split dev --gold v1 --model claude-cli-sonnet-5-5 \
    --out reports/exploratory/score-dev-claude-cli-sonnet-5-5.md
```

## Presentation demo

`uv run python scripts/present/server.py` serves a local page on http://127.0.0.1:8770: the pipeline, the dev-gold
scoreboard (parsed from `reports/exploratory/score-dev-*.md`), format reliability (parsed from the `run-*` reports) and a
letter explorer that replays cached model outputs against the frozen dev gold. Replay only; letter text is read at request
time from the git-ignored `data/interim/` and never written.
