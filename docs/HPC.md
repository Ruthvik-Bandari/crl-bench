# Running CRL-Bench models on the university SLURM cluster (vLLM)

Full open-weight runs use vLLM, which serves the same OpenAI-compatible API as Ollama, so the
runner and cache work unchanged. The job template is `scripts/slurm/vllm_serve_and_run.sbatch`:
it starts `vllm serve` inside an Apptainer container, waits for `/v1/models` (with a timeout),
runs your command, and always stops the server (an `EXIT` trap).

## 1. Site values (fill in once)

| value | where it goes |
|---|---|
| login host | `ssh <LOGIN_HOST>` (your cluster's login node) |
| partition | `#SBATCH --partition=<PARTITION>` |
| GPU type | `#SBATCH --gres=gpu:<GPU_TYPE>:1` (pick a GPU with enough memory for the model) |
| scratch path | `SCRATCH=<SCRATCH_PATH>` (image, Hugging Face cache, run output) |

Also set `--time` and `--mem` in the header. Edit the `#SBATCH` lines directly (SLURM reads them
before the shell runs, so they cannot use variables). The script refuses to start while a
`<PLACEHOLDER>` is left in `SCRATCH` or `APPTAINER_IMAGE`. `tests/unit/test_sbatch.py` exercises
the script with stub `apptainer` and `curl` programs.

### Northeastern Explorer

| value | Explorer |
|---|---|
| login host | `ssh explorer` (alias; the second login node is `explorer-01`) |
| downloads | `ssh explorer-xfer` (transfer node; compute nodes have no internet) |
| Slurm account | `aai6610.202610` |
| partitions | `gpu` (8 h limit), `gpu-short` (2 h limit) |
| GPUs | `a100`, `h200`, `v100-sxm2`, `v100-pcie`, `t4` (request e.g. `--gres=gpu:a100:1`) |
| scratch | `/scratch/$USER` |

The committed template keeps its `<PLACEHOLDER>` `#SBATCH` lines; site values are not committed.
On the cluster (GNU sed), generate a site copy instead (no real usernames in the repository):

```bash
sed -e 's/<PARTITION>/gpu-short/' -e 's/<GPU_TYPE>/a100/' -e 's/<HH:MM:SS>/02:00:00/' \
    -e 's/<MEM, e.g. 64G>/64G/' \
    -e '/^#SBATCH --job-name/a #SBATCH --account=aai6610.202610' \
    scripts/slurm/vllm_serve_and_run.sbatch > $SCRATCH/vllm_serve_and_run.site.sbatch
sbatch --export=ALL,SCRATCH=/scratch/$USER,... $SCRATCH/vllm_serve_and_run.site.sbatch
```

Note the `SCRATCH=<...>` default inside the script is still a placeholder: export `SCRATCH`.

## 2. Build or pull the vLLM image (once)

On a node that allows it (often the login node or an interactive job), keep the cache on scratch:

```bash
export APPTAINER_CACHEDIR=$SCRATCH/apptainer-cache
apptainer pull $SCRATCH/vllm-openai.sif docker://vllm/vllm-openai:<PINNED_TAG>
```

Pin a tag (not `latest`) and record it in the run notes. If the cluster cannot reach Docker Hub,
build the `.sif` elsewhere and copy it to `$SCRATCH`.

### Alternative: vLLM in a Python venv (no Apptainer)

Where Apptainer exists only on login nodes (and heavy work there is forbidden), install vLLM into
a venv on scratch instead, on a node with internet, and point the job at it with `VLLM_BIN`:

```bash
export UV_CACHE_DIR=$SCRATCH/uv-cache HF_HOME=$SCRATCH/hf   # caches on scratch, never in $HOME
uv venv $SCRATCH/venvs/vllm-<PINNED_VERSION>
uv pip install --python $SCRATCH/venvs/vllm-<PINNED_VERSION>/bin/python vllm==<PINNED_VERSION>
# at submit time: --export=ALL,VLLM_BIN=$SCRATCH/venvs/vllm-<PINNED_VERSION>/bin/vllm,...
```

When `VLLM_BIN` is set the job runs `"$VLLM_BIN" serve "$MODEL" --revision "$REVISION" --port
"$PORT" --host 127.0.0.1 $VLLM_ARGS` directly with `HF_HOME` exported, skips the image checks and
exits 2 if `VLLM_BIN` is not an executable file. The readiness wait, port and revision
cross-checks and server shutdown are identical to the Apptainer path. Pin the vLLM version.

## 3. Get the code and a Python environment

```bash
ssh <LOGIN_HOST>
git clone <REPO_URL> crl-bench && cd crl-bench
uv sync --locked            # or: module load python && pip install -e .
```

Copy the (git-ignored) letter text over from your laptop: `data/interim/letters/<export>/`.

Compute nodes may be offline: install on the login node, then run with the environment frozen
and no network, for example `CMD='uv run --frozen --offline crl-bench pilot ...'` (or export
`UV_OFFLINE=1`).

## 4. Model config for vLLM

Uncomment and adjust the `vllm-*` example in `configs/models.yaml`:

- `base_url: http://localhost:8000/v1`. The job serves on `$PORT` (default 8000) and **refuses to
  start unless that port equals the port in the `base_url` of `MODEL_ALIAS`'s entry** (it parses
  `configs/models.yaml` with Python and PyYAML; set `PYTHON` to an interpreter that has `yaml`,
  for example the project's `.venv/bin/python`).
- `model` is the Hugging Face id passed to `vllm serve`.
- `revision`: the Hugging Face commit sha. **It must be set in `models.yaml`** (a null or empty
  `revision` fails the job before vLLM starts): the job runs
  `vllm serve "$MODEL" --revision "$REVISION"`, and the runner builds the pinned version
  (`model@revision`) from the same entry; an unpinned model is refused. `MODEL` and `REVISION`
  are optional in the submission: when unset they are taken from the yaml entry of
  `MODEL_ALIAS`, and when set they must equal it (a mismatch fails the job), so the served
  weights and the cache key cannot disagree.
- `context_window`: set it to vLLM's `--max-model-len` (pass `VLLM_ARGS='--max-model-len 32768'`,
  matching the full-run entry `ollama-crl-qwen2.5-14b-32k`) so a prompt that would be truncated
  is reported as an error instead. Set `task_max_tokens: {T1: 8192, T2: 1024}` as well: the
  longest letter needs about 10.4k input tokens and a T1 answer can exceed 4096 tokens.
- `supports_json_schema`: verify per server before enabling it.
- `vllm-mistral-small-24b` needs two more flags in `VLLM_ARGS` (D-021, amended 2026-11-19):
  `--tokenizer-mode mistral --structured-outputs-config {"backend":"guidance"}` (no spaces inside the JSON, because
  `VLLM_ARGS` is split on whitespace). The dev smoke used, on one H200,
  `VLLM_ARGS='--max-model-len 32768 --gpu-memory-utilization 0.92 --enforce-eager --tokenizer-mode mistral --structured-outputs-config {"backend":"guidance"}'`.
  Do not use `disable_any_whitespace` with it: T1 then returns far fewer deficiencies and every T4 request is rejected (HTTP 400).
- Seeds: vLLM honours a per-request `seed`, and the runner sends `seed + trial_id` on every
  request, so multi-trial runs are independent, and reproducible on the same server build and
  hardware (not across vLLM versions or GPUs). Keep `temperature` at 0.7 for
  `trials > 1` (the runner refuses temperature 0 with several trials).

Compute nodes often have no internet. Download the model once on a node that does (this fills
`$HF_HOME`), then submit jobs with `HF_HUB_OFFLINE=1` in the environment so vLLM and the
Hugging Face libraries never try the network:

```bash
HF_HOME=$SCRATCH/hf huggingface-cli download <HF_MODEL_ID> --revision <HF_COMMIT_SHA>
```

## 5. Submit

```bash
sbatch --export=ALL,MODEL=<HF_MODEL_ID>,REVISION=<HF_COMMIT_SHA>,MODEL_ALIAS=<ALIAS>,HF_HUB_OFFLINE=1,\
CMD='uv run crl-bench run --matrix dev --models <ALIAS>' scripts/slurm/vllm_serve_and_run.sbatch
```

The `dev` matrix (and later `test`, once the gold is frozen and tagged) needs the frozen contexts and gold on the
cluster; `docs/RUNS.md` lists what to copy. Required variables: `MODEL_ALIAS`, `CMD`. Optional: `MODEL`, `REVISION` (cross-checked against
`models.yaml`, see section 4), `PORT` (8000), `READY_POLL_S` (2),
`APPTAINER_IMAGE` (`$SCRATCH/vllm-openai.sif`), `VLLM_BIN` (venv path, see section 2), `READY_TIMEOUT_S` (900), `VLLM_ARGS` (extra
`vllm serve` flags, split on whitespace without globbing), `HF_HOME` (`$SCRATCH/hf`), `WORKDIR` (`$SCRATCH/work/<jobid>`), `PYTHON`.

`CMD` is trusted shell code: it is run with `bash -c` as you, so never build it from untrusted
input.

The job rsyncs the repository (without `.git`, `.venv` and `runs/`) into `WORKDIR` and runs `CMD`
there, so the cache, ledger and reports land on scratch, not in your home directory. The server
is stopped on every exit path: success, `CMD` failure (its exit status is the job's), readiness
timeout, `scancel` and time limit (SIGTERM, exit 143).

### Retrieval contexts on Explorer (CPU job, same working copy)

`retrieval contexts` encodes queries with bge-m3 on CPU, so build the `#d` bundles in a CPU job on
`short` between the T1 job and the retrieval job, not inside a GPU job, where the GPU sits idle. Keep one
`WORKDIR` for all three jobs so they share the T1 cache. The smoke matrices name the Mac Ollama alias:
pass `--models vllm-qwen2.5-14b` to both `run` and `retrieval contexts` rather than editing
`configs/runs.yaml`. The encoder loads from the pinned snapshot in `HF_HOME` with `HF_HUB_OFFLINE=1`; it
must be downloaded once on `explorer-xfer`. Submit the retrieval job with `--dependency=afterok:<cpu job>`.

Copy the code with `rsync` and check its exit status (`rsync ...; echo $?`): a broken transfer that is
piped into `grep` or `tail` looks like a success and leaves a mixed old and new tree on scratch. Expect the
vLLM start (imports, then weights from scratch) to take about 13 minutes on H200, and the cluster may
warn that the GPU is idle during it.

## 6. Monitor

```bash
squeue -u $USER
tail -f slurm-<JOBID>.out            # the job log, including the readiness wait
tail -f $SCRATCH/vllm-<JOBID>.log    # the vLLM server log
scancel <JOBID>                      # the trap still stops the server
```

Runs are resumable: the response cache is keyed by model, version, prompt hash, input and trial.
To resume, copy the earlier `runs/` into the new working copy (or set `WORKDIR` to the same
directory) and resubmit the same `CMD`; only the missing calls are made.

## 7. Copy results back

`runs/` (cache and ledger) is git-ignored. The job's results are in `$WORKDIR`; from your laptop:

```bash
rsync -av --ignore-existing <LOGIN_HOST>:<SCRATCH_PATH>/work/<JOBID>/runs/cache/ runs/cache/
rsync -av <LOGIN_HOST>:<SCRATCH_PATH>/work/<JOBID>/runs/ledger/ runs/ledger/
rsync -av <LOGIN_HOST>:<SCRATCH_PATH>/work/<JOBID>/reports/ reports/
```

Why `--ignore-existing` for the cache: records are content-addressed and **never overwritten**
(a different record at an existing key is a nondeterminism bug that must surface, not be
silently replaced), and a plain `rsync -av` would overwrite a local file whose content differs
(for example a record written twice with different timestamps or metadata). The ledger has one
file per writer, so those files never collide and a plain copy is safe. Then re-run the report command locally: with
a warm cache it makes no calls.

## Local Mac path (Ollama)

Start Ollama with `OLLAMA_NUM_PARALLEL=1` so seeded sampling is reproducible:

```bash
OLLAMA_NUM_PARALLEL=1 ollama serve
```

Ollama's OpenAI-compatible endpoint uses the model's default `num_ctx` and silently truncates
longer prompts, so the pilot uses a derived model with a 16k context (see the README and D-015).

## Publishing the raw cache (sha256-pinned release tarball)

`runs/` is git-ignored: the committed record of a pilot is the text-free scored fixture plus the
report (`README.md`, "Reproduce the pilot tables"). To let others re-run offline from the raw
model responses, publish the cache as a release asset, pinned by hash. This is documentation
only; nothing is published by the code. The cache holds model output, so check the data license
of the letters before uploading anything that quotes them.

GNU tar is required (`--sort`, `--owner` and `--mtime` are not in macOS bsdtar): on macOS run
`brew install gnu-tar` and use `gtar` in place of `tar` below. `sha256sum` is `shasum -a 256` on macOS.

```bash
# from the repo root, after `crl-bench run --matrix <name> --dry-run` (or `crl-bench runs missing ...`) reports nothing missing
tar --sort=name --mtime='UTC 1970-01-01' --owner=0 --group=0 --numeric-owner \
    -czf crl-bench-cache-<export>-<model>.tar.gz runs/cache runs/ledger
sha256sum crl-bench-cache-<export>-<model>.tar.gz > crl-bench-cache-<export>-<model>.sha256
gh release create cache-<export> crl-bench-cache-*.tar.gz crl-bench-cache-*.sha256
```

Record the tarball name and its sha256 in the PR or `protocols/decisions.md`. To use it:

```bash
curl -L -o cache.tar.gz <release asset url>
echo "<sha256>  cache.tar.gz" | sha256sum -c -      # must print: cache.tar.gz: OK
tar -xzf cache.tar.gz                                # creates runs/cache and runs/ledger
uv run crl-bench pilot --offline --t1-prompt <name>  # no model server needed
```

Extract into a checkout without a `runs/` directory: `tar` overwrites files, while the cache
itself never replaces an entry (identical is a no-op, a differing one is refused).
