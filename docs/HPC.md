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

## 2. Build or pull the vLLM image (once)

On a node that allows it (often the login node or an interactive job), keep the cache on scratch:

```bash
export APPTAINER_CACHEDIR=$SCRATCH/apptainer-cache
apptainer pull $SCRATCH/vllm-openai.sif docker://vllm/vllm-openai:<PINNED_TAG>
```

Pin a tag (not `latest`) and record it in the run notes. If the cluster cannot reach Docker Hub,
build the `.sif` elsewhere and copy it to `$SCRATCH`.

## 3. Get the code and a Python environment

```bash
ssh <LOGIN_HOST>
git clone <REPO_URL> crl-bench && cd crl-bench
uv sync --locked            # or: module load python && pip install -e .
```

Copy the (git-ignored) letter text over from your laptop: `data/interim/letters/<export>/`.

## 4. Model config for vLLM

Uncomment and adjust the `vllm-*` example in `configs/models.yaml`:

- `base_url: http://localhost:8000/v1`. The job serves on `$PORT` (default 8000) and **refuses to
  start unless that port equals the port in the `base_url` of `MODEL_ALIAS`'s entry** (it parses
  `configs/models.yaml` with Python and PyYAML; set `PYTHON` to an interpreter that has `yaml`,
  for example the project's `.venv/bin/python`).
- `model` is the Hugging Face id passed to `vllm serve`.
- `revision`: the Hugging Face commit sha. **`REVISION` is required**: the job runs
  `vllm serve "$MODEL" --revision "$REVISION"`, and the runner needs the same value in
  `models.yaml` to build a pinned version (`model@revision`); an unpinned model is refused.
- `context_window`: set it to vLLM's `--max-model-len` (pass `VLLM_ARGS='--max-model-len 32768'`,
  matching the full-run entry `ollama-crl-qwen2.5-14b-32k`) so a prompt that would be truncated
  is reported as an error instead. Set `task_max_tokens: {T1: 8192, T2: 1024}` as well: the
  longest letter needs about 10.4k input tokens and a T1 answer can exceed 4096 tokens.
- `supports_json_schema`: verify per server before enabling it.
- Seeds: vLLM honours a per-request `seed`, and the runner sends `seed + trial_id` on every
  request, so multi-trial runs are independent and reproducible. Keep `temperature` at 0.7 for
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
CMD='uv run crl-bench pilot --model <ALIAS>' scripts/slurm/vllm_serve_and_run.sbatch
```

Required variables: `MODEL`, `REVISION`, `MODEL_ALIAS`, `CMD`. Optional: `PORT` (8000),
`APPTAINER_IMAGE` (`$SCRATCH/vllm-openai.sif`), `READY_TIMEOUT_S` (900), `VLLM_ARGS` (extra
`vllm serve` flags), `HF_HOME` (`$SCRATCH/hf`), `WORKDIR` (`$SCRATCH/work/<jobid>`), `PYTHON`.

The job rsyncs the repository (without `.git`, `.venv` and `runs/`) into `WORKDIR` and runs `CMD`
there, so the cache, ledger and reports land on scratch, not in your home directory. The server
is stopped on every exit path: success, `CMD` failure (its exit status is the job's), readiness
timeout, `scancel` and time limit (SIGTERM, exit 143).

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
rsync -av <LOGIN_HOST>:<SCRATCH_PATH>/work/<JOBID>/runs/ runs/
rsync -av <LOGIN_HOST>:<SCRATCH_PATH>/work/<JOBID>/reports/ reports/
```

Records are content-addressed and never overwritten, and the ledger has one file per writer, so
merging two machines' `runs/` directories is safe. Then re-run the report command locally: with
a warm cache it makes no calls.

## Local Mac path (Ollama)

Start Ollama with `OLLAMA_NUM_PARALLEL=1` so seeded sampling is reproducible:

```bash
OLLAMA_NUM_PARALLEL=1 ollama serve
```

Ollama's OpenAI-compatible endpoint uses the model's default `num_ctx` and silently truncates
longer prompts, so the pilot uses a derived model with a 16k context (see the README and D-015).
