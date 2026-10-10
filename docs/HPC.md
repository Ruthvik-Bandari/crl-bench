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
`<PLACEHOLDER>` is left in `SCRATCH` or `APPTAINER_IMAGE`.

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

- `base_url: http://localhost:8000/v1` (the job serves on `$PORT`, default 8000)
- `model` is the Hugging Face id passed to `vllm serve`
- `revision`: pin the Hugging Face commit. A model version must be pinned (`model@revision`)
  or the runner refuses to call it.
- `context_window`: set it to vLLM's `--max-model-len` (pass it via `VLLM_ARGS`) so a prompt that
  would be truncated is reported as an error instead.
- `supports_json_schema`: verify per server before enabling it.
- Seeds: vLLM honours a per-request `seed`, and the runner sends `seed + trial_id` on every
  request, so multi-trial runs are independent and reproducible. Keep `temperature` at 0.7 for
  `trials > 1` (the runner refuses temperature 0 with several trials).

## 5. Submit

```bash
sbatch --export=ALL,MODEL=<HF_MODEL_ID>,CMD='uv run crl-bench pilot --model <ALIAS>' \
  scripts/slurm/vllm_serve_and_run.sbatch
```

Variables: `MODEL` and `CMD` (required), `PORT` (8000), `APPTAINER_IMAGE`
(`$SCRATCH/vllm-openai.sif`), `READY_TIMEOUT_S` (900), `VLLM_ARGS` (extra `vllm serve` flags,
e.g. `--max-model-len 16384`), `HF_HOME` (`$SCRATCH/hf`).

## 6. Monitor

```bash
squeue -u $USER
tail -f slurm-<JOBID>.out            # the job log, including the readiness wait
tail -f $SCRATCH/vllm-<JOBID>.log    # the vLLM server log
scancel <JOBID>                      # the trap still stops the server
```

Runs are resumable: the response cache is keyed by model, version, prompt hash, input and trial,
so resubmitting the same `CMD` after a timeout only makes the missing calls.

## 7. Copy `runs/` back

`runs/` (cache and ledger) is git-ignored. From your laptop:

```bash
rsync -av <LOGIN_HOST>:crl-bench/runs/ runs/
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
