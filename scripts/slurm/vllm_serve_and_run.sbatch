#!/bin/bash
# Serve a model with vLLM (inside Apptainer, or from a venv) and run a CRL-Bench command against it.
#
# Submit (from the repository root):
#   sbatch --export=ALL,MODEL=Qwen/Qwen3-8B,REVISION=<HF_COMMIT_SHA>,MODEL_ALIAS=vllm-qwen3-8b,\
#   CMD='uv run crl-bench run --matrix dev --models vllm-qwen3-8b' scripts/slurm/vllm_serve_and_run.sbatch
# See docs/HPC.md. Every <PLACEHOLDER> below is a site value you must replace.
#
# SECURITY: CMD is trusted shell code. It is run with `bash -c` as you; never build it from
# untrusted input. VLLM_ARGS is split on whitespace into words (no globbing, no quoting).
# Venv alternative: when VLLM_BIN is set (e.g. /scratch/$USER/venvs/vllm-0.31.0/bin/vllm), that
# executable serves directly with HF_HOME exported, and no Apptainer image is needed (use this
# where Apptainer exists only on login nodes). Keep UV_CACHE_DIR and HF_HOME on scratch, not $HOME.
# MODEL and REVISION are optional: when unset they are taken from configs/models.yaml
# (`model`, `revision` of MODEL_ALIAS); when set they must equal those values, so the served
# weights and the cache key's pinned version can never disagree. A null/empty `revision` fails.
#
# ---- site values (placeholders; set once for your cluster) ---------------------------------
#SBATCH --job-name=crl-bench-vllm
#SBATCH --partition=<PARTITION>
#SBATCH --gres=gpu:<GPU_TYPE>:1
#SBATCH --time=<HH:MM:SS>
#SBATCH --mem=<MEM, e.g. 64G>
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm-%j.out
# Login host (for docs/HPC.md only): <LOGIN_HOST>
# Scratch path (models, image, working copy, runs): SCRATCH=<SCRATCH_PATH, e.g. /scratch/$USER>
# ----------------------------------------------------------------------------------------------
set -euo pipefail

SCRATCH="${SCRATCH:-<SCRATCH_PATH>}"
APPTAINER_IMAGE="${APPTAINER_IMAGE:-$SCRATCH/vllm-openai.sif}"
MODEL="${MODEL:-}"        # optional; checked against / taken from configs/models.yaml
REVISION="${REVISION:-}"  # optional; a model version must be pinned (see the header)
MODEL_ALIAS="${MODEL_ALIAS:?set MODEL_ALIAS, the entry in configs/models.yaml that CMD uses}"
PORT="${PORT:-8000}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
READY_POLL_S="${READY_POLL_S:-2}"
HF_HOME="${HF_HOME:-$SCRATCH/hf}"
CMD="${CMD:?set CMD, the command to run once the server is ready}"
SRC_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
WORKDIR="${WORKDIR:-$SCRATCH/work/${SLURM_JOB_ID:-local}}"
SERVER_LOG="${SERVER_LOG:-$SCRATCH/vllm-${SLURM_JOB_ID:-local}.log}"
PYTHON="${PYTHON:-python3}"

VLLM_BIN="${VLLM_BIN:-}"  # optional: a vLLM executable (venv) used instead of Apptainer
if [ -n "$VLLM_BIN" ]; then
  case "$SCRATCH" in
    *"<"*) echo "replace the <PLACEHOLDER> site values first (see docs/HPC.md)" >&2; exit 2 ;;
  esac
  [ -f "$VLLM_BIN" ] && [ -x "$VLLM_BIN" ] || {
    echo "VLLM_BIN is not an executable file: $VLLM_BIN" >&2; exit 2; }
else
  case "$SCRATCH$APPTAINER_IMAGE" in
    *"<"*) echo "replace the <PLACEHOLDER> site values first (see docs/HPC.md)" >&2; exit 2 ;;
  esac
  [ -f "$APPTAINER_IMAGE" ] || { echo "image not found: $APPTAINER_IMAGE" >&2; exit 2; }
fi

# The yaml entry of MODEL_ALIAS is the source of truth: the port CMD talks to, and the model and
# the pinned revision that vLLM must serve (the runner builds the cache key from the same entry).
CONFIG="$("$PYTHON" - "$SRC_DIR/configs/models.yaml" "$MODEL_ALIAS" <<'PY'
import sys
from urllib.parse import urlparse

import yaml

entry = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))[sys.argv[2]]
print(urlparse(entry["base_url"]).port)
print(entry.get("model") or "")
print(entry.get("revision") or "")
PY
)"
CONFIG_PORT="$(printf '%s\n' "$CONFIG" | sed -n 1p)"
CONFIG_MODEL="$(printf '%s\n' "$CONFIG" | sed -n 2p)"
CONFIG_REVISION="$(printf '%s\n' "$CONFIG" | sed -n 3p)"
if [ "$CONFIG_PORT" != "$PORT" ]; then
  echo "PORT=$PORT but configs/models.yaml:$MODEL_ALIAS uses port $CONFIG_PORT; make them equal" >&2
  exit 2
fi
if [ -z "$CONFIG_REVISION" ]; then
  echo "configs/models.yaml:$MODEL_ALIAS has no revision; pin the Hugging Face commit sha" >&2
  exit 2
fi
if [ -n "$MODEL" ] && [ "$MODEL" != "$CONFIG_MODEL" ]; then
  echo "MODEL=$MODEL differs from configs/models.yaml:$MODEL_ALIAS model $CONFIG_MODEL" >&2
  exit 2
fi
if [ -n "$REVISION" ] && [ "$REVISION" != "$CONFIG_REVISION" ]; then
  echo "REVISION=$REVISION differs from configs/models.yaml:$MODEL_ALIAS revision" \
    "$CONFIG_REVISION" >&2
  exit 2
fi
MODEL="$CONFIG_MODEL"
REVISION="$CONFIG_REVISION"
# Word-split VLLM_ARGS into an array (read does not glob), so a stray * never expands.
read -r -a VLLM_ARGV <<<"${VLLM_ARGS:-}"

SERVER_PID=""
CMD_PID=""
# shellcheck disable=SC2329  # called from the traps below
stop_pid() {
  local pid="$1"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 50); do kill -0 "$pid" 2>/dev/null || return 0; sleep 0.1; done
    kill -9 "$pid" 2>/dev/null || true
  fi
}
# shellcheck disable=SC2329  # called from the traps below
cleanup() {
  trap - EXIT
  stop_pid "$CMD_PID"
  if [ -n "$SERVER_PID" ]; then echo "stopping vLLM (pid $SERVER_PID)"; fi
  stop_pid "$SERVER_PID"
  # A signal can land between launching CMD and recording CMD_PID; stop any job still left.
  for pid in $(jobs -p); do stop_pid "$pid"; done
}
trap cleanup EXIT
trap 'cleanup; exit 143' TERM INT

mkdir -p "$HF_HOME"
echo "starting vLLM: $MODEL@$REVISION on port $PORT (log: $SERVER_LOG)"
if [ -n "$VLLM_BIN" ]; then
  export HF_HOME
  "$VLLM_BIN" serve "$MODEL" --revision "$REVISION" --port "$PORT" --host 127.0.0.1 \
    ${VLLM_ARGV[@]+"${VLLM_ARGV[@]}"} \
    >"$SERVER_LOG" 2>&1 &
else
  apptainer exec --nv --bind "$HF_HOME:$HF_HOME" --env HF_HOME="$HF_HOME" "$APPTAINER_IMAGE" \
    vllm serve "$MODEL" --revision "$REVISION" --port "$PORT" --host 127.0.0.1 \
    ${VLLM_ARGV[@]+"${VLLM_ARGV[@]}"} \
    >"$SERVER_LOG" 2>&1 &
fi
SERVER_PID=$!

# GPU nodes may set an HTTP proxy that answers 403 for 127.0.0.1: never proxy the local server.
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}" no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"
echo "waiting up to ${READY_TIMEOUT_S}s for http://127.0.0.1:$PORT/v1/models"
deadline=$((SECONDS + READY_TIMEOUT_S))
until curl --noproxy "*" -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM exited before becoming ready; tail of $SERVER_LOG:" >&2
    tail -n 30 "$SERVER_LOG" >&2
    exit 1
  fi
  if [ $((SECONDS % 60)) -lt "$READY_POLL_S" ]; then  # once a minute: what does the probe see?
    echo "readiness probe at ${SECONDS}s: http=$(curl --noproxy "*" -s -o /dev/null --max-time 5 -w '%{http_code}' \
      "http://127.0.0.1:$PORT/v1/models" 2>&1 || true)" >&2
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "timed out after ${READY_TIMEOUT_S}s waiting for vLLM" >&2
    tail -n 30 "$SERVER_LOG" >&2
    exit 1
  fi
  sleep "$READY_POLL_S"
done
echo "vLLM ready"

# Run CMD in a scratch working copy, so runs/ and reports are written on scratch, not in $HOME.
mkdir -p "$WORKDIR"
# The copy has no .git, so record the sha here; current_code_sha() prefers this variable.
CRL_BENCH_CODE_SHA="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
export CRL_BENCH_CODE_SHA
rsync -a --exclude /.git --exclude /.venv --exclude /runs "$SRC_DIR/" "$WORKDIR/"
echo "running in $WORKDIR: $CMD"
(cd "$WORKDIR" && exec bash -c "$CMD") &
CMD_PID=$!
rc=0
wait "$CMD_PID" || rc=$?
CMD_PID=""
echo "CMD exited with status $rc; results are in $WORKDIR (rsync runs/ and reports/ back)"
exit "$rc"
