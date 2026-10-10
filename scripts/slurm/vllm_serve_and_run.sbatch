#!/bin/bash
# Serve a model with vLLM (inside Apptainer) and run a CRL-Bench command against it.
#
# Submit:  sbatch --export=ALL,MODEL=Qwen/Qwen3-8B,CMD='uv run crl-bench pilot --model vllm-qwen3-8b' \
#              scripts/slurm/vllm_serve_and_run.sbatch
# See docs/HPC.md. Every <PLACEHOLDER> below is a site value you must replace.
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
# Scratch path (models, image, runs): SCRATCH=<SCRATCH_PATH, e.g. /scratch/$USER>
# ----------------------------------------------------------------------------------------------
set -euo pipefail

SCRATCH="${SCRATCH:-<SCRATCH_PATH>}"
APPTAINER_IMAGE="${APPTAINER_IMAGE:-$SCRATCH/vllm-openai.sif}"
MODEL="${MODEL:?set MODEL, e.g. Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-900}"
HF_HOME="${HF_HOME:-$SCRATCH/hf}"
CMD="${CMD:?set CMD, the command to run once the server is ready}"
SERVER_LOG="${SERVER_LOG:-$SCRATCH/vllm-${SLURM_JOB_ID:-local}.log}"

case "$SCRATCH$APPTAINER_IMAGE" in
  *"<"*) echo "replace the <PLACEHOLDER> site values first (see docs/HPC.md)" >&2; exit 2 ;;
esac
[ -f "$APPTAINER_IMAGE" ] || { echo "image not found: $APPTAINER_IMAGE" >&2; exit 2; }

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "stopping vLLM (pid $SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null || true
    # give it a few seconds to exit, then force
    for _ in 1 2 3 4 5; do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

mkdir -p "$HF_HOME"
echo "starting vLLM: $MODEL on port $PORT (log: $SERVER_LOG)"
# shellcheck disable=SC2086  # VLLM_ARGS is deliberately word-split into flags
apptainer exec --nv --bind "$HF_HOME:$HF_HOME" --env HF_HOME="$HF_HOME" "$APPTAINER_IMAGE" \
  vllm serve "$MODEL" --port "$PORT" --host 127.0.0.1 ${VLLM_ARGS:-} >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

echo "waiting up to ${READY_TIMEOUT_S}s for http://localhost:$PORT/v1/models"
deadline=$((SECONDS + READY_TIMEOUT_S))
until curl -sf "http://localhost:$PORT/v1/models" >/dev/null; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vLLM exited before becoming ready; tail of $SERVER_LOG:" >&2
    tail -n 30 "$SERVER_LOG" >&2
    exit 1
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "timed out after ${READY_TIMEOUT_S}s waiting for vLLM" >&2
    tail -n 30 "$SERVER_LOG" >&2
    exit 1
  fi
  sleep 5
done
echo "vLLM ready"

# The command talks to the server at this base URL (match base_url in configs/models.yaml).
export OPENAI_BASE_URL="http://localhost:$PORT/v1"
bash -c "$CMD"
