#!/usr/bin/env bash
# Launch vLLM with the flags that matter. Run this ON THE GPU HOST.
#
#   MODEL=Qwen/Qwen2.5-7B-Instruct GPU_UTIL=0.90 ./scripts/serve.sh
#
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.90}"
MAX_LEN="${MAX_LEN:-8192}"
# Pin a version -- an unpinned result is not reproducible.
VLLM_VERSION="${VLLM_VERSION:-}"

ARGS=(
  --model "$MODEL"
  --port "$PORT"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MAX_LEN"
  --disable-log-requests
)

# Leave unset unless you are deliberately testing scheduling.
[[ -n "${MAX_SEQS:-}" ]] && ARGS+=(--max-num-seqs "$MAX_SEQS")
[[ -n "${ENFORCE_EAGER:-}" ]] && ARGS+=(--enforce-eager)

echo "vLLM launch:"
echo "  model=$MODEL port=$PORT util=$GPU_UTIL max_len=$MAX_LEN"
echo "  version=$(pip show vllm 2>/dev/null | awk '/^Version:/{print $2}')"
echo

exec vllm serve "${ARGS[@]}"
