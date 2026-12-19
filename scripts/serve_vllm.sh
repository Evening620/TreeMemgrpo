#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
set +u
conda activate "$VLLM_ENV"
set -u
exec vllm serve "${AGENT_PATH:-${AGENT_MODEL_ID}}" --served-model-name "$AGENT_MODEL_ID" --tensor-parallel-size "${TENSOR_PARALLEL:-1}" --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.88}" --max-model-len "${MAX_MODEL_LEN:-12288}" "$@"
