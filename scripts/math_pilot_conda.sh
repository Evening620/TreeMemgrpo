#!/usr/bin/env bash
# Standalone Linux MATH pilot. Copy to scripts/ or run from the repository root.
set -euo pipefail
if [[ ! -f experiments/train.py ]]; then
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
fi
stage=${1:-setup}
case "$stage" in
  setup|check|download|data|prepare|train|resume|all) ;;
  *) echo "Usage: bash scripts/math_pilot_conda.sh [setup|check|download|data|prepare|train|resume|all]" >&2; exit 2 ;;
esac
if [[ "$stage" == setup || "$stage" == all ]]; then TREEMEM_CREATE_ENV=1; fi
source scripts/common.sh
source scripts/install.sh
py="$CONDA_PREFIX/bin/python"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" NUM_GPUS=1
export AGENT_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
export ROUTER_MODEL_ID=Qwen/Qwen3-4B-Base
export EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B
export MODEL_DIR=models/math-pilot HF_HOME="$PWD/models/hf" DATA_DIR=data/math-pilot
export LOG_DIR=logs/pilot CHECKPOINT_DIR=checkpoints/pilot OUTPUT_DIR=outputs/pilot
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"

check_math() {
  check_gpu
  check_math_sandbox
}

setup_math() {
  install_project
  check_math
}

download_math() {
  echo "Downloading $AGENT_MODEL_ID, $ROUTER_MODEL_ID, $EMBEDDING_MODEL_ID"
  echo "Hugging Face endpoint: ${HF_ENDPOINT:-https://huggingface.co}"
  # The baseline-only weak and reward models are skipped by the local path check.
  "$py" -m experiments.download math --set model.weak=. model.rm=.
}

prepare_math() {
  download_math
  "$py" -m experiments.prepare math
  TREEMEM_REAL=1 "$py" -m pytest -q tests/test_server.py::test_frozen_backend
}

run_pilot() {
  for file in "$MODEL_DIR/lock.json" "$DATA_DIR/math/manifest.json"; do
    if [[ ! -s "$file" ]]; then
      echo "Missing $file. Run bash scripts/math_pilot_conda.sh prepare first." >&2
      exit 1
    fi
  done
  check_math
  exec "$py" -u -m experiments.train math "$@" --set seed=42 model.offline=true "sandbox.backend=$MATH_SANDBOX" \
    train.rounds=20 train.batch=4 train.accumulate=1 train.tree_calls=24 \
    train.dev_every=5 train.dev_size=16 memory.validation_source=all_wrong \
    memory.every=5 memory.validation_size=16 memory.candidates=3 memory.min_tasks=8
}

case "$stage" in
  setup) setup_math ;;
  check) check_math ;;
  download) download_math ;;
  data) "$py" -m experiments.prepare math ;;
  prepare) prepare_math ;;
  train) run_pilot ;;
  resume) run_pilot --resume ;;
  all) setup_math; prepare_math; run_pilot ;;
esac
