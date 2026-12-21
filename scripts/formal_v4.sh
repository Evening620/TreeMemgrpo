#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TREEMEM_FORMAL_DIR="${TREEMEM_FORMAL_DIR:-/root/autodl-tmp/treemem-math}"
run="$TREEMEM_FORMAL_DIR/formal-v4-aime25-every100/seed42"
mkdir -p "$run"
case "${1:-run}" in
  run|test|prepare)
    mode=${1:-run}
    name=treemem-v4-aime25
    tmux new-session -d -s "$name" -c "$PWD" -e "TREEMEM_FORMAL_DIR=$TREEMEM_FORMAL_DIR" \
      "bash scripts/formal_v4.sh worker $mode"
    echo "tmux attach -t $name"
    echo "tail -F $run/$mode.log"
    exit 0 ;;
  worker) mode=$2 ;;
  *) echo "Usage: bash scripts/formal_v4.sh [run|test|prepare]"; exit 2 ;;
esac
exec 9>"$run/run.lock"
flock -n 9 || exit 1
exec > >(tee -a "$run/$mode.log") 2>&1
export TREEMEM_ENV=base REQUIRE_PREINSTALLED_TORCH=1 MATH_SANDBOX=seccomp
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export NUM_GPUS=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TREEMEM_PROGRESS_SECONDS=15 TREEMEM_OVERLAP_JUDGE=1
source scripts/common.sh
source scripts/install.sh
export AGENT_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507 ROUTER_MODEL_ID=Qwen/Qwen3-4B-Base
export EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B DTYPE=bfloat16
export HF_HOME="$TREEMEM_FORMAL_DIR/hf"
[[ -s "$TREEMEM_FORMAL_DIR/models/lock.json" && -s "$TREEMEM_FORMAL_DIR/data/math/manifest.json" ]] || {
  echo "Missing models or MATH manifest under $TREEMEM_FORMAL_DIR"; exit 1;
}
python -m experiments.formal_v4 prepare
if [[ "$mode" == prepare ]]; then exit 0; fi
check_gpu
check_math_sandbox
if [[ "$mode" == run ]]; then
  echo "D seed=42 MATH 50 x 100 unique tasks, 500 rounds, AIME25 after each 100 tasks, one router update per round, L2 state"
  python -m experiments.formal_v4 run
else
  python -m experiments.formal_v4 test
fi
