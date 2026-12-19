#!/usr/bin/env bash
# Linux MATH pilot. Run from the repository root. No Docker daemon required.
set -eo pipefail
stage=${1:-all}
case "$stage" in
  setup|prepare|train|resume|all) ;;
  *) echo "Usage: bash math_pilot_conda.sh [setup|prepare|train|resume|all]" >&2; exit 2 ;;
esac
if [[ ! -f experiments/train.py || ! -f pyproject.toml ]]; then
  echo "Run from the TreeMem-GRPO repository root." >&2
  exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda_channel=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
if [[ "$stage" == setup || "$stage" == all ]]; then
  if ! conda activate treemem 2>/dev/null; then
    conda create -y -n treemem --override-channels -c "$conda_channel" python=3.11 pip
    conda activate treemem
  fi
else
  conda activate treemem
fi
set -u
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_CONFIG_FILE=/dev/null
unset PIP_EXTRA_INDEX_URL
export PYTHONNOUSERSITE=1
python - <<'PY'
import os, sys
print("Python:", sys.executable)
if sys.version_info[:2] != (3, 11) or not os.path.samefile(sys.prefix, os.environ["CONDA_PREFIX"]):
    sys.exit("Expected Python 3.11 in the treemem Conda environment.")
PY

# Call the module entry points directly. scripts/common.sh would activate .venv.
export CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export AGENT_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
export ROUTER_MODEL_ID=Qwen/Qwen3-4B-Base
export EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B
export MODEL_DIR=models/math-pilot HF_HOME="$PWD/models/hf"
export DATA_DIR=data/math-pilot
export LOG_DIR=logs/pilot CHECKPOINT_DIR=checkpoints/pilot OUTPUT_DIR=outputs/pilot

setup_environment() {
  for f in configs/models/default.yaml treemem/models/{__init__,frozen}.py; do
    if [[ ! -f "$f" ]]; then
      tar -xzf TreeMem-GRPO-source.tar.gz --strip-components=1 "TreeMem-GRPO/$f"
    fi
  done
  if ! python -I -c 'import ctypes.util, sys; sys.exit(not ctypes.util.find_library("seccomp"))'; then
    conda install -y -n treemem --override-channels -c "$conda_channel" python=3.11 seccomp
  fi
  # Only the +cu128 wheel comes from PyTorch. Resolve its dependencies via TUNA.
  python -m pip install --no-deps 'torch==2.7.1+cu128' --index-url https://download.pytorch.org/whl/cu128
  python -m pip install -e . 'torch==2.7.1+cu128' 'math-verify==0.8.0' 'sympy==1.14.0' 'pyseccomp==0.1.2'
  python -m pip check
  python - <<'PY'
import torch
from treemem.runtime import Runtime
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
assert torch.version.cuda == "12.8"
x = torch.ones(32, 32, device="cuda", dtype=torch.bfloat16)
assert (x @ x)[0, 0].item() == 32
print("CUDA BF16 OK")
PY
}

check_math_sandbox() {
  python -m pytest -q tests/linux_math_check.py
}

prepare_math() {
  check_math_sandbox
  python -m experiments.prepare math
  # The downloader skips local paths. Neither auxiliary model is used in D.
  python -m experiments.download math --set model.weak=. model.rm=.
  TREEMEM_REAL=1 python -m pytest -q tests/test_server.py::test_frozen_backend
}

run_pilot() {
  check_math_sandbox
  mkdir -p "$LOG_DIR"
  exec python -u -m experiments.train math "$@" --set seed=42 model.offline=true sandbox.backend=seccomp \
    train.rounds=20 train.batch=4 train.accumulate=1 train.tree_calls=24 \
    train.dev_every=5 train.dev_size=16 memory.validation_source=all_wrong \
    memory.every=5 memory.validation_size=16 memory.candidates=3 memory.min_tasks=8
}

case "$stage" in
  setup) setup_environment ;;
  prepare) prepare_math ;;
  train) run_pilot ;;
  resume) run_pilot --resume ;;
  all) setup_environment; prepare_math; run_pilot ;;
esac
