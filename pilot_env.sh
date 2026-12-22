# Source from bash. No changes to ~/.bashrc or to the base site-packages.
export PILOT_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$PILOT_HOME" || return 1
export PILOT_CONDA="${PILOT_CONDA:-/root/miniconda3}"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
if [[ ! -r "$PILOT_CONDA/etc/profile.d/conda.sh" ]]; then
    echo "未找到 $PILOT_CONDA/etc/profile.d/conda.sh，请设置 PILOT_CONDA" >&2
    return 1
fi
source "$PILOT_CONDA/etc/profile.d/conda.sh" || return 1
conda activate base || return 1
if [[ "$CONDA_DEFAULT_ENV" != base || ! "$CONDA_PREFIX" -ef "$PILOT_CONDA" ]]; then
    echo "未进入指定的 base，停止。" >&2
    return 1
fi
export ROOT="${TREEMEM_FORMAL_DIR:-/root/autodl-tmp/treemem-math}"
export MODEL_DIR="$ROOT/models" DATA_DIR="$ROOT/data" HF_HOME="$ROOT/hf"
export AGENT_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
export ROUTER_MODEL_ID=Qwen/Qwen3-4B-Base
export EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B
export MATH_SANDBOX=seccomp DTYPE=bfloat16 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TREEMEM_PROGRESS_SECONDS="${TREEMEM_PROGRESS_SECONDS:-15}"
export TOKENIZERS_PARALLELISM=false
export PILOT_DEPS="$PILOT_HOME/.autodl/current"
export PYTHONPATH="$PILOT_DEPS/packages"
export TREEMEM_SECCOMP_PYTHON="$PILOT_DEPS/judge/bin/python"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
