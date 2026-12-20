#!/usr/bin/env bash
# Single-GPU MATH, Conda, Linux seccomp by default or explicit Docker.
set -euo pipefail
if [[ ! -f experiments/run_matrix.py ]]; then cd "$(dirname "$0")/.."; fi
stage=${1:-setup}
case "$stage" in
  env|prepare|sandbox|check|setup|plan|main|full) ;;
  *) echo "Usage: bash scripts/math_formal.sh [env|prepare|sandbox|check|setup|plan|main|full]" >&2; exit 2 ;;
esac

die() { echo "$*" >&2; exit 1; }
matrix_args=(--domain math)
if (( $# > 1 )); then
  [[ $# == 3 && "$2" == --seed && "${3:-}" =~ ^[0-9]+$ ]] || die "Usage: bash scripts/math_formal.sh main [--seed 42]"
  case "$stage" in
    plan|check|setup|main|full) matrix_args+=(--seed "$3") ;;
    *) die "--seed requires plan, check, setup, main or full" ;;
  esac
fi
require_engine() {
  command -v docker >/dev/null || die "Missing Docker CLI. Use a Docker host or an authorized Docker-over-SSH connection. No pilot fallback."
  docker info >/dev/null || die "Docker daemon not reachable. Check docker info and the active context."
}

if [[ "$stage" == setup || "$stage" == env ]]; then TREEMEM_CREATE_ENV=1; fi
source scripts/common.sh
source scripts/install.sh
py="$CONDA_PREFIX/bin/python"

root=${TREEMEM_FORMAL_DIR:-$PWD/outputs/math-formal}
export MODEL_DIR="$root/models" DATA_DIR="$root/data" HF_HOME="$root/hf"
export LOG_DIR="$root/logs" CHECKPOINT_DIR="$root/checkpoints" OUTPUT_DIR="$root/outputs"
export AGENT_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507 ROUTER_MODEL_ID=Qwen/Qwen3-4B-Base
export EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B WEAK_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" NUM_GPUS=1 DTYPE=bfloat16
export BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=2
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
mkdir -p "$LOG_DIR"
echo "Formal MATH directory: $root"
index=${DOCKER_PIP_INDEX_URL:-https://pypi.org/simple}
image=treemem-sandbox:1
settings=(model.backend=hf model.offline=true "sandbox.backend=$MATH_SANDBOX" memory.validation_source=all_wrong)

install_env() {
  install_project
  check_gpu
}

build_sandbox() {
  if [[ "$MATH_SANDBOX" == seccomp ]]; then
    check_math_sandbox
    "$py" -m pip freeze > "$LOG_DIR/seccomp.lock"
    return
  fi
  require_engine
  if [[ -s "$LOG_DIR/sandbox.id" ]]; then
    local recorded
    recorded=$(cat "$LOG_DIR/sandbox.id")
    if [[ "$(docker image inspect "$image" --format '{{.Id}}' 2>/dev/null || true)" == "$recorded" ]]; then
      TREEMEM_REAL=1 "$py" -m pytest -q tests/test_server.py::test_sandbox
      return
    fi
    die "The recorded Docker image is missing or changed. Restore it or use a new TREEMEM_FORMAL_DIR."
  fi
  docker build --build-arg PIP_INDEX_URL="$index" -f treemem/tools/Dockerfile -t "$image" treemem/tools
  local id
  id=$(docker image inspect "$image" --format '{{.Id}}')
  TREEMEM_REAL=1 "$py" -m pytest -q tests/test_server.py::test_sandbox
  docker run --rm --network=none --entrypoint python "$id" -m pip freeze > "$LOG_DIR/sandbox.lock"
  printf '%s\n' "$id" > "$LOG_DIR/sandbox.id"
}

prepare_inputs() {
  if [[ ! -s "$DATA_DIR/math/manifest.json" ]]; then "$py" -m experiments.prepare math; fi
  # Include the weak agent and PRM for the ablations and MAgICoRe baseline.
  if [[ ! -s "$MODEL_DIR/lock.json" ]]; then "$py" -m experiments.download math; fi
  "$py" - <<'PY'
import json
from pathlib import Path
from treemem.config import config
from treemem.datasets.splits import Split
c = config("math")
lock = json.loads((Path(c.models) / "lock.json").read_text())
for key in ("agent","router","embedding","weak","rm"):
    repo = c.model[key]
    row = lock[repo]
    if not (Path(c.models) / row["path"] / "config.json").is_file():
        raise FileNotFoundError(repo)
    print(key, repo, row["sha"])
for split in ("train", "validation", "dev", "audit", "test"):
    print(split, len(Split(c, split).tasks))
PY
}

verify() {
  if [[ "$MATH_SANDBOX" == docker ]]; then
    require_engine
    [[ -s "$LOG_DIR/sandbox.id" ]] || die "Run the sandbox stage first."
    local id
    id=$(docker image inspect "$image" --format '{{.Id}}')
    [[ "$id" == "$(cat "$LOG_DIR/sandbox.id")" ]] || die "Docker image changed. Verify the sandbox before continuing."
    settings+=("sandbox.image=$id")
  fi
  [[ -s "$MODEL_DIR/lock.json" && -s "$DATA_DIR/math/manifest.json" ]] || die "Run the prepare stage first."
  export HF_HUB_OFFLINE=1
  "$py" -m pip check
  check_gpu
  check_math_sandbox
  TREEMEM_REAL=1 "$py" -m pytest -q tests/test_server.py::test_frozen_backend
  "$py" - <<'PY'
import torch
from treemem.config import config
from treemem.models.frozen import Frozen, Meter
c = config("math", overrides=["model.offline=true"])
m = Meter()
m.reset()
encoder = Frozen(c, "router", m)
h = encoder.encode(["Decide the next routing action."], "state")[0]
assert h.numel() == encoder.dim and torch.isfinite(h).all()
print("Frozen state encoder OK:", encoder.dim)
PY
}

matrix() {
  local group=$1
  shift
  "$py" -u -m experiments.run_matrix "$group" "${matrix_args[@]}" "$@" --set "${settings[@]}"
}

case "$stage" in
  env) install_env ;;
  prepare) prepare_inputs ;;
  sandbox) build_sandbox ;;
  check) verify; matrix main --dry-run ;;
  setup) install_env; build_sandbox; prepare_inputs; verify; matrix main --dry-run ;;
  plan) matrix main --dry-run ;;
  main) verify; matrix main ;;
  full) verify; matrix all ;;
esac
