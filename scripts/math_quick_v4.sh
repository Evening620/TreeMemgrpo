#!/usr/bin/env bash
# Standalone, single GPU pre-experiment. No downloads, no formal run writes.
set -euo pipefail
cd "$(dirname "$0")/.."
export TREEMEM_ENV=base REQUIRE_PREINSTALLED_TORCH=1 MATH_SANDBOX=seccomp
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export NUM_GPUS=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TREEMEM_PROGRESS_SECONDS=15 TREEMEM_OVERLAP_JUDGE=1
source scripts/common.sh
root=${TREEMEM_FORMAL_DIR:-/root/autodl-tmp/treemem-math}
run="$root/quick-v4/seed42"
export MODEL_DIR="$root/models" DATA_DIR="$root/data" HF_HOME="$root/hf"
export LOG_DIR="$run/logs" CHECKPOINT_DIR="$run/checkpoints" OUTPUT_DIR="$run/outputs"
export AGENT_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507 ROUTER_MODEL_ID=Qwen/Qwen3-4B-Base
export EMBEDDING_MODEL_ID=Qwen/Qwen3-Embedding-0.6B DTYPE=bfloat16
[[ -s "$MODEL_DIR/lock.json" && -s "$DATA_DIR/math/manifest.json" ]] || { echo "Missing inputs under $root"; exit 1; }
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9 || { echo "Quick run already active"; exit 1; }
echo "Quick MATH seed=42 Pilot 5 + D 10 -> $run"
source scripts/install.sh
check_gpu
check_math_sandbox
if pgrep -af '^[^ ]*python[0-9.]* (-u )?-m experiments[.](train|run_matrix) '; then
  echo "Another TreeMem job is active. Aborting."
  exit 1
fi
common=(seed=42 model.template=math-v4 model.backend=hf model.offline=true sandbox.backend=seccomp
  train.batch=4 train.accumulate=1 train.tree_calls=32 train.depth=8 model.generation=1536
  memory.validation_source=all_wrong memory.every=5 memory.validation_size=4
  memory.min_tasks=3 memory.candidates=1 memory.audit_repeats=1 train.dev_size=4)
pilot=(train.rounds=5 train.dev_every=0)
train_stage() {
  local variant=$1
  shift
  local resume=()
  if [[ -s "$CHECKPOINT_DIR/math/$variant/42/latest.pt" ]]; then resume=(--resume); fi
  python -m experiments.train math --variant "$variant" "${resume[@]}" --set "${common[@]}" "$@"
}
selection="$OUTPUT_DIR/math/pilot/42/dev/selection.json"
if [[ ! -s "$selection" ]]; then
  train_stage pilot "${pilot[@]}"
  echo "Pilot calibration on up to 4 dev questions"
  python - "${common[@]}" "${pilot[@]}" <<'PY'
import sys
from treemem.config import config
from treemem.analysis.audit import audit
audit(config("math", "pilot", sys.argv[1:]), tune=True, dev_limit=4)
PY
fi
params=$(python - "$selection" <<'PY'
import json,sys
from pathlib import Path
choice=json.loads(Path(sys.argv[1]).read_text()).get("dual")
if choice:
    print(f"memory.threshold={float(choice['threshold'])} memory.lambda_struct={float(choice['weight'])}")
else:
    print("No supported dev positives. Using defaults.", file=sys.stderr)
PY
)
read -ra tuned <<< "$params"
echo "D 10 rounds, calibration ${params:-defaults}"
train_stage D train.rounds=10 train.dev_every=10 "${tuned[@]}"
python - "$LOG_DIR/math/D/42/rounds.jsonl" <<'PY'
import json,sys
from pathlib import Path
row=json.loads(Path(sys.argv[1]).read_text().splitlines()[-1])
assert row["step"] == 10
print(f"Quick run complete. D dev (4 questions)={row['dev']:.3f}, memory={row['size']}")
PY
