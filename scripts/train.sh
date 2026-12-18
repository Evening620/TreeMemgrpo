#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
if (( ${NUM_GPUS:-1} > 1 )); then
 exec accelerate launch --config_file configs/accelerate.yaml --num_processes "$NUM_GPUS" -m experiments.train "$@"
fi
exec python -m experiments.train "$@"
