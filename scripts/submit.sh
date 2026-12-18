#!/usr/bin/env bash
#SBATCH --array=0-8%2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
set -euo pipefail
source "$(dirname "$0")/common.sh"
domains=(math code alfworld)
seeds=(42 123 2025)
task=${SLURM_ARRAY_TASK_ID:-0}
export NUM_GPUS="${SLURM_GPUS_ON_NODE:-1}"
exec bash scripts/run_all_experiments.sh --domain "${domains[task/3]}" --seed "${seeds[task%3]}" "$@"
