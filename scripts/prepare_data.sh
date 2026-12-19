#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
domains=("${@}")
if [[ $# -eq 0 ]]; then domains=(math code alfworld); fi
for domain in "${domains[@]}"; do
 if [[ "$domain" == alfworld && ! -f "${DATA_DIR:-data}/alfworld/input.jsonl" ]]; then
  export ALFWORLD_DATA="${ALFWORLD_DATA:-data/alfworld}"
  mkdir -p "$ALFWORLD_DATA"
  if [[ "${OFFLINE:-0}" != 1 ]]; then conda run --no-capture-output -n "$ALF_ENV" alfworld-download; fi
 fi
 python -m experiments.prepare "$domain"
done
