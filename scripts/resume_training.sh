#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
domain="${1:-math}"
if [[ $# -gt 0 ]]; then shift; fi
exec bash scripts/train.sh "$domain" --resume "$@"
