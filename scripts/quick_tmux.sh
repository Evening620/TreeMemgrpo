#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v tmux >/dev/null || { echo "tmux missing"; exit 1; }
case "${1:-}" in
  probe) script=diagnose_math ;;
  train) script=math_quick ;;
  *) echo "Usage: bash scripts/quick_tmux.sh probe|train"; exit 2 ;;
esac
name=treemem-v3
log="/root/autodl-tmp/quick_v3_$1.log"
tmux new-session -d -s "$name" -c "$PWD" "bash -o pipefail -c 'bash scripts/$script.sh 2>&1 | tee -a $log'"
echo "tmux attach -t $name"
echo "tail -F $log"
