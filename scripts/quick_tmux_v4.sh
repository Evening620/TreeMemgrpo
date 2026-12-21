#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v tmux >/dev/null || { echo "tmux missing"; exit 1; }
case "${1:-}" in
  probe) script=diagnose_math_v4 ;;
  train) script=math_quick_v4 ;;
  test) script=test_quick_v4 ;;
  *) echo "Usage: bash scripts/quick_tmux_v4.sh probe|train|test"; exit 2 ;;
esac
name=treemem-v4
log="/root/autodl-tmp/quick_v4_$1.log"
tmux new-session -d -s "$name" -c "$PWD" "bash -o pipefail -c 'bash scripts/$script.sh 2>&1 | tee -a $log'"
echo "tmux attach -t $name"
echo "tail -F $log"
