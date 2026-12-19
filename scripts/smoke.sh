#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
python -m pytest -q tests/test_integration.py
if [[ "${MATH_SANDBOX}" == seccomp ]]; then
 python -m pytest -q tests/linux_math_check.py
fi
args=()
if [[ "${TREEMEM_DOCKER:-0}" != 1 && "$MATH_SANDBOX" != docker ]]; then
 args+=(-k "not test_sandbox")
fi
TREEMEM_REAL=1 python -m pytest -q tests/test_server.py "${args[@]}"
