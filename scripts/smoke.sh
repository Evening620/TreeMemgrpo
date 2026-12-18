#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
python -m pytest -q tests/test_integration.py
TREEMEM_REAL=1 python -m pytest -q tests/test_server.py
