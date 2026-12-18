#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
python -m pip check
mkdir -p "${LOG_DIR:-logs}"
python -m pip freeze > "${LOG_DIR:-logs}/server.lock"
docker build -f treemem/tools/Dockerfile -t treemem-sandbox:1 treemem/tools
docker image inspect treemem-sandbox:1 --format '{{.Id}}' > "${LOG_DIR:-logs}/sandbox.id"
if [[ "${INSTALL_ALF:-1}" == 1 ]]; then
 python3.11 -m venv .venv-alf
 .venv-alf/bin/python -m pip install 'alfworld==0.4.2' 'numpy<2'
 .venv-alf/bin/python -m pip freeze > "${LOG_DIR:-logs}/alf.lock"
fi
if [[ "${INSTALL_VLLM:-0}" == 1 ]]; then
 python3.11 -m venv .venv-vllm
 .venv-vllm/bin/python -m pip install 'vllm==0.10.0'
fi
