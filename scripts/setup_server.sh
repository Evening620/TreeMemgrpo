#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-env}" in
 math) exec bash scripts/math_formal.sh setup ;;
 env|auto|docker) ;;
 *) echo "Usage: bash scripts/setup_server.sh [env|math|docker]" >&2; exit 2 ;;
esac
TREEMEM_CREATE_ENV=1
source scripts/common.sh
source scripts/install.sh
install_project
if [[ "${1:-env}" == docker ]]; then
 docker build -f treemem/tools/Dockerfile -t treemem-sandbox:1 treemem/tools
 docker image inspect treemem-sandbox:1 --format '{{.Id}}' > "${LOG_DIR:-logs}/sandbox.id"
 TREEMEM_REAL=1 python -m pytest -q tests/test_server.py::test_sandbox
fi

install_optional() {
 local name=$1
 shift
 if [[ "$name" == "$TREEMEM_ENV" || "$ALF_ENV" == "$VLLM_ENV" ]]; then
  echo "Choose distinct Conda names for training, ALFWorld and vLLM." >&2
  return 1
 fi
 if ! conda run -n "$name" python --version >/dev/null 2>&1; then
  conda create -y -n "$name" python=3.11 pip
 fi
 conda run --no-capture-output -n "$name" python -m pip install "$@"
 conda run -n "$name" python -m pip freeze > "${LOG_DIR:-logs}/$name.lock"
}
if [[ "${INSTALL_ALF:-0}" == 1 ]]; then install_optional "$ALF_ENV" 'alfworld==0.4.2' 'numpy<2'; fi
if [[ "${INSTALL_VLLM:-0}" == 1 ]]; then install_optional "$VLLM_ENV" 'vllm==0.10.0'; fi
