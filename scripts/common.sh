#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f .env ]]; then
 while IFS='=' read -r key value; do
  if [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ && -z "${!key+x}" ]]; then export "$key=$value"; fi
 done < .env
fi

export TREEMEM_ENV="${TREEMEM_ENV:-treemem}" ALF_ENV="${ALF_ENV:-treemem-alf}" VLLM_ENV="${VLLM_ENV:-treemem-vllm}"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MATH_SANDBOX="${MATH_SANDBOX:-seccomp}"
case "$MATH_SANDBOX" in
 seccomp|docker) ;;
 *) echo "MATH_SANDBOX must be seccomp or docker" >&2; exit 2 ;;
esac
command -v conda >/dev/null || { echo "Conda is required. Add the Conda bin directory to PATH." >&2; exit 1; }
# Third-party Conda activation hooks may reference unset variables.
set +u
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda activate "$TREEMEM_ENV" 2>/dev/null; then
 if [[ "${TREEMEM_CREATE_ENV:-0}" != 1 || "${REQUIRE_PREINSTALLED_TORCH:-0}" == 1 ]]; then
  echo "Cannot activate $TREEMEM_ENV. Select an existing TREEMEM_ENV, or allow setup to create one." >&2
  exit 1
 fi
 conda env create -n "$TREEMEM_ENV" -f environment.yml
 conda activate "$TREEMEM_ENV"
fi
set -u
python - <<'PY'
import os, sys
if sys.version_info[:2] not in ((3, 11), (3, 12)) or not os.path.samefile(sys.prefix, os.environ["CONDA_PREFIX"]):
    sys.exit("Select a Python 3.11 or 3.12 Conda environment with TREEMEM_ENV.")
PY
