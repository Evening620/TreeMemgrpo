#!/usr/bin/env bash
# Sourced after common.sh in an active Conda environment.
install_project() {
  local installed
  installed=$(python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
try:
    print(version("torch"))
except PackageNotFoundError:
    print("")
PY
)
  local selected="${installed:-${TORCH_VERSION:-2.8.0}}"
  case "$selected" in
    2.7.1|2.7.1+*|2.8.0|2.8.0+*) ;;
    *) echo "Unsupported Torch $selected. Select 2.7.1 or 2.8.0. Leaving Torch untouched." >&2; return 1 ;;
  esac
  if [[ -n "$installed" ]]; then
    echo "Reusing torch $installed in $CONDA_PREFIX"
  elif [[ "${REQUIRE_PREINSTALLED_TORCH:-0}" == 1 ]]; then
    echo "No Torch in $CONDA_PREFIX. Check TREEMEM_ENV. Torch download disabled." >&2
    return 1
  else
    python -m pip install "torch==$selected" --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
  fi
  # Reuse Conda's build tools. Keep pip's normal isolation for third-party packages.
  if ! python -m pip install 'setuptools>=69' wheel; then
    echo "Build tools unavailable. Check the pip index with: python -m pip index versions setuptools" >&2
    echo "To retry with PyPI: export PIP_INDEX_URL=https://pypi.org/simple" >&2
    return 1
  fi
  python -m pip install -r requirements.txt "torch==$selected"
  python -m pip install --no-build-isolation --no-deps -e .
  python -m pip check
  if [[ "$MATH_SANDBOX" == seccomp ]] && ! python -I -c 'import seccomp' 2>/dev/null && ! python -I -c 'import pyseccomp' 2>/dev/null; then
    conda install -y -p "$CONDA_PREFIX" --freeze-installed -c conda-forge seccomp
  fi
  mkdir -p "${LOG_DIR:-logs}"
  python -m pip freeze > "${LOG_DIR:-logs}/server.lock"
}

check_gpu() {
  python - <<'PY'
import torch
from treemem.runtime import Runtime
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("This single-GPU MATH profile requires a working CUDA device with BF16 support.")
print(torch.cuda.get_device_name(0))
x = torch.ones((32,32), device="cuda", dtype=torch.bfloat16)
if (x @ x)[0,0].item() != 32:
    raise RuntimeError("BF16 matrix check failed")
PY
}

check_math_sandbox() {
  if [[ "$MATH_SANDBOX" == seccomp ]]; then
    python -m pytest -q tests/linux_math_check.py || {
      echo "Linux math isolation failed. Check libseccomp and the provider's filter policy. No unrestricted execution." >&2
      return 1
    }
  else
    TREEMEM_REAL=1 python -m pytest -q tests/test_server.py::test_sandbox
  fi
}
