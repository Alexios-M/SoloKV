#!/usr/bin/env bash
set -euo pipefail
echo "=== Installing SoloKV (Cross-Layer Shared KV Caching Library & Runtime) ==="

if [ ! -f "./pyproject.toml" ]; then
  echo "Please run ./install.sh from the cloned SoloKV repository root (where pyproject.toml is located)."
  exit 1
fi

PY_BIN="python3"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
  if ! python3 -m pip install --dry-run pip >/dev/null 2>&1; then
    VENV_DIR="${HOME}/.solokv-venv"
    echo "[SoloKV] PEP 668 externally-managed system Python detected; creating virtual environment at ${VENV_DIR} ..."
    python3 -m venv "${VENV_DIR}"
    PY_BIN="${VENV_DIR}/bin/python"
  fi
fi

"${PY_BIN}" -m pip install --upgrade pip
if ! "${PY_BIN}" -m pip install -e ".[vllm,modelscope]"; then
  echo "[SoloKV] Prebuilt vLLM wheel unavailable on this platform; installing standalone PyTorch/Triton library + ModelScope support..."
  "${PY_BIN}" -m pip install -e ".[modelscope]"
fi

echo ""
if [ "${PY_BIN}" != "python3" ]; then
  echo "[SoloKV Installed in ${HOME}/.solokv-venv] Activate via: source ~/.solokv-venv/bin/activate"
fi
echo "[SoloKV Ready] Run 'solokv --help' or 'solokv serve <model> --mtp' to start."
