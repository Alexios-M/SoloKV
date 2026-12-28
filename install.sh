#!/usr/bin/env bash
set -euo pipefail
echo "=== Installing SoloKV (Cross-Layer Shared KV Cache Runtime) ==="
python3 -m pip install --upgrade pip
if [ -f "./pyproject.toml" ]; then
  if ! python3 -m pip install -e ".[vllm,modelscope]"; then
    echo "[SoloKV] vLLM wheel unavailable on this platform; installing standalone toolkit + ModelScope support..."
    python3 -m pip install -e ".[modelscope]"
  fi
else
  echo "Please run ./install.sh from the cloned SoloKV repository root (where pyproject.toml is located)."
  exit 1
fi
echo ""
echo "[SoloKV Installed] Run 'solokv --help' or 'solokv serve <model> --backend vllm --mtp' to start."
