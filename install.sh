#!/usr/bin/env bash
# SoloKV Linux / WSL2 installer: uv venv at ~/.solokv-venv + solokv[vllm] (+ modelscope).
#   ./install.sh            (from a clone: installs this checkout)
#   SOLOKV_MIRROR=cn ./install.sh
set -euo pipefail
echo "=== Installing SoloKV (shared KV cache for vLLM) ==="

INDEX=()
[ "${SOLOKV_MIRROR:-}" = "cn" ] && INDEX=(--index-url "https://mirrors.aliyun.com/pypi/simple/")
SPEC="solokv[vllm,modelscope]"
[ -f "./pyproject.toml" ] && SPEC=".[vllm,modelscope]"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
VENV="${HOME}/.solokv-venv"
[ -x "${VENV}/bin/python" ] || uv venv "${VENV}" --python 3.12
uv pip install --python "${VENV}/bin/python" "${INDEX[@]}" "${SPEC}"
"${VENV}/bin/python" -c "import torch, vllm; assert torch.cuda.is_available(), 'CUDA not available'; print('[SoloKV] torch', torch.__version__, '| vLLM', vllm.__version__)"

echo ""
if [ "${SOLOKV_MIRROR:-}" = "cn" ]; then
  echo "[SoloKV Ready] ${VENV}/bin/solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4 --dry-run"
  echo "  (or plain: VLLM_USE_MODELSCOPE=true vllm serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4 --language-model-only --gpu-memory-utilization 0.95)"
else
  echo "[SoloKV Ready] ${VENV}/bin/solokv serve solokv/Qwen4-35B-A3B-SoloKV-INT4 --dry-run"
  echo "  (or plain: vllm serve solokv/Qwen4-35B-A3B-SoloKV-INT4 --language-model-only --gpu-memory-utilization 0.95)"
fi
