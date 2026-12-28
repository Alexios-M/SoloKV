# SoloKV Windows Installer (PowerShell)
# Supports:
#   1) Native Windows Python (pair with prebuilt `SystemPanic/vllm-windows` + `triton-windows` wheels, or standalone `solokv fit`)
#   2) Automatic WSL2 passthrough (`wsl -e bash install.sh` installs official Linux vLLM >= 0.36; `solokv serve` in PowerShell bridges automatically)
$ErrorActionPreference = "Stop"
Write-Host "=== Installing SoloKV (Cross-Layer Shared KV Cache Runtime) ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "Python 3.10+ is required. Install Python from https://www.python.org/downloads/" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path ".\pyproject.toml")) {
    Write-Host "Run this script from the cloned SoloKV repository root (where pyproject.toml is located)." -ForegroundColor Yellow
    exit 1
}

python -m pip install --upgrade pip
$hasVllm = python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm') else 1)" 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "[SoloKV] Detected existing Windows vLLM installation; preserving wheel and installing SoloKV plugin..." -ForegroundColor Green
    python -m pip install -e ".[modelscope]"
} else {
    python -m pip install -e ".[modelscope]"
    Write-Host "`n[SoloKV Windows High-Speed vLLM Options]" -ForegroundColor Cyan
    Write-Host "  Option A (Native Windows, no WSL/Docker): Install prebuilt wheel from https://github.com/SystemPanic/vllm-windows/releases"
    Write-Host "  Option B (Official vLLM via WSL2)       : Run 'wsl -e bash ./install.sh' once (PowerShell 'solokv serve' bridges to WSL2 automatically)"
    Write-Host "  Option C (Official Docker Desktop GPU)  : docker build -t solokv . ; docker run --gpus all --ipc=host -p 8000:8000 solokv <model>"
}

Write-Host "`n[SoloKV Installed] Run 'solokv --help' or 'solokv serve <model>' to start." -ForegroundColor Green
