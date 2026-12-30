# SoloKV Windows installer: WSL2 + Ubuntu + uv venv (~/.solokv-venv) + solokv[vllm] + a `solokv` command on PATH.
#
#   irm https://raw.githubusercontent.com/Alexios-M/SoloKV/main/install.ps1 | iex
#   $env:SOLOKV_MIRROR = "cn"; irm https://raw.githubusercontent.com/Alexios-M/SoloKV/main/install.ps1 | iex
#   .\install.ps1 -Mirror cn
#
# No Windows Python is needed. `solokv serve ...` in PowerShell runs `~/.solokv-venv/bin/solokv` inside WSL2.
param(
    [string]$Mirror = $env:SOLOKV_MIRROR,
    [string]$Spec = $(if ($env:SOLOKV_PIP_SPEC) { $env:SOLOKV_PIP_SPEC } else { "solokv[vllm]" }),
    [switch]$Force
)
$ErrorActionPreference = "Continue"

function Install-SoloKV {
param([string]$Mirror, [string]$Spec)
Write-Host "=== SoloKV installer (WSL2 + vLLM) ===" -ForegroundColor Cyan

# 1. Hardware check up front: nvidia-smi + host RAM (GlobalMemoryStatusEx.ullAvailPhys).
$NeedGpuGiB = 24.0
$NeedWslRamGiB = 15.0   # ~13 GiB CPU-resident PLE tables + OS margin for Qwen4-35B-A3B
$gpuFree = $null; $gpuTotal = $null
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {
    Write-Host "[SoloKV] nvidia-smi not found: install a current NVIDIA driver (WSL2 CUDA support) first." -ForegroundColor Red
    return 1
}
$line = (& nvidia-smi --query-gpu=memory.free,memory.total,name --format=csv,noheader,nounits | Select-Object -First 1)
if ($line) {
    $parts = $line.Split(",") | ForEach-Object { $_.Trim() }
    $gpuFree = [math]::Round([double]$parts[0] / 1024, 2); $gpuTotal = [math]::Round([double]$parts[1] / 1024, 2)
    Write-Host ("[SoloKV] GPU: {0}  free {1} / {2} GiB" -f $parts[2], $gpuFree, $gpuTotal)
}
Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices;
public static class SoloKVMem {
  [StructLayout(LayoutKind.Sequential)] public struct MS { public uint dwLength; public uint dwMemoryLoad; public ulong ullTotalPhys; public ulong ullAvailPhys;
    public ulong ullTotalPageFile; public ulong ullAvailPageFile; public ulong ullTotalVirtual; public ulong ullAvailVirtual; public ulong ullAvailExtendedVirtual; }
  [DllImport("kernel32.dll")] public static extern bool GlobalMemoryStatusEx(ref MS m);
  public static ulong[] Get() { MS m = new MS(); m.dwLength = (uint)Marshal.SizeOf(typeof(MS)); GlobalMemoryStatusEx(ref m); return new ulong[] { m.ullTotalPhys, m.ullAvailPhys }; }
}
"@ -ErrorAction SilentlyContinue
$mem = [SoloKVMem]::Get()
$ramTotal = [math]::Round($mem[0] / 1GB, 2); $ramAvail = [math]::Round($mem[1] / 1GB, 2)
$wslDefault = [math]::Round($ramTotal / 2, 2)
Write-Host ("[SoloKV] Host RAM: {0} GiB available of {1} GiB (WSL2 default VM limit ~{2} GiB)" -f $ramAvail, $ramTotal, $wslDefault)
$cannot = @()
if ($gpuTotal -ne $null -and $gpuTotal -lt $NeedGpuGiB) { $cannot += "GPU has $gpuTotal GiB (< $NeedGpuGiB GiB; 32 GB recommended on a Windows desktop)" }
if ($ramTotal -lt 2 * $NeedWslRamGiB) { $cannot += "host RAM $ramTotal GiB is too small for the ~13 GiB CPU-resident weights inside WSL2" }
if ($cannot.Count -gt 0) {
    Write-Host "[SoloKV] Warning: this machine cannot serve Qwen4-35B-A3B:" -ForegroundColor Yellow
    $cannot | ForEach-Object { Write-Host "  - $_" -ForegroundColor Yellow }
    Write-Host "  SoloKV still installs (smaller models, fit, or remote use); `solokv serve` will refuse cleanly with exact numbers." -ForegroundColor Yellow
}

# 2. WSL2 + Ubuntu.
& wsl.exe --status *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[SoloKV] WSL2 is not installed. Installing Ubuntu-24.04 (needs an elevated PowerShell and a reboot)..." -ForegroundColor Yellow
    & wsl.exe --install -d Ubuntu-24.04 --no-launch | Out-Host
    Write-Host "[SoloKV] Reboot, open 'Ubuntu-24.04' once to create your Linux user, then re-run this installer." -ForegroundColor Yellow
    return 0
}
$distros = ((& wsl.exe -l -q) -join "`n").Replace("`0", "").Split("`n") | ForEach-Object { $_.Trim() } | Where-Object { $_ }
if (-not $distros) {
    Write-Host "[SoloKV] No WSL distro found. Installing Ubuntu-24.04..." -ForegroundColor Yellow
    & wsl.exe --install -d Ubuntu-24.04 --no-launch | Out-Host
    Write-Host "[SoloKV] Open 'Ubuntu-24.04' once to create your Linux user, then re-run this installer." -ForegroundColor Yellow
    return 0
}

# 3. Inside WSL: uv, ~/.solokv-venv (Python 3.12), solokv[vllm]; 4. verify CUDA + vLLM.
$index = ""
$uvFallback = ""
if ($Mirror -eq "cn") {
    $index = "https://mirrors.aliyun.com/pypi/simple/"
    $uvFallback = "https://pypi.tuna.tsinghua.edu.cn/simple/"
    Write-Host "[SoloKV] Using China mirrors (Aliyun PyPI, Tsinghua fallback; ModelScope for weights)." -ForegroundColor Cyan
}
$sh = @'
set -euo pipefail
INDEX="__INDEX__"; FALLBACK="__FALLBACK__"; SPEC="__SPEC__"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[SoloKV] installing uv ..."
  if ! curl -LsSf https://astral.sh/uv/install.sh | sh; then
    [ -n "$INDEX" ] || exit 1
    python3 -m pip install --user --break-system-packages -i "$INDEX" uv || python3 -m pip install --user --break-system-packages -i "$FALLBACK" uv
  fi
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -x "$HOME/.solokv-venv/bin/python" ] || uv venv "$HOME/.solokv-venv" --python 3.12
IDX=(); [ -n "$INDEX" ] && IDX=(--index-url "$INDEX")
if ! uv pip install --python "$HOME/.solokv-venv/bin/python" "${IDX[@]}" "$SPEC"; then
  if [ -n "$FALLBACK" ]; then
    uv pip install --python "$HOME/.solokv-venv/bin/python" --index-url "$FALLBACK" "$SPEC"
  else
    exit 1
  fi
fi
[ -n "$INDEX" ] && uv pip install --python "$HOME/.solokv-venv/bin/python" "${IDX[@]}" "modelscope>=1.18" || true
"$HOME/.solokv-venv/bin/python" - <<'PY'
import torch, vllm
assert torch.cuda.is_available(), "torch.cuda.is_available() is False inside WSL2 (update the NVIDIA Windows driver)"
print(f"[SoloKV] OK: torch {torch.__version__} CUDA {torch.version.cuda} on {torch.cuda.get_device_name(0)}, vLLM {vllm.__version__}")
PY
MEM_GIB=$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo)
echo "[SoloKV] WSL2 VM memory: ${MEM_GIB} GiB"
'@
$sh = $sh.Replace("__INDEX__", $index).Replace("__FALLBACK__", $uvFallback).Replace("__SPEC__", $Spec).Replace("`r`n", "`n")
$tmp = Join-Path $env:TEMP "solokv_wsl_setup.sh"
[System.IO.File]::WriteAllText($tmp, $sh, (New-Object System.Text.UTF8Encoding($false)))
$wslTmp = "/mnt/" + $tmp.Substring(0, 1).ToLower() + "/" + $tmp.Substring(3).Replace("\", "/")
& wsl.exe -e bash $wslTmp | Out-Host
if ($LASTEXITCODE -ne 0) {
    Write-Host "[SoloKV] WSL2 setup failed (see output above). Fix it and re-run; nothing on Windows was changed." -ForegroundColor Red
    return 1
}

# 5. %LOCALAPPDATA%\solokv\solokv.cmd -> solokv_shim.ps1 -> wsl ~/.solokv-venv/bin/solokv (translates Windows paths & WSLENV).
$binDir = Join-Path $env:LOCALAPPDATA "solokv"
New-Item -ItemType Directory -Force -Path $binDir | Out-Null
$shimPs1 = Join-Path $binDir "solokv_shim.ps1"
$shimBody = @'
$ErrorActionPreference = "Continue"
function Convert-ToWslPath([string]$raw) {
    $s = $raw.Trim()
    if ($s.Length -ge 3 -and $s[1] -eq ':' -and ($s[2] -eq '\' -or $s[2] -eq '/') -and [char]::IsLetter($s[0])) {
        $drv = $s.Substring(0, 1).ToLower()
        $rest = $s.Substring(3).Replace('\', '/')
        if ($rest) { return "/mnt/$drv/$rest" } else { return "/mnt/$drv" }
    }
    return $s
}
function Convert-Arg([string]$a) {
    if ($a.StartsWith("--") -and $a.Contains("=")) {
        $idx = $a.IndexOf("=")
        return $a.Substring(0, $idx + 1) + (Convert-Arg $a.Substring($idx + 1))
    }
    if ($a.StartsWith("-")) { return $a }
    if (-not ($a.Length -ge 2 -and $a[1] -eq ':') -and ($a.StartsWith(".") -or $a.StartsWith("\") -or $a.Contains("\"))) {
        if (Test-Path -LiteralPath $a) {
            $a = (Resolve-Path -LiteralPath $a).Path
        }
    }
    return Convert-ToWslPath $a
}
$passEnv = @(
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "MODELSCOPE_API_TOKEN", "SOLOKV_HUB", "SOLOKV_TIER",
    "SOLOKV_CACHES", "SOLOKV_DISABLE", "SOLOKV_VRAM_CAP_GIB", "SOLOKV_RAM_CAP_GIB", "SOLOKV_AUTO_OFFLOAD",
    "VLLM_USE_MODELSCOPE"
)
$share = @()
foreach ($k in $passEnv) {
    if ([Environment]::GetEnvironmentVariable($k)) { $share += "$k/u" }
}
if ($share.Count -gt 0) {
    $cur = $env:WSLENV
    $env:WSLENV = (@($cur) + $share | Where-Object { $_ }) -join ":"
}
$outArgs = @()
$passthrough = $false
foreach ($a in $args) {
    if ($a -eq "--") { $passthrough = $true; $outArgs += $a; continue }
    if ($passthrough) { $outArgs += (Convert-ToWslPath $a) } else { $outArgs += (Convert-Arg $a) }
}
& wsl.exe --cd ~ -e .solokv-venv/bin/solokv @outArgs
exit $LASTEXITCODE
'@
[System.IO.File]::WriteAllText($shimPs1, $shimBody, (New-Object System.Text.UTF8Encoding($false)))
$shim = Join-Path $binDir "solokv.cmd"
Set-Content -Path $shim -Encoding ASCII -Value "@echo off`r`npowershell.exe -NoProfile -ExecutionPolicy Bypass -File `"%~dp0solokv_shim.ps1`" %*"
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not (($userPath -split ";") -contains $binDir)) {
    [Environment]::SetEnvironmentVariable("Path", (($userPath.TrimEnd(";") + ";" + $binDir).TrimStart(";")), "User")
    Write-Host "[SoloKV] Added $binDir to your user PATH (open a new terminal)."
}

# 6. Advice (never edits .wslconfig silently).
$sampleRepo = if ($Mirror -eq "cn") { "MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4" } else { "solokv/Qwen4-35B-A3B-SoloKV-INT4" }
Write-Host ""
Write-Host "[SoloKV] Installed. Try:  solokv serve $sampleRepo --dry-run" -ForegroundColor Green
Write-Host "  - Keep weights and the HF/ModelScope cache on the WSL ext4 disk (~/.cache), not under /mnt/c or /mnt/e (much slower)."
Write-Host ("  - WSL2 gets ~{0} GiB by default. For Qwen4-35B-A3B set %UserProfile%\.wslconfig:  [wsl2]`n      memory={1}GB   then run: wsl --shutdown" -f $wslDefault, [math]::Max(24, [math]::Floor($ramTotal * 0.75)))
Write-Host "  - NVIDIA Control Panel > CUDA Sysmem Fallback Policy > Prefer No Sysmem Fallback (clean OOM instead of a frozen desktop)."
return 0
}

$rc = Install-SoloKV -Mirror $Mirror -Spec $Spec
if ($PSCommandPath) { exit $rc }
