"""Hardware Detector & Dual-Hub (ModelScope Domestic + HuggingFace Global) Model Manager."""
from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any

import torch

from .kernels import HAS_TRITON

DEFAULT_MODELS_DIR = Path(os.environ.get("SOLOKV_HOME", Path.home() / ".solokv" / "models"))

PRESET_CATALOG: list[dict[str, Any]] = [
    {
        "id": "qwen4-35b-a3b-solokv-int4",
        "title": "Qwen4-35B-A3B-SoloKV-INT4",
        "badge": "24 GB+ VRAM · 4-bit",
        "hf_repo": "solokv/Qwen4-35B-A3B-SoloKV-INT4",
        "ms_repo": "MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4",
        "cache_repo_hf": "solokv/Qwen4-35B-A3B-SoloKV-Caches",
        "cache_repo_ms": "MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches",
        "upstream_base": "Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16",
        "merged_layers": "10 Layers -> 1 Shared KV Cache (20x KV)",
        "tiers": ["int4", "fp8", "bf16", "extreme"],
        "recommended_tier": "int4",
        "notes": "4-bit MoE weights + calibrated shared KV cache (20x tier default, up to 40x in extreme).",
    },
    {
        "id": "qwen4-35b-a3b-solokv-fp8",
        "title": "Qwen4-35B-A3B-SoloKV-FP8",
        "badge": "Recommended · FP8",
        "hf_repo": "solokv/Qwen4-35B-A3B-SoloKV-FP8",
        "ms_repo": "MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8",
        "cache_repo_hf": "solokv/Qwen4-35B-A3B-SoloKV-Caches",
        "cache_repo_ms": "MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches",
        "upstream_base": "Qwen/Qwen4-35B-A3B-FP8",
        "merged_layers": "10 Layers -> 1 Shared KV Cache (10x KV)",
        "tiers": ["fp8", "int4", "bf16", "extreme"],
        "recommended_tier": "fp8",
        "notes": "Official block-128 FP8 backbone + calibrated shared KV cache (10x tier default, switchable across 5x / 10x / 20x / 40x).",
    },
    {
        "id": "qwen4-35b-a3b-solokv-bf16",
        "title": "Qwen4-35B-A3B-SoloKV-BF16",
        "badge": "80 GB+ VRAM · Full BF16",
        "hf_repo": "solokv/Qwen4-35B-A3B-SoloKV-BF16",
        "ms_repo": "MyagentGPT/Qwen4-35B-A3B-SoloKV-BF16",
        "cache_repo_hf": "solokv/Qwen4-35B-A3B-SoloKV-Caches",
        "cache_repo_ms": "MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches",
        "upstream_base": "Qwen/Qwen4-35B-A3B",
        "merged_layers": "10 Layers -> 1 Shared KV Cache (5x–40x KV)",
        "tiers": ["bf16", "fp8", "int4", "extreme"],
        "recommended_tier": "fp8",
        "notes": "Unquantized full BF16 weights paired with calibrated shared-KV cache packs for workstation & multi-GPU deployments.",
    },
    {
        "id": "qwen4-35b-a3b-caches-only",
        "title": "Qwen4-35B-A3B-SoloKV-Caches",
        "badge": "226 MB · Shared-KV Pack",
        "hf_repo": "solokv/Qwen4-35B-A3B-SoloKV-Caches",
        "ms_repo": "MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches",
        "upstream_base": "Qwen/Qwen4-35B-A3B",
        "merged_layers": "BF16 (5x) + FP8 (10x) + INT4 (20x) + Extreme (40x)",
        "tiers": ["fp8", "int4", "bf16", "extreme"],
        "recommended_tier": "fp8",
        "notes": "Standalone calibrated .safetensors shared-KV cache pack. Pairs directly with any existing local Qwen4-35B-A3B checkpoint.",
    },
]


def detect_local_hardware() -> dict[str, Any]:
    gpu_available = torch.cuda.is_available()
    gpus: list[dict[str, Any]] = []
    total_vram_gb = 0.0
    if gpu_available:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            v_gb = round(props.total_memory / (1024 ** 3), 2)
            total_vram_gb += v_gb
            gpus.append({
                "index": idx,
                "name": props.name,
                "vram_gb": v_gb,
                "capability": f"{props.major}.{props.minor}",
            })

    ram_gb = 0.0
    try:
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_gb = round(stat.ullTotalPhys / (1024 ** 3), 1)
        elif hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            ram_gb = round((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3), 1)
    except Exception:
        ram_gb = 0.0

    rec_tier = "int4" if (0 < total_vram_gb <= 24.5) else "fp8"
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cuda_available": gpu_available,
        "triton_available": HAS_TRITON,
        "gpus": gpus,
        "primary_gpu": gpus[0]["name"] if gpus else "CPU Only",
        "total_vram_gb": round(total_vram_gb, 2),
        "system_ram_gb": ram_gb,
        "recommended_tier": rec_tier,
        "models_dir": str(DEFAULT_MODELS_DIR),
    }


def scan_local_models(extra_dirs: list[str | Path] | None = None) -> list[dict[str, Any]]:
    """Scans `~/.solokv/models` and optional user paths for ready-to-load HuggingFace / SoloKV checkpoints."""
    roots = [DEFAULT_MODELS_DIR]
    if extra_dirs:
        roots.extend(Path(p) for p in extra_dirs if p)

    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        candidates = [root] + [p for p in root.iterdir() if p.is_dir()]
        for cand in candidates:
            rp = str(cand.resolve())
            if rp in seen:
                continue
            has_cfg = (cand / "config.json").exists()
            cache_files = sorted(cand.glob("solokv_*.safetensors")) + sorted((cand / "solokv_caches").glob("solokv_*.safetensors"))
            if has_cfg or cache_files:
                seen.add(rp)
                found.append({
                    "name": cand.name,
                    "path": rp,
                    "has_backbone": has_cfg,
                    "solokv_caches": [p.name for p in cache_files],
                })
    return found
