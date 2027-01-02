"""SoloKV: depth-independent cross-layer shared KV caching library and inference runtime.

Imports are lazy so `solokv serve` (and the vLLM plugin entrypoint) start without importing torch.
"""
from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.4.0"

_LAZY: dict[str, str] = {
    "SoloKVBackbone": ".backbone",
    "calibrate_solokv_codec": ".calibrate",
    "SoloKVCodec": ".codec",
    "fit_solokv_codec": ".codec",
    "sanitize_model_id": ".plan",
    "SoloKVEngine": ".engine",
    "mount_solokv": ".engine",
    "export_safetensors_to_gguf": ".gguf_export",
    "export_caches_to_gguf": ".gguf_export",
    "embed_solokv_into_gguf": ".gguf_export",
    "SoloKVPagedLayout": ".vllm_plugin",
    "enable_solokv_vllm": ".vllm_plugin",
    "plan_serve": ".plan",
    "pick_tier": ".plan",
    "InsufficientMemoryError": ".plan",
}

__all__ = ["__version__", *sorted(_LAZY)]


def __getattr__(name: str) -> Any:
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'solokv' has no attribute {name!r}")
    value = getattr(importlib.import_module(mod, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
