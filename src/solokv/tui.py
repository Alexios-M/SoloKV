"""Live Terminal Monitor (`solokv monitor`) for SoloKV Local Engine.

Zero-dependency ANSI dashboard polling `/api/status` every 1s to display:
  - Active model, tier, shared KV dimension (`d_slot`), and slice precisions (`quant_rope` / `quant_abs`)
  - Shared KV VRAM vs Standard Multi-Layer KV VRAM bar + saved GB
  - Live decode throughput (`tok/s`), TTFT (`ms`), and GPU VRAM allocation
  - Ready-to-copy OpenAI & Anthropic (Claude Code / Cherry Studio / Cursor) endpoints
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.request
from typing import Any


def _fetch_status(host: str, port: int) -> dict[str, Any] | None:
    h = "127.0.0.1" if host in ("0.0.0.0", "127.0.0.1", "localhost") else host
    try:
        with urllib.request.urlopen(f"http://{h}:{port}/api/status", timeout=1.5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        pass
    try:
        with urllib.request.urlopen(f"http://{h}:{port}/v1/models", timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            rows = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(rows, list):
                from .hub_manager import detect_local_hardware

                loaded_id = rows[0].get("id", "vllm-solokv") if rows and isinstance(rows[0], dict) else "vllm-solokv"
                return {
                    "engine": "SoloKV-vLLM",
                    "backend": "vllm",
                    "status": "ready (vllm paged)",
                    "loaded_model": loaded_id,
                    "api_base_openai": f"http://{h}:{port}/v1",
                    "api_base_anthropic": f"http://{h}:{port}",
                    "hardware": detect_local_hardware(),
                    "telemetry": None,
                }
    except Exception:
        pass
    return None


def _bar(frac: float, width: int = 28) -> str:
    f = max(0.0, min(1.0, float(frac)))
    filled = int(round(f * width))
    return "█" * filled + "░" * (width - filled)


def render_monitor_snapshot(st: dict[str, Any] | None, host: str, port: int) -> str:
    cols = min(96, max(68, shutil.get_terminal_size((88, 26)).columns - 2))
    sep = "─" * cols
    lines: list[str] = [
        f"┌{sep}┐",
        f"│  SoloKV Live Engine Monitor  ·  http://{host}:{port}".ljust(cols + 1) + "│",
        f"├{sep}┤",
    ]
    if st is None:
        lines.extend([
            f"│  Status      : OFFLINE (no active SoloKV host on {host}:{port})".ljust(cols + 1) + "│",
            f"│  Start Host  : `solokv serve <model>`  or  `solokv serve <model> --backend vllm --mtp`".ljust(cols + 1) + "│",
            f"└{sep}┘",
        ])
        return "\n".join(lines)

    hw = st.get("hardware") or {}
    tm = st.get("telemetry") or {}
    status = str(st.get("status", "idle")).upper()
    loaded = st.get("loaded_model") or "(none loaded)"
    gpu_name = hw.get("primary_gpu", "CPU")
    vram_tot = hw.get("total_vram_gb", 0.0)

    lines.append(f"│  Host State  : {status}  |  GPU: {gpu_name} ({vram_tot} GB)".ljust(cols + 1) + "│")
    lines.append(f"│  Model       : {loaded}".ljust(cols + 1)[: cols + 1].ljust(cols + 1) + "│")

    if tm:
        tier = str(tm.get("tier", "fp8")).upper()
        comp = tm.get("nominal_compression", "—")
        d_slot = tm.get("d_slot", "—")
        qr = tm.get("quant_rope", "—")
        qa = tm.get("quant_abs", "—")
        cal_tag = "Calibrated" if tm.get("calibrated") else "Closed-Form SVD"
        ctx_toks = tm.get("active_tokens", 0)
        base_mb = float(tm.get("baseline_kv_mb", 0.0))
        solo_mb = float(tm.get("solokv_kv_mb", 0.0))
        saved_mb = float(tm.get("saved_vram_mb", 0.0))
        tps = tm.get("tok_per_s", 0.0)
        ttft = tm.get("ttft_ms", 0.0)
        gpu_alloc = float(tm.get("gpu_allocated_gb", 0.0))
        kv_ratio = (solo_mb / base_mb) if base_mb > 0 else 0.1

        lines.extend([
            f"├{sep}┤",
            f"│  Shared KV   : {tm.get('n_merged_layers', '?')} Layers -> 1 Shared KV  |  Tier: {tier} ({comp})  |  {cal_tag}".ljust(cols + 1) + "│",
            f"│  Cache Slices: d_slot={d_slot}  (RoPE={qr}, Absorbed={qa})".ljust(cols + 1) + "│",
            f"│  Context     : {ctx_toks:,} tokens  |  Speed: {tps} tok/s  |  TTFT: {ttft} ms".ljust(cols + 1) + "│",
            f"│  SoloKV Cache: [{_bar(kv_ratio, 24)}] {solo_mb:.1f} MB vs {base_mb:.1f} MB (Saved {saved_mb:.1f} MB)".ljust(cols + 1)[: cols + 1].ljust(cols + 1) + "│",
            f"│  GPU Memory  : [{_bar(gpu_alloc / max(vram_tot, 1.0), 24)}] {gpu_alloc:.2f} / {vram_tot} GB".ljust(cols + 1) + "│",
        ])
    elif st.get("backend") == "vllm":
        lines.extend([
            f"├{sep}┤",
            f"│  KV Runtime   : Active vLLM Paged Shared-KV Backend (Dual-Path Prefill & Continuous Batching)".ljust(cols + 1)[: cols + 1].ljust(cols + 1) + "│",
        ])
    else:
        lines.extend([
            f"├{sep}┤",
            f"│  KV Telemetry : Idle (0 MB GPU VRAM allocated — load a model via API or CLI)".ljust(cols + 1) + "│",
        ])

    lines.extend([
        f"├{sep}┤",
        f"│  OpenAI API    : {st.get('api_base_openai', '')}".ljust(cols + 1) + "│",
        f"│  Anthropic API : {st.get('api_base_anthropic', '')}   (Ctrl+C to exit monitor)".ljust(cols + 1) + "│",
        f"└{sep}┘",
    ])
    return "\n".join(lines)


def run_live_monitor(host: str = "127.0.0.1", port: int = 8000, interval: float = 1.0, once: bool = False) -> None:
    if os.name == "nt":
        os.system("")  # Enable ANSI escape sequences on Windows 10/11 consoles
    if once:
        print(render_monitor_snapshot(_fetch_status(host, port), host, port))
        return
    try:
        while True:
            snap = render_monitor_snapshot(_fetch_status(host, port), host, port)
            sys.stdout.write("\033[2J\033[H" + snap + "\n")
            sys.stdout.flush()
            time.sleep(max(0.25, float(interval)))
    except KeyboardInterrupt:
        print("\n[SoloKV] Exited monitor (local host remains running).")
