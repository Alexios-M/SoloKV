"""Command-Line Entrypoint (`solokv`) — Zero-Friction Serving, Interactive Chat & Conversion CLI.

Daily Commands:
  - `solokv serve <model>`        : Start OpenAI + Anthropic server with automatic vLLM & shared-KV tier matching
  - `solokv chat [model]`         : Stream chat in terminal at 0 extra VRAM against a running server, or load locally
  - `solokv pull <repo_or_alias>` : Download from Hugging Face or ModelScope with automatic Hub routing

Client & Monitoring:
  - `solokv connect`              : Print ready-to-copy configs for Claude Code, Cherry Studio, Open WebUI, Cursor & Python
  - `solokv monitor`              : Live terminal dashboard for shared-KV & GPU telemetry
  - `solokv status` / `stop`      : Inspect or gracefully stop a running local SoloKV / vLLM server

Conversion & Evaluation:
  - `solokv fit <model>`          : Extract & calibrate 5x / 10x / 20x / 40x .safetensors shared-KV weights for new checkpoints
  - `solokv bench <model>`        : Run autoregressive PPL, stepwise KLD, Top-1 / Top-5 agreement, and passkey verification
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import sys
import time
import urllib.request
from pathlib import Path

VALID_TIERS = ["bf16", "fp8", "int4", "extreme"]
TIER_ALIASES = {
    "bf16": "bf16",
    "5x": "bf16",
    "fp8": "fp8",
    "10x": "fp8",
    "int4": "int4",
    "20x": "int4",
    "extreme": "extreme",
    "40x": "extreme",
}
TIER_CHOICES = ["auto", "fp8", "int4", "bf16", "extreme", "10x", "20x", "5x", "40x"]
TIER_DISPLAY = {
    "bf16": "BF16 · 5x",
    "fp8": "FP8 · 10x",
    "int4": "INT4 · 20x",
    "extreme": "EXTREME · 40x",
}
PULL_SHORT_ALIASES = {
    "caches": "Qwen4-35B-A3B-SoloKV-Caches",
    "qwen4-caches": "Qwen4-35B-A3B-SoloKV-Caches",
    "qwen4-35b-a3b-solokv-caches": "Qwen4-35B-A3B-SoloKV-Caches",
    "fp8": "Qwen4-35B-A3B-SoloKV-FP8",
    "qwen4-fp8": "Qwen4-35B-A3B-SoloKV-FP8",
    "qwen4-35b-a3b-solokv-fp8": "Qwen4-35B-A3B-SoloKV-FP8",
    "int4": "Qwen4-35B-A3B-SoloKV-INT4",
    "qwen4-int4": "Qwen4-35B-A3B-SoloKV-INT4",
    "qwen4-35b-a3b-solokv-int4": "Qwen4-35B-A3B-SoloKV-INT4",
    "bf16": "Qwen4-35B-A3B-SoloKV-BF16",
    "qwen4-bf16": "Qwen4-35B-A3B-SoloKV-BF16",
    "qwen4-35b-a3b-solokv-bf16": "Qwen4-35B-A3B-SoloKV-BF16",
}


def _pid_file_for_port(port: int) -> Path:
    base = Path.home() / ".solokv" / "run"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"server_{int(port)}.pid"


def resolve_tier(raw_tier: str | None, model_ref: str | None = None) -> str:
    """Normalizes `5x/10x/20x/40x` or `bf16/fp8/int4/extreme`, and auto-matches `20x` (`int4`) for 4-bit models when `auto`."""
    t = (raw_tier or "auto").strip().lower().replace("×", "x")
    if t != "auto":
        if t in TIER_ALIASES:
            return TIER_ALIASES[t]
        raise SystemExit(f"[SoloKV] Unknown tier {raw_tier!r}. Choose from: auto, 10x (fp8), 20x (int4), 40x (extreme), 5x (bf16).")

    if model_ref:
        p = Path(model_ref).expanduser()
        cfg_candidates = [p / "config.json"]
        if not p.exists():
            from .hub_manager import DEFAULT_MODELS_DIR

            tail = model_ref.replace("\\", "/").split("/")[-1]
            cfg_candidates.append(DEFAULT_MODELS_DIR / tail / "config.json")
        for cfg_fp in cfg_candidates:
            if cfg_fp.is_file():
                try:
                    cfg_js = json.loads(cfg_fp.read_text(encoding="utf-8"))
                    sc = cfg_js.get("solokv_config") or {}
                    dt = str(sc.get("default_tier", "")).lower()
                    if dt in TIER_ALIASES:
                        return TIER_ALIASES[dt]
                except Exception:
                    pass

        low = model_ref.lower()
        if any(k in low for k in ("extreme", "40x")):
            return "extreme"
        if any(k in low for k in ("int4", "20x", "awq", "4bit", "4-bit", "w4a16", "gptq")):
            return "int4"
    return "fp8"


def resolve_hub_and_repo(raw_repo: str, raw_hub: str = "auto") -> tuple[str, str]:
    """Resolves `(hub, normalized_repo_id)` across Hugging Face (`solokv/...`) & ModelScope (`MyagentGPT/...`) without 404s."""
    r = raw_repo.strip()
    hub_pref = (raw_hub or "auto").strip().lower()
    env_ms = os.environ.get("SOLOKV_HUB", "").lower() == "modelscope"

    if r.lower() in PULL_SHORT_ALIASES:
        base_name = PULL_SHORT_ALIASES[r.lower()]
        use_ms = (hub_pref == "modelscope") or (hub_pref == "auto" and env_ms)
        return ("modelscope", f"MyagentGPT/{base_name}") if use_ms else ("huggingface", f"solokv/{base_name}")

    if "/" in r:
        org, name = [x for x in r.split("/", 1)]
        is_solokv_official = name.lower().startswith("qwen4-35b-a3b-solokv-")
        if hub_pref == "auto":
            if org.lower() == "myagentgpt":
                return "modelscope", f"MyagentGPT/{name}"
            if env_ms and is_solokv_official and org.lower() == "solokv":
                return "modelscope", f"MyagentGPT/{name}"
            return ("modelscope" if env_ms else "huggingface"), r
        if hub_pref == "modelscope":
            if is_solokv_official and org.lower() == "solokv":
                return "modelscope", f"MyagentGPT/{name}"
            return "modelscope", r
        if hub_pref == "huggingface":
            if is_solokv_official and org.lower() == "myagentgpt":
                return "huggingface", f"solokv/{name}"
            return "huggingface", r

    return ("modelscope" if (hub_pref == "modelscope" or env_ms) else "huggingface"), r


def _is_qwen4_35b_a3b_family(resolved_model: str, raw_model: str) -> bool:
    for s in (resolved_model.lower(), raw_model.lower()):
        if "qwen4-35b-a3b" in s:
            return True
    cfg_fp = Path(resolved_model).expanduser() / "config.json"
    if cfg_fp.is_file():
        try:
            cfg = json.loads(cfg_fp.read_text(encoding="utf-8"))
            archs = cfg.get("architectures") or []
            tcfg = cfg.get("text_config") or cfg
            if (
                any("Qwen4Moe" in a or "Qwen4Exp" in a for a in archs)
                and int(tcfg.get("num_hidden_layers", 0)) == 40
                and int(tcfg.get("hidden_size", 0)) == 2048
            ):
                return True
        except Exception:
            pass
    return False


def _query_host(
    host: str, port: int, path: str = "/api/status", method: str = "GET", payload: dict | None = None
) -> dict | None:
    h = "127.0.0.1" if host in ("0.0.0.0", "127.0.0.1", "localhost") else host
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"http://{h}:{port}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _probe_vllm_models(host: str, port: int) -> list[str] | None:
    res = _query_host(host, port, "/v1/models", "GET")
    if isinstance(res, dict) and isinstance(res.get("data"), list):
        return [str(m.get("id")) for m in res["data"] if isinstance(m, dict) and m.get("id")]
    return None


def _cmd_status(args: argparse.Namespace) -> None:
    st = _query_host(args.host, args.port, "/api/status", "GET")
    if st is None:
        vllm_models = _probe_vllm_models(args.host, args.port)
        if vllm_models is not None:
            h = "127.0.0.1" if args.host in ("0.0.0.0", "127.0.0.1", "localhost") else args.host
            print(json.dumps({
                "status": "ready",
                "backend": "vllm",
                "loaded_model": vllm_models[0] if vllm_models else "vllm-solokv",
                "api_base_openai": f"http://{h}:{args.port}/v1",
                "api_base_anthropic": f"http://{h}:{args.port}",
            }, indent=2, ensure_ascii=False))
            return
        print(f"[SoloKV] No active host on {args.host}:{args.port}.")
        return
    print(json.dumps({
        "status": st.get("status"),
        "message": st.get("message"),
        "loaded_model": st.get("loaded_model"),
        "api_base_openai": st.get("api_base_openai"),
        "api_base_anthropic": st.get("api_base_anthropic"),
        "telemetry": st.get("telemetry"),
    }, indent=2, ensure_ascii=False))


def _terminate_pid_file(port: int) -> bool:
    pf = _pid_file_for_port(port)
    if not pf.exists():
        return False
    try:
        pid = int(pf.read_text(encoding="utf-8").strip())
        if os.name == "nt":
            import subprocess

            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, check=False)
        else:
            os.kill(pid, signal.SIGTERM)
        pf.unlink(missing_ok=True)
        return True
    except Exception:
        pf.unlink(missing_ok=True)
        return False


def windows_to_wsl_path(raw_arg: str) -> str:
    """Translates local Windows drive paths (`E:\\models\\Qwen4` -> `/mnt/e/models/Qwen4`) while keeping Hub repo IDs intact."""
    s = raw_arg.strip()
    if len(s) >= 3 and s[1] == ":" and s[2] in ("\\", "/") and s[0].isalpha():
        drive = s[0].lower()
        rest = s[3:].replace("\\", "/")
        return f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"
    return s


def resolve_default_generation_config(
    resolved_model: str,
    raw_model: str,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
) -> dict[str, float | int | bool] | None:
    """Returns server-side fallback sampling defaults (never locks client API overrides).

    - Explicit `--temperature` / `--top-p` / `--top-k` flags on `solokv serve` set the fallback baseline chosen by the user.
    - For `Qwen4-35B-A3B` (or checkpoints with missing / greedy `do_sample: false` `generation_config.json`), defaults to
      official Qwen4 Thinking recommendations (`temperature=1.0, top_p=0.95, top_k=20`).
    - For other model families that already ship a valid non-greedy `generation_config.json`, returns `None` so
      `vLLM --generation-config auto` preserves their native defaults unmodified.
    """
    user_set = any(v is not None for v in (temperature, top_p, top_k))
    is_qwen4 = _is_qwen4_35b_a3b_family(resolved_model, raw_model) or ("qwen4" in resolved_model.lower()) or ("qwen4" in raw_model.lower())

    model_gen_cfg: dict | None = None
    gen_fp = Path(resolved_model).expanduser() / "generation_config.json"
    if gen_fp.is_file():
        try:
            model_gen_cfg = json.loads(gen_fp.read_text(encoding="utf-8"))
        except Exception:
            model_gen_cfg = None

    if not user_set and not is_qwen4 and isinstance(model_gen_cfg, dict):
        has_non_greedy = bool(model_gen_cfg.get("do_sample", True)) and float(model_gen_cfg.get("temperature", 0.0) or 0.0) > 0.0
        if has_non_greedy:
            return None

    base_t = 1.0 if temperature is None else float(temperature)
    base_tp = 0.95 if top_p is None else float(top_p)
    base_tk = 20 if top_k is None else int(top_k)
    if base_t <= 1e-5:
        return {"do_sample": False, "temperature": 0.0}
    cfg: dict[str, float | int | bool] = {
        "do_sample": True,
        "temperature": base_t,
        "top_p": base_tp,
    }
    if base_tk > 0:
        cfg["top_k"] = base_tk
    return cfg


def _default_bind_host() -> str:
    if os.environ.get("SOLOKV_IN_DOCKER") == "1" or Path("/.dockerenv").exists():
        return "0.0.0.0"
    return "127.0.0.1"


def _is_vllm_paged_supported_model(resolved_model: str, raw_model: str | None = None) -> bool:
    """Returns True ONLY for Qwen4 QSA architectures supported by `solokv.vllm_plugin`."""
    candidates: list[Path] = []
    for ref in (resolved_model, raw_model or ""):
        if not ref:
            continue
        p = Path(ref).expanduser()
        candidates.append(p / "config.json")
        if not p.exists():
            from .hub_manager import DEFAULT_MODELS_DIR

            tail = ref.replace("\\", "/").split("/")[-1]
            candidates.append(DEFAULT_MODELS_DIR / tail / "config.json")
    for cfg_fp in candidates:
        if cfg_fp.is_file():
            try:
                cfg = json.loads(cfg_fp.read_text(encoding="utf-8"))
                archs = cfg.get("architectures") or []
                mtype = str(cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type") or "").lower()
                if any(a in ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM") for a in archs):
                    return True
                if mtype in ("qwen4_moe", "qwen4_exp"):
                    return True
                return False
            except Exception:
                pass
    combined = f"{resolved_model} {raw_model or ''}".lower()
    return "qwen4" in combined


_WSL_PATH_EXPORT = 'export PATH="$HOME/.solokv-venv/bin:$HOME/.venv/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin:$HOME/.local/bin:$PATH"; '


def _probe_wsl_solokv() -> bool:
    """Checks on native Windows whether WSL2 has both `solokv` and `vllm` installed for transparent passthrough."""
    if os.name != "nt":
        return False
    import shutil
    import subprocess

    if shutil.which("wsl") is None:
        return False
    try:
        r = subprocess.run(
            ["wsl", "-e", "bash", "-lc", _WSL_PATH_EXPORT + "command -v solokv >/dev/null 2>&1 && python3 -c 'import vllm' >/dev/null 2>&1"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return r.returncode == 0
    except Exception:
        return False


def detect_vllm_parsers_for_model(resolved_model: str, raw_model: str) -> tuple[str | None, str | None]:
    """Detects registered vLLM `(reasoning_parser, tool_call_parser)` for Qwen4 checkpoints so Cherry Studio & Agents work out of the box."""
    is_qwen4 = _is_qwen4_35b_a3b_family(resolved_model, raw_model) or ("qwen4" in resolved_model.lower()) or ("qwen4" in raw_model.lower())
    if not is_qwen4:
        return None, None

    r_parser: str | None = None
    t_parser: str | None = None
    try:
        from vllm.reasoning import ReasoningParserManager

        reg_r = getattr(ReasoningParserManager, "reasoning_parsers", {}) or {}
        for cand in ("qwen4", "qwen3"):
            if cand in reg_r:
                r_parser = cand
                break
    except Exception:
        pass

    try:
        from vllm.entrypoints.openai.tool_parsers import ToolParserManager

        reg_t = getattr(ToolParserManager, "tool_parsers", {}) or {}
        for cand in ("qwen4", "qwen3_xml", "qwen3_coder", "hermes"):
            if cand in reg_t:
                t_parser = cand
                break
    except Exception:
        pass
    return r_parser, t_parser


def _cmd_unload(args: argparse.Namespace) -> None:
    res = _query_host(args.host, args.port, "/api/unload", "POST")
    if res is None:
        if _probe_vllm_models(args.host, args.port) is not None:
            if _terminate_pid_file(args.port):
                print(f"[SoloKV] Stopped local vLLM server on port {args.port} and released GPU VRAM.")
            else:
                print(f"[SoloKV] Active vLLM server detected on {args.host}:{args.port}. Press Ctrl+C in its terminal to release GPU VRAM.")
        else:
            print(f"[SoloKV] No active host found on {args.host}:{args.port}.")
    else:
        print(f"[SoloKV] Unloaded model ({res.get('message', '0 MB GPU VRAM used')}). Host remains warm.")


def _cmd_stop(args: argparse.Namespace) -> None:
    res = _query_host(args.host, args.port, "/api/shutdown", "POST")
    if res is None:
        if _probe_vllm_models(args.host, args.port) is not None:
            if _terminate_pid_file(args.port):
                print(f"[SoloKV] Gracefully stopped local vLLM server on {args.host}:{args.port}.")
            else:
                print(f"[SoloKV] Active vLLM server detected on {args.host}:{args.port}. Press Ctrl+C in its terminal to shut it down.")
        else:
            print(f"[SoloKV] No active host found on {args.host}:{args.port}.")
    else:
        _pid_file_for_port(args.port).unlink(missing_ok=True)
        print(f"[SoloKV] {res.get('message', 'Stopped.')}")


def _cmd_monitor(args: argparse.Namespace) -> None:
    from .tui import run_live_monitor

    run_live_monitor(host=args.host, port=args.port, interval=args.interval, once=args.once)


def _cmd_connect(args: argparse.Namespace) -> None:
    h = "127.0.0.1" if args.host in ("0.0.0.0", "127.0.0.1", "localhost") else args.host
    base = f"http://{h}:{args.port}"
    st = _query_host(args.host, args.port, "/api/status", "GET")
    model_name = st.get("loaded_model") if st else None
    if not model_name:
        vllm_models = _probe_vllm_models(args.host, args.port)
        if vllm_models:
            model_name = vllm_models[0]
    model_name = model_name or "solokv-local"
    print(
        f"=== SoloKV Local Client Connection Guide ({base}) ===\n\n"
        f"1. Claude Code (Anthropic Messages API):\n"
        f"   PowerShell : $env:ANTHROPIC_BASE_URL=\"{base}\"; $env:ANTHROPIC_API_KEY=\"solokv\"; claude --model \"{model_name}\"\n"
        f"   Bash / Zsh : ANTHROPIC_BASE_URL={base} ANTHROPIC_API_KEY=solokv claude --model \"{model_name}\"\n\n"
        f"2. Cherry Studio / Open WebUI / Cursor / OpenCode (OpenAI API):\n"
        f"   Base URL   : {base}/v1\n"
        f"   API Key    : solokv\n"
        f"   Model ID   : {model_name}\n\n"
        f"3. Python SDK (`openai`):\n"
        f"   from openai import AsyncOpenAI\n"
        f"   client = AsyncOpenAI(base_url=\"{base}/v1\", api_key=\"solokv\")\n"
    )


def _cmd_pull(args: argparse.Namespace) -> None:
    from .hub_manager import DEFAULT_MODELS_DIR

    hub, repo_id = resolve_hub_and_repo(args.repo, getattr(args, "hub", "auto"))
    safe_name = repo_id.split("/")[-1]
    dst = Path(args.dir) if args.dir else (DEFAULT_MODELS_DIR / safe_name)
    dst.mkdir(parents=True, exist_ok=True)
    print(f"[SoloKV Pull] Downloading `{repo_id}` via {hub} -> {dst} ...", flush=True)
    if hub == "modelscope":
        try:
            from modelscope.hub.snapshot_download import snapshot_download as ms_download

            ms_download(model_id=repo_id, local_dir=str(dst))
        except ImportError:
            _, hf_repo = resolve_hub_and_repo(repo_id, "huggingface")
            print(f"[SoloKV Pull] `modelscope` not installed; falling back to hf-mirror.com (`{hf_repo}`) ...", flush=True)
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from huggingface_hub import snapshot_download as hf_download

            hf_download(repo_id=hf_repo, local_dir=str(dst))
    else:
        from huggingface_hub import snapshot_download as hf_download

        hf_download(repo_id=repo_id, local_dir=str(dst))
    print(f"[SoloKV Pull] Ready at: {dst}", flush=True)


def _select_serve_backend(requested_backend: str, model_arg: str | None) -> str:
    b = (requested_backend or "auto").strip().lower()
    if b in ("vllm", "native"):
        return b
    if not model_arg:
        return "native"
    if not _is_vllm_paged_supported_model(model_arg, model_arg):
        print(
            f"[SoloKV Auto-Backend] Paged vLLM backend currently targets Qwen4 QSA architectures; "
            f"routing `{model_arg}` to standalone PyTorch/Triton `SoloKVEngine` (`--backend native`).",
            flush=True,
        )
        return "native"
    has_vllm = importlib.util.find_spec("vllm") is not None
    if has_vllm:
        try:
            import torch

            if torch.cuda.is_available():
                if torch.cuda.get_device_capability(0) >= (8, 0):
                    return "vllm"
                print(
                    "[SoloKV Auto-Backend] GPU < sm_80 detected; falling back to `--backend native` "
                    "(upstream vLLM Qwen4 kernels require Ampere sm_80+ BF16).",
                    flush=True,
                )
                return "native"
        except Exception:
            pass
    else:
        if os.name == "nt" and _probe_wsl_solokv():
            return "wsl_vllm"
        if any(k in model_arg.lower() for k in ("qwen4", "35b", "30b", "moe")):
            if os.name == "nt":
                print(
                    "[SoloKV Windows Tip] `vllm` not found in native Windows Python; falling back to PyTorch reference backend.\n"
                    "  For 120-220+ tok/s serving on Windows, install a prebuilt wheel from `SystemPanic/vllm-windows`, "
                    "or install once inside WSL2 (`wsl -e bash ./install.sh`) for automatic PowerShell passthrough.",
                    flush=True,
                )
            else:
                print(
                    "[SoloKV Tip] `vllm` is not installed; falling back to PyTorch reference backend. "
                    "For 120-220+ tok/s high-speed serving, install vLLM: `pip install -e \".[vllm]\"`.",
                    flush=True,
                )
    return "native"


def _auto_resolve_cache_file(resolved_model: str, model_arg: str, tier: str, explicit_cache: str | None) -> Path | None:
    from .server import SoloKVRuntimeState
    from .vllm_plugin import resolve_solokv_safetensors

    helper = SoloKVRuntimeState()
    cache_fp = helper.resolve_cache_file(Path(resolved_model), tier, explicit_cache)
    if cache_fp is not None and cache_fp.exists():
        return cache_fp

    if explicit_cache:
        try:
            return resolve_solokv_safetensors(explicit_cache, tier=tier)
        except FileNotFoundError:
            return None

    # 1) Try resolving directly from `model_arg` if it's a SoloKV Hub repo ID
    if "solokv" in model_arg.lower():
        try:
            return resolve_solokv_safetensors(model_arg, tier=tier)
        except FileNotFoundError:
            pass

    # 2) Zero-config auto-fetch of the ~35-65 MB pre-calibrated cache file for any Qwen4-35B-A3B checkpoint!
    if _is_qwen4_35b_a3b_family(resolved_model, model_arg):
        default_pack = (
            "MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches"
            if (model_arg.lower().startswith("myagentgpt/") or os.environ.get("SOLOKV_HUB", "").lower() == "modelscope")
            else "solokv/Qwen4-35B-A3B-SoloKV-Caches"
        )
        try:
            return resolve_solokv_safetensors(default_pack, tier=tier)
        except FileNotFoundError:
            return None
    return None


def _cmd_serve(args: argparse.Namespace) -> None:
    import shlex

    tier = resolve_tier(getattr(args, "tier", "auto"), args.model)
    req_backend = getattr(args, "backend", "auto")
    backend = _select_serve_backend(req_backend, args.model)
    if backend == "vllm" and os.name == "nt" and importlib.util.find_spec("vllm") is None and _probe_wsl_solokv():
        backend = "wsl_vllm"

    if backend == "wsl_vllm":
        import subprocess

        if not args.model:
            raise SystemExit("[SoloKV] `solokv serve` requires specifying a model path or repo ID.")
        wsl_args = ["solokv", "serve", windows_to_wsl_path(args.model), "--backend", "vllm", "--tier", tier, "--host", args.host, "--port", str(args.port), "--max-len", str(args.max_len), "--gpu-util", str(args.gpu_util)]
        if args.cache:
            wsl_args.extend(["--cache", windows_to_wsl_path(args.cache)])
        if args.dtype != "auto":
            wsl_args.extend(["--dtype", args.dtype])
        if float(args.cpu_offload_gb) >= 0.0:
            wsl_args.extend(["--cpu-offload-gb", str(args.cpu_offload_gb)])
        if getattr(args, "no_prefix_cache", False):
            wsl_args.append("--no-prefix-cache")
        if getattr(args, "no_parsers", False):
            wsl_args.append("--no-parsers")
        if getattr(args, "mtp", False):
            wsl_args.extend(["--mtp", "--mtp-tokens", str(args.mtp_tokens)])
        for flg, val in (("--temperature", args.temperature), ("--top-p", args.top_p), ("--top-k", args.top_k)):
            if val is not None:
                wsl_args.extend([flg, str(val)])
        extra_vllm = list(getattr(args, "extra_vllm_args", None) or [])
        if extra_vllm:
            wsl_args.append("--")
            wsl_args.extend(extra_vllm)
        env_exports = []
        for ek in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_ENDPOINT", "MODELSCOPE_API_TOKEN", "SOLOKV_HUB"):
            if os.environ.get(ek):
                env_exports.append(f"{ek}={shlex.quote(os.environ[ek])}")
        prefix = _WSL_PATH_EXPORT + ((" ".join(env_exports) + " ") if env_exports else "")
        cmd_str = prefix + " ".join(shlex.quote(x) for x in wsl_args)
        print(f"[SoloKV Windows -> WSL2 Bridge] Launching official vLLM backend on http://{args.host}:{args.port} ...", flush=True)
        proc = subprocess.Popen(["wsl", "-e", "bash", "-lc", cmd_str])
        pf = _pid_file_for_port(args.port)
        pf.write_text(str(proc.pid), encoding="utf-8")
        try:
            raise SystemExit(proc.wait())
        finally:
            pf.unlink(missing_ok=True)

    if backend == "vllm":
        import subprocess
        import torch
        from .hub_manager import DEFAULT_MODELS_DIR

        if not args.model:
            raise SystemExit("[SoloKV] `--backend vllm` requires specifying a model path or repo ID.")

        model_arg = args.model.strip()
        m_expanded = Path(model_arg).expanduser()
        if m_expanded.exists():
            resolved_model = str(m_expanded)
        else:
            local_cand = DEFAULT_MODELS_DIR / model_arg.replace("\\", "/").split("/")[-1]
            if (local_cand / "config.json").exists():
                resolved_model = str(local_cand)
                print(f"[SoloKV] Using downloaded local checkpoint: {resolved_model}", flush=True)
            else:
                resolved_model = model_arg

        if not _is_vllm_paged_supported_model(resolved_model, model_arg):
            raise SystemExit(
                f"[SoloKV] `--backend vllm` currently supports Qwen4 QSA architectures (`Qwen4MoeForConditionalGeneration`), "
                f"whereas `{model_arg}` uses a different backbone. Run without `--backend vllm` (or pass `--backend native`) "
                f"to serve `{model_arg}` with true shared-KV compression via `SoloKVEngine`."
            )

        extra_check = [x for x in (getattr(args, "extra_vllm_args", None) or []) if x != "--"]
        for idx_arg, tok_arg in enumerate(extra_check):
            tp_val: int | None = None
            if tok_arg in ("-tp", "--tensor-parallel-size") and idx_arg + 1 < len(extra_check):
                try:
                    tp_val = int(extra_check[idx_arg + 1])
                except ValueError:
                    pass
            elif tok_arg.startswith("--tensor-parallel-size="):
                try:
                    tp_val = int(tok_arg.split("=", 1)[1])
                except ValueError:
                    pass
            if tp_val is not None and tp_val > 1:
                raise SystemExit(
                    f"[SoloKV] Detected `--tensor-parallel-size {tp_val}`: the open-source SoloKV v0.2 vLLM plugin "
                    f"currently targets single-GPU (`TP=1`) execution."
                )

        cache_fp = _auto_resolve_cache_file(resolved_model, model_arg, tier, args.cache)
        if cache_fp is None or not cache_fp.exists():
            raise SystemExit(
                f"[SoloKV] Could not locate `solokv_{tier}.safetensors` for {args.model}. "
                f"For a custom model, extract calibrated weights first via `solokv fit {args.model} -o ./solokv_caches --calibrate` "
                f"and pass `--cache ./solokv_caches`."
            )

        env = os.environ.copy()
        env["SOLOKV_VLLM_ENABLE"] = "1"
        env["SOLOKV_VLLM_SAFETENSORS"] = str(cache_fp.resolve())
        env["SOLOKV_VLLM_TIER"] = tier
        wants_ms = resolved_model.lower().startswith("myagentgpt/") or os.environ.get("SOLOKV_HUB", "").lower() == "modelscope"
        if wants_ms:
            if importlib.util.find_spec("modelscope") is not None:
                env.setdefault("VLLM_USE_MODELSCOPE", "True")
            elif resolved_model.lower().startswith("myagentgpt/qwen4-35b-a3b-solokv-"):
                resolved_model = "solokv/" + resolved_model.split("/", 1)[1]
                env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
                print(
                    f"[SoloKV Hub] `modelscope` package is not installed; routing via mirror `{env['HF_ENDPOINT']}` (`{resolved_model}`). "
                    f"Install `pip install modelscope` anytime for direct ModelScope downloads.",
                    flush=True,
                )
            else:
                raise SystemExit(
                    f"[SoloKV] Model `{resolved_model}` requests ModelScope download, but `modelscope` is not installed. "
                    f"Run `pip install modelscope` first."
                )

        if not Path(resolved_model).exists():
            print(
                f"[SoloKV Notice] Remote checkpoint `{resolved_model}` is not yet in local directory `{DEFAULT_MODELS_DIR}`; "
                f"vLLM will download backbone weights on first launch (subsequent runs start directly from local cache).",
                flush=True,
            )

        dtype_req = getattr(args, "dtype", "auto")
        raw_offload = float(getattr(args, "cpu_offload_gb", -1.0))
        cpu_offload = 0.0 if raw_offload < 0.0 else raw_offload
        gpu_util = float(args.gpu_util)
        resolved_dtype = "bfloat16" if dtype_req == "auto" else dtype_req
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if cc < (8, 0):
                raise SystemExit(
                    f"[SoloKV] Detected GPU sm_{cc[0]}{cc[1]} (< sm_80): upstream vLLM 0.36 Qwen4Exp QSA kernels require "
                    f"hardware BF16 (NVIDIA Ampere RTX 30 series / A100 or newer). Use `--backend native` on Volta/Turing."
                )
            if dtype_req == "auto":
                resolved_dtype = "bfloat16"
            if cc < (8, 9) and "fp8" in resolved_model.lower():
                print(
                    f"[SoloKV Note] Detected GPU sm_{cc[0]}{cc[1]} (< sm_89): SoloKV's shared-KV FP8/INT4 cache runs via "
                    f"bit-exact software E4M3, while if base model weights use hardware FP8, prefer a 4-bit (INT4/AWQ) or FP16/BF16 backbone.",
                    flush=True,
                )
            is_35b_class = any(tag in resolved_model.lower() for tag in ("35b", "30b", "27b", "32b"))
            if raw_offload < 0.0 and is_35b_class:
                if 7.5 <= vram_gb < 11.0:
                    cpu_offload = 16.0
                    if abs(gpu_util - 0.88) < 1e-4:
                        gpu_util = 0.85
                    print(
                        f"[SoloKV Auto-Fit] Detected ~{vram_gb:.1f} GB GPU: enabling `--cpu-offload-gb {cpu_offload} --gpu-util {gpu_util}` "
                        f"(requires >=48-64 GB system RAM and runs at PCIe offload speed; pass `--cpu-offload-gb 0` to override).",
                        flush=True,
                    )
                elif 11.0 <= vram_gb <= 14.2:
                    cpu_offload = 14.0
                    if abs(gpu_util - 0.88) < 1e-4:
                        gpu_util = 0.85
                    print(
                        f"[SoloKV Auto-Fit] Detected ~{vram_gb:.1f} GB GPU: enabling `--cpu-offload-gb {cpu_offload} --gpu-util {gpu_util}` "
                        f"(requires >=48-64 GB system RAM and runs at PCIe offload speed; pass `--cpu-offload-gb 0` to override).",
                        flush=True,
                    )
                elif 14.2 < vram_gb <= 18.5:
                    cpu_offload = 10.0
                    if abs(gpu_util - 0.88) < 1e-4:
                        gpu_util = 0.86
                    print(
                        f"[SoloKV Auto-Fit] Detected ~{vram_gb:.1f} GB GPU: enabling `--cpu-offload-gb {cpu_offload} --gpu-util {gpu_util}` "
                        f"(requires >=48 GB system RAM and runs at PCIe offload speed; pass `--cpu-offload-gb 0` to override).",
                        flush=True,
                    )
                elif 18.5 < vram_gb <= 24.6:
                    if abs(gpu_util - 0.88) < 1e-4:
                        gpu_util = 0.94
                    if int(args.max_len) > 163840:
                        cpu_offload = 2.5
                        print(
                            f"[SoloKV Auto-Fit] Detected ~{vram_gb:.1f} GB GPU with {args.max_len:,}-token max context: "
                            f"enabling `--gpu-util {gpu_util} --cpu-offload-gb {cpu_offload}` for smooth 256K startup "
                            f"(for 100% pure-VRAM 256K on headless 24 GB, pass `--cpu-offload-gb 0 --tier 40x --gpu-util 0.95`).",
                            flush=True,
                        )
                    else:
                        print(
                            f"[SoloKV Auto-Fit] Detected ~{vram_gb:.1f} GB GPU: setting `--gpu-util {gpu_util}` "
                            f"(if desktop display usage reduces free VRAM, add `--cpu-offload-gb 2`).",
                            flush=True,
                        )
            elif raw_offload == 0.0 and is_35b_class and (18.5 < vram_gb <= 24.6):
                if abs(gpu_util - 0.88) < 1e-4:
                    gpu_util = 0.95
                if str(getattr(args, "tier", "auto")).lower() == "auto" and int(args.max_len) > 170000 and tier == "int4":
                    ext_fp = _auto_resolve_cache_file(resolved_model, model_arg, "extreme", args.cache)
                    if ext_fp is not None and ext_fp.exists():
                        tier = "extreme"
                        cache_fp = ext_fp
                        env["SOLOKV_VLLM_SAFETENSORS"] = str(cache_fp.resolve())
                        env["SOLOKV_VLLM_TIER"] = tier
                        print(
                            f"[SoloKV Auto-Fit] ~{vram_gb:.1f} GB pure-VRAM (`--cpu-offload-gb 0`) at {args.max_len:,} context: "
                            f"auto-selecting 40x tier (`solokv_extreme`) and `--gpu-util {gpu_util}`.",
                            flush=True,
                        )

        gen_cfg_dict = resolve_default_generation_config(
            resolved_model,
            model_arg,
            temperature=getattr(args, "temperature", None),
            top_p=getattr(args, "top_p", None),
            top_k=getattr(args, "top_k", None),
        )
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            resolved_model,
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--dtype",
            resolved_dtype,
            "--max-model-len",
            str(args.max_len),
            "--gpu-memory-utilization",
            str(gpu_util),
            "--generation-config",
            "auto",
            "--trust-remote-code",
            "--language-model-only",
        ]
        if gen_cfg_dict is not None:
            cmd.extend(["--override-generation-config", json.dumps(gen_cfg_dict)])
        if cpu_offload > 0.0:
            cmd.extend(["--cpu-offload-gb", str(cpu_offload)])
        prefix_cache_on = not getattr(args, "no_prefix_cache", False)
        if prefix_cache_on:
            cmd.append("--enable-prefix-caching")
        else:
            cmd.append("--no-enable-prefix-caching")
        if getattr(args, "mtp", False):
            spec_json = json.dumps({"method": "mtp", "num_speculative_tokens": int(args.mtp_tokens)})
            cmd.extend(["--speculative-config", spec_json])

        extra_vllm = [x for x in (getattr(args, "extra_vllm_args", None) or []) if x != "--"]
        r_parser, t_parser = (None, None)
        if not getattr(args, "no_parsers", False):
            r_parser, t_parser = detect_vllm_parsers_for_model(resolved_model, model_arg)
            if r_parser and "--reasoning-parser" not in extra_vllm:
                cmd.extend(["--reasoning-parser", r_parser])
            if t_parser and "--tool-call-parser" not in extra_vllm:
                if "--enable-auto-tool-choice" not in extra_vllm:
                    cmd.append("--enable-auto-tool-choice")
                cmd.extend(["--tool-call-parser", t_parser])
        if extra_vllm:
            cmd.extend(extra_vllm)

        pc_tag = "ON (default; block granularity aligned with native 1x)" if prefix_cache_on else "OFF (--no-prefix-cache)"
        if getattr(args, "mtp", False):
            mtp_tag = f"ON (num_speculative_tokens={args.mtp_tokens})"
        else:
            mtp_tag = "OFF (pass --mtp for faster 1-8 stream interactive/agent decode)"
        parser_parts = []
        if r_parser:
            parser_parts.append(f"reasoning={r_parser}")
        if t_parser:
            parser_parts.append(f"tool_calls={t_parser}")
        parser_tag = ", ".join(parser_parts) if parser_parts else "raw stream"
        if gen_cfg_dict is not None:
            samp_tag = (
                f"temperature={gen_cfg_dict.get('temperature')}, top_p={gen_cfg_dict.get('top_p', 'auto')}, "
                f"top_k={gen_cfg_dict.get('top_k', 'auto')} (server default; freely overridable per client request)"
            )
        else:
            samp_tag = "model native generation_config.json (freely overridable per client request)"
        print(
            f"\n[SoloKV vLLM Server]\n"
            f"  Model              : {resolved_model} (dtype={resolved_dtype})\n"
            f"  Shared KV Cache    : {cache_fp} ({TIER_DISPLAY.get(tier, tier.upper())})\n"
            f"  Prefix Caching     : {pc_tag}\n"
            f"  Default Sampling   : {samp_tag}\n"
            f"  Structured Parsers : {parser_tag}\n"
            f"  Native MTP SpecDec : {mtp_tag}\n"
            f"  OpenAI Endpoint    : http://{args.host}:{args.port}/v1\n"
            f"  Anthropic Base URL : http://{args.host}:{args.port}  (Messages route: /v1/messages)\n",
            flush=True,
        )
        pf = _pid_file_for_port(args.port)
        if os.name != "nt":
            pf.write_text(str(os.getpid()), encoding="utf-8")
            os.execvpe(cmd[0], cmd, env)
        proc = subprocess.Popen(cmd, env=env)
        pf.write_text(str(proc.pid), encoding="utf-8")
        try:
            raise SystemExit(proc.wait())
        finally:
            pf.unlink(missing_ok=True)

    import uvicorn
    from .server import LoadModelRequest, SoloKVRuntimeState, create_solokv_app

    state = SoloKVRuntimeState(host=args.host, port=args.port)
    if args.model:
        auto_cache = _auto_resolve_cache_file(args.model, args.model, tier, args.cache)
        state.load_model(
            LoadModelRequest(
                model_path=args.model,
                cache_path=str(auto_cache) if auto_cache else args.cache,
                tier=tier,
                max_seq_len=args.max_len,
            )
        )
    app = create_solokv_app(state)
    pf = _pid_file_for_port(args.port)
    pf.write_text(str(os.getpid()), encoding="utf-8")
    print(
        f"\n[SoloKV Server Ready]\n"
        f"  OpenAI Endpoint    : http://{args.host}:{args.port}/v1\n"
        f"  Anthropic Endpoint : http://{args.host}:{args.port}  (Claude Code: ANTHROPIC_BASE_URL=http://127.0.0.1:{args.port})\n"
        f"  Health & Telemetry : http://127.0.0.1:{args.port}/api/status\n",
        flush=True,
    )
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        pf.unlink(missing_ok=True)
        state.unload_model()


def stream_openai_chat_turn(
    host: str,
    port: int,
    model_id: str,
    messages: list[dict[str, str]],
    max_tokens: int = 1024,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
) -> tuple[str, dict[str, float | int]]:
    """Streams one chat turn from a running local SoloKV / vLLM OpenAI-compatible server with 0 extra GPU VRAM."""
    h = "127.0.0.1" if host in ("0.0.0.0", "127.0.0.1", "localhost") else host
    payload: dict[str, object] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k
    req = urllib.request.Request(
        f"http://{h}:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    n_pieces = 0
    in_reasoning = False
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_ln in resp:
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            body = ln[5:].strip()
            if body == "[DONE]":
                break
            r_delta = ""
            c_delta = ""
            try:
                ev = json.loads(body)
                d_obj = (ev.get("choices") or [{}])[0].get("delta") or {}
                r_delta = d_obj.get("reasoning_content") or d_obj.get("reasoning") or ""
                c_delta = d_obj.get("content") or ""
            except Exception:
                pass
            if r_delta:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if not in_reasoning:
                    print("<think>", end="", flush=True)
                    in_reasoning = True
                print(r_delta, end="", flush=True)
                n_pieces += 1
            if c_delta:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if in_reasoning:
                    print("</think>\n", end="", flush=True)
                    in_reasoning = False
                print(c_delta, end="", flush=True)
                chunks.append(c_delta)
                n_pieces += 1
    if in_reasoning:
        print("</think>\n", end="", flush=True)
    total_s = max(time.perf_counter() - t0, 1e-4)
    gen_s = max(total_s - ((ttft_ms or 0.0) / 1000.0), 1e-4)
    stats = {
        "pieces": n_pieces,
        "ttft_ms": round(ttft_ms or (total_s * 1000.0), 1),
        "tok_per_s": round(n_pieces / gen_s, 1) if n_pieces > 1 else round(n_pieces / total_s, 1),
    }
    return "".join(chunks), stats


def _cmd_run(args: argparse.Namespace) -> None:
    host = getattr(args, "host", "127.0.0.1")
    port = int(getattr(args, "port", 8000))
    force_local = getattr(args, "local", False)

    # 1) Human-friendly zero-VRAM attach: if `solokv serve` is already running on host:port, chat with it directly!
    if not force_local:
        active_models = _probe_vllm_models(host, port)
        if active_models:
            active_id = active_models[0]
            print(
                f"[SoloKV Chat] Connected to running local server on http://{host}:{port} (`{active_id}`, 0 extra VRAM).\n"
                f"Commands: `/clear`, `exit`.\n",
                flush=True,
            )
            history: list[dict[str, str]] = []
            try:
                while True:
                    user_in = input("\nYou > ").strip()
                    if not user_in:
                        continue
                    if user_in.lower() in ("exit", "quit", "/exit", "/quit"):
                        break
                    if user_in.lower() == "/clear":
                        history.clear()
                        print("[SoloKV] Cleared conversation history.")
                        continue
                    history.append({"role": "user", "content": user_in})
                    print("SoloKV > ", end="", flush=True)
                    reply, stats = stream_openai_chat_turn(
                        host=host,
                        port=port,
                        model_id=active_id,
                        messages=history,
                        max_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                    )
                    history.append({"role": "assistant", "content": reply})
                    print(f"\n  [Server Stream | TTFT={stats['ttft_ms']} ms | ~{stats['tok_per_s']} tok/s]", flush=True)
            except (KeyboardInterrupt, EOFError):
                print("\n[SoloKV] Disconnected from server (server remains running).", flush=True)
            return

    if not args.model:
        raise SystemExit(
            f"[SoloKV] No running server detected on {host}:{port}.\n"
            f"  1) Start a high-speed server first : solokv serve <model> --mtp\n"
            f"     and then run                    : solokv chat\n"
            f"  2) Or load a model directly here   : solokv chat <model>"
        )

    import torch
    from transformers import AutoTokenizer
    from .backbone import SoloKVBackbone
    from .codec import SoloKVCodec, fit_solokv_codec
    from .engine import SoloKVEngine

    tier = resolve_tier(getattr(args, "tier", "auto"), args.model)
    if any(k in args.model.lower() for k in ("qwen4", "35b", "30b", "moe")) and importlib.util.find_spec("vllm") is not None:
        print(
            f"[SoloKV Tip] For 120-220+ tok/s fused-MoE speed on `{args.model}`, start `solokv serve {args.model} --mtp` "
            f"and run `solokv chat` in a second terminal.",
            flush=True,
        )

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SoloKV] Loading {args.model} on {dev} ({TIER_DISPLAY.get(tier, tier.upper())})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    bb = SoloKVBackbone.from_pretrained(args.model, device=dev, trust_remote_code=True)

    cache_fp = _auto_resolve_cache_file(args.model, args.model, tier, args.cache)
    if cache_fp and cache_fp.exists():
        codec = SoloKVCodec.from_safetensors(cache_fp)
    else:
        print("[SoloKV] No pre-built cache file found; fitting closed-form shared-KV projection...", flush=True)
        texts = ["Explain transformer residual stream subspace sharing and write clean Python code.\n" * 16 for _ in range(8)]
        cal_ids = tok(texts, return_tensors="pt", truncation=True, max_length=512, padding="max_length")["input_ids"]
        codec = fit_solokv_codec(bb, cal_ids, tier=tier)

    eng = SoloKVEngine(backbone=bb, codec=codec, tokenizer=tok, tier=tier, max_seq_len=args.max_len)
    st0 = eng.telemetry()
    print(
        f"[SoloKV Mounted] {st0['n_merged_layers']} layers -> 1 Shared KV Cache "
        f"({TIER_DISPLAY.get(st0['tier'], st0['tier'].upper())}, d_slot={st0['d_slot']}, {st0['nominal_compression']} KV reduction).\n"
        f"Commands: `/tier 10x|20x|40x|5x`, `/clear`, `exit`.\n",
        flush=True,
    )

    history_loc: list[dict[str, str]] = []
    try:
        while True:
            user_in = input("\nYou > ").strip()
            if not user_in:
                continue
            if user_in.lower() in ("exit", "quit", "/exit", "/quit"):
                break
            if user_in.lower() == "/clear":
                history_loc.clear()
                print("[SoloKV] Cleared conversation history.")
                continue
            if user_in.lower().startswith("/tier "):
                raw_new = user_in.split(None, 1)[1].strip().lower().replace("×", "x")
                if raw_new in TIER_ALIASES:
                    new_t = TIER_ALIASES[raw_new]
                    cfp = _auto_resolve_cache_file(args.model, args.model, new_t, args.cache)
                    if cfp and cfp.exists():
                        eng.codec = SoloKVCodec.from_safetensors(cfp).to(eng.dev)
                        eng.set_tier(new_t, quant_rope=eng.codec.quant_rope, quant_abs=eng.codec.quant_abs)
                        eng._prepack_weights()
                    else:
                        eng.set_tier(new_t)
                    st_now = eng.telemetry()
                    print(f"[SoloKV] Switched to {TIER_DISPLAY.get(new_t, new_t.upper())} ({st_now['nominal_compression']}).")
                continue

            history_loc.append({"role": "user", "content": user_in})
            print("SoloKV > ", end="", flush=True)
            reply_chunks: list[str] = []
            last_st = st0
            for delta, st in eng.chat_stream(
                history_loc,
                max_new_tokens=args.max_new_tokens,
                temperature=1.0 if args.temperature is None else args.temperature,
                top_p=0.95 if args.top_p is None else args.top_p,
                top_k=20 if args.top_k is None else args.top_k,
                enable_thinking=not args.no_thinking,
            ):
                print(delta, end="", flush=True)
                reply_chunks.append(delta)
                last_st = st
            history_loc.append({"role": "assistant", "content": "".join(reply_chunks)})
            print(
                f"\n  [{last_st['tier'].upper()} {last_st['nominal_compression']} | "
                f"ctx={last_st['active_tokens']} tok | KV={last_st['solokv_kv_mb']} MB "
                f"(Saved {last_st['saved_vram_mb']} MB) | {last_st['tok_per_s']} tok/s]",
                flush=True,
            )
    except (KeyboardInterrupt, EOFError):
        print("\n[SoloKV] Exiting and releasing GPU VRAM...", flush=True)
    finally:
        eng.shutdown()


def _cmd_fit(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer
    from .backbone import SoloKVBackbone
    from .calibrate import calibrate_solokv_codec
    from .codec import fit_solokv_codec

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SoloKV Fit] Loading frozen backbone: {args.model} on {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    bb = SoloKVBackbone.from_pretrained(args.model, device=dev, trust_remote_code=True, drop_vision_tower=True)

    n_seqs = int(args.num_seqs)
    seq_len = int(args.seq_len)
    if args.corpus_jsonl and Path(args.corpus_jsonl).exists():
        rows = [json.loads(ln)["text"] for ln in Path(args.corpus_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        texts = [rows[i % len(rows)] for i in range(n_seqs)]
    else:
        if args.calibrate:
            print(
                "[SoloKV Note] Using built-in multi-domain fallback prompts. For best quality on a new model, "
                "pass `--corpus-jsonl your_texts.jsonl` (128+ diverse rows).",
                flush=True,
            )
        base_corpus = [
            "In modern large language models, every attention block reads from and writes back into the same residual stream, "
            "causing cross-layer key and value subspaces to correlate strongly across network depth.\n",
            "def async_batch_pipeline(items, concurrency=32):\n    '''High-throughput local batch document processor.'''\n"
            "    results = [process_record(x) for x in items]\n    return {'count': len(results), 'ok': True}\n",
            "企业本地私有化部署大模型时，长上下文与多并发批处理的显存瓶颈主要来自逐层累加的 KV 缓存，将多层缓存离线归并为唯一一份共享缓存即可显著提升单卡并发容量。\n",
            "Theorem: Let W be the diagonal expected attention-output sensitivity matrix. Orthogonal slice partitioning separates "
            "rotary key channels from position-free channels, enabling query-side matrix absorption without per-token value expansion.\n",
            "SELECT department, COUNT(*) AS active_users, AVG(latency_ms) AS p50_ms FROM inference_events "
            "WHERE created_at >= CURRENT_DATE - INTERVAL '7 days' GROUP BY department ORDER BY active_users DESC;\n",
            "在分布式一致性协议中，Raft 通过领导者选举与日志复制两阶段状态机保证线性一致性，节点在网络分区恢复后会自动截断未提交的冲突日志分支。\n",
            "class LRUScheduler:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.slots = {}\n"
            "    def touch(self, key: str, step: int) -> None:\n        self.slots[key] = step\n",
            "Consider a damped harmonic oscillator governed by m x'' + c x' + k x = F_0 cos(omega t). "
            "Its steady-state amplitude peaks near the natural angular frequency sqrt(k / m - c^2 / (2 m^2)).\n",
        ]
        n_c = len(base_corpus)
        texts = []
        for i in range(n_seqs):
            rotated = [base_corpus[(i + k * 3) % n_c] for k in range(n_c)]
            chunk = f"[Document #{i + 1}]\n" + "".join(rotated)
            texts.append(chunk * max(2, (seq_len // 256) + 2))

    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    cal_ids = tok(texts, return_tensors="pt", truncation=True, max_length=seq_len, padding="max_length")["input_ids"][:, :seq_len]
    if n_seqs >= 4:
        n_val = max(1, min(4, n_seqs // 5))
        train_seqs, val_seqs = cal_ids[:-n_val], cal_ids[-n_val:]
    else:
        train_seqs, val_seqs = cal_ids, None

    d_slot = int(args.slot_dim) if args.slot_dim > 0 else bb.default_slot_dim(wide=not args.narrow)
    print(f"[SoloKV Fit] Fitting {bb.L_fa} layers -> d_slot={d_slot} on {n_seqs}x{seq_len} tokens...", flush=True)
    codec = fit_solokv_codec(bb, train_seqs, d_slot=d_slot, tier="bf16")

    if args.calibrate:
        print(f"[SoloKV Cal] Running lightweight frozen-backbone calibration ({args.cal_tokens:,} tokens)...", flush=True)
        codec, cal_info = calibrate_solokv_codec(
            bb, codec, train_seqs=train_seqs, val_seqs=val_seqs, total_tokens=args.cal_tokens, mode=args.cal_mode
        )
        print(f"[SoloKV Cal] Done: {cal_info}", flush=True)

    narrow_codec = None
    if args.export_extreme and d_slot > bb.default_slot_dim(wide=False):
        d_ext = bb.default_slot_dim(wide=False)
        print(f"[SoloKV Fit] Fitting 40x compact tier -> d_slot={d_ext}...", flush=True)
        narrow_codec = fit_solokv_codec(bb, train_seqs, d_slot=d_ext, tier="bf16")
        if args.calibrate:
            print(f"[SoloKV Cal] Calibrating 40x compact tier ({args.cal_tokens:,} tokens)...", flush=True)
            narrow_codec, ext_cal_info = calibrate_solokv_codec(
                bb, narrow_codec, train_seqs=train_seqs, val_seqs=val_seqs, total_tokens=args.cal_tokens, mode=args.cal_mode
            )
            print(f"[SoloKV Cal] 40x tier done: {ext_cal_info}", flush=True)

    manifest = codec.export_three_tiers(args.output, bb, train_seqs, narrow_codec=narrow_codec)
    print(f"\n[SoloKV Fit Complete] Exported cache tiers to {args.output}:")
    print(json.dumps(manifest["tiers"], indent=2, ensure_ascii=False))


def _cmd_bench(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer
    from .backbone import SoloKVBackbone
    from .eval_fidelity import run_lossless_verification_suite

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    bb = SoloKVBackbone.from_pretrained(args.model, device=dev, trust_remote_code=True, drop_vision_tower=True)
    c_dir = Path(args.cache_dir) if args.cache_dir else (Path(args.model) / "solokv_caches")
    total_len = args.ctx_len + args.eval_len
    eval_corpus = [
        "Distributed storage engines rely on write-ahead logs, snapshot isolation, and deterministic consensus state machines to guarantee linearizability under network partitions.\n" * 48,
        "def dijkstra_shortest_path(graph, source):\n    import heapq\n    dist = {node: float('inf') for node in graph}\n    dist[source] = 0\n    pq = [(0, source)]\n" * 48,
        "在大型语言模型推理系统中，跨层共享键值缓存通过将多头注意力投影折叠到查询与输出矩阵，在无需额外在线旋转开销的前提下显著降低长文本显存占用。\n" * 48,
        "Consider a continuous-time Markov chain on a finite state space with generator matrix Q. Its stationary distribution pi satisfies pi Q = 0 and sum_i pi_i = 1.\n" * 48,
    ]
    texts = [eval_corpus[i % len(eval_corpus)] for i in range(args.num_seqs)]
    eval_ids = tok(texts, return_tensors="pt", truncation=True, max_length=total_len, padding="max_length")["input_ids"][:, :total_len]
    report = run_lossless_verification_suite(
        backbone=bb,
        cache_dir=c_dir,
        eval_ids=eval_ids,
        tokenizer=tok,
        ctx_len=args.ctx_len,
        eval_len=args.eval_len,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    epilog = (
        "Quick Examples:\n"
        "  # 1-line serve (auto-uses vLLM, auto-attaches calibrated SoloKV cache, prefix caching ON)\n"
        "  solokv serve Qwen/Qwen4-35B-A3B-FP8 --mtp\n"
        "  solokv serve solokv/Qwen4-35B-A3B-SoloKV-INT4\n\n"
        "  # Terminal chat (connects instantly to running server at 0 extra VRAM)\n"
        "  solokv chat\n\n"
        "  # Download from Hugging Face or ModelScope (auto-detects Hub & aliases)\n"
        "  solokv pull solokv/Qwen4-35B-A3B-SoloKV-INT4\n"
        "  solokv pull MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4\n"
    )
    parser = argparse.ArgumentParser(
        prog="solokv",
        description="SoloKV — Cross-Layer Shared KV Cache Runtime & Conversion CLI",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", title="Commands")

    # --- Group 1: Daily Core Commands ---
    p_serve = sub.add_parser("serve", help="[Core] Start OpenAI + Anthropic server (auto-selects vLLM & tier)")
    p_serve.add_argument("model", nargs="?", default=None, help="Model path or Hugging Face / ModelScope repo ID")
    p_serve.add_argument("-m", "--model", dest="model_opt", default=None, help="Optional flag alias for positional <model>")
    p_serve.add_argument("--tier", default="auto", choices=TIER_CHOICES, help="Shared-KV tier: `auto` (default), `10x` (`fp8`), `20x` (`int4`), `40x` (`extreme`), or `5x` (`bf16`)")
    p_serve.add_argument("--mtp", action="store_true", help="Enable native Multi-Token Prediction speculative decoding (recommended for 1-8 streams on >=24 GB GPUs)")
    p_serve.add_argument("--mtp-tokens", type=int, default=2, help="Number of MTP speculative draft tokens per step (1 or 2, default: 2)")
    p_serve.add_argument("--max-len", type=int, default=262144, help="Maximum context length in tokens (default: 262144)")
    p_serve.add_argument("--cache", default=None, help="Optional path or Hub ID for solokv_*.safetensors (auto-resolved for Qwen4-35B-A3B)")
    p_serve.add_argument("--backend", default="auto", choices=["auto", "vllm", "native"], help="Execution backend (`auto` uses `vllm` whenever installed)")
    p_serve.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16"], help="Compute dtype for vLLM (`auto` selects BF16 on Ampere+)")
    p_serve.add_argument("--cpu-offload-gb", type=float, default=-1.0, help="Offload N GiB of backbone weights to RAM (-1 = auto on 12-18 GB GPUs, 0 = disabled)")
    p_serve.add_argument("--gpu-util", type=float, default=0.88, help="GPU memory utilization fraction for vLLM (default: 0.88)")
    p_serve.add_argument("--no-prefix-cache", action="store_true", help="Disable automatic prefix caching (enabled by default) for raw uncached capacity benchmarks")
    p_serve.add_argument("--no-parsers", action="store_true", help="Disable automatic reasoning & tool-call parser registration on vLLM")
    p_serve.add_argument("--temperature", type=float, default=None, help="Optional server default temperature (defaults to official Qwen4 Thinking 1.0; overridable per API request)")
    p_serve.add_argument("--top-p", type=float, default=None, help="Optional server default top_p (defaults to official 0.95; overridable per API request)")
    p_serve.add_argument("--top-k", type=int, default=None, help="Optional server default top_k (defaults to official 20; overridable per API request)")
    p_serve.add_argument("--host", default=_default_bind_host(), help="Bind address (defaults to 127.0.0.1 locally, 0.0.0.0 inside Docker)")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("extra_vllm_args", nargs=argparse.REMAINDER, help="Optional extra vLLM arguments passed after `--`")
    p_serve.set_defaults(func=_cmd_serve)

    p_run = sub.add_parser(
        "chat",
        aliases=["run"],
        help="[Core] Terminal chat (auto-attaches to running local server, or loads model directly)",
    )
    p_run.add_argument("model", nargs="?", default=None, help="Optional model path/ID (omit to chat with running local server)")
    p_run.add_argument("-m", "--model", dest="model_opt", default=None, help="Optional flag alias for positional [model]")
    p_run.add_argument("--host", default="127.0.0.1")
    p_run.add_argument("--port", type=int, default=8000)
    p_run.add_argument("--local", action="store_true", help="Force direct local PyTorch load instead of attaching to running server")
    p_run.add_argument("--cache", default=None, help="Optional path to solokv_*.safetensors")
    p_run.add_argument("--tier", default="auto", choices=TIER_CHOICES)
    p_run.add_argument("--max-len", type=int, default=32768)
    p_run.add_argument("--max-new-tokens", type=int, default=1024)
    p_run.add_argument("--temperature", type=float, default=None, help="Sampling temperature (omit to use server/official default 1.0)")
    p_run.add_argument("--top-p", type=float, default=None, help="Nucleus sampling top_p (omit to use server/official default 0.95)")
    p_run.add_argument("--top-k", type=int, default=None, help="Top-k sampling (omit to use server/official default 20)")
    p_run.add_argument("--no-thinking", action="store_true", help="Disable reasoning <think> blocks in local engine mode")
    p_run.set_defaults(func=_cmd_run)

    p_pull = sub.add_parser("pull", help="[Core] Download model or calibrated shared-KV weights from Hugging Face or ModelScope")
    p_pull.add_argument("repo", help="Repo ID or short alias (`caches`, `fp8`, `int4`, `bf16`, `solokv/...`, `MyagentGPT/...`)")
    p_pull.add_argument("--hub", default="auto", choices=["auto", "huggingface", "modelscope"], help="Hub source (`auto` detects from org prefix or `SOLOKV_HUB`)")
    p_pull.add_argument("--dir", default=None, help="Target local folder (defaults to ~/.solokv/models/<name>)")
    p_pull.set_defaults(func=_cmd_pull)

    # --- Group 2: Client & Server Management ---
    p_con = sub.add_parser("connect", help="[Client] Print snippets for Claude Code, Cherry Studio, Open WebUI & Cursor")
    p_con.add_argument("--host", default="127.0.0.1")
    p_con.add_argument("--port", type=int, default=8000)
    p_con.set_defaults(func=_cmd_connect)

    p_mon = sub.add_parser("monitor", help="[Client] Live terminal dashboard for shared-KV & GPU telemetry")
    p_mon.add_argument("--host", default="127.0.0.1")
    p_mon.add_argument("--port", type=int, default=8000)
    p_mon.add_argument("--interval", type=float, default=1.0)
    p_mon.add_argument("--once", action="store_true", help="Print a single snapshot and exit")
    p_mon.set_defaults(func=_cmd_monitor)

    p_st = sub.add_parser("status", help="[Client] Print JSON status of active local SoloKV / vLLM server")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8000)
    p_st.set_defaults(func=_cmd_status)

    p_stop = sub.add_parser("stop", help="[Client] Gracefully stop running local server and release GPU VRAM")
    p_stop.add_argument("--host", default="127.0.0.1")
    p_stop.add_argument("--port", type=int, default=8000)
    p_stop.set_defaults(func=_cmd_stop)

    p_un = sub.add_parser("unload")
    p_un.add_argument("--host", default="127.0.0.1")
    p_un.add_argument("--port", type=int, default=8000)
    p_un.set_defaults(func=_cmd_unload)

    # --- Group 3: Offline Conversion & Evaluation ---
    p_fit = sub.add_parser("fit", help="[Toolkit] Extract & calibrate 5x/10x/20x/40x shared-KV subspace weights for custom models")
    p_fit.add_argument("model", nargs="?", default=None, help="Frozen model path or repo ID")
    p_fit.add_argument("-m", "--model", dest="model_opt", default=None, help="Optional flag alias for positional <model>")
    p_fit.add_argument("-o", "--output", default="./solokv_caches", help="Output directory for .safetensors tiers")
    p_fit.add_argument("--slot-dim", type=int, default=0, help="Shared KV dimension (0 = automatic default)")
    p_fit.add_argument("--narrow", action="store_true", help="Use 1x compact width instead of 2x default width")
    p_fit.add_argument("--export-extreme", action="store_true", help="Also export solokv_extreme.safetensors")
    p_fit.add_argument("--calibrate", action="store_true", help="Run lightweight frozen-backbone WSD calibration")
    p_fit.add_argument("--cal-tokens", type=int, default=1_000_000)
    p_fit.add_argument("--cal-mode", default="auto", choices=["auto", "e2e_kl", "layerwise"])
    p_fit.add_argument("--corpus-jsonl", default=None, help="Optional UTF-8 JSONL file with {'text': ...} rows")
    p_fit.add_argument("--num-seqs", type=int, default=32)
    p_fit.add_argument("--seq-len", type=int, default=2048)
    p_fit.set_defaults(func=_cmd_fit)

    p_bench = sub.add_parser("bench", help="[Toolkit] Evaluate autoregressive PPL, KLD, Top-1/Top-5, and passkey retrieval")
    p_bench.add_argument("model", nargs="?", default=None, help="Model path or repo ID")
    p_bench.add_argument("-m", "--model", dest="model_opt", default=None, help="Optional flag alias for positional <model>")
    p_bench.add_argument("--cache-dir", default=None, help="Directory containing solokv_{bf16,fp8,int4}.safetensors")
    p_bench.add_argument("--num-seqs", type=int, default=8)
    p_bench.add_argument("--ctx-len", type=int, default=1024)
    p_bench.add_argument("--eval-len", type=int, default=128)
    p_bench.add_argument("-o", "--out", default=None, help="Optional JSON report path")
    p_bench.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        parser.print_help()
        return
    if hasattr(args, "model_opt") and getattr(args, "model", None) is None and args.model_opt is not None:
        args.model = args.model_opt
    if getattr(args, "cmd", None) in ("fit", "bench") and not getattr(args, "model", None):
        raise SystemExit(f"[SoloKV] `solokv {args.cmd}` requires a <model> path or repo ID.")
    if getattr(args, "model", None):
        raw_m = str(args.model).strip()
        if not Path(raw_m).expanduser().exists() and raw_m.lower() in PULL_SHORT_ALIASES:
            _, args.model = resolve_hub_and_repo(raw_m)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
