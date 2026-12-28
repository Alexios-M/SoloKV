"""SoloKV Local Host Server: Serves OpenAI (`/v1/chat/completions`) & Anthropic (`/v1/messages`) REST APIs.

Lifecycle:
  - External clients (Cherry Studio, Open WebUI, Claude Code, Cursor, Python SDKs) connect over HTTP.
  - Explicitly release GPU VRAM anytime via `solokv unload` (`POST /api/unload`) or stop the host
    via `solokv stop` (`POST /api/shutdown`).
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from .backbone import SoloKVBackbone
from .codec import SoloKVCodec, fit_solokv_codec
from .engine import SoloKVEngine
from .hub_manager import DEFAULT_MODELS_DIR, PRESET_CATALOG, detect_local_hardware, scan_local_models
from .vllm_plugin import download_hub_solokv_file


def _count_text_tokens(tok: Any, text: str) -> int:
    if not text:
        return 0
    if tok is not None and hasattr(tok, "encode"):
        try:
            ids = tok.encode(text, add_special_tokens=False)
            if hasattr(ids, "numel"):
                return max(1, int(ids.numel()))
            if isinstance(ids, (list, tuple)) and len(ids) > 0:
                return len(ids)
        except Exception:
            pass
    return max(1, len(text.encode("utf-8")) // 4)


def _count_messages_tokens(tok: Any, messages: list[dict[str, str]]) -> int:
    joined = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
    return _count_text_tokens(tok, joined)


class LoadModelRequest(BaseModel):
    model_path: str
    cache_path: str | None = None
    tier: str = "fp8"
    max_seq_len: int = 32768
    auto_fit_if_missing: bool = True


class SwitchTierRequest(BaseModel):
    tier: str
    cache_path: str | None = None


class SoloKVRuntimeState:
    def __init__(self, host: str = "127.0.0.1", port: int = 8000):
        self.host = host
        self.port = port
        self.engine: SoloKVEngine | None = None
        self.loaded_model_path: str | None = None
        self.loaded_cache_dir: Path | None = None
        self.loading_status: str = "idle"  # idle | loading | ready | error
        self.loading_message: str = "No model loaded"
        self.hardware = detect_local_hardware()
        self.shutdown_requested: bool = False
        self._gen_lock = threading.Lock()

    def resolve_cache_file(self, model_dir: Path, tier: str, explicit_cache: str | None = None) -> Path | None:
        fname = f"solokv_{tier.lower()}.safetensors"
        if explicit_cache:
            raw_c = explicit_cache.strip()
            p = Path(raw_c).expanduser()
            if p.is_file():
                return p
            c_tail = raw_c.replace("\\", "/").split("/")[-1]
            for sub in (p, p / "solokv_caches", DEFAULT_MODELS_DIR / c_tail, DEFAULT_MODELS_DIR / c_tail / "solokv_caches"):
                cand = sub / fname
                if cand.exists():
                    return cand
            if "/" in raw_c.replace("\\", "/") and not p.exists():
                dl = download_hub_solokv_file(raw_c.replace("\\", "/"), tier=tier)
                if dl is not None and dl.exists():
                    return dl

        m_tail = str(model_dir).replace("\\", "/").split("/")[-1]
        subs = (
            model_dir,
            model_dir / "solokv_caches",
            DEFAULT_MODELS_DIR / m_tail,
            DEFAULT_MODELS_DIR / m_tail / "solokv_caches",
        )
        for sub in subs:
            cand = sub / fname
            if cand.exists():
                return cand
        for sub in subs:
            any_files = sorted(sub.glob("solokv_*.safetensors")) if sub.exists() else []
            if any_files:
                return any_files[0]
        raw_m = str(model_dir).replace("\\", "/")
        if "/" in raw_m and not model_dir.exists():
            dl = download_hub_solokv_file(raw_m, tier=tier)
            if dl is not None and dl.exists():
                return dl
        return None

    def load_model(self, req: LoadModelRequest) -> dict[str, Any]:
        with self._gen_lock:
            self.unload_model()
            self.loading_status = "loading"
            self.loading_message = f"Loading backbone: {req.model_path}..."
            try:
                from transformers import AutoTokenizer

                dev = "cuda" if self.hardware["cuda_available"] else "cpu"
                tok = AutoTokenizer.from_pretrained(req.model_path, trust_remote_code=True)
                bb = SoloKVBackbone.from_pretrained(req.model_path, device=dev, trust_remote_code=True)

                m_path = Path(req.model_path)
                cache_fp = self.resolve_cache_file(m_path, req.tier, req.cache_path)

                if cache_fp is not None and cache_fp.exists():
                    self.loading_message = f"Mounting SoloKV shared KV cache ({cache_fp.name})..."
                    codec = SoloKVCodec.from_safetensors(cache_fp)
                    self.loaded_cache_dir = cache_fp.parent
                elif req.auto_fit_if_missing:
                    self.loading_message = "Computing closed-form SoloKV shared-KV projection (~45s)..."
                    sample_texts = [
                        "Distributed storage engines rely on write-ahead logging, snapshot isolation, and consensus protocols "
                        "to preserve linearizability across replicas, while asynchronous Python worker pools schedule bounded I/O batches.\n" * 16
                        for _ in range(8)
                    ]
                    enc = tok(sample_texts, return_tensors="pt", truncation=True, max_length=512, padding="max_length")
                    cal_ids = enc["input_ids"][:, : min(512, enc["input_ids"].shape[1])]
                    codec = fit_solokv_codec(bb, cal_ids, tier="bf16")
                    save_dir = (m_path / "solokv_caches") if m_path.is_dir() else (Path.home() / ".solokv" / "fitted_caches" / m_path.name)
                    codec.export_three_tiers(save_dir, bb, cal_ids)
                    self.loaded_cache_dir = save_dir
                    tier_cand = save_dir / f"solokv_{req.tier.lower()}.safetensors"
                    if tier_cand.exists():
                        codec = SoloKVCodec.from_safetensors(tier_cand)
                else:
                    raise FileNotFoundError(f"No solokv_*.safetensors found for {req.model_path}")

                self.engine = SoloKVEngine(
                    backbone=bb, codec=codec, tokenizer=tok, tier=req.tier, max_seq_len=req.max_seq_len
                )
                self.loaded_model_path = req.model_path
                self.loading_status = "ready"
                self.loading_message = (
                    f"Mounted {bb.L_fa} layers -> 1 SoloKV slot "
                    f"({self.engine.tier.upper()}, {self.engine.codec.nominal_compression_ratio()}x)"
                )
                return self.status_payload()
            except Exception as exc:
                self.loading_status = "error"
                self.loading_message = str(exc)
                raise

    def switch_tier(self, tier: str, cache_path: str | None = None) -> dict[str, Any]:
        if self.engine is None:
            raise RuntimeError("No model is currently loaded.")
        with self._gen_lock:
            t_low = tier.strip().lower()
            cache_fp = None
            if cache_path:
                cache_fp = Path(cache_path)
            elif self.loaded_cache_dir is not None:
                cand = self.loaded_cache_dir / f"solokv_{t_low}.safetensors"
                if cand.exists():
                    cache_fp = cand
            if cache_fp is not None and cache_fp.exists():
                new_codec = SoloKVCodec.from_safetensors(cache_fp).to(self.engine.dev)
                self.engine.codec = new_codec
                self.engine.set_tier(t_low, quant_rope=new_codec.quant_rope, quant_abs=new_codec.quant_abs)
                self.engine._prepack_weights()
            else:
                self.engine.set_tier(t_low)
            self.loading_message = f"Active tier: {t_low.upper()} ({self.engine.codec.nominal_compression_ratio()}x)"
        return self.status_payload()

    def unload_model(self) -> None:
        if self.engine is not None:
            self.engine.shutdown()
            del self.engine.bb.hf_model
            del self.engine
            self.engine = None
        self.loaded_model_path = None
        self.loading_status = "idle"
        self.loading_message = "No model loaded (0 MB GPU VRAM used)"
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def status_payload(self) -> dict[str, Any]:
        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "127.0.0.1", "localhost") else self.host
        return {
            "engine": "SoloKV",
            "status": self.loading_status,
            "message": self.loading_message,
            "loaded_model": self.loaded_model_path,
            "api_base_openai": f"http://{display_host}:{self.port}/v1",
            "api_base_anthropic": f"http://{display_host}:{self.port}",
            "hardware": detect_local_hardware(),
            "telemetry": self.engine.telemetry() if self.engine is not None else None,
            "local_models": scan_local_models(),
            "catalog": PRESET_CATALOG,
        }


def create_solokv_app(state: SoloKVRuntimeState) -> FastAPI:
    app = FastAPI(title="SoloKV Local Engine", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    async def root_info():
        h = "127.0.0.1" if state.host in ("0.0.0.0", "127.0.0.1", "localhost") else state.host
        return {
            "engine": "SoloKV",
            "version": "0.2.0",
            "status": state.loading_status,
            "loaded_model": state.loaded_model_path,
            "openai_base_url": f"http://{h}:{state.port}/v1",
            "anthropic_base_url": f"http://{h}:{state.port}",
            "status_endpoint": "/api/status",
        }

    @app.get("/api/status")
    async def api_status():
        return state.status_payload()

    @app.post("/api/shutdown")
    async def api_shutdown():
        state.shutdown_requested = True
        state.unload_model()
        threading.Timer(0.4, lambda: os._exit(0)).start()
        return {"ok": True, "message": "SoloKV host stopped and GPU VRAM released."}

    @app.post("/api/load")
    async def api_load(req: LoadModelRequest):
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(None, state.load_model, req)
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tier")
    async def api_tier(req: SwitchTierRequest):
        try:
            return state.switch_tier(req.tier, req.cache_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/unload")
    async def api_unload():
        state.unload_model()
        return state.status_payload()

    # ==========================================================================
    # OpenAI Compatible Endpoint (`/v1/models` & `/v1/chat/completions`)
    # ==========================================================================

    @app.get("/v1/models")
    async def openai_models():
        mid = state.loaded_model_path or "solokv-local"
        return {
            "object": "list",
            "data": [{"id": mid, "object": "model", "created": int(time.time()), "owned_by": "solokv"}],
        }

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request):
        if state.engine is None:
            raise HTTPException(status_code=503, detail="No model loaded in SoloKV. Load a model first.")
        body = await request.json()
        messages = body.get("messages", [])
        stream = bool(body.get("stream", False))
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
        raw_temp = body.get("temperature")
        raw_tp = body.get("top_p")
        raw_tk = body.get("top_k")
        temperature = 1.0 if raw_temp is None else float(raw_temp)
        top_p = 0.95 if raw_tp is None else float(raw_tp)
        top_k = 20 if raw_tk is None else int(raw_tk)
        chat_kw = body.get("chat_template_kwargs") or {}
        enable_thinking = bool(chat_kw.get("enable_thinking", body.get("enable_thinking", True)))
        model_name = body.get("model") or state.loaded_model_path or "solokv"
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        if not stream:
            def _run_sync() -> tuple[str, dict[str, Any]]:
                with state._gen_lock:
                    chunks: list[str] = []
                    last_st: dict[str, Any] = {}
                    for delta, st in state.engine.chat_stream(
                        messages,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        enable_thinking=enable_thinking,
                    ):
                        chunks.append(delta)
                        last_st = st
                    return "".join(chunks), last_st

            loop = asyncio.get_running_loop()
            full_text, stats = await loop.run_in_executor(None, _run_sync)
            return JSONResponse({
                "id": req_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": full_text},
                    "finish_reason": "stop",
                }],
                "solokv_telemetry": stats,
            })

        def _sse_gen():
            with state._gen_lock:
                for delta, stats in state.engine.chat_stream(
                    messages,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    enable_thinking=enable_thinking,
                ):
                    payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        "solokv_telemetry": stats,
                    }
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                done_payload = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "solokv_telemetry": state.engine.telemetry(),
                }
                yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    # ==========================================================================
    # Anthropic Compatible Endpoint (`/v1/messages` for Claude Code)
    # ==========================================================================

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        if state.engine is None:
            raise HTTPException(status_code=503, detail="No model loaded in SoloKV. Load a model first.")
        body = await request.json()
        sys_prompt = body.get("system", "")
        raw_msgs = body.get("messages", [])
        messages: list[dict[str, str]] = []
        if sys_prompt:
            if isinstance(sys_prompt, list):
                sys_prompt = "\n".join(b.get("text", "") for b in sys_prompt if isinstance(b, dict))
            messages.append({"role": "system", "content": str(sys_prompt)})
        for m in raw_msgs:
            c = m.get("content", "")
            if isinstance(c, list):
                c = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
            messages.append({"role": m.get("role", "user"), "content": str(c)})

        max_tokens = int(body.get("max_tokens") or 2048)
        raw_temp = body.get("temperature")
        raw_tp = body.get("top_p")
        raw_tk = body.get("top_k")
        temperature = 1.0 if raw_temp is None else float(raw_temp)
        top_p = 0.95 if raw_tp is None else float(raw_tp)
        top_k = 20 if raw_tk is None else int(raw_tk)
        stream = bool(body.get("stream", False))
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        model_name = body.get("model") or state.loaded_model_path or "solokv"

        tok_ref = getattr(state.engine, "tokenizer", None)
        in_toks = _count_messages_tokens(tok_ref, messages)

        if not stream:
            def _run_sync() -> str:
                with state._gen_lock:
                    return "".join(
                        d for d, _ in state.engine.chat_stream(
                            messages, max_new_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k
                        )
                    )

            loop = asyncio.get_running_loop()
            text = await loop.run_in_executor(None, _run_sync)
            out_toks = _count_text_tokens(tok_ref, text)
            return JSONResponse({
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": in_toks, "output_tokens": out_toks},
            })

        def _anth_sse():
            start_ev = {
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant",
                    "content": [], "model": model_name, "stop_reason": None,
                    "usage": {"input_tokens": in_toks, "output_tokens": 0},
                },
            }
            yield f"event: message_start\ndata: {json.dumps(start_ev)}\n\n"
            yield 'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
            gen_parts: list[str] = []
            with state._gen_lock:
                for delta, _ in state.engine.chat_stream(
                    messages, max_new_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k
                ):
                    gen_parts.append(delta)
                    ev = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": delta}}
                    yield f"event: content_block_delta\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
            out_toks = _count_text_tokens(tok_ref, "".join(gen_parts))
            yield 'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
            yield f'event: message_delta\ndata: {json.dumps({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": out_toks}})}\n\n'
            yield 'event: message_stop\ndata: {"type":"message_stop"}\n\n'

        return StreamingResponse(_anth_sse(), media_type="text/event-stream")

    return app
