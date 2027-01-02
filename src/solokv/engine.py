"""Standalone PyTorch and Triton inference engine for SoloKV single-slot KV caching.

Patches `self_attn.forward` on full/sparse attention layers (`L_fa` layers) while executing
the outer `hf_model` forward pass unchanged, preserving Per-Layer N-gram Embeddings (PLE),
Hyper-Connections / GatedResidual streams, Gated DeltaNet linear layers, and MoE routers.
"""
from __future__ import annotations

import gc
import inspect
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import SoloKVBackbone
from .codec import SoloKVCodec
from .kernels import (
    SplitKVScratch,
    allocate_splitkv_scratch,
    apply_partial_rope_hf,
    can_use_triton_decode,
    dequantize_unpack_fp8,
    dequantize_unpack_int4_g64,
    fused_online_softmax_block,
    normalize_quant_mode,
    quant_write_row_fp8,
    quant_write_row_int4_g64,
    quantize_pack_fp8,
    quantize_pack_int4_g64,
    resolve_slice_quants,
    solokv_decode_attn,
)


@dataclass
class SoloKVSlotBuffer:
    """Single shared latent KV cache `[C_rope, C_abs]` serving all `L_fa` full-attention layers."""

    batch_size: int
    max_seq_len: int
    r_dim: int
    d_abs: int
    d_rot: int
    quant_rope: str = "bf16"
    quant_abs: str = "fp8_e4m3"
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    compute_dtype: torch.dtype = torch.bfloat16
    quant_mode: str | None = None
    seq_len: int = 0
    C_rope: torch.Tensor = field(init=False)
    C_abs: torch.Tensor = field(init=False)
    C_rope_scale: torch.Tensor | None = field(init=False, default=None)
    C_abs_scale: torch.Tensor | None = field(init=False, default=None)
    cos_full: torch.Tensor = field(init=False)
    sin_full: torch.Tensor = field(init=False)
    cos_half: torch.Tensor = field(init=False)
    sin_half: torch.Tensor = field(init=False)
    stage_r: torch.Tensor = field(init=False)
    stage_a: torch.Tensor = field(init=False)
    prefill_chunk_r: torch.Tensor | None = field(init=False, default=None)
    prefill_chunk_a: torch.Tensor | None = field(init=False, default=None)
    scratch: SplitKVScratch | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.quant_mode is not None:
            m = normalize_quant_mode(self.quant_mode)
            self.quant_rope = m
            self.quant_abs = m
        else:
            self.quant_rope = normalize_quant_mode(self.quant_rope)
            self.quant_abs = normalize_quant_mode(self.quant_abs)
            self.quant_mode = self.quant_abs

        B, M, r_p, d_a = self.batch_size, self.max_seq_len, self.r_dim, self.d_abs
        dev, dt = self.device, self.compute_dtype

        if self.quant_rope == "fp8_e4m3":
            use_u8_r = dev.type == "cuda" and torch.cuda.get_device_capability(dev) < (8, 9)
            self.C_rope = torch.zeros((B, M, r_p), dtype=torch.uint8 if use_u8_r else torch.float8_e4m3fn, device=dev)
            self.C_rope_scale = torch.zeros((B, M), dtype=torch.float16, device=dev)
        elif self.quant_rope == "int4_g64":
            self.C_rope = torch.zeros((B, M, r_p // 2), dtype=torch.uint8, device=dev)
            self.C_rope_scale = torch.zeros((B, M, r_p // 64), dtype=torch.float16, device=dev)
        else:
            self.C_rope = torch.zeros((B, M, r_p), dtype=dt, device=dev)
            self.C_rope_scale = None

        if self.quant_abs == "fp8_e4m3":
            use_u8_a = dev.type == "cuda" and torch.cuda.get_device_capability(dev) < (8, 9)
            self.C_abs = torch.zeros((B, M, d_a), dtype=torch.uint8 if use_u8_a else torch.float8_e4m3fn, device=dev)
            self.C_abs_scale = torch.zeros((B, M), dtype=torch.float16, device=dev)
        elif self.quant_abs == "int4_g64":
            self.C_abs = torch.zeros((B, M, d_a // 2), dtype=torch.uint8, device=dev)
            self.C_abs_scale = torch.zeros((B, M, d_a // 64), dtype=torch.float16, device=dev)
        else:
            self.C_abs = torch.zeros((B, M, d_a), dtype=dt, device=dev)
            self.C_abs_scale = None

        self.cos_full = torch.ones((M, self.d_rot), dtype=torch.float32, device=dev)
        self.sin_full = torch.zeros((M, self.d_rot), dtype=torch.float32, device=dev)
        self.cos_half = torch.ones((M, self.d_rot // 2), dtype=torch.float32, device=dev)
        self.sin_half = torch.zeros((M, self.d_rot // 2), dtype=torch.float32, device=dev)
        self.stage_r = torch.zeros((B, r_p), dtype=dt, device=dev)
        self.stage_a = torch.zeros((B, d_a), dtype=dt, device=dev)

    def reset(self) -> None:
        self.seq_len = 0
        self.prefill_chunk_r = None
        self.prefill_chunk_a = None


class SoloKVEngine:
    """High-speed single-slot KV engine with live VRAM-saved telemetry, streaming chat, and batch runner."""

    def __init__(
        self,
        backbone: SoloKVBackbone,
        codec: SoloKVCodec,
        tokenizer: Any = None,
        tier: str | None = None,
        max_seq_len: int = 32768,
    ):
        self.bb = backbone
        self.codec = codec.to(backbone.device)
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.dev = backbone.device
        if self.dev.type == "cuda" and torch.cuda.get_device_capability(self.dev) < (8, 0):
            self.dt = torch.float16
        else:
            self.dt = backbone.dtype if backbone.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        if tier is not None and str(tier).strip().lower() != str(codec.tier).strip().lower():
            self.set_tier(tier)
        else:
            self.tier = codec.tier
            self.quant_rope = codec.quant_rope
            self.quant_abs = codec.quant_abs
            self.quant_mode = codec.quant_abs

        self._orig_forwards: dict[int, Any] = {}
        self._returns_tuple: dict[int, bool] = {}
        self._active_slot: SoloKVSlotBuffer | None = None
        self._mounted = False

        core_params = set(inspect.signature(self.bb.core.forward).parameters.keys())
        self._cache_kwarg = "cache" if "cache" in core_params else "past_key_values"
        self._accepts_cache_pos = "cache_position" in core_params

        # Live telemetry counters surfaced in UI & API headers
        self.active_context_tokens: int = 0
        self.active_batch_size: int = 1
        self.last_tok_per_s: float = 0.0
        self.last_ttft_ms: float = 0.0

        self._prepack_weights()
        self.mount()

    def set_tier(self, tier: str, quant_rope: str | None = None, quant_abs: str | None = None) -> None:
        self.tier = str(tier).strip().lower()
        if quant_rope is None and quant_abs is None and str(self.codec.tier).strip().lower() == self.tier:
            qr, qa = self.codec.quant_rope, self.codec.quant_abs
        else:
            qr, qa = resolve_slice_quants(self.tier, quant_rope, quant_abs)
        self.quant_rope = qr
        self.quant_abs = qa
        self.quant_mode = qa
        self.codec.tier = self.tier
        self.codec.quant_rope = qr
        self.codec.quant_abs = qa
        self.codec.quant_mode = qa

    def _prepack_weights(self) -> None:
        L, G, d_rot, d_nope = self.bb.L_fa, self.bb.G, self.bb.d_rot, self.bb.d_nope
        r_p, d_abs = self.codec.block_rope_dims, self.codec.d_abs
        d_half = d_rot // 2
        dt, dev = self.dt, self.dev

        self.ek_r_l: list[torch.Tensor] = []
        self.ekv_abs_l: list[torch.Tensor] = []
        self.dk_r_full_l: list[torch.Tensor] = []
        self.d1_l: list[torch.Tensor] = []
        self.d2_l: list[torch.Tensor] = []
        self.dn_scaled_l: list[torch.Tensor | None] = []
        self.dv_t_l: list[torch.Tensor] = []

        for l in range(L):
            k_sc = torch.exp(self.codec.far_k_log_scale[l].clamp(-1.5, 1.5)).float()
            self.ek_r_l.append(self.codec.E_k_rope[l].to(device=dev, dtype=dt).contiguous())
            if d_nope > 0 and self.codec.E_k_nope is not None and self.codec.D_k_nope is not None:
                ekv = torch.cat([self.codec.E_k_nope[l], self.codec.E_v[l]], dim=1).to(device=dev, dtype=dt).contiguous()
                dn_sc = (
                    self.codec.D_k_nope[l].float().view(G, d_nope, d_abs)
                    * (k_sc.view(G, 1, 1) * self.bb.scale)
                ).to(device=dev, dtype=dt).contiguous()
            else:
                ekv = self.codec.E_v[l].to(device=dev, dtype=dt).contiguous()
                dn_sc = None
            self.ekv_abs_l.append(ekv)
            self.dn_scaled_l.append(dn_sc)

            dkr_sc = (self.codec.D_k_rope[l].float().view(G, d_rot, r_p) * k_sc.view(G, 1, 1))
            self.dk_r_full_l.append(dkr_sc.reshape(G * d_rot, r_p).to(device=dev, dtype=dt).contiguous())
            dkr_g_r_d = dkr_sc.transpose(1, 2).to(device=dev, dtype=dt).contiguous()
            self.d1_l.append(dkr_g_r_d[:, :, :d_half].contiguous())
            self.d2_l.append(dkr_g_r_d[:, :, d_half:].contiguous())
            self.dv_t_l.append(self.codec.D_v[l].view(G, self.bb.hd, d_abs).transpose(1, 2).to(device=dev, dtype=dt).contiguous())

    def _make_hybrid_cache(self) -> Any:
        if not self.bb.is_hybrid:
            return None
        from transformers import DynamicCache

        dc_params = set(inspect.signature(DynamicCache.__init__).parameters.keys())
        if "config" in dc_params:
            for cfg_cand in (getattr(self.bb.core, "config", None), self.bb.tcfg, getattr(self.bb.hf_model, "config", None)):
                if cfg_cand is not None and hasattr(cfg_cand, "get_text_config"):
                    try:
                        return DynamicCache(config=cfg_cand)
                    except Exception:
                        continue
        return DynamicCache()

    @staticmethod
    def _extract_hybrid_cache(out: Any, fallback: Any) -> Any:
        c = getattr(out, "cache", None)
        if c is not None:
            return c
        pkv = getattr(out, "past_key_values", None)
        if pkv is not None:
            return pkv
        return fallback

    @staticmethod
    def _strip_full_attn_from_hf_cache(past_kv: Any, layer_idx: int) -> None:
        """Releases any transient full/indexed-attention KV or QSA indexer state inside HF `DynamicCache`
        without disturbing any PLE n-gram / conv state on the same layer.
        """
        if past_kv is None:
            return
        if hasattr(past_kv, "key_cache") and isinstance(past_kv.key_cache, list) and layer_idx < len(past_kv.key_cache):
            past_kv.key_cache[layer_idx] = []
            past_kv.value_cache[layer_idx] = []
        if hasattr(past_kv, "layers") and isinstance(past_kv.layers, list) and layer_idx < len(past_kv.layers):
            lyr_c = past_kv.layers[layer_idx]
            if hasattr(lyr_c, "keys"):
                lyr_c.keys = None
            if hasattr(lyr_c, "values"):
                lyr_c.values = None
            for attr_dict in ("compressed_states", "compression_tails", "compression_history", "compression_tail"):
                d_obj = getattr(lyr_c, attr_dict, None)
                if isinstance(d_obj, dict):
                    d_obj.clear()
                elif isinstance(d_obj, torch.Tensor):
                    setattr(lyr_c, attr_dict, None)

    def _chunked_slot_prefill_attn(
        self,
        slot: SoloKVSlotBuffer,
        pos_idx: int,
        t0_p: int,
        q_pre: torch.Tensor,
        k_pre: torch.Tensor,
        v_raw: torch.Tensor,
        cos_cur: torch.Tensor,
        sin_cur: torch.Tensor,
        q_chunk: int = 256,
        h_blk: int = 4096,
    ) -> torch.Tensor:
        """Fast Tensor-Core continuation prefill attention (`S > 1` with `t0_p > 0`):
        tiles sealed historical single-slot KV `[0 : t0_p)` in bounded `h_blk` windows using native `dt`
        (`BF16 / FP16`) Tensor-Core `matmul`/`bmm` with exact FP32 online-softmax `(m, l, c_bar_acc)`
        merged with causal current-chunk tokens `[t0_p : t0_p + S)` — zero `[B, H, Q_c, t0_p]` score materialization.
        """
        B, S, H, hd = q_pre.shape
        G, n_rep, d_rot, d_nope = self.bb.G, self.bb.n_rep, self.bb.d_rot, self.bb.d_nope
        dt = self.dt
        scale = float(self.bb.scale)

        q_cur_rot = apply_partial_rope_hf(q_pre.transpose(1, 2), cos_cur, sin_cur).contiguous()  # [B, H, S, hd]
        k_cur_rot = apply_partial_rope_hf(k_pre.transpose(1, 2), cos_cur, sin_cur).contiguous()  # [B, G, S, hd]
        v_cur = v_raw.transpose(1, 2).contiguous()  # [B, G, S, hd]

        dn_sc = self.dn_scaled_l[pos_idx]
        dv_t = self.dv_t_l[pos_idx]
        dk_r_scaled = (self.dk_r_full_l[pos_idx].float() * scale).to(dt)
        has_nope = d_nope > 0 and dn_sc is not None

        # Batch up to 512 queries per Tensor-Core GEMM pass while bounding historical windows to `h_blk <= 4096`
        q_super = max(int(q_chunk), 512)
        ao_chunks: list[torch.Tensor] = []

        for qs0 in range(0, S, q_super):
            qs1 = min(S, qs0 + q_super)
            Q_s = qs1 - qs0
            qg_s = q_cur_rot[:, :, qs0:qs1, :]  # [B, H, Q_s, hd]
            q_rot_s = qg_s[..., :d_rot].reshape(B, G, n_rep * Q_s, d_rot).contiguous()
            if has_nope:
                qn_gn = qg_s[..., d_rot:].reshape(B, G, n_rep * Q_s, d_nope).contiguous()
                qt_s = torch.matmul(qn_gn, dn_sc).reshape(B, H * Q_s, slot.d_abs).contiguous()
            else:
                qt_s = None

            rows_s = B * H * Q_s
            m_s = torch.full((rows_s,), float("-inf"), dtype=torch.float32, device=self.dev)
            l_s = torch.zeros((rows_s,), dtype=torch.float32, device=self.dev)
            alpha_s = torch.empty((rows_s,), dtype=torch.float32, device=self.dev)
            cbar_s = torch.zeros((rows_s, slot.d_abs), dtype=torch.float32, device=self.dev)
            p_buf_s = torch.empty((rows_s, min(t0_p, h_blk)), dtype=dt, device=self.dev)

            # 1. Stream historical KV `[0 : t0_p)` in bounded `h_blk` Tensor-Core tiles
            for h0 in range(0, t0_p, h_blk):
                h1 = min(t0_p, h0 + h_blk)
                H_len = h1 - h0

                if slot.quant_rope == "fp8_e4m3":
                    Cr_blk = dequantize_unpack_fp8(slot.C_rope[:, h0:h1, :], slot.C_rope_scale[:, h0:h1], dtype=dt)
                elif slot.quant_rope == "int4_g64":
                    Cr_blk = dequantize_unpack_int4_g64(slot.C_rope[:, h0:h1, :], slot.C_rope_scale[:, h0:h1, :], dtype=dt)
                else:
                    Cr_blk = slot.C_rope[:, h0:h1, :].to(dt)

                if slot.quant_abs == "fp8_e4m3":
                    Ca_blk = dequantize_unpack_fp8(slot.C_abs[:, h0:h1, :], slot.C_abs_scale[:, h0:h1], dtype=dt)
                elif slot.quant_abs == "int4_g64":
                    Ca_blk = dequantize_unpack_int4_g64(slot.C_abs[:, h0:h1, :], slot.C_abs_scale[:, h0:h1, :], dtype=dt)
                else:
                    Ca_blk = slot.C_abs[:, h0:h1, :].to(dt)

                kr_pre_blk = F.linear(Cr_blk, dk_r_scaled).view(B, H_len, G, d_rot).transpose(1, 2)
                cos_blk = slot.cos_full[h0:h1].to(dt).unsqueeze(0)
                sin_blk = slot.sin_full[h0:h1].to(dt).unsqueeze(0)
                kr_blk_t = apply_partial_rope_hf(kr_pre_blk, cos_blk, sin_blk).transpose(-1, -2).contiguous()
                Ca_blk_c = Ca_blk.contiguous()

                # Fuse `sc_rot + qt @ Ca^T` directly inside cuBLAS Tensor-Core `baddbmm` epilogue (zero FP32 score materialization!)
                sc_3d = torch.matmul(q_rot_s, kr_blk_t).view(B, H * Q_s, H_len)
                if qt_s is not None:
                    torch.baddbmm(sc_3d, qt_s, Ca_blk_c.transpose(1, 2), out=sc_3d)

                p_view = p_buf_s[:, :H_len] if H_len == p_buf_s.shape[1] else torch.empty((rows_s, H_len), dtype=dt, device=self.dev)
                fused_online_softmax_block(sc_3d.view(rows_s, H_len), m_s, l_s, alpha_s, p_view, is_first=(h0 == 0))
                cbar_step = torch.bmm(p_view.view(B, H * Q_s, H_len), Ca_blk_c).view(rows_s, slot.d_abs)
                if h0 == 0:
                    cbar_s.copy_(cbar_step)
                else:
                    cbar_s.mul_(alpha_s.unsqueeze(-1)).add_(cbar_step)

            # 2. Merge online historical state with causal current-chunk `[0 : q1)` via Tensor-Core matmul
            m_4d = m_s.view(B, H, Q_s, 1)
            l_4d = l_s.view(B, H, Q_s, 1)
            cbar_4d = cbar_s.view(B, H, Q_s, slot.d_abs)

            for q0 in range(qs0, qs1, q_chunk):
                q1 = min(qs1, q0 + q_chunk)
                Q_c = q1 - q0
                rel0, rel1 = q0 - qs0, q1 - qs0
                qg_full = q_cur_rot[:, :, q0:q1, :].reshape(B, G, n_rep * Q_c, hd).contiguous()
                q_idx = torch.arange(q0, q1, device=self.dev).unsqueeze(1)

                m_c = m_4d[:, :, rel0:rel1, :]
                l_c = l_4d[:, :, rel0:rel1, :]
                cbar_acc_c = cbar_4d[:, :, rel0:rel1, :]

                if q1 <= h_blk:
                    k_sub_t = k_cur_rot[:, :, :q1, :].transpose(-1, -2).contiguous()
                    v_sub = v_cur[:, :, :q1, :]
                    sc_cur = torch.matmul(qg_full, k_sub_t).view(B, H, Q_c, q1).float() * scale
                    k_idx = torch.arange(0, q1, device=self.dev).unsqueeze(0)
                    sc_cur = sc_cur.masked_fill((k_idx > q_idx).view(1, 1, Q_c, q1), float("-inf"))

                    m_cur = sc_cur.amax(dim=-1, keepdim=True)
                    m_all = torch.maximum(m_c, m_cur)
                    alpha_past = torch.exp(m_c - m_all)
                    e_cur = torch.exp(sc_cur - m_all)
                    denom = (l_c * alpha_past + e_cur.sum(dim=-1, keepdim=True)).clamp_min(1e-30)

                    cbar_norm = ((cbar_acc_c * alpha_past) / denom).to(dt).reshape(B, G, n_rep * Q_c, slot.d_abs)
                    ao_past = torch.matmul(cbar_norm, dv_t).view(B, H, Q_c, hd)
                    p_cur = (e_cur / denom).to(dt).view(B, G, n_rep * Q_c, q1)
                    ao_cur = torch.matmul(p_cur, v_sub).view(B, H, Q_c, hd)
                    ao_chunks.append(ao_past + ao_cur)
                else:
                    m_c = m_c.clone()
                    l_c = l_c.clone()
                    cbar_acc_c = cbar_acc_c.clone()
                    ao_cur_acc = torch.zeros((B, H, Q_c, hd), dtype=torch.float32, device=self.dev)
                    for c0 in range(0, q1, h_blk):
                        c1 = min(q1, c0 + h_blk)
                        C_len = c1 - c0
                        k_sub_t = k_cur_rot[:, :, c0:c1, :].transpose(-1, -2).contiguous()
                        v_sub = v_cur[:, :, c0:c1, :]
                        sc_cur = torch.matmul(qg_full, k_sub_t).view(B, H, Q_c, C_len).float() * scale
                        if c1 > q0:
                            k_idx = torch.arange(c0, c1, device=self.dev).unsqueeze(0)
                            sc_cur = sc_cur.masked_fill((k_idx > q_idx).view(1, 1, Q_c, C_len), float("-inf"))
                        m_blk = sc_cur.amax(dim=-1, keepdim=True)
                        m_new = torch.maximum(m_c, m_blk)
                        alpha = torch.where(m_new == float("-inf"), torch.zeros_like(m_c), torch.exp(m_c - m_new))
                        p_blk = torch.where(m_new == float("-inf"), torch.zeros_like(sc_cur), torch.exp(sc_cur - m_new))
                        m_c = m_new
                        l_c = l_c * alpha + p_blk.sum(dim=-1, keepdim=True)
                        cbar_acc_c = cbar_acc_c * alpha
                        ao_step = torch.matmul(p_blk.to(dt).view(B, G, n_rep * Q_c, C_len), v_sub).view(B, H, Q_c, hd).float()
                        ao_cur_acc = ao_cur_acc * alpha + ao_step

                    denom = l_c.clamp_min(1e-30)
                    cbar_norm = (cbar_acc_c / denom).to(dt).reshape(B, G, n_rep * Q_c, slot.d_abs)
                    ao_past = torch.matmul(cbar_norm, dv_t).view(B, H, Q_c, hd)
                    ao_cur = (ao_cur_acc / denom).to(dt)
                    ao_chunks.append(ao_past + ao_cur)

        return torch.cat(ao_chunks, dim=2).transpose(1, 2).reshape(B, S, H * hd)

    def mount(self) -> None:
        """Patches `self_attn.forward` on the `L_fa` full-attention layers without touching outer backbone logic."""
        if self._mounted:
            return

        for pi, li in enumerate(self.bb.full_attn_idxs):
            sa_mod = self.bb.layers[li].self_attn
            orig_fwd = sa_mod.forward
            self._orig_forwards[li] = orig_fwd
            sig_params = set(inspect.signature(orig_fwd).parameters.keys())
            is_last_fa = pi == (self.bb.L_fa - 1)

            def _make_patched(
                layer_idx: int,
                pos_idx: int,
                mod_ref: nn.Module,
                orig_fn: Any,
                params_set: set[str],
                last_flag: bool,
            ):
                def _patched_forward(*args: Any, **kwargs: Any):
                    slot = self._active_slot
                    if slot is None:
                        return orig_fn(*args, **kwargs)

                    hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                    B, S, _ = hs.shape
                    pos_emb = kwargs.get("position_embeddings", None)
                    if pos_emb is None and len(args) > 1 and isinstance(args[1], tuple) and len(args[1]) == 2:
                        pos_emb = args[1]
                    if pos_emb is None:
                        pos_emb = self.bb.compute_position_embeddings(B, S, start_pos=slot.seq_len)
                    cos_in, sin_in = pos_emb
                    d_rot, d_nope = self.bb.d_rot, self.bb.d_nope
                    d_half = d_rot // 2

                    # ---- Case 1: Prefill / Multi-Token Chunk (S > 1) ----
                    if S > 1:
                        t0_p, t1_p = slot.seq_len, slot.seq_len + S
                        if pos_idx == 0:
                            c0 = cos_in[0, :, :d_rot].to(device=self.dev, dtype=torch.float32)
                            s0 = sin_in[0, :, :d_rot].to(device=self.dev, dtype=torch.float32)
                            slot.cos_full[t0_p:t1_p].copy_(c0)
                            slot.sin_full[t0_p:t1_p].copy_(s0)
                            slot.cos_half[t0_p:t1_p].copy_(c0[:, :d_half])
                            slot.sin_half[t0_p:t1_p].copy_(s0[:, :d_half])
                            slot.prefill_chunk_r = torch.zeros((B, S, slot.r_dim), dtype=self.dt, device=self.dev)
                            slot.prefill_chunk_a = torch.zeros((B, S, slot.d_abs), dtype=self.dt, device=self.dev)

                        q_pre, gate, k_pre, v_raw = self.bb.project_qkv(mod_ref, hs)
                        k_pre_d = k_pre.to(device=self.dev, dtype=self.dt)
                        v_raw_d = v_raw.to(device=self.dev, dtype=self.dt)
                        kr_in = k_pre_d[..., :d_rot].reshape(B, S, -1)
                        if d_nope > 0:
                            kv_in = torch.cat(
                                [k_pre_d[..., d_rot:].reshape(B, S, -1), v_raw_d.reshape(B, S, -1)], dim=-1
                            )
                        else:
                            kv_in = v_raw_d.reshape(B, S, -1)
                        slot.prefill_chunk_r.add_(F.linear(kr_in, self.ek_r_l[pos_idx]))
                        slot.prefill_chunk_a.add_(F.linear(kv_in, self.ekv_abs_l[pos_idx]))

                        def _seal_prefill_chunk() -> None:
                            if slot.quant_rope == "fp8_e4m3":
                                qr, sr = quantize_pack_fp8(slot.prefill_chunk_r)
                                slot.C_rope[:, t0_p:t1_p, :].copy_(qr)
                                slot.C_rope_scale[:, t0_p:t1_p].copy_(sr)
                            elif slot.quant_rope == "int4_g64":
                                qr, sr = quantize_pack_int4_g64(slot.prefill_chunk_r)
                                slot.C_rope[:, t0_p:t1_p, :].copy_(qr)
                                slot.C_rope_scale[:, t0_p:t1_p].copy_(sr)
                            else:
                                slot.C_rope[:, t0_p:t1_p, :].copy_(slot.prefill_chunk_r)

                            if slot.quant_abs == "fp8_e4m3":
                                qa, sa_q = quantize_pack_fp8(slot.prefill_chunk_a)
                                slot.C_abs[:, t0_p:t1_p, :].copy_(qa)
                                slot.C_abs_scale[:, t0_p:t1_p].copy_(sa_q)
                            elif slot.quant_abs == "int4_g64":
                                qa, sa_q = quantize_pack_int4_g64(slot.prefill_chunk_a)
                                slot.C_abs[:, t0_p:t1_p, :].copy_(qa)
                                slot.C_abs_scale[:, t0_p:t1_p].copy_(sa_q)
                            else:
                                slot.C_abs[:, t0_p:t1_p, :].copy_(slot.prefill_chunk_a)

                            slot.prefill_chunk_r = None
                            slot.prefill_chunk_a = None
                            slot.seq_len = t1_p
                            self.active_context_tokens = t1_p

                        if t0_p == 0:
                            # First / single-pass prefill: run native exact FlashAttention / SDPA / QSA without persisting per-layer KV
                            if last_flag:
                                _seal_prefill_chunk()
                            clean_kwargs = dict(kwargs)
                            past_obj = None
                            for pk in ("past_key_values", "past_key_value", "cache"):
                                if pk in clean_kwargs and clean_kwargs[pk] is not None:
                                    past_obj = clean_kwargs[pk]
                                    if pk in params_set:
                                        clean_kwargs[pk] = None
                            out = orig_fn(*args, **clean_kwargs)
                            self._strip_full_attn_from_hf_cache(past_obj, layer_idx)
                            self._returns_tuple[layer_idx] = isinstance(out, tuple)
                            return out

                        # Continuation chunk (`t0_p > 0`): attend to sealed historical slot `[0:t0_p)` + causal current chunk `[t0_p:t1_p)`
                        q_pre_d = q_pre.to(device=self.dev, dtype=self.dt)
                        cos_c = cos_in[:, :, :d_rot].to(device=self.dev, dtype=self.dt)
                        sin_c = sin_in[:, :, :d_rot].to(device=self.dev, dtype=self.dt)
                        ao_flat = self._chunked_slot_prefill_attn(
                            slot, pos_idx, t0_p, q_pre_d, k_pre_d, v_raw_d, cos_c, sin_c
                        )
                        if gate is not None:
                            g_cast = gate.to(device=ao_flat.device, dtype=ao_flat.dtype)
                            ao_flat = ao_flat * (
                                F.silu(g_cast) if self.bb.gate_act_type == "silu" else torch.sigmoid(g_cast)
                            )
                        attn_out = mod_ref.o_proj(ao_flat.to(device=hs.device, dtype=hs.dtype))
                        if last_flag:
                            _seal_prefill_chunk()
                        for pk in ("past_key_values", "past_key_value", "cache"):
                            if pk in kwargs and kwargs[pk] is not None:
                                self._strip_full_attn_from_hf_cache(kwargs[pk], layer_idx)
                        if self._returns_tuple.get(layer_idx, True):
                            return attn_out, None
                        return attn_out

                    # ---- Case 2: Autoregressive Decode Step (S == 1) Reading Shared SoloKV Single Slot ----
                    T = slot.seq_len
                    if pos_idx == 0:
                        c_step = cos_in[0, 0, :d_rot].to(device=self.dev, dtype=torch.float32)
                        s_step = sin_in[0, 0, :d_rot].to(device=self.dev, dtype=torch.float32)
                        slot.cos_full[T].copy_(c_step)
                        slot.sin_full[T].copy_(s_step)
                        slot.cos_half[T].copy_(c_step[:d_half])
                        slot.sin_half[T].copy_(s_step[:d_half])
                        slot.stage_r.zero_()
                        slot.stage_a.zero_()
                        if slot.quant_rope == "bf16":
                            slot.C_rope[:, T, :].zero_()
                        if slot.quant_abs == "bf16":
                            slot.C_abs[:, T, :].zero_()

                    q_pre, gate, k_self_pre, v_self_raw = self.bb.project_qkv(mod_ref, hs)
                    q_pre = q_pre.to(device=self.dev, dtype=self.dt)
                    k_self_pre = k_self_pre.to(device=self.dev, dtype=self.dt)
                    v_self_raw = v_self_raw.to(device=self.dev, dtype=self.dt)
                    vs_bg1h = v_self_raw[:, 0, :, :].unsqueeze(2)  # [B, G, 1, hd]

                    # 1. Accumulate live token contribution into shared slot row `T`
                    kr_step = k_self_pre[:, 0, :, :d_rot].reshape(B, -1)
                    if d_nope > 0:
                        kv_step = torch.cat(
                            [k_self_pre[:, 0, :, d_rot:].reshape(B, -1), v_self_raw[:, 0].reshape(B, -1)], dim=-1
                        )
                    else:
                        kv_step = v_self_raw[:, 0].reshape(B, -1)

                    if slot.quant_rope == "bf16":
                        slot.C_rope[:, T, :].add_(F.linear(kr_step, self.ek_r_l[pos_idx]))
                    else:
                        slot.stage_r.add_(F.linear(kr_step, self.ek_r_l[pos_idx]))

                    if slot.quant_abs == "bf16":
                        slot.C_abs[:, T, :].add_(F.linear(kv_step, self.ekv_abs_l[pos_idx]))
                    else:
                        slot.stage_a.add_(F.linear(kv_step, self.ekv_abs_l[pos_idx]))

                    # 2. Exact D=0 self attention + query-absorbed single-slot historical attention
                    H, G, n_rep, hd = self.bb.H, self.bb.G, self.bb.n_rep, self.bb.hd
                    cos_cur = cos_in[:, :, :d_rot].to(device=self.dev, dtype=self.dt)
                    sin_cur = sin_in[:, :, :d_rot].to(device=self.dev, dtype=self.dt)
                    q_rot = apply_partial_rope_hf(q_pre.transpose(1, 2), cos_cur, sin_cur)
                    ks_rot = apply_partial_rope_hf(k_self_pre.transpose(1, 2), cos_cur, sin_cur)
                    qg = q_rot[:, :, 0, :].view(B, G, n_rep, hd)
                    s_self = (qg.float() * ks_rot[:, :, 0, :].unsqueeze(2).float()).sum(dim=-1).reshape(B, H) * self.bb.scale

                    if T == 0:
                        ao = vs_bg1h.expand(B, G, n_rep, hd)
                    else:
                        q_tilde = (
                            torch.matmul(qg[..., d_rot:], self.dn_scaled_l[pos_idx]).reshape(B, H, slot.d_abs)
                            if (d_nope > 0 and self.dn_scaled_l[pos_idx] is not None)
                            else None
                        )
                        c_bar_bhd, p_self = solokv_decode_attn(
                            slot.C_rope,
                            slot.C_rope_scale,
                            slot.C_abs,
                            slot.C_abs_scale,
                            self.d1_l[pos_idx],
                            self.d2_l[pos_idx],
                            self.dk_r_full_l[pos_idx],
                            qg[..., :d_rot],
                            q_tilde,
                            slot.cos_full[:T].unsqueeze(0).expand(B, -1, -1),
                            slot.sin_full[:T].unsqueeze(0).expand(B, -1, -1),
                            slot.cos_half[:T],
                            slot.sin_half[:T],
                            s_self,
                            T=T,
                            scale=self.bb.scale,
                            r_dim=slot.r_dim,
                            d_abs=slot.d_abs,
                            quant_rope=slot.quant_rope,
                            quant_abs=slot.quant_abs,
                            scratch=slot.scratch,
                            compute_dtype=self.dt,
                        )
                        c_bar = c_bar_bhd.view(B, G, n_rep, slot.d_abs)
                        ao = torch.matmul(c_bar, self.dv_t_l[pos_idx]) + p_self.view(B, G, n_rep, 1) * vs_bg1h

                    ao_flat = ao.reshape(B, 1, H * hd)
                    if gate is not None:
                        g_cast = gate.to(device=ao_flat.device, dtype=ao_flat.dtype)
                        ao_flat = ao_flat * (F.silu(g_cast) if self.bb.gate_act_type == "silu" else torch.sigmoid(g_cast))
                    attn_out = mod_ref.o_proj(ao_flat.to(device=hs.device, dtype=hs.dtype))

                    if last_flag:
                        if slot.quant_rope == "fp8_e4m3":
                            quant_write_row_fp8(slot.stage_r, slot.C_rope[:, T, :], slot.C_rope_scale[:, T])
                        elif slot.quant_rope == "int4_g64":
                            quant_write_row_int4_g64(slot.stage_r, slot.C_rope[:, T, :], slot.C_rope_scale[:, T, :])

                        if slot.quant_abs == "fp8_e4m3":
                            quant_write_row_fp8(slot.stage_a, slot.C_abs[:, T, :], slot.C_abs_scale[:, T])
                        elif slot.quant_abs == "int4_g64":
                            quant_write_row_int4_g64(slot.stage_a, slot.C_abs[:, T, :], slot.C_abs_scale[:, T, :])
                        slot.seq_len = T + 1
                        self.active_context_tokens = T + 1

                    for pk in ("past_key_values", "past_key_value", "cache"):
                        if pk in kwargs and kwargs[pk] is not None:
                            self._strip_full_attn_from_hf_cache(kwargs[pk], layer_idx)

                    if self._returns_tuple.get(layer_idx, True):
                        return attn_out, None
                    return attn_out

                return _patched_forward

            sa_mod.forward = _make_patched(li, pi, sa_mod, orig_fwd, sig_params, is_last_fa)

        self._mounted = True

    def unmount(self) -> None:
        if not self._mounted:
            return
        for li, orig_fwd in self._orig_forwards.items():
            self.bb.layers[li].self_attn.forward = orig_fwd
        self._orig_forwards.clear()
        self._active_slot = None
        self._mounted = False

    def create_slot(self, batch_size: int = 1, max_seq_len: int | None = None) -> SoloKVSlotBuffer:
        m_len = int(max_seq_len or self.max_seq_len)
        slot = SoloKVSlotBuffer(
            batch_size=batch_size,
            max_seq_len=m_len,
            r_dim=self.codec.block_rope_dims,
            d_abs=self.codec.d_abs,
            d_rot=self.bb.d_rot,
            quant_rope=self.quant_rope,
            quant_abs=self.quant_abs,
            device=self.dev,
            compute_dtype=self.dt,
        )
        if can_use_triton_decode(
            is_cuda=(self.dev.type == "cuda"),
            compute_dtype=self.dt,
            r_dim=self.codec.block_rope_dims,
            d_abs=self.codec.d_abs,
            d_rot=self.bb.d_rot,
        ):
            slot.scratch = allocate_splitkv_scratch(
                batch_size, self.bb.H, self.bb.G, self.bb.d_rot, self.codec.d_abs, m_len, self.quant_abs, self.dev, compute_dtype=self.dt
            )
        return slot

    def telemetry(self, seq_len: int | None = None, batch_size: int | None = None) -> dict[str, Any]:
        """Returns live human-readable VRAM savings & speed stats for the UI top bar and API headers."""
        toks = int(seq_len if seq_len is not None else self.active_context_tokens)
        bsz = int(batch_size if batch_size is not None else self.active_batch_size)
        base_bpt = self.codec.baseline_bytes_per_token()
        solo_bpt = self.codec.bytes_per_token()
        base_mb = (bsz * toks * base_bpt) / (1024 ** 2)
        solo_mb = (bsz * toks * solo_bpt) / (1024 ** 2)
        saved_mb = max(0.0, base_mb - solo_mb)
        gpu_alloc_gb = (
            round(torch.cuda.memory_allocated(self.dev) / (1024 ** 3), 2)
            if (self.dev.type == "cuda" and torch.cuda.is_available())
            else 0.0
        )
        return {
            "model_id": self.bb.model_id,
            "tier": self.tier,
            "d_slot": self.codec.d_slot,
            "quant_rope": self.quant_rope,
            "quant_abs": self.quant_abs,
            "quant_mode": self.quant_abs,
            "calibrated": bool(self.codec.meta.get("calibrated", False)),
            "n_merged_layers": self.bb.L_fa,
            "nominal_compression": f"{self.codec.nominal_compression_ratio()}x",
            "effective_compression": f"{self.codec.effective_compression_ratio()}x",
            "active_tokens": toks,
            "batch_size": bsz,
            "baseline_kv_mb": round(base_mb, 2),
            "solokv_kv_mb": round(solo_mb, 2),
            "saved_vram_mb": round(saved_mb, 2),
            "saved_vram_gb": round(saved_mb / 1024.0, 3),
            "tok_per_s": round(self.last_tok_per_s, 1),
            "ttft_ms": round(self.last_ttft_ms, 1),
            "gpu_allocated_gb": gpu_alloc_gb,
        }

    def _sample_next_token(
        self, logits_bv: torch.Tensor, temperature: float = 1.0, top_p: float = 0.95, top_k: int = 20
    ) -> torch.Tensor:
        if temperature <= 1e-4:
            return logits_bv.argmax(dim=-1, keepdim=True)
        probs = F.softmax(logits_bv.float() / float(temperature), dim=-1)
        if top_k > 0 and top_k < probs.shape[-1]:
            vals, idxs = torch.topk(probs, k=top_k, dim=-1)
            if 0.0 < top_p < 1.0:
                csum = torch.cumsum(vals, dim=-1)
                mask = (csum - vals) > top_p
                vals = vals.masked_fill(mask, 0.0)
            vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            pick = torch.multinomial(vals, num_samples=1)
            return idxs.gather(-1, pick)
        return torch.multinomial(probs, num_samples=1)

    def _apply_lm_head(self, last_hs: torch.Tensor) -> torch.Tensor:
        head_dev = next(self.bb.lm_head.parameters()).device
        return self.bb.lm_head(last_hs.to(head_dev)).to(self.dev)

    def forward_core(
        self,
        input_ids: torch.Tensor,
        lin_cache: Any = None,
        position_ids: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool | None = None,
    ) -> tuple[Any, Any]:
        """Unified core forward wrapper handling both `cache=` (transformers >= 5.26) and `past_key_values=`."""
        uc = self.bb.is_hybrid if use_cache is None else bool(use_cache)
        kw: dict[str, Any] = {
            "input_ids": input_ids,
            "use_cache": uc,
        }
        if uc or lin_cache is not None:
            kw[self._cache_kwarg] = lin_cache
        if position_ids is not None:
            kw["position_ids"] = position_ids
        if cache_position is not None and self._accepts_cache_pos:
            kw["cache_position"] = cache_position
        try:
            out = self.bb.core(**kw)
        except TypeError:
            kw.pop("cache_position", None)
            out = self.bb.core(**kw)
        new_cache = self._extract_hybrid_cache(out, lin_cache) if uc else None
        return out, new_cache

    @torch.no_grad()
    def generate_ids_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        eos_token_ids: set[int] | None = None,
        prefill_chunk_size: int = 16384,
    ) -> Iterator[tuple[torch.Tensor, dict[str, Any]]]:
        """Streams `(next_token_ids [B, 1], live_telemetry)` from the single shared SoloKV slot."""
        B, S = input_ids.shape
        need_len = max(256, S + max_new_tokens + 8)
        slot = self.create_slot(batch_size=B, max_seq_len=need_len)
        self.active_batch_size = B
        self._active_slot = slot
        lin_cache = self._make_hybrid_cache()

        try:
            t_pf0 = time.perf_counter()
            embed_dev = next(self.bb.embed_tokens.parameters()).device
            ids_dev = input_ids.to(embed_dev)
            if S <= prefill_chunk_size or S <= 1:
                out, lin_cache = self.forward_core(ids_dev, lin_cache=lin_cache)
            else:
                out = None
                for c0 in range(0, S, prefill_chunk_size):
                    c1 = min(S, c0 + prefill_chunk_size)
                    chunk = ids_dev[:, c0:c1]
                    p_ids = torch.arange(c0, c1, dtype=torch.long, device=embed_dev).unsqueeze(0).expand(B, -1)
                    c_pos = torch.arange(c0, c1, dtype=torch.long, device=embed_dev)
                    out, lin_cache = self.forward_core(chunk, lin_cache=lin_cache, position_ids=p_ids, cache_position=c_pos)
            logits = self._apply_lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1)
            self.last_ttft_ms = (time.perf_counter() - t_pf0) * 1000.0

            next_tok = self._sample_next_token(logits, temperature=temperature, top_p=top_p, top_k=top_k)
            finished = torch.zeros(B, dtype=torch.bool, device=self.dev)
            t_dec0 = time.perf_counter()
            gen_steps = 0

            for step in range(max_new_tokens):
                gen_steps = step + 1
                elapsed = max(time.perf_counter() - t_dec0, 1e-4)
                self.last_tok_per_s = (gen_steps * B) / elapsed
                yield next_tok, self.telemetry(seq_len=slot.seq_len, batch_size=B)

                if eos_token_ids:
                    for eid in eos_token_ids:
                        finished |= (next_tok[:, 0] == eid)
                    if bool(finished.all().item()):
                        break

                if step + 1 >= max_new_tokens:
                    break

                pos_ids = torch.full((B, 1), slot.seq_len, dtype=torch.long, device=embed_dev)
                cache_pos = torch.tensor([slot.seq_len], dtype=torch.long, device=embed_dev)
                out, lin_cache = self.forward_core(
                    next_tok.to(embed_dev), lin_cache=lin_cache, position_ids=pos_ids, cache_position=cache_pos
                )
                logits = self._apply_lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1)
                next_tok = self._sample_next_token(logits, temperature=temperature, top_p=top_p, top_k=top_k)
        finally:
            self._active_slot = None
            del slot, lin_cache

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 0.95,
        enable_thinking: bool = True,
        top_k: int = 20,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Formats `messages` with the model's chat template (incl. `Qwen4Tokenizer` Python encoder) and streams chunks."""
        assert self.tokenizer is not None, "SoloKVEngine.chat_stream requires a tokenizer."
        tok = self.tokenizer
        prompt_text: str | None = None
        if hasattr(tok, "apply_chat_template"):
            try:
                prompt_text = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            except TypeError:
                try:
                    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                except Exception:
                    prompt_text = None
            except Exception:
                prompt_text = None
        if not prompt_text:
            prompt_text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant: "

        enc = tok(prompt_text, return_tensors="pt")
        input_ids = enc["input_ids"]
        eos_set: set[int] = set()
        for src_eos in (getattr(tok, "eos_token_id", None), getattr(self.bb.tcfg, "eos_token_id", None)):
            if src_eos is not None:
                if isinstance(src_eos, (list, tuple, set)):
                    eos_set.update(int(x) for x in src_eos)
                else:
                    eos_set.add(int(src_eos))
        if hasattr(tok, "convert_tokens_to_ids"):
            unk_id = getattr(tok, "unk_token_id", None)
            for sym in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
                try:
                    tid_sym = tok.convert_tokens_to_ids(sym)
                    if isinstance(tid_sym, int) and tid_sym >= 0 and tid_sym != unk_id:
                        eos_set.add(tid_sym)
                except Exception:
                    pass

        generated_ids: list[int] = []
        prev_text = ""
        for next_tok, stats in self.generate_ids_stream(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_ids=eos_set,
        ):
            tid = int(next_tok[0, 0].item())
            if tid in eos_set:
                break
            generated_ids.append(tid)
            cur_text = tok.decode(generated_ids, skip_special_tokens=False)
            if cur_text.endswith("\ufffd"):
                continue
            delta = cur_text[len(prev_text) :]
            prev_text = cur_text
            if delta:
                yield delta, stats

    def shutdown(self) -> None:
        """Cleanly unmounts hooks and frees GPU memory when the user explicitly requests unload."""
        self.unmount()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def mount_solokv(
    model_or_backbone: nn.Module | SoloKVBackbone,
    codec_or_path: SoloKVCodec | str | Path,
    tokenizer: Any = None,
    tier: str | None = None,
    max_seq_len: int = 32768,
) -> SoloKVEngine:
    """One-line helper to mount a `.safetensors` SoloKV cache pack onto any loaded HuggingFace model."""
    bb = model_or_backbone if isinstance(model_or_backbone, SoloKVBackbone) else SoloKVBackbone(model_or_backbone)
    codec = codec_or_path if isinstance(codec_or_path, SoloKVCodec) else SoloKVCodec.from_safetensors(codec_or_path)
    return SoloKVEngine(backbone=bb, codec=codec, tokenizer=tokenizer, tier=tier, max_seq_len=max_seq_len)
