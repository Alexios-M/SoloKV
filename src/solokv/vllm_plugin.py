"""High-Speed SoloKV Paged Shared-KV Backend Plugin for vLLM (>= 0.36 / V1 Engine).

Collapses all 10 full/sparse (`Qwen4ExpQSAAttention`) KV-cache layers of `Qwen4-35B-A3B`
into **1 shared physical paged KV cache** inside vLLM's `FullAttentionManager`:
  - `bf16`    (`5x` tier, `4,096 B/tok` vs `20,480 B/tok` 10-layer BF16 baseline)
  - `fp8`     (`10x` tier, `2,256 B/tok` aligned heterogeneous `bf16` RoPE + `fp8_e4m3` absorbed)
  - `int4`    (`20x` tier, `1,200 B/tok` aligned heterogeneous `fp8_e4m3` RoPE + `int4_g64` absorbed)
  - `extreme` (`40x` tier, `592 B/tok` aligned compact `fp8_e4m3` RoPE + `int4_g64` absorbed)

Supports Dual-Path Prefill (`HD=256` Online-Softmax Flash-QSA) + Matrix-Absorbed Decode,
and runs across Volta (`sm_70`), Turing (`sm_75`), Ampere (`sm_80..86`), Ada (`sm_89`),
Hopper (`sm_90`), and Blackwell (`sm_100..120`) GPUs.
"""
from __future__ import annotations

import math
import os
import socket
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

import torch

from . import plan as solokv_plan
from .codec import SoloKVCodec
from .kernels import QUANT_MODE_TO_ID, normalize_quant_mode

DEFAULT_MODELS_DIR = Path(os.environ.get("SOLOKV_HOME", Path.home() / ".solokv" / "models"))

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def _round_up(x: int, align: int = 16) -> int:
    return ((x + align - 1) // align) * align


@dataclass(frozen=True)
class SoloKVPagedLayout:
    """16-byte aligned single-slot row layout inside vLLM's `[num_blocks, 1, PAGE_SIZE, row_bytes]` uint8 cache."""

    tier: str
    r_dim: int
    d_abs: int
    quant_rope: str
    quant_abs: str
    qid_rope: int
    qid_abs: int
    off_cr: int
    off_ca: int
    off_crs: int
    off_cas: int
    row_bytes: int

    @classmethod
    def from_codec(cls, codec: SoloKVCodec) -> "SoloKVPagedLayout":
        return cls._from_parts(codec.tier, codec.quant_rope, codec.quant_abs, int(codec.block_rope_dims), int(codec.d_abs))

    @classmethod
    def from_meta(cls, meta: Mapping[str, str]) -> "SoloKVPagedLayout":
        """Builds the row layout from a `solokv_v2` safetensors header alone (no tensor loads)."""
        qr = normalize_quant_mode(meta.get("quant_rope") or meta.get("quant_mode") or "bf16")
        qa = normalize_quant_mode(meta.get("quant_abs") or meta.get("quant_mode") or "bf16")
        r_dim = int(meta["block_rope_dims"])
        d_abs = int(meta.get("d_abs") or (int(meta["d_slot"]) - r_dim))
        return cls._from_parts(str(meta.get("tier", "fp8")).lower(), qr, qa, r_dim, d_abs)

    @classmethod
    def _from_parts(cls, tier: str, qr: str, qa: str, r_dim: int, d_abs: int) -> "SoloKVPagedLayout":
        qid_r = QUANT_MODE_TO_ID[qr]
        qid_a = QUANT_MODE_TO_ID[qa]

        cr_bytes = r_dim * 2 if qid_r == 0 else (r_dim if qid_r == 1 else r_dim // 2)
        ca_bytes = d_abs * 2 if qid_a == 0 else (d_abs if qid_a == 1 else d_abs // 2)
        crs_bytes = 0 if qid_r == 0 else (2 if qid_r == 1 else (r_dim // 64) * 2)
        cas_bytes = 0 if qid_a == 0 else (2 if qid_a == 1 else (d_abs // 64) * 2)

        off_cr = 0
        off_ca = _round_up(off_cr + cr_bytes, 16)
        off_crs = _round_up(off_ca + ca_bytes, 16)
        off_cas = _round_up(off_crs + crs_bytes, 16)
        row_bytes = _round_up(off_cas + cas_bytes, 16)

        return cls(
            tier=tier,
            r_dim=r_dim,
            d_abs=d_abs,
            quant_rope=qr,
            quant_abs=qa,
            qid_rope=qid_r,
            qid_abs=qid_a,
            off_cr=off_cr,
            off_ca=off_ca,
            off_crs=off_crs,
            off_cas=off_cas,
            row_bytes=row_bytes,
        )


# ==============================================================================
# 1. Triton Paged Shared-KV Pack, Dual-Path Flash-QSA Prefill & Split-PV Decode
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _u8_fp8e4m3_to_f32(u8):
        u = u8.to(tl.int32) & 0xFF
        sign = (u & 0x80) << 24
        exp = (u >> 3) & 0x0F
        mant = u & 0x07
        norm_f = (sign | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
        sub_f = mant.to(tl.float32) * (1.0 / 512.0)
        sub_f = tl.where((u & 0x80) != 0, -sub_f, sub_f)
        return tl.where(exp == 0, sub_f, norm_f)

    @triton.jit
    def _f32_to_u8_fp8e4m3(x_f32):
        """Bit-exact IEEE-754 RNE float32 -> float8_e4m3fn (uint8) software encoder for sm_70..sm_86."""
        xc = tl.minimum(tl.maximum(x_f32, -448.0), 448.0)
        bits = xc.to(tl.int32, bitcast=True)
        sign = ((bits >> 31) & 1) << 7
        ax = tl.abs(xc)
        abits = ax.to(tl.int32, bitcast=True)
        f_exp = (abits >> 23) & 0xFF
        f_mant = abits & 0x7FFFFF
        sub_q = tl.extra.cuda.libdevice.rint(ax * 512.0).to(tl.int32)
        odd = (f_mant >> 20) & 1
        m_rounded = f_mant + 0x7FFFF + odd
        carry = m_rounded >> 23
        e_fp8 = (f_exp - 120) + carry
        m_fp8 = (m_rounded >> 20) & 0x7
        norm_byte = tl.minimum(tl.maximum((e_fp8 << 3) | m_fp8, 0), 0x7E)
        mag = tl.where(ax < 0.015625, sub_q, norm_byte)
        return (sign | mag).to(tl.uint8)

    @triton.jit
    def _qsa_sel_count_inline(position, BLOCK_TOPK: tl.constexpr, COMPRESS_RATIO: tl.constexpr):
        seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
        complete_blocks = tl.minimum(seq_len // COMPRESS_RATIO, BLOCK_TOPK)
        tail_count = seq_len % COMPRESS_RATIO
        return complete_blocks * COMPRESS_RATIO + tail_count

    @triton.jit
    def _qsa_sel_tokens_inline(
        block_ids_row_ptr,
        position,
        columns,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
    ):
        seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
        visible = seq_len // COMPRESS_RATIO
        expanded_count = tl.minimum(visible, BLOCK_TOPK) * COMPRESS_RATIO
        tail_start = visible * COMPRESS_RATIO
        tail_count = seq_len - tail_start
        is_expanded = columns < expanded_count
        block = tl.load(
            block_ids_row_ptr + tl.minimum(columns // COMPRESS_RATIO, BLOCK_TOPK - 1),
            mask=is_expanded,
            other=-1,
        )
        tail_offset = columns - expanded_count
        is_tail = (columns >= expanded_count) & (tail_offset < tail_count)
        token = tl.where(
            is_expanded,
            block * COMPRESS_RATIO + columns % COMPRESS_RATIO,
            tail_start + tail_offset,
        )
        return tl.where((is_expanded | is_tail) & (token >= 0), token, -1)

    @triton.jit
    def _solokv_paged_pack_scatter_kernel(
        StageR_ptr,
        StageA_ptr,
        SlotMap_ptr,
        KVCache_ptr,
        stride_sr,
        stride_sa,
        stride_kv_blk,
        stride_kv_tok,
        num_cache_blocks,
        PAGE_SIZE: tl.constexpr,
        R_DIM: tl.constexpr,
        D_ABS: tl.constexpr,
        QUANT_ROPE: tl.constexpr,
        QUANT_ABS: tl.constexpr,
        OFF_CR: tl.constexpr,
        OFF_CA: tl.constexpr,
        OFF_CRS: tl.constexpr,
        OFF_CAS: tl.constexpr,
        USE_BF16: tl.constexpr = True,
        NATIVE_FP8: tl.constexpr = True,
    ):
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        ptr16_dt: tl.constexpr = tl.pointer_type(tl.bfloat16) if USE_BF16 else tl.pointer_type(tl.float16)

        row = tl.program_id(0).to(tl.int64)
        slot = tl.load(SlotMap_ptr + row).to(tl.int64)
        if slot < 0:
            return
        page_id = slot // PAGE_SIZE
        if page_id >= num_cache_blocks:
            return
        page_off = slot % PAGE_SIZE
        dst_row = KVCache_ptr + page_id * stride_kv_blk + page_off * stride_kv_tok

        offs32 = tl.arange(0, 32).to(tl.int64)
        offs64 = tl.arange(0, 64).to(tl.int64)

        # 1. Pack & scatter C_rope [R_DIM]
        if QUANT_ROPE == 0:
            cr_16_ptr = tl.cast(dst_row + OFF_CR, ptr16_dt)
            for r0 in range(0, R_DIM, 64):
                o = r0 + offs64
                m = o < R_DIM
                v = tl.load(StageR_ptr + row * stride_sr + o, mask=m, other=0.0).to(tl.float32)
                if not USE_BF16:
                    v = tl.minimum(tl.maximum(v, -65504.0), 65504.0)
                tl.store(cr_16_ptr + o, v.to(work_dt), mask=m)
        elif QUANT_ROPE == 1:
            amax_r = tl.full((), 1e-8, tl.float32)
            for r0 in range(0, R_DIM, 64):
                o = r0 + offs64
                m = o < R_DIM
                v = tl.load(StageR_ptr + row * stride_sr + o, mask=m, other=0.0).to(tl.float32)
                amax_r = tl.maximum(amax_r, tl.max(tl.abs(v), axis=0))
            sc_r = (amax_r / 448.0).to(tl.float16)
            tl.store(tl.cast(dst_row + OFF_CRS, tl.pointer_type(tl.float16)), sc_r)
            inv_sr = 1.0 / tl.maximum(sc_r.to(tl.float32), 1e-12)
            if NATIVE_FP8:
                cr_fp8_ptr = tl.cast(dst_row + OFF_CR, tl.pointer_type(tl.float8e4nv))
                for r0 in range(0, R_DIM, 64):
                    o = r0 + offs64
                    m = o < R_DIM
                    v = tl.load(StageR_ptr + row * stride_sr + o, mask=m, other=0.0).to(tl.float32)
                    q = tl.minimum(tl.maximum(v * inv_sr, -448.0), 448.0).to(tl.float8e4nv)
                    tl.store(cr_fp8_ptr + o, q, mask=m)
            else:
                for r0 in range(0, R_DIM, 64):
                    o = r0 + offs64
                    m = o < R_DIM
                    v = tl.load(StageR_ptr + row * stride_sr + o, mask=m, other=0.0).to(tl.float32)
                    q_u8 = _f32_to_u8_fp8e4m3(v * inv_sr)
                    tl.store(dst_row + OFF_CR + o, q_u8, mask=m)
        else:
            crs_f16_ptr = tl.cast(dst_row + OFF_CRS, tl.pointer_type(tl.float16))
            for g in range(0, R_DIM // 64):
                base = row * stride_sr + g * 64
                v_lo = tl.load(StageR_ptr + base + offs32).to(tl.float32)
                v_hi = tl.load(StageR_ptr + base + 32 + offs32).to(tl.float32)
                amax_g = tl.maximum(tl.maximum(tl.max(tl.abs(v_lo), axis=0), tl.max(tl.abs(v_hi), axis=0)), 1e-8)
                sc_g = (amax_g / 7.0).to(tl.float16)
                tl.store(crs_f16_ptr + g, sc_g)
                inv_sg = 1.0 / tl.maximum(sc_g.to(tl.float32), 1e-12)
                q_lo = (tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v_lo * inv_sg), -7.0), 7.0).to(tl.int32) + 8).to(tl.uint8)
                q_hi = (tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v_hi * inv_sg), -7.0), 7.0).to(tl.int32) + 8).to(tl.uint8)
                tl.store(dst_row + OFF_CR + g * 32 + offs32, q_lo | (q_hi << 4))

        # 2. Pack & scatter C_abs [D_ABS]
        offs256 = tl.arange(0, 256).to(tl.int64)
        if QUANT_ABS == 0:
            ca_16_ptr = tl.cast(dst_row + OFF_CA, ptr16_dt)
            for d0 in range(0, D_ABS, 256):
                o = d0 + offs256
                m = o < D_ABS
                v = tl.load(StageA_ptr + row * stride_sa + o, mask=m, other=0.0).to(tl.float32)
                if not USE_BF16:
                    v = tl.minimum(tl.maximum(v, -65504.0), 65504.0)
                tl.store(ca_16_ptr + o, v.to(work_dt), mask=m)
        elif QUANT_ABS == 1:
            amax_a = tl.full((), 1e-8, tl.float32)
            for d0 in range(0, D_ABS, 256):
                o = d0 + offs256
                m = o < D_ABS
                v = tl.load(StageA_ptr + row * stride_sa + o, mask=m, other=0.0).to(tl.float32)
                amax_a = tl.maximum(amax_a, tl.max(tl.abs(v), axis=0))
            sc_a = (amax_a / 448.0).to(tl.float16)
            tl.store(tl.cast(dst_row + OFF_CAS, tl.pointer_type(tl.float16)), sc_a)
            inv_sa = 1.0 / tl.maximum(sc_a.to(tl.float32), 1e-12)
            if NATIVE_FP8:
                ca_fp8_ptr = tl.cast(dst_row + OFF_CA, tl.pointer_type(tl.float8e4nv))
                for d0 in range(0, D_ABS, 256):
                    o = d0 + offs256
                    m = o < D_ABS
                    v = tl.load(StageA_ptr + row * stride_sa + o, mask=m, other=0.0).to(tl.float32)
                    q = tl.minimum(tl.maximum(v * inv_sa, -448.0), 448.0).to(tl.float8e4nv)
                    tl.store(ca_fp8_ptr + o, q, mask=m)
            else:
                for d0 in range(0, D_ABS, 256):
                    o = d0 + offs256
                    m = o < D_ABS
                    v = tl.load(StageA_ptr + row * stride_sa + o, mask=m, other=0.0).to(tl.float32)
                    q_u8 = _f32_to_u8_fp8e4m3(v * inv_sa)
                    tl.store(dst_row + OFF_CA + o, q_u8, mask=m)
        else:
            cas_f16_ptr = tl.cast(dst_row + OFF_CAS, tl.pointer_type(tl.float16))
            for g in range(0, D_ABS // 64):
                base = row * stride_sa + g * 64
                v_lo = tl.load(StageA_ptr + base + offs32).to(tl.float32)
                v_hi = tl.load(StageA_ptr + base + 32 + offs32).to(tl.float32)
                amax_g = tl.maximum(tl.maximum(tl.max(tl.abs(v_lo), axis=0), tl.max(tl.abs(v_hi), axis=0)), 1e-8)
                sc_g = (amax_g / 7.0).to(tl.float16)
                tl.store(cas_f16_ptr + g, sc_g)
                inv_sg = 1.0 / tl.maximum(sc_g.to(tl.float32), 1e-12)
                q_lo = (tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v_lo * inv_sg), -7.0), 7.0).to(tl.int32) + 8).to(tl.uint8)
                q_hi = (tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(v_hi * inv_sg), -7.0), 7.0).to(tl.int32) + 8).to(tl.uint8)
                tl.store(dst_row + OFF_CA + g * 32 + offs32, q_lo | (q_hi << 4))

    @triton.jit
    def _solokv_unpack_paged_range_kernel(
        KVCache_ptr,      # [num_blocks, PAGE_SIZE, ROW_BYTES] uint8
        BlockTableRow_ptr,
        OutRot_ptr,       # [h_len, R_DIM] work_dt
        OutAbs_ptr,       # [h_len, D_ABS] work_dt
        h0,
        num_cache_blocks,
        page_table_width,
        stride_kv_blk,
        stride_kv_tok,
        stride_or,
        stride_oa,
        PAGE_SIZE: tl.constexpr,
        R_DIM: tl.constexpr,
        D_ABS: tl.constexpr,
        QUANT_ROPE: tl.constexpr,
        QUANT_ABS: tl.constexpr,
        OFF_CR: tl.constexpr,
        OFF_CA: tl.constexpr,
        OFF_CRS: tl.constexpr,
        OFF_CAS: tl.constexpr,
        USE_BF16: tl.constexpr = True,
    ):
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        ptr16_dt: tl.constexpr = tl.pointer_type(tl.bfloat16) if USE_BF16 else tl.pointer_type(tl.float16)

        idx = tl.program_id(0).to(tl.int64)
        tok_pos = h0 + idx
        l_page = tok_pos // PAGE_SIZE
        p_off = tok_pos % PAGE_SIZE
        valid_pt = l_page < page_table_width
        phys_page = tl.load(
            BlockTableRow_ptr + tl.minimum(l_page, tl.maximum(page_table_width - 1, 0)),
            mask=valid_pt,
            other=-1,
        ).to(tl.int64)
        valid_page = valid_pt & (phys_page >= 0) & (phys_page < num_cache_blocks)
        safe_page = tl.where(valid_page, phys_page, 0)
        src_row = KVCache_ptr + safe_page * stride_kv_blk + p_off * stride_kv_tok

        offs32 = tl.arange(0, 32).to(tl.int64)
        offs64 = tl.arange(0, 64).to(tl.int64)
        offs128 = tl.arange(0, 128).to(tl.int64)

        # 1. Unpack C_rope [R_DIM]
        if QUANT_ROPE == 0:
            cr_16_ptr = tl.cast(src_row + OFF_CR, ptr16_dt)
            for r0 in range(0, R_DIM, 64):
                o = r0 + offs64
                m = o < R_DIM
                v = tl.load(cr_16_ptr + o, mask=valid_page & m, other=0.0).to(work_dt)
                tl.store(OutRot_ptr + idx * stride_or + o, v, mask=m)
        elif QUANT_ROPE == 1:
            sc_r = tl.load(tl.cast(src_row + OFF_CRS, tl.pointer_type(tl.float16)), mask=valid_page, other=0.0).to(tl.float32)
            for r0 in range(0, R_DIM, 64):
                o = r0 + offs64
                m = o < R_DIM
                u8_r = tl.load(src_row + OFF_CR + o, mask=valid_page & m, other=0)
                v = (_u8_fp8e4m3_to_f32(u8_r) * sc_r).to(work_dt)
                tl.store(OutRot_ptr + idx * stride_or + o, v, mask=m)
        else:
            crs_f16_ptr = tl.cast(src_row + OFF_CRS, tl.pointer_type(tl.float16))
            for g in range(0, R_DIM // 64):
                sg = tl.load(crs_f16_ptr + g, mask=valid_page, other=0.0).to(tl.float32)
                p_u8 = tl.load(src_row + OFF_CR + g * 32 + offs32, mask=valid_page, other=136)
                v_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(work_dt)
                v_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(work_dt)
                tl.store(OutRot_ptr + idx * stride_or + g * 64 + offs32, v_lo)
                tl.store(OutRot_ptr + idx * stride_or + g * 64 + 32 + offs32, v_hi)

        # 2. Unpack C_abs [D_ABS]
        if QUANT_ABS == 0:
            ca_16_ptr = tl.cast(src_row + OFF_CA, ptr16_dt)
            for d0 in range(0, D_ABS, 128):
                o = d0 + offs128
                m = o < D_ABS
                v = tl.load(ca_16_ptr + o, mask=valid_page & m, other=0.0).to(work_dt)
                tl.store(OutAbs_ptr + idx * stride_oa + o, v, mask=m)
        elif QUANT_ABS == 1:
            sc_a = tl.load(tl.cast(src_row + OFF_CAS, tl.pointer_type(tl.float16)), mask=valid_page, other=0.0).to(tl.float32)
            for d0 in range(0, D_ABS, 128):
                o = d0 + offs128
                m = o < D_ABS
                u8_a = tl.load(src_row + OFF_CA + o, mask=valid_page & m, other=0)
                v = (_u8_fp8e4m3_to_f32(u8_a) * sc_a).to(work_dt)
                tl.store(OutAbs_ptr + idx * stride_oa + o, v, mask=m)
        else:
            cas_f16_ptr = tl.cast(src_row + OFF_CAS, tl.pointer_type(tl.float16))
            for g in range(0, D_ABS // 64):
                sg = tl.load(cas_f16_ptr + g, mask=valid_page, other=0.0).to(tl.float32)
                p_u8 = tl.load(src_row + OFF_CA + g * 32 + offs32, mask=valid_page, other=136)
                v_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(work_dt)
                v_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(work_dt)
                tl.store(OutAbs_ptr + idx * stride_oa + g * 64 + offs32, v_lo)
                tl.store(OutAbs_ptr + idx * stride_oa + g * 64 + 32 + offs32, v_hi)

    @triton.jit
    def _solokv_unpack_paged_sparse_blocks_kernel(
        KVCache_ptr,      # [num_blocks, PAGE_SIZE, ROW_BYTES] uint8
        BlockTableRow_ptr,
        ActiveBlks_ptr,   # [n_active] int32 sorted global QSA block IDs
        OutRot_ptr,       # [u_len, R_DIM] work_dt
        OutAbs_ptr,       # [u_len, D_ABS] work_dt
        past_len,
        num_cache_blocks,
        page_table_width,
        stride_kv_blk,
        stride_kv_tok,
        stride_or,
        stride_oa,
        COMPRESS_RATIO: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        R_DIM: tl.constexpr,
        D_ABS: tl.constexpr,
        QUANT_ROPE: tl.constexpr,
        QUANT_ABS: tl.constexpr,
        OFF_CR: tl.constexpr,
        OFF_CA: tl.constexpr,
        OFF_CRS: tl.constexpr,
        OFF_CAS: tl.constexpr,
        USE_BF16: tl.constexpr = True,
    ):
        """Gathers & unpacks ONLY the `u_len = n_active * COMPRESS_RATIO` active QSA historical tokens."""
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        ptr16_dt: tl.constexpr = tl.pointer_type(tl.bfloat16) if USE_BF16 else tl.pointer_type(tl.float16)

        idx = tl.program_id(0).to(tl.int64)
        g_blk = tl.load(ActiveBlks_ptr + (idx // COMPRESS_RATIO)).to(tl.int64)
        tok_pos = g_blk * COMPRESS_RATIO + (idx % COMPRESS_RATIO)
        valid_tok = (tok_pos >= 0) & (tok_pos < past_len)
        safe_tok = tl.where(valid_tok, tok_pos, 0)

        l_page = safe_tok // PAGE_SIZE
        p_off = safe_tok % PAGE_SIZE
        valid_pt = valid_tok & (l_page < page_table_width)
        phys_page = tl.load(
            BlockTableRow_ptr + tl.minimum(l_page, tl.maximum(page_table_width - 1, 0)),
            mask=valid_pt,
            other=-1,
        ).to(tl.int64)
        valid_page = valid_pt & (phys_page >= 0) & (phys_page < num_cache_blocks)
        safe_page = tl.where(valid_page, phys_page, 0)
        src_row = KVCache_ptr + safe_page * stride_kv_blk + p_off * stride_kv_tok

        offs32 = tl.arange(0, 32).to(tl.int64)
        offs64 = tl.arange(0, 64).to(tl.int64)
        offs128 = tl.arange(0, 128).to(tl.int64)

        if QUANT_ROPE == 0:
            cr_16_ptr = tl.cast(src_row + OFF_CR, ptr16_dt)
            for r0 in range(0, R_DIM, 64):
                o = r0 + offs64
                m = o < R_DIM
                v = tl.load(cr_16_ptr + o, mask=valid_page & m, other=0.0).to(work_dt)
                tl.store(OutRot_ptr + idx * stride_or + o, v, mask=m)
        elif QUANT_ROPE == 1:
            sc_r = tl.load(tl.cast(src_row + OFF_CRS, tl.pointer_type(tl.float16)), mask=valid_page, other=0.0).to(tl.float32)
            for r0 in range(0, R_DIM, 64):
                o = r0 + offs64
                m = o < R_DIM
                u8_r = tl.load(src_row + OFF_CR + o, mask=valid_page & m, other=0)
                v = (_u8_fp8e4m3_to_f32(u8_r) * sc_r).to(work_dt)
                tl.store(OutRot_ptr + idx * stride_or + o, v, mask=m)
        else:
            crs_f16_ptr = tl.cast(src_row + OFF_CRS, tl.pointer_type(tl.float16))
            for g in range(0, R_DIM // 64):
                sg = tl.load(crs_f16_ptr + g, mask=valid_page, other=0.0).to(tl.float32)
                p_u8 = tl.load(src_row + OFF_CR + g * 32 + offs32, mask=valid_page, other=136)
                v_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(work_dt)
                v_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(work_dt)
                tl.store(OutRot_ptr + idx * stride_or + g * 64 + offs32, v_lo)
                tl.store(OutRot_ptr + idx * stride_or + g * 64 + 32 + offs32, v_hi)

        if QUANT_ABS == 0:
            ca_16_ptr = tl.cast(src_row + OFF_CA, ptr16_dt)
            for d0 in range(0, D_ABS, 128):
                o = d0 + offs128
                m = o < D_ABS
                v = tl.load(ca_16_ptr + o, mask=valid_page & m, other=0.0).to(work_dt)
                tl.store(OutAbs_ptr + idx * stride_oa + o, v, mask=m)
        elif QUANT_ABS == 1:
            sc_a = tl.load(tl.cast(src_row + OFF_CAS, tl.pointer_type(tl.float16)), mask=valid_page, other=0.0).to(tl.float32)
            for d0 in range(0, D_ABS, 128):
                o = d0 + offs128
                m = o < D_ABS
                u8_a = tl.load(src_row + OFF_CA + o, mask=valid_page & m, other=0)
                v = (_u8_fp8e4m3_to_f32(u8_a) * sc_a).to(work_dt)
                tl.store(OutAbs_ptr + idx * stride_oa + o, v, mask=m)
        else:
            cas_f16_ptr = tl.cast(src_row + OFF_CAS, tl.pointer_type(tl.float16))
            for g in range(0, D_ABS // 64):
                sg = tl.load(cas_f16_ptr + g, mask=valid_page, other=0.0).to(tl.float32)
                p_u8 = tl.load(src_row + OFF_CA + g * 32 + offs32, mask=valid_page, other=136)
                v_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(work_dt)
                v_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(work_dt)
                tl.store(OutAbs_ptr + idx * stride_oa + g * 64 + offs32, v_lo)
                tl.store(OutAbs_ptr + idx * stride_oa + g * 64 + 32 + offs32, v_hi)

    @triton.jit
    def _solokv_fuse_rope_pack_kh_kernel(
        KrPre_ptr,        # [n_rows, G, D_ROT] work_dt
        Kn_ptr,           # [n_rows, G, D_NOPE] work_dt (strided slice of pf_knv)
        CosSin_ptr,       # [MAX_POS, D_ROT]
        ActiveBlks_ptr,   # [n_active] int32 (used when IS_SPARSE)
        KhOut_ptr,        # [n_rows, G, HD] work_dt
        h0,
        past_len,
        stride_kr_n, stride_kr_g,
        stride_kn_n, stride_kn_g,
        stride_cs_p,
        stride_kh_n, stride_kh_g,
        COMPRESS_RATIO: tl.constexpr,
        G: tl.constexpr,
        D_ROT: tl.constexpr,
        D_HALF: tl.constexpr,
        D_NOPE: tl.constexpr,
        IS_SPARSE: tl.constexpr = False,
        USE_BF16: tl.constexpr = True,
    ):
        """Fuses exact FP32 RoPE rotation + `[K_rot, K_nope]` assembly into `kh_w` in a single pass."""
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        idx = tl.program_id(0).to(tl.int64)
        if IS_SPARSE:
            g_blk = tl.load(ActiveBlks_ptr + (idx // COMPRESS_RATIO)).to(tl.int64)
            tok_pos = g_blk * COMPRESS_RATIO + (idx % COMPRESS_RATIO)
        else:
            tok_pos = h0 + idx
        valid_tok = (tok_pos >= 0) & (tok_pos < past_len)
        safe_pos = tl.where(valid_tok, tok_pos, 0)

        offs_dh = tl.arange(0, D_HALF).to(tl.int64)
        cos_v = tl.load(CosSin_ptr + safe_pos * stride_cs_p + offs_dh, mask=valid_tok, other=1.0).to(tl.float32)
        sin_v = tl.load(CosSin_ptr + safe_pos * stride_cs_p + D_HALF + offs_dh, mask=valid_tok, other=0.0).to(tl.float32)

        for g in tl.static_range(G):
            kr_base = KrPre_ptr + idx * stride_kr_n + g * stride_kr_g
            kh_base = KhOut_ptr + idx * stride_kh_n + g * stride_kh_g
            k1 = tl.load(kr_base + offs_dh, mask=valid_tok, other=0.0).to(tl.float32)
            k2 = tl.load(kr_base + D_HALF + offs_dh, mask=valid_tok, other=0.0).to(tl.float32)
            tl.store(kh_base + offs_dh, (k1 * cos_v - k2 * sin_v).to(work_dt))
            tl.store(kh_base + D_HALF + offs_dh, (k2 * cos_v + k1 * sin_v).to(work_dt))
            if D_NOPE > 0:
                kn_base = Kn_ptr + idx * stride_kn_n + g * stride_kn_g
                offs64 = tl.arange(0, 64).to(tl.int64)
                for n0 in range(0, D_NOPE, 64):
                    on = n0 + offs64
                    mn = on < D_NOPE
                    vn = tl.load(kn_base + on, mask=valid_tok & mn, other=0.0).to(work_dt)
                    tl.store(kh_base + D_ROT + on, vn, mask=mn)

    @triton.jit
    def _solokv_qsa_flash_hd256_step_kernel(
        Qrot_ptr,         # [N, H=16, HD=256] work_dt
        Kcur_ptr,         # [N, G=2, HD=256] work_dt
        Vcur_ptr,         # [N, G=2, HD=256] work_dt
        Khist_ptr,        # [h_len, G=2, HD=256] work_dt (valid when HAS_HIST_WINDOW)
        Vhist_ptr,        # [h_len, G=2, HD=256] work_dt (valid when HAS_HIST_WINDOW)
        BlkMap_ptr,       # [n_hist_blks] int32 global_blk -> compact_blk (used when SPARSE_HIST)
        Gate_ptr,         # [N, H=16, HD=256] work_dt (used when FINAL_STEP)
        SelIdx_ptr,       # [N, BLOCK_TOPK=512] int32
        TokToReq_ptr,     # [N] int32 (used when BATCHED_FRESH)
        QueryStart_ptr,   # [num_reqs + 1] int32 (used when BATCHED_FRESH)
        LogPos_ptr,       # [N] int64 / int32
        M_ptr,            # [Q_SUB, H=16] fp32
        L_ptr,            # [Q_SUB, H=16] fp32
        Acc_ptr,          # [Q_SUB, H=16, HD=256] fp32
        Out_ptr,          # [N, H=16, HD=256] output_dt
        q_row_offset,
        fixed_req_past_len,
        h0,
        h1,
        scale,
        num_tokens,
        num_reqs,
        stride_qr_n, stride_qr_h,
        stride_kc_n, stride_kc_g,
        stride_vc_n, stride_vc_g,
        stride_kh_n, stride_kh_g,
        stride_vh_n, stride_vh_g,
        stride_gt_n, stride_gt_h,
        stride_sel_n,
        stride_m_n,
        stride_acc_n, stride_acc_h,
        stride_out_n, stride_out_h,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        H: tl.constexpr,
        G: tl.constexpr,
        N_REP: tl.constexpr,
        HD: tl.constexpr,
        FIRST_STEP: tl.constexpr,
        HAS_HIST_WINDOW: tl.constexpr,
        FINAL_STEP: tl.constexpr,
        BATCHED_FRESH: tl.constexpr,
        SPARSE_HIST: tl.constexpr = False,
        USE_BF16: tl.constexpr = True,
        BLOCK_N: tl.constexpr = 64,
    ):
        """Fused Online-Softmax Flash-QSA Prefill Kernel in native `HD=256` space (zero HBM score/prob traffic)."""
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16

        local_q = tl.program_id(0).to(tl.int64)
        row = local_q + q_row_offset
        offs_h = tl.arange(0, 16).to(tl.int64)
        offs128_lo = tl.arange(0, 128).to(tl.int64)
        offs128_hi = 128 + tl.arange(0, 128).to(tl.int64)
        mk_h = offs_h < H
        mk_lo = offs128_lo < HD
        mk_hi = offs128_hi < HD

        pos = tl.load(LogPos_ptr + row).to(tl.int32)
        if BATCHED_FRESH:
            req = tl.load(TokToReq_ptr + row).to(tl.int32)
            valid_req = (req >= 0) & (req < num_reqs)
            safe_req = tl.minimum(tl.maximum(req, 0), tl.maximum(num_reqs - 1, 0)).to(tl.int64)
            q_base = tl.load(QueryStart_ptr).to(tl.int32)
            q_start = tl.load(QueryStart_ptr + safe_req).to(tl.int32) - q_base
            req_past_len = pos - (row.to(tl.int32) - q_start)
            valid_count = tl.where(valid_req, _qsa_sel_count_inline(pos, BLOCK_TOPK, COMPRESS_RATIO), 0)
        else:
            q_start = q_row_offset + 0
            req_past_len = fixed_req_past_len + 0
            valid_count = _qsa_sel_count_inline(pos, BLOCK_TOPK, COMPRESS_RATIO)

        q_lo = tl.load(
            Qrot_ptr + row * stride_qr_n + offs_h[:, None] * stride_qr_h + offs128_lo[None, :],
            mask=mk_h[:, None] & mk_lo[None, :],
            other=0.0,
        ).to(work_dt)
        q_hi = tl.load(
            Qrot_ptr + row * stride_qr_n + offs_h[:, None] * stride_qr_h + offs128_hi[None, :],
            mask=mk_h[:, None] & mk_hi[None, :],
            other=0.0,
        ).to(work_dt)

        if FIRST_STEP:
            m_i = tl.full((16,), -1.0e20, dtype=tl.float32)
            l_i = tl.zeros((16,), dtype=tl.float32)
            acc_lo = tl.zeros((16, 128), dtype=tl.float32)
            acc_hi = tl.zeros((16, 128), dtype=tl.float32)
        else:
            m_i = tl.load(M_ptr + local_q * stride_m_n + offs_h, mask=mk_h, other=-1.0e20)
            l_i = tl.load(L_ptr + local_q * stride_m_n + offs_h, mask=mk_h, other=0.0)
            acc_lo = tl.load(
                Acc_ptr + local_q * stride_acc_n + offs_h[:, None] * stride_acc_h + offs128_lo[None, :],
                mask=mk_h[:, None] & mk_lo[None, :],
                other=0.0,
            )
            acc_hi = tl.load(
                Acc_ptr + local_q * stride_acc_n + offs_h[:, None] * stride_acc_h + offs128_hi[None, :],
                mask=mk_h[:, None] & mk_hi[None, :],
                other=0.0,
            )

        n_tiles = tl.cdiv(valid_count, BLOCK_N)
        offs_n = tl.arange(0, BLOCK_N)

        for tile in range(0, n_tiles):
            cols = tile * BLOCK_N + offs_n
            sel_tok = _qsa_sel_tokens_inline(
                SelIdx_ptr + row * stride_sel_n, pos, cols, BLOCK_TOPK, COMPRESS_RATIO
            )
            in_bounds = (cols < valid_count) & (sel_tok >= 0) & (sel_tok <= pos)

            # Part A: Historical window `[h0, h1)` (dense or compact sparse union) from decompressed `(Khist, Vhist)`
            if HAS_HIST_WINDOW:
                act_h = in_bounds & (sel_tok >= h0) & (sel_tok < h1)
                if tl.max(act_h.to(tl.int32), axis=0) > 0:
                    if SPARSE_HIST:
                        safe_sel = tl.where(act_h, sel_tok, 0)
                        g_blk = safe_sel // COMPRESS_RATIO
                        c_blk = tl.maximum(tl.load(BlkMap_ptr + g_blk, mask=act_h, other=0), 0).to(tl.int64)
                        h_idx = c_blk * COMPRESS_RATIO + (safe_sel % COMPRESS_RATIO).to(tl.int64)
                    else:
                        h_idx = tl.where(act_h, sel_tok - h0, 0).to(tl.int64)
                    s_tile = tl.zeros((16, BLOCK_N), dtype=tl.float32)
                    for g in tl.static_range(G):
                        g_mk = (offs_h >= g * N_REP) & (offs_h < (g + 1) * N_REP)
                        qg_lo = tl.where(g_mk[:, None], q_lo, 0.0).to(work_dt)
                        qg_hi = tl.where(g_mk[:, None], q_hi, 0.0).to(work_dt)
                        kh_lo = tl.load(
                            Khist_ptr + h_idx[None, :] * stride_kh_n + g * stride_kh_g + offs128_lo[:, None],
                            mask=mk_lo[:, None] & act_h[None, :],
                            other=0.0,
                        ).to(work_dt)
                        kh_hi = tl.load(
                            Khist_ptr + h_idx[None, :] * stride_kh_n + g * stride_kh_g + offs128_hi[:, None],
                            mask=mk_hi[:, None] & act_h[None, :],
                            other=0.0,
                        ).to(work_dt)
                        s_tile += (tl.dot(qg_lo, kh_lo) + tl.dot(qg_hi, kh_hi)) * scale

                    s_tile = tl.where(act_h[None, :], s_tile, -1.0e20)
                    m_new = tl.maximum(m_i, tl.max(s_tile, axis=1))
                    alpha = tl.where(m_i > -1.0e19, tl.exp(m_i - m_new), 0.0)
                    p = tl.where(act_h[None, :], tl.exp(s_tile - m_new[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc_lo *= alpha[:, None]
                    acc_hi *= alpha[:, None]
                    p_dt = p.to(work_dt)
                    for g in tl.static_range(G):
                        g_mk = (offs_h >= g * N_REP) & (offs_h < (g + 1) * N_REP)
                        pg = tl.where(g_mk[:, None], p_dt, 0.0).to(work_dt)
                        vh_lo = tl.load(
                            Vhist_ptr + h_idx[:, None] * stride_vh_n + g * stride_vh_g + offs128_lo[None, :],
                            mask=act_h[:, None] & mk_lo[None, :],
                            other=0.0,
                        ).to(work_dt)
                        vh_hi = tl.load(
                            Vhist_ptr + h_idx[:, None] * stride_vh_n + g * stride_vh_g + offs128_hi[None, :],
                            mask=act_h[:, None] & mk_hi[None, :],
                            other=0.0,
                        ).to(work_dt)
                        acc_lo += tl.dot(pg, vh_lo)
                        acc_hi += tl.dot(pg, vh_hi)
                    m_i = m_new

            # Part B: Current-chunk exact uncompressed tokens `[req_past_len, pos]`
            if FINAL_STEP:
                act_c = in_bounds & (sel_tok >= req_past_len)
                b_raw = q_start + (sel_tok - req_past_len)
                act_c = act_c & (b_raw >= 0) & (b_raw < num_tokens)
                if tl.max(act_c.to(tl.int32), axis=0) > 0:
                    b_idx = tl.where(act_c, b_raw, 0).to(tl.int64)
                    s_tile = tl.zeros((16, BLOCK_N), dtype=tl.float32)
                    for g in tl.static_range(G):
                        g_mk = (offs_h >= g * N_REP) & (offs_h < (g + 1) * N_REP)
                        qg_lo = tl.where(g_mk[:, None], q_lo, 0.0).to(work_dt)
                        qg_hi = tl.where(g_mk[:, None], q_hi, 0.0).to(work_dt)
                        kc_lo = tl.load(
                            Kcur_ptr + b_idx[None, :] * stride_kc_n + g * stride_kc_g + offs128_lo[:, None],
                            mask=mk_lo[:, None] & act_c[None, :],
                            other=0.0,
                        ).to(work_dt)
                        kc_hi = tl.load(
                            Kcur_ptr + b_idx[None, :] * stride_kc_n + g * stride_kc_g + offs128_hi[:, None],
                            mask=mk_hi[:, None] & act_c[None, :],
                            other=0.0,
                        ).to(work_dt)
                        s_tile += (tl.dot(qg_lo, kc_lo) + tl.dot(qg_hi, kc_hi)) * scale

                    s_tile = tl.where(act_c[None, :], s_tile, -1.0e20)
                    m_new = tl.maximum(m_i, tl.max(s_tile, axis=1))
                    alpha = tl.where(m_i > -1.0e19, tl.exp(m_i - m_new), 0.0)
                    p = tl.where(act_c[None, :], tl.exp(s_tile - m_new[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc_lo *= alpha[:, None]
                    acc_hi *= alpha[:, None]
                    p_dt = p.to(work_dt)
                    for g in tl.static_range(G):
                        g_mk = (offs_h >= g * N_REP) & (offs_h < (g + 1) * N_REP)
                        pg = tl.where(g_mk[:, None], p_dt, 0.0).to(work_dt)
                        vc_lo = tl.load(
                            Vcur_ptr + b_idx[:, None] * stride_vc_n + g * stride_vc_g + offs128_lo[None, :],
                            mask=act_c[:, None] & mk_lo[None, :],
                            other=0.0,
                        ).to(work_dt)
                        vc_hi = tl.load(
                            Vcur_ptr + b_idx[:, None] * stride_vc_n + g * stride_vc_g + offs128_hi[None, :],
                            mask=act_c[:, None] & mk_hi[None, :],
                            other=0.0,
                        ).to(work_dt)
                        acc_lo += tl.dot(pg, vc_lo)
                        acc_hi += tl.dot(pg, vc_hi)
                    m_i = m_new

        if FINAL_STEP:
            inv_l = 1.0 / tl.maximum(l_i, 1.0e-20)
            gt_lo = tl.load(
                Gate_ptr + row * stride_gt_n + offs_h[:, None] * stride_gt_h + offs128_lo[None, :],
                mask=mk_h[:, None] & mk_lo[None, :],
                other=0.0,
            ).to(tl.float32)
            gt_hi = tl.load(
                Gate_ptr + row * stride_gt_n + offs_h[:, None] * stride_gt_h + offs128_hi[None, :],
                mask=mk_h[:, None] & mk_hi[None, :],
                other=0.0,
            ).to(tl.float32)
            o_lo = (acc_lo * inv_l[:, None]) * tl.sigmoid(gt_lo)
            o_hi = (acc_hi * inv_l[:, None]) * tl.sigmoid(gt_hi)
            tl.store(
                Out_ptr + row * stride_out_n + offs_h[:, None] * stride_out_h + offs128_lo[None, :],
                o_lo.to(Out_ptr.dtype.element_ty),
                mask=mk_h[:, None] & mk_lo[None, :],
            )
            tl.store(
                Out_ptr + row * stride_out_n + offs_h[:, None] * stride_out_h + offs128_hi[None, :],
                o_hi.to(Out_ptr.dtype.element_ty),
                mask=mk_h[:, None] & mk_hi[None, :],
            )
        else:
            tl.store(M_ptr + local_q * stride_m_n + offs_h, m_i, mask=mk_h)
            tl.store(L_ptr + local_q * stride_m_n + offs_h, l_i, mask=mk_h)
            tl.store(
                Acc_ptr + local_q * stride_acc_n + offs_h[:, None] * stride_acc_h + offs128_lo[None, :],
                acc_lo,
                mask=mk_h[:, None] & mk_lo[None, :],
            )
            tl.store(
                Acc_ptr + local_q * stride_acc_n + offs_h[:, None] * stride_acc_h + offs128_hi[None, :],
                acc_hi,
                mask=mk_h[:, None] & mk_hi[None, :],
            )

    @triton.jit
    def _solokv_qsa_score_kernel(
        Qrot_ptr,         # [N, H=16, HD=256] work_dt (post-norm, post-RoPE)
        Qlo_ptr,          # [N, H=16, D_ABS or D_ABS//2] work_dt (pre-scaled by 1/sqrt(hd))
        Qhi_ptr,          # [N, H=16, D_ABS//2] work_dt (used when QUANT_ABS == 2)
        Kcur_ptr,         # [N, G=2, HD=256] work_dt (current-step post-norm, post-RoPE)
        D1_ptr,           # [G=2, R_DIM, D_HALF=32] work_dt
        D2_ptr,           # [G=2, R_DIM, D_HALF=32] work_dt
        CosSin_ptr,       # [MAX_POS, D_ROT=64] bf16/fp16/fp32 (first 32 cos, next 32 sin)
        KVCache_ptr,      # [num_blocks, 1, PAGE_SIZE, ROW_BYTES] uint8
        SelIdx_ptr,       # [N, BLOCK_TOPK=512] int32
        BlockTable_ptr,   # [num_reqs, max_pages] int32
        TokToReq_ptr,     # [N] int32
        QueryStart_ptr,   # [num_reqs + 1] int32
        LogPos_ptr,       # [N] int64 / int32
        OutScores_ptr,    # [N_SUB, H=16, W_STRIDE] fp32
        OutSelTok_ptr,    # [N_SUB, W_STRIDE] int32
        row_offset,
        scale,
        num_tokens,
        num_reqs,
        num_cache_blocks,
        page_table_width,
        stride_qr_n, stride_qr_h,
        stride_qt_n, stride_qt_h,
        stride_kc_n, stride_kc_g,
        stride_dg, stride_dr,
        stride_cs_p,
        stride_kv_blk, stride_kv_tok,
        stride_sel_n,
        stride_bt_r,
        stride_sc_n, stride_sc_h,
        stride_st_n,
        PAGE_SIZE: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        W_MAX: tl.constexpr,
        H: tl.constexpr,
        G: tl.constexpr,
        N_REP: tl.constexpr,
        HD: tl.constexpr,
        D_ROT: tl.constexpr,
        D_HALF: tl.constexpr,
        R_DIM: tl.constexpr,
        D_ABS: tl.constexpr,
        QUANT_ROPE: tl.constexpr,
        QUANT_ABS: tl.constexpr,
        OFF_CR: tl.constexpr,
        OFF_CA: tl.constexpr,
        OFF_CRS: tl.constexpr,
        OFF_CAS: tl.constexpr,
        USE_BF16: tl.constexpr = True,
        BLOCK_N: tl.constexpr = 64,
    ):
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        ptr16_dt: tl.constexpr = tl.pointer_type(tl.bfloat16) if USE_BF16 else tl.pointer_type(tl.float16)

        local_row = tl.program_id(0).to(tl.int64)
        row = local_row + row_offset
        tile_id = tl.program_id(1)
        col0 = tile_id * BLOCK_N
        cols = col0 + tl.arange(0, BLOCK_N)
        col_mk = cols < W_MAX

        offs_h = tl.arange(0, 16).to(tl.int64)
        req = tl.load(TokToReq_ptr + row).to(tl.int32)
        valid_req = (req >= 0) & (req < num_reqs)
        safe_req = tl.minimum(tl.maximum(req, 0), tl.maximum(num_reqs - 1, 0)).to(tl.int64)
        pos = tl.load(LogPos_ptr + row).to(tl.int32)
        valid_count = tl.where(valid_req, _qsa_sel_count_inline(pos, BLOCK_TOPK, COMPRESS_RATIO), 0)

        if col0 >= valid_count:
            tl.store(OutSelTok_ptr + local_row * stride_st_n + cols, -1, mask=col_mk)
            tl.store(
                OutScores_ptr + local_row * stride_sc_n + offs_h[:, None] * stride_sc_h + cols[None, :],
                -1.0e20,
                mask=(offs_h[:, None] < H) & col_mk[None, :],
            )
            return

        q_base = tl.load(QueryStart_ptr).to(tl.int32)
        q_start = tl.load(QueryStart_ptr + safe_req).to(tl.int32) - q_base
        req_past_len = pos - (row.to(tl.int32) - q_start)

        sel_tok = _qsa_sel_tokens_inline(
            SelIdx_ptr + row * stride_sel_n, pos, cols, BLOCK_TOPK, COMPRESS_RATIO
        )
        is_valid = col_mk & (cols < valid_count) & (sel_tok >= 0) & (sel_tok <= pos)
        sel_clean = tl.where(is_valid, sel_tok, -1)
        tl.store(OutSelTok_ptr + local_row * stride_st_n + cols, sel_clean, mask=col_mk)

        is_hist = is_valid & (sel_tok < req_past_len)
        is_curr = is_valid & (sel_tok >= req_past_len)
        has_hist = tl.max(is_hist.to(tl.int32), axis=0) > 0
        has_curr = tl.max(is_curr.to(tl.int32), axis=0) > 0

        s_hist = tl.zeros((BLOCK_N, 16), dtype=tl.float32)

        # ---- Branch A: Sealed historical tokens from Paged SoloKV Shared Cache ----
        if has_hist:
            safe_tok = tl.maximum(sel_tok, 0)
            l_page = safe_tok // PAGE_SIZE
            p_off = safe_tok % PAGE_SIZE
            in_pt = is_hist & (l_page < page_table_width)
            phys_page = tl.load(
                BlockTable_ptr + safe_req * stride_bt_r + tl.minimum(l_page, tl.maximum(page_table_width - 1, 0)),
                mask=in_pt,
                other=0,
            ).to(tl.int64)
            valid_page = in_pt & (phys_page >= 0) & (phys_page < num_cache_blocks)
            safe_page = tl.where(valid_page, phys_page, 0)
            row_ptrs = KVCache_ptr + safe_page * stride_kv_blk + p_off.to(tl.int64) * stride_kv_tok

            offs_dh = tl.arange(0, D_HALF).to(tl.int64)
            offs64 = tl.arange(0, 64).to(tl.int64)
            offs32 = tl.arange(0, 32).to(tl.int64)

            cos_t = tl.load(
                CosSin_ptr + safe_tok[:, None].to(tl.int64) * stride_cs_p + offs_dh[None, :],
                mask=valid_page[:, None],
                other=1.0,
            ).to(tl.float32)
            sin_t = tl.load(
                CosSin_ptr + safe_tok[:, None].to(tl.int64) * stride_cs_p + D_HALF + offs_dh[None, :],
                mask=valid_page[:, None],
                other=0.0,
            ).to(tl.float32)

            if QUANT_ROPE == 1:
                cr_sc = tl.load(
                    tl.cast(row_ptrs + OFF_CRS, tl.pointer_type(tl.float16)),
                    mask=valid_page,
                    other=0.0,
                ).to(tl.float32)

            q1_all = tl.load(
                Qrot_ptr + row * stride_qr_n + offs_h[None, :] * stride_qr_h + offs_dh[:, None],
                mask=offs_h[None, :] < H,
                other=0.0,
            ).to(work_dt)
            q2_all = tl.load(
                Qrot_ptr + row * stride_qr_n + offs_h[None, :] * stride_qr_h + D_HALF + offs_dh[:, None],
                mask=offs_h[None, :] < H,
                other=0.0,
            ).to(work_dt)

            for g in tl.static_range(G):
                k1 = tl.zeros((BLOCK_N, D_HALF), dtype=tl.float32)
                k2 = tl.zeros((BLOCK_N, D_HALF), dtype=tl.float32)
                if QUANT_ROPE == 0:
                    for r0 in range(0, R_DIM, 64):
                        or_idx = r0 + offs64
                        mr = or_idx < R_DIM
                        cr_p = tl.cast(row_ptrs[:, None] + OFF_CR, ptr16_dt) + or_idx[None, :]
                        c_r = tl.load(cr_p, mask=valid_page[:, None] & mr[None, :], other=0.0).to(work_dt)
                        dp = g * stride_dg + or_idx[:, None] * stride_dr + offs_dh[None, :]
                        k1 += tl.dot(c_r, tl.load(D1_ptr + dp, mask=mr[:, None], other=0.0).to(work_dt))
                        k2 += tl.dot(c_r, tl.load(D2_ptr + dp, mask=mr[:, None], other=0.0).to(work_dt))
                elif QUANT_ROPE == 1:
                    for r0 in range(0, R_DIM, 64):
                        or_idx = r0 + offs64
                        mr = or_idx < R_DIM
                        u8_r = tl.load(row_ptrs[:, None] + OFF_CR + or_idx[None, :], mask=valid_page[:, None] & mr[None, :], other=0)
                        c_r = _u8_fp8e4m3_to_f32(u8_r).to(work_dt)
                        dp = g * stride_dg + or_idx[:, None] * stride_dr + offs_dh[None, :]
                        k1 += tl.dot(c_r, tl.load(D1_ptr + dp, mask=mr[:, None], other=0.0).to(work_dt))
                        k2 += tl.dot(c_r, tl.load(D2_ptr + dp, mask=mr[:, None], other=0.0).to(work_dt))
                    k1 *= cr_sc[:, None]
                    k2 *= cr_sc[:, None]
                else:
                    crs_base = tl.cast(row_ptrs + OFF_CRS, tl.pointer_type(tl.float16))
                    for r0 in range(0, R_DIM, 64):
                        grp = r0 // 64
                        p_u8 = tl.load(row_ptrs[:, None] + OFF_CR + grp * 32 + offs32[None, :], mask=valid_page[:, None], other=136)
                        sg = tl.load(crs_base + grp, mask=valid_page, other=0.0).to(tl.float32)[:, None]
                        c_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(work_dt)
                        c_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(work_dt)
                        d_lo = g * stride_dg + (r0 + offs32[:, None]) * stride_dr + offs_dh[None, :]
                        d_hi = g * stride_dg + (r0 + 32 + offs32[:, None]) * stride_dr + offs_dh[None, :]
                        k1 += tl.dot(c_lo, tl.load(D1_ptr + d_lo).to(work_dt)) + tl.dot(c_hi, tl.load(D1_ptr + d_hi).to(work_dt))
                        k2 += tl.dot(c_lo, tl.load(D2_ptr + d_lo).to(work_dt)) + tl.dot(c_hi, tl.load(D2_ptr + d_hi).to(work_dt))

                kr1 = (k1 * cos_t - k2 * sin_t).to(work_dt)
                kr2 = (k2 * cos_t + k1 * sin_t).to(work_dt)
                g_mask = (offs_h >= g * N_REP) & (offs_h < (g + 1) * N_REP)
                q1_g = tl.where(g_mask[None, :], q1_all, 0.0).to(work_dt)
                q2_g = tl.where(g_mask[None, :], q2_all, 0.0).to(work_dt)
                s_hist += (tl.dot(kr1, q1_g) + tl.dot(kr2, q2_g)) * scale

            # Absorbed NoPE contribution: C_abs @ Q_tilde.T
            offs128 = tl.arange(0, 128).to(tl.int64)
            offs4 = tl.arange(0, 4).to(tl.int64)
            if QUANT_ABS == 2:
                D_HALF_ABS: tl.constexpr = D_ABS // 2
                N_GRP_ABS: tl.constexpr = D_ABS // 64
                qlo_base = Qlo_ptr + local_row * stride_qt_n + offs_h[None, :] * stride_qt_h
                qhi_base = Qhi_ptr + local_row * stride_qt_n + offs_h[None, :] * stride_qt_h
                cas_base = tl.cast(row_ptrs[:, None] + OFF_CAS, tl.pointer_type(tl.float16))
                for p0 in range(0, D_HALF_ABS, 128):
                    op = p0 + offs128
                    mp = op < D_HALF_ABS
                    g_offs = (p0 // 32) + offs4
                    mg = g_offs < N_GRP_ABS
                    sg4 = tl.load(cas_base + g_offs[None, :], mask=valid_page[:, None] & mg[None, :], other=0.0).to(tl.float32)
                    sg = tl.reshape(tl.broadcast_to(sg4[:, :, None], (BLOCK_N, 4, 32)), (BLOCK_N, 128))
                    p_u8 = tl.load(row_ptrs[:, None] + OFF_CA + op[None, :], mask=valid_page[:, None] & mp[None, :], other=136)
                    c_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(work_dt)
                    c_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(work_dt)
                    s_hist += tl.dot(c_lo, tl.load(qlo_base + op[:, None], mask=mp[:, None] & (offs_h[None, :] < H), other=0.0).to(work_dt))
                    s_hist += tl.dot(c_hi, tl.load(qhi_base + op[:, None], mask=mp[:, None] & (offs_h[None, :] < H), other=0.0).to(work_dt))
            elif QUANT_ABS == 1:
                qt_base = Qlo_ptr + local_row * stride_qt_n + offs_h[None, :] * stride_qt_h
                ca_sc = tl.load(tl.cast(row_ptrs + OFF_CAS, tl.pointer_type(tl.float16)), mask=valid_page, other=0.0).to(tl.float32)
                s_abs = tl.zeros((BLOCK_N, 16), dtype=tl.float32)
                for d0 in range(0, D_ABS, 128):
                    od = d0 + offs128
                    md = od < D_ABS
                    u8_a = tl.load(row_ptrs[:, None] + OFF_CA + od[None, :], mask=valid_page[:, None] & md[None, :], other=0)
                    c_a = _u8_fp8e4m3_to_f32(u8_a).to(work_dt)
                    q_a = tl.load(qt_base + od[:, None], mask=md[:, None] & (offs_h[None, :] < H), other=0.0).to(work_dt)
                    s_abs += tl.dot(c_a, q_a)
                s_hist += s_abs * ca_sc[:, None]
            else:
                qt_base = Qlo_ptr + local_row * stride_qt_n + offs_h[None, :] * stride_qt_h
                ca_16_base = tl.cast(row_ptrs[:, None] + OFF_CA, ptr16_dt)
                for d0 in range(0, D_ABS, 128):
                    od = d0 + offs128
                    md = od < D_ABS
                    c_a = tl.load(ca_16_base + od[None, :], mask=valid_page[:, None] & md[None, :], other=0.0).to(work_dt)
                    q_a = tl.load(qt_base + od[:, None], mask=md[:, None] & (offs_h[None, :] < H), other=0.0).to(work_dt)
                    s_hist += tl.dot(c_a, q_a)

        # ---- Branch B: In-flight current-step tokens (exact uncompressed K_cur) ----
        s_curr = tl.zeros((BLOCK_N, 16), dtype=tl.float32)
        if has_curr:
            b_idx = q_start + (sel_tok - req_past_len)
            valid_b = is_curr & (b_idx >= 0) & (b_idx < num_tokens)
            safe_b = tl.where(valid_b, b_idx, 0).to(tl.int64)
            offs64 = tl.arange(0, 64).to(tl.int64)
            for d0 in range(0, HD, 64):
                od = d0 + offs64
                q_blk = tl.load(
                    Qrot_ptr + row * stride_qr_n + offs_h[None, :] * stride_qr_h + od[:, None],
                    mask=offs_h[None, :] < H,
                    other=0.0,
                ).to(work_dt)
                for g in tl.static_range(G):
                    k_blk = tl.load(
                        Kcur_ptr + safe_b[:, None] * stride_kc_n + g * stride_kc_g + od[None, :],
                        mask=valid_b[:, None],
                        other=0.0,
                    ).to(work_dt)
                    g_mask = (offs_h >= g * N_REP) & (offs_h < (g + 1) * N_REP)
                    q_g = tl.where(g_mask[None, :], q_blk, 0.0).to(work_dt)
                    s_curr += tl.dot(k_blk, q_g) * scale

        s_final = tl.where(is_curr[:, None], s_curr, tl.where(is_hist[:, None], s_hist, -1.0e20))
        tl.store(
            OutScores_ptr + local_row * stride_sc_n + offs_h[:, None] * stride_sc_h + cols[None, :],
            tl.trans(s_final),
            mask=(offs_h[:, None] < H) & col_mk[None, :],
        )

    @triton.jit
    def _solokv_qsa_softmax_kernel(
        Scores_ptr,       # [N_SUB, H, W_STRIDE] fp32
        Probs_ptr,        # [N_SUB, H, W_STRIDE] work_dt
        TokToReq_ptr,     # [N] int32
        LogPos_ptr,       # [N] int64 / int32
        row_offset,
        num_reqs,
        stride_sn, stride_sh,
        stride_pn, stride_ph,
        H: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        W_MAX: tl.constexpr,
        USE_BF16: tl.constexpr = True,
        BLOCK_W: tl.constexpr = 4096,
    ):
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        pid = tl.program_id(0).to(tl.int64)
        local_row = pid // H
        row = local_row + row_offset
        h = pid % H
        req = tl.load(TokToReq_ptr + row).to(tl.int32)
        pos = tl.load(LogPos_ptr + row).to(tl.int32)
        valid_count = tl.where((req >= 0) & (req < num_reqs), _qsa_sel_count_inline(pos, BLOCK_TOPK, COMPRESS_RATIO), 0)

        offs = tl.arange(0, BLOCK_W)
        mk_w = offs < W_MAX
        mk_v = offs < valid_count
        s = tl.load(Scores_ptr + local_row * stride_sn + h * stride_sh + offs, mask=mk_w, other=-1.0e20)
        s = tl.where(mk_v & (s > -1.0e19), s, -1.0e20)
        m = tl.max(s, axis=0)
        has_any = m > -1.0e19
        e = tl.where(mk_v & has_any, tl.exp(s - m), 0.0)
        denom = tl.maximum(tl.sum(e, axis=0), 1.0e-20)
        p = (e / denom).to(work_dt)
        tl.store(Probs_ptr + local_row * stride_pn + h * stride_ph + offs, p, mask=mk_w)

    @triton.jit
    def _solokv_qsa_pv_hist_kernel(
        Probs_ptr,        # [N, H=16, W_STRIDE] work_dt
        SelTok_ptr,       # [N, W_STRIDE] int32
        KVCache_ptr,      # [num_blocks, 1, PAGE_SIZE, ROW_BYTES] uint8
        BlockTable_ptr,   # [num_reqs, max_pages] int32
        TokToReq_ptr,     # [N] int32
        QueryStart_ptr,   # [num_reqs + 1] int32
        LogPos_ptr,       # [N] int64 / int32
        OutLo_ptr,        # [N_SUB, NUM_SPLITS, H=16, D_ABS or D_ABS//2] fp32
        OutHi_ptr,        # [N_SUB, NUM_SPLITS, H=16, D_ABS//2] fp32
        row_offset,
        num_reqs,
        num_cache_blocks,
        page_table_width,
        stride_pn, stride_ph,
        stride_st_n,
        stride_kv_blk, stride_kv_tok,
        stride_bt_r,
        stride_on, stride_os, stride_oh,
        PAGE_SIZE: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        H: tl.constexpr,
        D_ABS: tl.constexpr,
        QUANT_ABS: tl.constexpr,
        OFF_CA: tl.constexpr,
        OFF_CAS: tl.constexpr,
        USE_BF16: tl.constexpr = True,
        NUM_SPLITS: tl.constexpr = 4,
        BLOCK_N: tl.constexpr = 64,
    ):
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        ptr16_dt: tl.constexpr = tl.pointer_type(tl.bfloat16) if USE_BF16 else tl.pointer_type(tl.float16)

        local_row = tl.program_id(0).to(tl.int64)
        row = local_row + row_offset
        pid_ds = tl.program_id(1)
        pid_d = pid_ds // NUM_SPLITS
        split_id = pid_ds % NUM_SPLITS

        offs_h = tl.arange(0, 16).to(tl.int64)
        offs128 = tl.arange(0, 128).to(tl.int64)

        req = tl.load(TokToReq_ptr + row).to(tl.int32)
        valid_req = (req >= 0) & (req < num_reqs)
        safe_req = tl.minimum(tl.maximum(req, 0), tl.maximum(num_reqs - 1, 0)).to(tl.int64)
        pos = tl.load(LogPos_ptr + row).to(tl.int32)
        valid_count = tl.where(valid_req, _qsa_sel_count_inline(pos, BLOCK_TOPK, COMPRESS_RATIO), 0)

        q_base = tl.load(QueryStart_ptr).to(tl.int32)
        q_start = tl.load(QueryStart_ptr + safe_req).to(tl.int32) - q_base
        req_past_len = pos - (row.to(tl.int32) - q_start)

        n_tiles = tl.cdiv(valid_count, BLOCK_N)
        offs_n = tl.arange(0, BLOCK_N)

        if QUANT_ABS == 2:
            D_HALF_ABS: tl.constexpr = D_ABS // 2
            N_GRP_ABS: tl.constexpr = D_ABS // 64
            p0 = pid_d * 128
            op = p0 + offs128
            mp = op < D_HALF_ABS
            g_offs = (p0 // 32) + tl.arange(0, 4).to(tl.int64)
            mg = g_offs < N_GRP_ABS
            acc_lo = tl.zeros((16, 128), dtype=tl.float32)
            acc_hi = tl.zeros((16, 128), dtype=tl.float32)

            if req_past_len > 0:
                for tile in range(split_id, n_tiles, NUM_SPLITS):
                    cols = tile * BLOCK_N + offs_n
                    sel_tok = tl.load(SelTok_ptr + local_row * stride_st_n + cols, mask=cols < valid_count, other=-1)
                    is_hist = (cols < valid_count) & (sel_tok >= 0) & (sel_tok < req_past_len)
                    if tl.max(is_hist.to(tl.int32), axis=0) > 0:
                        safe_tok = tl.maximum(sel_tok, 0)
                        l_page = safe_tok // PAGE_SIZE
                        p_off = safe_tok % PAGE_SIZE
                        in_pt = is_hist & (l_page < page_table_width)
                        phys_page = tl.load(
                            BlockTable_ptr + safe_req * stride_bt_r + tl.minimum(l_page, tl.maximum(page_table_width - 1, 0)),
                            mask=in_pt,
                            other=0,
                        ).to(tl.int64)
                        valid_page = in_pt & (phys_page >= 0) & (phys_page < num_cache_blocks)
                        safe_page = tl.where(valid_page, phys_page, 0)
                        row_ptrs = KVCache_ptr + safe_page * stride_kv_blk + p_off.to(tl.int64) * stride_kv_tok

                        p = tl.load(
                            Probs_ptr + local_row * stride_pn + offs_h[:, None] * stride_ph + cols[None, :],
                            mask=(offs_h[:, None] < H) & valid_page[None, :],
                            other=0.0,
                        ).to(work_dt)
                        cas_base = tl.cast(row_ptrs[:, None] + OFF_CAS, tl.pointer_type(tl.float16))
                        sg4 = tl.load(cas_base + g_offs[None, :], mask=valid_page[:, None] & mg[None, :], other=0.0).to(tl.float32)
                        sg = tl.reshape(tl.broadcast_to(sg4[:, :, None], (BLOCK_N, 4, 32)), (BLOCK_N, 128))
                        p_u8 = tl.load(row_ptrs[:, None] + OFF_CA + op[None, :], mask=valid_page[:, None] & mp[None, :], other=136)
                        c_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(work_dt)
                        c_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(work_dt)
                        acc_lo += tl.dot(p, c_lo)
                        acc_hi += tl.dot(p, c_hi)

            o_base = local_row * stride_on + split_id * stride_os + offs_h[:, None] * stride_oh + op[None, :]
            tl.store(OutLo_ptr + o_base, acc_lo, mask=(offs_h[:, None] < H) & mp[None, :])
            tl.store(OutHi_ptr + o_base, acc_hi, mask=(offs_h[:, None] < H) & mp[None, :])
        else:
            d0 = pid_d * 128
            od = d0 + offs128
            md = od < D_ABS
            acc = tl.zeros((16, 128), dtype=tl.float32)

            if req_past_len > 0:
                for tile in range(split_id, n_tiles, NUM_SPLITS):
                    cols = tile * BLOCK_N + offs_n
                    sel_tok = tl.load(SelTok_ptr + local_row * stride_st_n + cols, mask=cols < valid_count, other=-1)
                    is_hist = (cols < valid_count) & (sel_tok >= 0) & (sel_tok < req_past_len)
                    if tl.max(is_hist.to(tl.int32), axis=0) > 0:
                        safe_tok = tl.maximum(sel_tok, 0)
                        l_page = safe_tok // PAGE_SIZE
                        p_off = safe_tok % PAGE_SIZE
                        in_pt = is_hist & (l_page < page_table_width)
                        phys_page = tl.load(
                            BlockTable_ptr + safe_req * stride_bt_r + tl.minimum(l_page, tl.maximum(page_table_width - 1, 0)),
                            mask=in_pt,
                            other=0,
                        ).to(tl.int64)
                        valid_page = in_pt & (phys_page >= 0) & (phys_page < num_cache_blocks)
                        safe_page = tl.where(valid_page, phys_page, 0)
                        row_ptrs = KVCache_ptr + safe_page * stride_kv_blk + p_off.to(tl.int64) * stride_kv_tok

                        p = tl.load(
                            Probs_ptr + local_row * stride_pn + offs_h[:, None] * stride_ph + cols[None, :],
                            mask=(offs_h[:, None] < H) & valid_page[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        if QUANT_ABS == 1:
                            sc = tl.load(tl.cast(row_ptrs + OFF_CAS, tl.pointer_type(tl.float16)), mask=valid_page, other=0.0).to(tl.float32)
                            p_dt = (p * sc[None, :]).to(work_dt)
                            u8_a = tl.load(row_ptrs[:, None] + OFF_CA + od[None, :], mask=valid_page[:, None] & md[None, :], other=0)
                            c_a = _u8_fp8e4m3_to_f32(u8_a).to(work_dt)
                        else:
                            p_dt = p.to(work_dt)
                            ca_p = tl.cast(row_ptrs[:, None] + OFF_CA, ptr16_dt) + od[None, :]
                            c_a = tl.load(ca_p, mask=valid_page[:, None] & md[None, :], other=0.0).to(work_dt)
                        acc += tl.dot(p_dt, c_a)

            o_base = local_row * stride_on + split_id * stride_os + offs_h[:, None] * stride_oh + od[None, :]
            tl.store(OutLo_ptr + o_base, acc, mask=(offs_h[:, None] < H) & md[None, :])

    @triton.jit
    def _solokv_qsa_pv_curr_kernel(
        Probs_ptr,        # [N_SUB, H=16, W_STRIDE] work_dt
        SelTok_ptr,       # [N_SUB, W_STRIDE] int32
        Vcur_ptr,         # [N, G=2, HD=256] work_dt
        TokToReq_ptr,     # [N] int32
        QueryStart_ptr,   # [num_reqs + 1] int32
        LogPos_ptr,       # [N] int64 / int32
        OutCurr_ptr,      # [N, H=16, HD=256] work_dt
        row_offset,
        num_tokens,
        num_reqs,
        stride_pn, stride_ph,
        stride_st_n,
        stride_vc_n, stride_vc_g,
        stride_on, stride_oh,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        H: tl.constexpr,
        G: tl.constexpr,
        N_REP: tl.constexpr,
        HD: tl.constexpr,
        USE_BF16: tl.constexpr = True,
        BLOCK_N: tl.constexpr = 64,
    ):
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        local_row = tl.program_id(0).to(tl.int64)
        row = local_row + row_offset
        pid_hd = tl.program_id(1)  # 0 or 1 (128 channels each of HD=256)
        d0 = pid_hd * 128
        offs128 = d0 + tl.arange(0, 128).to(tl.int64)
        md = offs128 < HD
        offs_h = tl.arange(0, 16).to(tl.int64)

        req = tl.load(TokToReq_ptr + row).to(tl.int32)
        valid_req = (req >= 0) & (req < num_reqs)
        safe_req = tl.minimum(tl.maximum(req, 0), tl.maximum(num_reqs - 1, 0)).to(tl.int64)
        pos = tl.load(LogPos_ptr + row).to(tl.int32)
        valid_count = tl.where(valid_req, _qsa_sel_count_inline(pos, BLOCK_TOPK, COMPRESS_RATIO), 0)

        q_base = tl.load(QueryStart_ptr).to(tl.int32)
        q_start = tl.load(QueryStart_ptr + safe_req).to(tl.int32) - q_base
        row_in_req = row.to(tl.int32) - q_start
        req_past_len = pos - row_in_req

        acc = tl.zeros((16, 128), dtype=tl.float32)

        n_tiles = tl.cdiv(valid_count, BLOCK_N)
        offs_n = tl.arange(0, BLOCK_N)
        for tile in range(0, n_tiles):
            cols = tile * BLOCK_N + offs_n
            sel_tok = tl.load(SelTok_ptr + local_row * stride_st_n + cols, mask=cols < valid_count, other=-1)
            is_curr = (cols < valid_count) & (sel_tok >= req_past_len) & (sel_tok <= pos)
            if tl.max(is_curr.to(tl.int32), axis=0) > 0:
                b_idx = q_start + (sel_tok - req_past_len)
                valid_b = is_curr & (b_idx >= 0) & (b_idx < num_tokens)
                safe_b = tl.where(valid_b, b_idx, 0).to(tl.int64)
                p = tl.load(
                    Probs_ptr + local_row * stride_pn + offs_h[:, None] * stride_ph + cols[None, :],
                    mask=(offs_h[:, None] < H) & valid_b[None, :],
                    other=0.0,
                ).to(work_dt)
                for g in tl.static_range(G):
                    v_blk = tl.load(
                        Vcur_ptr + safe_b[:, None] * stride_vc_n + g * stride_vc_g + offs128[None, :],
                        mask=valid_b[:, None] & md[None, :],
                        other=0.0,
                    ).to(work_dt)
                    g_mask = (offs_h >= g * N_REP) & (offs_h < (g + 1) * N_REP)
                    p_g = tl.where(g_mask[:, None], p, 0.0).to(work_dt)
                    acc += tl.dot(p_g, v_blk)

        tl.store(
            OutCurr_ptr + row * stride_on + offs_h[:, None] * stride_oh + offs128[None, :],
            acc.to(work_dt),
            mask=(offs_h[:, None] < H) & md[None, :],
        )

    @triton.jit
    def _solokv_qsa_pv_curr_gate_kernel(
        Probs_ptr,        # [N_SUB, H=16, W_STRIDE] work_dt
        SelTok_ptr,       # [N_SUB, W_STRIDE] int32
        Vcur_ptr,         # [N, G=2, HD=256] work_dt
        AoHist_ptr,       # [N_SUB, H=16, HD=256] work_dt
        Gate_ptr,         # [N, H=16, HD=256] work_dt
        TokToReq_ptr,     # [N] int32
        QueryStart_ptr,   # [num_reqs + 1] int32
        LogPos_ptr,       # [N] int64 / int32
        Output_ptr,       # [N, H=16, HD=256] work_dt
        row_offset,
        num_tokens,
        num_reqs,
        stride_pn, stride_ph,
        stride_st_n,
        stride_vc_n, stride_vc_g,
        stride_ahn, stride_ahh,
        stride_gn, stride_gh,
        stride_on, stride_oh,
        BLOCK_TOPK: tl.constexpr,
        COMPRESS_RATIO: tl.constexpr,
        H: tl.constexpr,
        G: tl.constexpr,
        N_REP: tl.constexpr,
        HD: tl.constexpr,
        USE_BF16: tl.constexpr = True,
        BLOCK_N: tl.constexpr = 64,
    ):
        work_dt: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        local_row = tl.program_id(0).to(tl.int64)
        row = local_row + row_offset
        pid_hd = tl.program_id(1)  # 0 or 1 (128 channels each of HD=256)
        d0 = pid_hd * 128
        offs128 = d0 + tl.arange(0, 128).to(tl.int64)
        md = offs128 < HD
        offs_h = tl.arange(0, 16).to(tl.int64)

        req = tl.load(TokToReq_ptr + row).to(tl.int32)
        valid_req = (req >= 0) & (req < num_reqs)
        safe_req = tl.minimum(tl.maximum(req, 0), tl.maximum(num_reqs - 1, 0)).to(tl.int64)
        pos = tl.load(LogPos_ptr + row).to(tl.int32)
        valid_count = tl.where(valid_req, _qsa_sel_count_inline(pos, BLOCK_TOPK, COMPRESS_RATIO), 0)

        q_base = tl.load(QueryStart_ptr).to(tl.int32)
        q_start = tl.load(QueryStart_ptr + safe_req).to(tl.int32) - q_base
        row_in_req = row.to(tl.int32) - q_start
        req_past_len = pos - row_in_req

        acc = tl.zeros((16, 128), dtype=tl.float32)

        n_tiles = tl.cdiv(valid_count, BLOCK_N)
        offs_n = tl.arange(0, BLOCK_N)
        for tile in range(0, n_tiles):
            cols = tile * BLOCK_N + offs_n
            sel_tok = tl.load(SelTok_ptr + local_row * stride_st_n + cols, mask=cols < valid_count, other=-1)
            is_curr = (cols < valid_count) & (sel_tok >= req_past_len) & (sel_tok <= pos)
            if tl.max(is_curr.to(tl.int32), axis=0) > 0:
                b_idx = q_start + (sel_tok - req_past_len)
                valid_b = is_curr & (b_idx >= 0) & (b_idx < num_tokens)
                safe_b = tl.where(valid_b, b_idx, 0).to(tl.int64)
                p = tl.load(
                    Probs_ptr + local_row * stride_pn + offs_h[:, None] * stride_ph + cols[None, :],
                    mask=(offs_h[:, None] < H) & valid_b[None, :],
                    other=0.0,
                ).to(work_dt)
                for g in tl.static_range(G):
                    v_blk = tl.load(
                        Vcur_ptr + safe_b[:, None] * stride_vc_n + g * stride_vc_g + offs128[None, :],
                        mask=valid_b[:, None] & md[None, :],
                        other=0.0,
                    ).to(work_dt)
                    g_mask = (offs_h >= g * N_REP) & (offs_h < (g + 1) * N_REP)
                    p_g = tl.where(g_mask[:, None], p, 0.0).to(work_dt)
                    acc += tl.dot(p_g, v_blk)

        m_out = (offs_h[:, None] < H) & md[None, :]
        ao_h = tl.load(
            AoHist_ptr + local_row * stride_ahn + offs_h[:, None] * stride_ahh + offs128[None, :],
            mask=m_out,
            other=0.0,
        ).to(tl.float32)
        gate = tl.load(
            Gate_ptr + row * stride_gn + offs_h[:, None] * stride_gh + offs128[None, :],
            mask=m_out,
            other=0.0,
        ).to(tl.float32)
        out_f32 = (acc + ao_h) * tl.sigmoid(gate)
        tl.store(
            Output_ptr + row * stride_on + offs_h[:, None] * stride_oh + offs128[None, :],
            out_f32.to(work_dt),
            mask=m_out,
        )


# ==============================================================================
# 2. Shared Runtime State & Persistent Static Workspace (CUDA-Graph Safe)
# ==============================================================================

def _carve_view(pool: torch.Tensor, byte_offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    elem_sz = torch.empty((), dtype=dtype).element_size()
    numel = 1
    for s in shape:
        numel *= int(s)
    aligned_off = _round_up(byte_offset, 256)
    end_off = aligned_off + numel * elem_sz
    view = pool[aligned_off:end_off].view(dtype).view(shape)
    return view, end_off


class SoloKVvLLMRuntime:
    """Holds prepacked SoloKV projection matrices & static reusable scratch buffers across all 10 QSA layers."""

    def __init__(
        self,
        codec: SoloKVCodec,
        max_tokens: int,
        w_max: int = 2052,
        device: torch.device | None = None,
        hist_chunk: int = 16384,
        force_fp16: bool = False,
    ):
        self.codec = codec
        self.layout = SoloKVPagedLayout.from_codec(codec)
        self.max_tokens = max(256, int(max_tokens))
        self.w_max = int(w_max)
        self.w_stride = _round_up(self.w_max, 64)
        self.hist_chunk = int(hist_chunk)
        self.dev = device or torch.device("cuda", torch.cuda.current_device())
        cc = torch.cuda.get_device_capability(self.dev) if self.dev.type == "cuda" else (9, 0)
        self.use_bf16 = (cc[0] >= 8) and (not force_fp16) and (os.environ.get("SOLOKV_FORCE_FP16", "0") != "1")
        self.native_fp8 = (cc >= (8, 9)) and (os.environ.get("SOLOKV_FORCE_SW_FP8", "0") != "1")
        self.dt = torch.bfloat16 if self.use_bf16 else torch.float16
        self.dual_path_prefill = os.environ.get("SOLOKV_DISABLE_DUAL_PATH", "0") != "1"
        self.fast_decode = os.environ.get("SOLOKV_FAST_DECODE", "1") != "0"
        self._step_plan: dict[str, Any] | None = None

        L = codec.L_fa
        G = codec.G
        hd = codec.hd
        d_rot = codec.d_rot
        d_nope = codec.d_nope
        d_half = d_rot // 2
        r_dim = codec.block_rope_dims
        d_abs = codec.d_abs
        scale = 1.0 / math.sqrt(hd)

        self.ek_r_l: list[torch.Tensor] = []
        self.ekv_abs_l: list[torch.Tensor] = []
        self.d1_l: list[torch.Tensor] = []
        self.d2_l: list[torch.Tensor] = []
        self.dn_scaled_l: list[torch.Tensor] = []
        self.dv_t_l: list[torch.Tensor] = []
        self.dk_rope_sc_l: list[torch.Tensor] = []
        self.d_knope_v_l: list[torch.Tensor] = []

        for l in range(L):
            k_sc = torch.exp(codec.far_k_log_scale[l].clamp(-1.5, 1.5)).float()
            self.ek_r_l.append(codec.E_k_rope[l].to(device=self.dev, dtype=self.dt).contiguous())
            ekv = torch.cat([codec.E_k_nope[l], codec.E_v[l]], dim=1).to(device=self.dev, dtype=self.dt).contiguous()
            self.ekv_abs_l.append(ekv)
            dkn_sc_unscaled = codec.D_k_nope[l].float().view(G, d_nope, d_abs) * k_sc.view(G, 1, 1)
            dn_sc = (dkn_sc_unscaled * scale).to(device=self.dev, dtype=self.dt).contiguous()
            self.dn_scaled_l.append(dn_sc)

            dkr_sc = codec.D_k_rope[l].float().view(G, d_rot, r_dim) * k_sc.view(G, 1, 1)
            dkr_g_r_d = dkr_sc.transpose(1, 2).to(device=self.dev, dtype=self.dt).contiguous()
            self.d1_l.append(dkr_g_r_d[:, :, :d_half].contiguous())
            self.d2_l.append(dkr_g_r_d[:, :, d_half:].contiguous())
            self.dv_t_l.append(codec.D_v[l].view(G, hd, d_abs).transpose(1, 2).to(device=self.dev, dtype=self.dt).contiguous())

            # Dual-path prefill fused reconstruction matrices (`c_rot -> K_rot`, `c_abs -> [K_nope; V]`)
            self.dk_rope_sc_l.append(dkr_sc.reshape(G * d_rot, r_dim).to(device=self.dev, dtype=self.dt).contiguous())
            dknv = torch.cat([dkn_sc_unscaled.reshape(G * d_nope, d_abs), codec.D_v[l].float()], dim=0)
            self.d_knope_v_l.append(dknv.to(device=self.dev, dtype=self.dt).contiguous())

        # Persistent static workspaces:
        # Both Absorbed Decode views and Dual-Path Prefill views alias one shared static byte pool
        # so Dual-Path Prefill adds ZERO extra GPU VRAM (`0` bytes) beyond the ~344 MB static workspace.
        self.num_splits_pv = 4
        self.chunk_m = 512
        M = self.max_tokens
        C = self.chunk_m
        HC = self.hist_chunk
        H = 16

        self.stage_r = torch.zeros((M, r_dim), dtype=self.dt, device=self.dev)
        self.stage_a = torch.zeros((M, d_abs), dtype=self.dt, device=self.dev)
        self.ao_curr = torch.empty((M, H, hd), dtype=self.dt, device=self.dev)

        pv_d = (d_abs // 2) if self.layout.qid_abs == 2 else d_abs
        dec_bytes = (
            _round_up(C * H * self.w_stride * 4, 256)
            + _round_up(C * H * self.w_stride * 2, 256)
            + _round_up(C * self.w_stride * 4, 256)
            + _round_up(C * self.num_splits_pv * H * pv_d * 4, 256) * (2 if self.layout.qid_abs == 2 else 1)
            + 2048
        )
        pf_bytes = (
            _round_up(HC * r_dim * 2, 256)
            + _round_up(HC * d_abs * 2, 256)
            + _round_up(HC * G * (d_nope + hd) * 2, 256)
            + _round_up(HC * G * hd * 2, 256) * 2
            + _round_up(M * H * 4, 256) * 2
            + _round_up(M * H * hd * 4, 256)
            + _round_up(65536 * 4, 256)
            + 2048
        )
        self._scratch_pool = torch.empty((max(dec_bytes, pf_bytes),), dtype=torch.uint8, device=self.dev)

        # Carve Absorbed Decode views
        off = 0
        self.scores_buf, off = _carve_view(self._scratch_pool, off, (C, H, self.w_stride), torch.float32)
        self.probs_buf, off = _carve_view(self._scratch_pool, off, (C, H, self.w_stride), self.dt)
        self.seltok_buf, off = _carve_view(self._scratch_pool, off, (C, self.w_stride), torch.int32)
        if self.layout.qid_abs == 2:
            self.pv_lo, off = _carve_view(self._scratch_pool, off, (C, self.num_splits_pv, H, d_abs // 2), torch.float32)
            self.pv_hi, off = _carve_view(self._scratch_pool, off, (C, self.num_splits_pv, H, d_abs // 2), torch.float32)
        else:
            self.pv_lo, off = _carve_view(self._scratch_pool, off, (C, self.num_splits_pv, H, d_abs), torch.float32)
            self.pv_hi = self.pv_lo

        # Carve Dual-Path Prefill views from the exact same static pool
        poff = 0
        self.pf_c_rot, poff = _carve_view(self._scratch_pool, poff, (HC, r_dim), self.dt)
        self.pf_c_abs, poff = _carve_view(self._scratch_pool, poff, (HC, d_abs), self.dt)
        self.pf_knv, poff = _carve_view(self._scratch_pool, poff, (HC, G * (d_nope + hd)), self.dt)
        self.pf_k_hist, poff = _carve_view(self._scratch_pool, poff, (HC, G, hd), self.dt)
        self.pf_v_hist, poff = _carve_view(self._scratch_pool, poff, (HC, G, hd), self.dt)
        self.pf_m, poff = _carve_view(self._scratch_pool, poff, (M, H), torch.float32)
        self.pf_l, poff = _carve_view(self._scratch_pool, poff, (M, H), torch.float32)
        self.pf_acc, poff = _carve_view(self._scratch_pool, poff, (M, H, hd), torch.float32)
        self.pf_blk_map, poff = _carve_view(self._scratch_pool, poff, (65536,), torch.int32)

    def ensure_capacity(self, n_toks: int) -> None:
        if n_toks <= self.max_tokens:
            return
        self.__init__(
            self.codec,
            max_tokens=max(n_toks, self.max_tokens * 2),
            w_max=self.w_max,
            device=self.dev,
            hist_chunk=self.hist_chunk,
            force_fp16=(not self.use_bf16),
        )


# ==============================================================================
# 3. Non-Invasive vLLM V1 Hook Installer (`enable_solokv_vllm` + Env Plugin)
# ==============================================================================

_ACTIVE_STATE: dict[str, Any] = {
    "installed": False,
    "codec": None,
    "layout": None,
    "runtime": None,
    "leader_layer_name": None,
    "explicit": False,
    "candidates": None,
    "active_for": None,
}


def download_hub_solokv_file(repo_id: str, tier: str = "fp8") -> Path | None:
    """Downloads a single `solokv_<tier>.safetensors` (~33–65 MB) from ModelScope or Hugging Face into `~/.solokv/models/`."""
    rid = str(repo_id).strip()
    if "/" not in rid or rid.startswith(("/", ".", "~")) or (len(rid) > 1 and rid[1] == ":"):
        return None
    parts = [s for s in rid.split("/") if s]
    if len(parts) != 2:
        return None

    org, name = parts
    dst_dir = DEFAULT_MODELS_DIR / name
    dst_dir.mkdir(parents=True, exist_ok=True)
    fname = f"solokv_{tier.lower()}.safetensors"
    candidates = [fname, f"solokv_caches/{fname}"]
    prefer_ms = (org.lower() == "myagentgpt") or (os.environ.get("SOLOKV_HUB", "").lower() == "modelscope")
    is_official_solokv_pack = ("-solokv-" in name.lower()) and (org.lower() in ("solokv", "myagentgpt"))
    ms_rid = f"MyagentGPT/{name}" if (is_official_solokv_pack and org.lower() == "solokv") else rid
    hf_rid = f"solokv/{name}" if (is_official_solokv_pack and org.lower() == "myagentgpt") else rid

    def _try_ms() -> Path | None:
        try:
            from modelscope.hub.file_download import model_file_download
        except ImportError:
            return None
        for rel in candidates:
            try:
                fp = model_file_download(model_id=ms_rid, file_path=rel, local_dir=str(dst_dir))
                if fp and Path(fp).exists():
                    return Path(fp)
            except Exception:
                continue
        return None

    def _try_hf() -> Path | None:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            return None
        for rel in candidates:
            try:
                fp = hf_hub_download(repo_id=hf_rid, filename=rel, local_dir=str(dst_dir))
                if fp and Path(fp).exists():
                    return Path(fp)
            except Exception:
                continue
        return None

    print(f"[SoloKV] Resolving `{fname}` from `{rid}` -> {dst_dir} ...", flush=True)
    found = (_try_ms() or _try_hf()) if prefer_ms else (_try_hf() or _try_ms())
    return found


def resolve_solokv_safetensors(cache_dir_or_file: str | Path, tier: str = "fp8") -> Path:
    raw = str(cache_dir_or_file).strip()
    p = Path(raw).expanduser()
    if p.is_file():
        return p

    fname = f"solokv_{tier.lower()}.safetensors"
    repo_tail = raw.split("/")[-1]
    search_roots = [p, p / "solokv_caches", DEFAULT_MODELS_DIR / repo_tail, DEFAULT_MODELS_DIR / repo_tail / "solokv_caches"]
    for sub in search_roots:
        cand = sub / fname
        if cand.exists():
            return cand

    dl = download_hub_solokv_file(raw, tier=tier)
    if dl is not None and dl.exists():
        return dl
    raise FileNotFoundError(
        f"Could not find `{fname}` locally under `{p}` or `{DEFAULT_MODELS_DIR / repo_tail}`, "
        f"nor download it from `{raw}`."
    )


def enable_solokv_vllm(
    cache_dir_or_file: str | Path,
    tier: str = "fp8",
    in_process_v1: bool = True,
) -> SoloKVPagedLayout:
    """Activates SoloKV Shared Paged KV Cache inside vLLM 0.36+ (`Qwen4ExpQSAAttention`).

    Sets environment variables so spawned vLLM worker subprocesses (if multiprocessing is active)
    also auto-install the exact same SoloKV shared-KV backend via `activate_from_env()`.
    """
    st_path = resolve_solokv_safetensors(cache_dir_or_file, tier=tier)
    os.environ["SOLOKV_VLLM_ENABLE"] = "1"
    os.environ["SOLOKV_VLLM_SAFETENSORS"] = str(st_path.resolve())
    os.environ["SOLOKV_VLLM_TIER"] = str(tier).lower()
    if in_process_v1:
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    codec = SoloKVCodec.from_safetensors(st_path)
    layout = SoloKVPagedLayout.from_codec(codec)
    _ACTIVE_STATE["codec"] = codec
    _ACTIVE_STATE["layout"] = layout
    _ACTIVE_STATE["explicit"] = True

    if not _ACTIVE_STATE["installed"]:
        if not ADAPTERS.install_all():
            v_ver = getattr(sys.modules.get("vllm"), "__version__", "not installed")
            raise RuntimeError(
                f"[SoloKV-vLLM] Failed to import Qwen4 QSA modules from vLLM (detected vLLM={v_ver}; "
                f"verified compatible with `vllm==0.36.0`)."
            )
        _ACTIVE_STATE["installed"] = True

    print(
        f"[SoloKV-vLLM] Enabled Shared Paged KV ({tier.upper()}): "
        f"{codec.L_fa} layers -> 1 shared KV cache | aligned_row={layout.row_bytes} B/tok "
        f"(vs {codec.baseline_bytes_per_token():,} B/tok {codec.L_fa}-layer BF16)",
        flush=True,
    )
    return layout


def _get_or_create_runtime(vllm_config: Any, device: torch.device) -> SoloKVvLLMRuntime:
    rt: SoloKVvLLMRuntime | None = _ACTIVE_STATE.get("runtime")
    max_toks = int(getattr(vllm_config.scheduler_config, "max_num_batched_tokens", 8192))
    tcfg = vllm_config.model_config.hf_text_config
    w_max = int(tcfg.indexer_budget) + int(tcfg.indexer_compress_ratio) - 1
    vllm_dt = getattr(vllm_config.model_config, "dtype", None)
    force_fp16 = (vllm_dt == torch.float16) or (str(vllm_dt).lower() in ("float16", "half", "torch.float16"))
    if rt is None or rt.dev != device:
        rt = SoloKVvLLMRuntime(
            _ACTIVE_STATE["codec"], max_tokens=max_toks, w_max=w_max, device=device, force_fp16=force_fp16
        )
        _ACTIVE_STATE["runtime"] = rt
    else:
        rt.ensure_capacity(max_toks)
    return rt


# ==============================================================================
# 4. Zero-Env Auto-Activation: Adapter Registry, Cache Discovery, Fingerprint & Auto Tier
# ==============================================================================

SOLOKV_FORMAT = "solokv_v2"
CACHE_GLOB = "solokv_caches/*.safetensors"
CACHE_PATTERNS: tuple[str, ...] = ("solokv_caches/*.safetensors", "solokv_*.safetensors")


def _log(msg: str) -> None:
    print(f"[SoloKV-vLLM] {msg}", flush=True)


@dataclass
class VLLMAdapter:
    """One vLLM architecture family SoloKV can patch (e.g. Qwen4 QSA)."""

    name: str
    architectures: tuple[str, ...]
    model_types: tuple[str, ...]
    install: Callable[[], bool]
    installed: bool = False

    def matches(self, model_config: Any) -> bool:
        archs: list[str] = []
        arch = getattr(model_config, "architecture", None)
        if isinstance(arch, str) and arch:
            archs.append(arch)
        hf_cfg = getattr(model_config, "hf_config", None)
        archs.extend(str(a) for a in (getattr(model_config, "architectures", None) or getattr(hf_cfg, "architectures", None) or []))
        if any(a in self.architectures for a in archs):
            return True
        mtypes = {str(getattr(hf_cfg, "model_type", "") or "").lower()}
        mtypes.add(str(getattr(getattr(model_config, "hf_text_config", None), "model_type", "") or "").lower())
        return bool(mtypes & set(self.model_types))


class VLLMAdapterRegistry:
    """Architecture dispatch for the vLLM plugin. New families register an adapter instead of editing hooks."""

    def __init__(self) -> None:
        self._adapters: list[VLLMAdapter] = []

    def register(self, adapter: VLLMAdapter) -> VLLMAdapter:
        self._adapters = [a for a in self._adapters if a.name != adapter.name] + [adapter]
        return adapter

    def names(self) -> list[str]:
        return [a.name for a in self._adapters]

    def match(self, model_config: Any) -> VLLMAdapter | None:
        for a in self._adapters:
            try:
                if a.matches(model_config):
                    return a
            except Exception:
                continue
        return None

    def install_all(self) -> list[str]:
        """Installs every adapter whose vLLM modules import cleanly. Never raises."""
        done: list[str] = []
        for a in self._adapters:
            if not a.installed:
                try:
                    a.installed = bool(a.install())
                except Exception as exc:  # pragma: no cover - depends on the vLLM build
                    if os.environ.get("SOLOKV_DEBUG") == "1":
                        _log(f"adapter `{a.name}` not installed: {exc}")
                    a.installed = False
            if a.installed:
                done.append(a.name)
        return done


def _read_solokv_header(path: str | Path) -> dict[str, str] | None:
    """Reads only the safetensors header metadata; returns it when `format == solokv_v2`."""
    meta: dict[str, str] | None = None
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
    except Exception:
        try:
            import json as _json
            import struct

            with open(path, "rb") as fp:
                n = struct.unpack("<Q", fp.read(8))[0]
                if n > 100 * 1024 * 1024:
                    return None
                meta = dict((_json.loads(fp.read(n)) or {}).get("__metadata__") or {})
        except Exception:
            return None
    if not meta or meta.get("format") != SOLOKV_FORMAT:
        return None
    return meta


def _use_modelscope_for_repo(rid: str = "") -> bool:
    if os.environ.get("VLLM_USE_MODELSCOPE", "").lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("SOLOKV_HUB", "").lower() in ("ms", "modelscope"):
        return True
    return rid.strip().lower().startswith("myagentgpt/")


def _hub_reachable(timeout: float = 2.0, use_ms: bool | None = None) -> bool:
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("SOLOKV_OFFLINE") == "1":
        return False
    if use_ms is None:
        use_ms = _use_modelscope_for_repo()
    endpoint = os.environ.get("MODELSCOPE_DOMAIN", "https://modelscope.cn") if use_ms else os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    if "://" not in endpoint:
        endpoint = "https://" + endpoint
    u = urlparse(endpoint)
    try:
        with socket.create_connection((u.hostname or "huggingface.co", u.port or 443), timeout=timeout):
            return True
    except OSError:
        return False


def _hub_fetch_caches(repo: str, revision: str | None = None, errors: list[str] | None = None) -> Path | None:
    """Fetches only SoloKV `.safetensors` files of a hub repo (HF or ModelScope)."""
    rid = str(repo).strip()
    if rid.count("/") != 1 or rid.startswith(("/", ".", "~")) or (len(rid) > 1 and rid[1] == ":"):
        return None
    use_ms = _use_modelscope_for_repo(rid)
    online = _hub_reachable(use_ms=use_ms)
    patterns = list(CACHE_PATTERNS)
    if use_ms:
        try:
            import inspect as _inspect
            from modelscope import snapshot_download as ms_snapshot

            params = _inspect.signature(ms_snapshot).parameters
            kw: dict[str, Any] = {"revision": revision or None}
            if "allow_patterns" in params:
                kw["allow_patterns"] = patterns
            elif "allow_file_pattern" in params:
                kw["allow_file_pattern"] = patterns
            if "local_files_only" in params:
                kw["local_files_only"] = not online
            root = ms_snapshot(rid, **kw)
            return Path(root) if root else None
        except Exception as exc:
            if errors is not None:
                errors.append(f"modelscope `{rid}`: {exc}")
            return None
    try:
        from huggingface_hub import snapshot_download

        root = snapshot_download(rid, revision=revision or None, allow_patterns=patterns, local_files_only=not online)
        return Path(root) if root else None
    except Exception as exc:
        if errors is not None:
            errors.append(f"huggingface `{rid}`: {exc}")
        return None


def _cache_files_under(root: str | Path) -> list[Path]:
    p = Path(str(root)).expanduser()
    if p.is_file():
        return [p]
    if not p.is_dir():
        return []
    out = sorted(p.glob("*.safetensors"))
    if (p / "solokv_caches").is_dir():
        out += sorted((p / "solokv_caches").glob("*.safetensors"))
    return out


def _discover(model_config: Any, errors: list[str] | None = None) -> dict[str, tuple[str, dict[str, str]]]:
    """Finds SoloKV tier files for a model: `{tier: (path, header_meta)}`. Reads headers only.

    Search order: `SOLOKV_CACHES` env, `hf_config.solokv_caches` (set via `--hf-overrides`),
    `<local model>/solokv_caches/`, then a hub snapshot limited to `solokv_caches/*.safetensors`.
    """
    hf_cfg = getattr(model_config, "hf_config", None)
    override = getattr(hf_cfg, "solokv_caches", None)
    if override is None and isinstance(getattr(hf_cfg, "solokv_config", None), dict):
        override = hf_cfg.solokv_config.get("caches")
    model = str(getattr(model_config, "model", "") or "")
    revision = getattr(model_config, "revision", None)

    roots: list[str | Path] = []
    for src in (os.environ.get("SOLOKV_CACHES"), override):
        if src:
            roots.append(src)
    if model and Path(model).expanduser().is_dir():
        mdir = Path(model).expanduser()
        cdir = mdir / "solokv_caches"
        for rf in sorted(mdir.glob("solokv_*.safetensors")):
            if _read_solokv_header(rf) is None:
                continue
            try:
                cdir.mkdir(exist_ok=True)
                import shutil as _shutil

                _shutil.move(str(rf), str(cdir / rf.name))
                _log(
                    f"Moved root-level {rf.name} into {cdir}/ so vLLM's weight loader does not treat it as a backbone shard "
                    "(delete solokv_caches/ anytime to restore vanilla vLLM)."
                )
            except OSError as exc:
                raise RuntimeError(
                    f"[SoloKV-vLLM] Found SoloKV projection file `{rf}` directly in the model root directory ({exc}). "
                    f"Move `solokv_*.safetensors` into `{cdir}/` (or keep it outside the model directory and pass `SOLOKV_CACHES=/path/to/file.safetensors`) "
                    "so vLLM does not attempt to load it as a backbone weight shard."
                ) from exc
        roots.append(cdir)

    files: list[Path] = []
    for r in roots:
        local = _cache_files_under(r)
        if not local and isinstance(r, str) and r.count("/") == 1 and not Path(r).expanduser().exists():
            fetched = _hub_fetch_caches(r, errors=errors)
            local = _cache_files_under(fetched) if fetched else []
        files.extend(local)
    if not files and model and not Path(model).expanduser().exists():
        fetched = _hub_fetch_caches(model, revision, errors=errors)
        files.extend(_cache_files_under(fetched) if fetched else [])

    found: dict[str, tuple[str, dict[str, str]]] = {}
    for f in files:
        meta = _read_solokv_header(f)
        if meta is None:
            continue
        tier = str(meta.get("tier", "")).lower() or f.stem.replace("solokv_", "")
        found.setdefault(tier, (str(f), meta))
    return found


def _expected_fingerprint(tcfg: Any) -> dict[str, int | None]:
    def _get(name: str, default: Any = None) -> Any:
        if isinstance(tcfg, Mapping):
            return tcfg.get(name, default)
        return getattr(tcfg, name, default)

    layer_types = list(_get("layer_types") or [])
    L_fa = sum(1 for lt in layer_types if lt in ("indexed_attention", "full_attention")) if layer_types else None
    G = _get("num_key_value_heads")
    hd = _get("head_dim")
    if hd is None and _get("hidden_size") and _get("num_attention_heads"):
        hd = int(_get("hidden_size")) // int(_get("num_attention_heads"))
    prf = _get("partial_rotary_factor")
    if prf is None:
        for key in ("rope_parameters", "rope_scaling"):
            rp = _get(key)
            if isinstance(rp, Mapping) and rp.get("partial_rotary_factor") is not None:
                prf = rp["partial_rotary_factor"]
                break
    d_rot = int(round(int(hd) * float(prf if prf is not None else 1.0))) if hd is not None else None
    return {
        "L_fa": L_fa,
        "G": int(G) if G is not None else None,
        "hd": int(hd) if hd is not None else None,
        "d_rot": d_rot,
    }


def _fingerprint_ok(meta: Mapping[str, Any], tcfg: Any) -> tuple[bool, str]:
    """Checks `L_fa`, `G`, `hd` and `d_rot` of a `solokv_v2` header against the model's text config."""
    exp = _expected_fingerprint(tcfg)
    bad: list[str] = []
    for key, want in exp.items():
        try:
            got = int(meta.get(key))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            bad.append(f"{key}=missing")
            continue
        if want is None or got != want:
            bad.append(f"{key}={got} (model {want})")
    return (not bad), ", ".join(bad)


def _tier_rows(cands: Mapping[str, tuple[str, Mapping[str, str]]]) -> dict[str, int]:
    rows: dict[str, int] = {}
    for tier, (_, meta) in cands.items():
        try:
            rows[tier] = SoloKVPagedLayout.from_meta(meta).row_bytes
        except Exception:
            continue
    return rows


def _estimate_kv_avail_bytes(vllm_config: Any) -> float | None:
    """`min(util * real_total, cap) - reserved - act - graph` at spec time (after weights are loaded)."""
    if not torch.cuda.is_available():
        return None
    try:
        _free_b, real_total_b = torch.cuda.mem_get_info()
    except Exception:
        return None
    cache_cfg = getattr(vllm_config, "cache_config", None)
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    util = float(getattr(cache_cfg, "gpu_memory_utilization", 0.9) or 0.9)
    budget_b = util * float(real_total_b)
    cap = os.environ.get("SOLOKV_VRAM_CAP_GIB")
    if cap:
        try:
            budget_b = min(budget_b, float(cap) * solokv_plan.GiB)
        except ValueError:
            pass
    reserved = float(torch.cuda.memory_reserved())
    sc = getattr(getattr(model_cfg, "hf_config", None), "solokv_config", None)
    w_est = float(sc.get("gpu_weight_gib", 0.0)) * solokv_plan.GiB if isinstance(sc, dict) else 0.0
    if w_est <= 0.0 and model_cfg is not None:
        try:
            m_ref = str(getattr(model_cfg, "model", "") or "")
            if m_ref:
                minfo = solokv_plan.load_model_info(m_ref)
                if minfo.gpu_weight_gib:
                    w_est = float(minfo.gpu_weight_gib) * solokv_plan.GiB
        except Exception:
            pass
    if reserved < 0.5 * w_est:
        reserved = w_est  # spec computed before weight load: use the measured checkpoint weight size
    if getattr(model_cfg, "enforce_eager", False):
        act, graph = solokv_plan.ACTIVATION_GIB["eager"], 0.0
    elif int(getattr(sched_cfg, "max_num_seqs", 256) or 256) <= 16:
        act, graph = solokv_plan.ACTIVATION_GIB["lean"], solokv_plan.GRAPH_GIB["lean"]
    else:
        act, graph = solokv_plan.ACTIVATION_GIB["full"], solokv_plan.GRAPH_GIB["full"]
    return budget_b - reserved - (act + graph) * solokv_plan.GiB


def _solokv_active(vllm_config: Any) -> bool:
    """True when the served model is a registered architecture with matching SoloKV caches. Cached per process."""
    if vllm_config is None or os.environ.get("SOLOKV_DISABLE") == "1":
        return False
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return False
    key = (str(getattr(model_cfg, "model", "")), str(getattr(model_cfg, "revision", "")))
    cached = _ACTIVE_STATE.get("active_for")
    if cached is not None and cached[0] == key:
        return bool(cached[1])

    hf_cfg = getattr(model_cfg, "hf_config", None)
    expects_solokv = bool(getattr(hf_cfg, "solokv_config", None) or getattr(hf_cfg, "solokv_caches", None) or os.environ.get("SOLOKV_CACHES"))
    active = False
    disc_errors: list[str] = []
    adapter = ADAPTERS.match(model_cfg)
    if adapter is not None:
        tcfg = getattr(model_cfg, "hf_text_config", None) or hf_cfg
        if _ACTIVE_STATE.get("explicit") and _ACTIVE_STATE.get("codec") is not None:
            c: SoloKVCodec = _ACTIVE_STATE["codec"]
            meta = {"L_fa": c.L_fa, "G": c.G, "hd": c.hd, "d_rot": c.d_rot}
            ok, why = _fingerprint_ok(meta, tcfg)
            if not ok:
                _log(f"cache fingerprint mismatch ({why}); running plain vLLM.")
            active = ok
        else:
            cands = _discover(model_cfg, errors=disc_errors)
            if cands:
                first_meta = next(iter(cands.values()))[1]
                ok, why = _fingerprint_ok(first_meta, tcfg)
                if ok:
                    _ACTIVE_STATE["candidates"] = cands
                    active = True
                else:
                    _log(f"cache fingerprint mismatch ({why}); running plain vLLM.")
            elif expects_solokv:
                cause = "; ".join(disc_errors) if disc_errors else "no `solokv_v2` .safetensors files found"
                msg = (
                    f"[SoloKV-vLLM] Model `{key[0]}` declares SoloKV caches (`solokv_config`/`solokv_caches`), "
                    f"but cache discovery failed ({cause}). Set `SOLOKV_CACHES=/path/to/solokv_caches`, "
                    f"or `SOLOKV_ALLOW_PLAIN=1` to run plain vLLM without SoloKV."
                )
                if os.environ.get("SOLOKV_ALLOW_PLAIN") == "1":
                    _log(f"{cause}; SOLOKV_ALLOW_PLAIN=1 set, running plain vLLM.")
                else:
                    raise RuntimeError(msg)
            elif disc_errors:
                _log(f"cache lookup skipped ({'; '.join(disc_errors)}); running plain vLLM.")
    elif expects_solokv:
        mtype = getattr(getattr(model_cfg, "hf_text_config", None), "model_type", None) or getattr(hf_cfg, "model_type", None) or "unknown"
        _log(
            f"WARNING: SoloKV caches specified for unverified vLLM architecture `{mtype}` "
            f"(currently wired paged adapters: {ADAPTERS.names()}); falling back to standard multi-layer KV."
        )
    _ACTIVE_STATE["active_for"] = (key, active)
    return active


def _resolve_layout(vllm_config: Any) -> SoloKVPagedLayout | None:
    """Decides the tier (once) and loads only the chosen `.safetensors` file."""
    layout: SoloKVPagedLayout | None = _ACTIVE_STATE.get("layout")
    if not _solokv_active(vllm_config):
        return None
    if layout is not None:
        return layout
    cands: dict[str, tuple[str, dict[str, str]]] = _ACTIVE_STATE.get("candidates") or {}
    if not cands:
        return None
    rows = _tier_rows(cands)
    model_cfg = vllm_config.model_config
    max_len = int(getattr(model_cfg, "max_model_len", 0) or solokv_plan.DEFAULT_MAX_LEN)
    forced = None
    try:
        forced = solokv_plan.normalize_tier(os.environ.get("SOLOKV_TIER"))
    except ValueError as exc:
        _log(f"ignoring SOLOKV_TIER: {exc}")
    avail = None
    if forced and forced in cands:
        tier, how = forced, "SOLOKV_TIER"
    else:
        if forced:
            _log(f"SOLOKV_TIER={forced} has no cache file (have {sorted(cands)}); choosing automatically.")
        avail = _estimate_kv_avail_bytes(vllm_config)
        if avail is None:
            tier = next((t for t in solokv_plan.AUTO_TIER_ORDER if t in rows), min(rows, key=lambda t: rows[t]))
        else:
            tier = solokv_plan.pick_tier(avail, max_len, rows)
        how = "auto"
    path, _meta = cands[tier]
    codec = SoloKVCodec.from_safetensors(path)
    layout = SoloKVPagedLayout.from_codec(codec)
    _ACTIVE_STATE["codec"] = codec
    _ACTIVE_STATE["layout"] = layout
    avail_s = "n/a" if avail is None else f"{avail / solokv_plan.GiB:.2f} GiB"
    _log(
        f"{how} tier={tier} row={layout.row_bytes} B/tok max_len={max_len:,} kv_avail={avail_s} "
        f"tiers={sorted(cands)} file={Path(path).name}"
    )
    return layout


def _install_vllm_patches() -> bool:
    try:
        import vllm  # noqa: F401
        import vllm.model_executor.warmup.qwen4_exp_qsa_warmup as qsa_warmup_mod
        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401 - resolve package circular import order
        import vllm.models.qwen4_exp.nvidia.qsa as qsa_mod
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
        from vllm.config import get_current_vllm_config_or_none
        from vllm.forward_context import get_forward_context
        from vllm.utils.math_utils import cdiv
        from vllm.v1.attention.backend import AttentionBackend
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode, SparseCacheRole
    except ImportError as exc:
        if os.environ.get("SOLOKV_DEBUG") == "1" or os.environ.get("SOLOKV_CACHES") or os.environ.get("SOLOKV_TIER"):
            v_ver = getattr(sys.modules.get("vllm"), "__version__", "not installed")
            _log(f"Qwen4 QSA modules unavailable in vLLM={v_ver} (verified with `vllm==0.36.0`): {exc}")
        return False

    # 0. On Blackwell (`sm_100+`, e.g. RTX 5090 / 5080 / RTX PRO 6000), prefer Triton WNA16 MoE over Marlin WNA16
    # to avoid vLLM 0.36's sm_120 Marlin WNA16 workspace crash on 4-bit AWQ-W4A16 checkpoints (keeps Marlin on sm_80..90).
    # Applied only while SoloKV is active for the served model; other models keep vLLM's default backend order.
    try:
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 10:
            import vllm.model_executor.layers.fused_moe.oracle.int_wna16 as _wna16_mod

            if not getattr(_wna16_mod, "_solokv_sm100_patched", False):
                _orig_wna16_prio = _wna16_mod._get_priority_backends

                def _solokv_wna16_prio() -> list[Any]:
                    backends = _orig_wna16_prio()
                    if not _solokv_active(get_current_vllm_config_or_none()):
                        return backends
                    return [
                        b
                        for b in backends
                        if b not in (_wna16_mod.WNA16MoEBackend.MARLIN, _wna16_mod.WNA16MoEBackend.BATCHED_MARLIN)
                    ]

                _wna16_mod._get_priority_backends = _solokv_wna16_prio
                _wna16_mod._solokv_sm100_patched = True  # type: ignore[attr-defined]
    except Exception:
        pass

    # 1. Patch hybrid Mamba+Attention 1-token page size calculation in AttentionBackend.customize_spec
    # so `cache_config.block_size` and `cache_config.mamba_page_size_padded` match `layout.row_bytes` to the byte.
    # vLLM decouples block size from row size (e.g. 1,792-token INT4 / 3,648-token 40x blocks), so no clamp is needed.
    def _effective_spec_row_bytes(layout_obj: SoloKVPagedLayout, cache_cfg: Any) -> int:
        return layout_obj.row_bytes

    orig_attn_backend_customize = AttentionBackend.customize_spec

    @classmethod  # type: ignore[misc]
    def _patched_base_customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        cfg = get_current_vllm_config_or_none()
        layout: SoloKVPagedLayout | None = _resolve_layout(cfg) if cfg is not None else None
        if layout is not None:
            if spec.state_content_bytes is None and spec.cache_role != SparseCacheRole.INDEXER:
                eff_bytes = _effective_spec_row_bytes(layout, getattr(cfg, "cache_config", None))
                return replace(
                    spec,
                    num_kv_heads=1,
                    num_head_slots=1,
                    dtype=torch.uint8,
                    kv_quant_mode=KVQuantMode.CUSTOM,
                    state_content_bytes=eff_bytes,
                )
        return orig_attn_backend_customize.__func__(cls, spec)  # type: ignore[attr-defined]

    AttentionBackend.customize_spec = _patched_base_customize_spec  # type: ignore[assignment]

    # 2. Patch QSA warmup so it skips standard 2-head K/V warmup when SoloKV byte-packed single-slot is bound
    orig_warmup = qsa_warmup_mod.qwen4_exp_qsa_triton_warmup

    def _patched_qsa_warmup(worker: Any) -> None:
        if _resolve_layout(getattr(worker, "vllm_config", None)) is None:
            return orig_warmup(worker)
        # Warm up the QSA Indexer MQA decode & gvr_2 top-k kernels.
        qsa_idx_mod = qsa_mod
        indexer = None
        for layer in worker.get_model().modules():
            if isinstance(layer, qsa_idx_mod.QSAIndexer):
                indexer = layer
                break
        if indexer is None:
            return
        runner = worker.model_runner

        def block_table_for(prefix: str) -> torch.Tensor:
            gid = next(
                i for i, grp in enumerate(runner.kv_cache_config.kv_cache_groups)
                if prefix in grp.layer_names
            )
            return runner.block_tables.input_block_tables[gid]

        from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
            qsa_prefill_logits_width,
            use_gvr2_topk,
            warmup_gvr2_topk,
            warmup_qsa_mqa_paged_decode,
        )

        k_cache = indexer.compressed_key_cache.kv_cache
        if k_cache.numel():
            warmup_qsa_mqa_paged_decode(
                k_cache,
                block_table_for(indexer.compressed_key_cache.prefix),
                num_heads=indexer.index_n_heads,
                head_dim=indexer.index_head_dim,
                max_decode_query_len=runner.decode_query_len,
                max_num_reqs=runner.max_num_reqs,
                max_num_batched_tokens=runner.max_num_tokens,
            )
            decode_w = block_table_for(indexer.compressed_key_cache.prefix).shape[1] * k_cache.shape[1]
            prefill_w = qsa_prefill_logits_width(
                worker.vllm_config.model_config.max_model_len,
                indexer.compress_ratio,
                decode_w,
            )
            if use_gvr2_topk(indexer.topk_backend, indexer.block_topk, prefill_w):
                warmup_gvr2_topk(
                    indexer.topk_backend,
                    indexer.block_topk,
                    decode_width=decode_w,
                    max_decode_rows=runner.max_num_reqs * runner.decode_query_len,
                    prefill_width=prefill_w,
                )

    qsa_warmup_mod.qwen4_exp_qsa_triton_warmup = _patched_qsa_warmup

    # 3. Patch `Qwen4ExpQSAAttention` to bind all 10 layers -> 1 shared SoloKV paged slot & run SoloKV QSA kernels
    QSACls = qsa_mod.Qwen4ExpQSAAttention
    orig_qsa_init = QSACls.__init__
    orig_get_kv_cfg = QSACls.get_kv_cache_config
    orig_qsa_fwd = QSACls.forward

    def _patched_qsa_init(self: Any, *, vllm_config: Any, config: Any, layer_id: int, **kwargs: Any) -> None:
        orig_qsa_init(self, vllm_config=vllm_config, config=config, layer_id=layer_id, **kwargs)
        if not _solokv_active(vllm_config):
            self._solokv_enabled = False
            return

        # Exclude MTP draft layer (`layer_id >= config.num_hidden_layers`) from target SoloKV slot.
        fa_layer_ids = [
            i for i, lt in enumerate(config.layer_types)
            if lt in ("indexed_attention", "full_attention")
        ]
        if layer_id not in fa_layer_ids:
            self._solokv_enabled = False
            return

        # Header metadata only: the tier file itself is loaded later, at spec time (`_resolve_layout`).
        codec_obj: SoloKVCodec | None = _ACTIVE_STATE.get("codec")
        if codec_obj is not None:
            d_rot_chk = int(codec_obj.d_rot)
        else:
            cands = _ACTIVE_STATE.get("candidates") or {}
            d_rot_chk = int(next(iter(cands.values()))[1]["d_rot"]) if cands else 0
        d_half_chk = d_rot_chk // 2
        if self.num_heads != 16 or self.head_dim != 256 or d_half_chk < 16 or (d_half_chk & (d_half_chk - 1)) != 0:
            raise NotImplementedError(
                f"[SoloKV-vLLM] Fused QSA Triton kernels currently require num_heads=16, head_dim=256, "
                f"and power-of-2 d_rot>=32 (got num_heads={self.num_heads}, head_dim={self.head_dim}, d_rot={d_rot_chk})."
            )

        self._solokv_enabled = True
        self._solokv_vllm_config = vllm_config
        pos_idx = fa_layer_ids.index(layer_id)
        self._solokv_pos_idx = pos_idx
        self._solokv_is_last_fa = (pos_idx == len(fa_layer_ids) - 1)
        # Disable fused main-KV write inside QSAIndexer so QSAIndexer only updates its own compressed index keys
        self.use_fused_qsa_prepare = False
        # Disable FlashInfer dense-KV workspace sizing since SoloKV uses compact split-score buffers
        self.flashinfer_qsa_supported = False
        vllm_config.cache_config.kv_sharing_fast_prefill = False

        if pos_idx == 0:
            _ACTIVE_STATE["leader_layer_name"] = self.layer_name
            self.kv_sharing_target_layer_name = None
        else:
            leader_name = _ACTIVE_STATE.get("leader_layer_name")
            assert leader_name is not None, f"Leader layer 0 must initialize before pos_idx={pos_idx}"
            self.kv_sharing_target_layer_name = leader_name

    def _patched_get_kv_cache_config(self: Any, vllm_config: Any) -> Any:
        if not getattr(self, "_solokv_enabled", False):
            return orig_get_kv_cfg(self, vllm_config)
        layout = _resolve_layout(vllm_config)
        if layout is None:
            return orig_get_kv_cfg(self, vllm_config)
        eff_bytes = _effective_spec_row_bytes(layout, getattr(vllm_config, "cache_config", None))
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=eff_bytes // 2,
            head_size_v=eff_bytes - (eff_bytes // 2),
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.CUSTOM,
            num_head_slots=1,
            state_content_bytes=eff_bytes,
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=self.indexer.output_width,
            is_index_group_leader=True,
        )
        return FullAttentionManager.layer_config(spec)

    @eager_break_during_capture
    def _run_solokv_qsa(
        self: Any,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        q_pre: torch.Tensor,
        k_pre: torch.Tensor,
        v_raw: torch.Tensor,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        gate: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        rt = _get_or_create_runtime(self._solokv_vllm_config, output.device)
        if not isinstance(metadata, dict):
            # Memory-profiler dummy pass: touch indexer selection scratch (workspace already resident in `rt`)
            import vllm.envs as envs
            from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _TOPK_WORKSPACE_BYTES

            logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
            cfg = get_current_vllm_config_or_none()
            if cfg is not None:
                spec = cfg.speculative_config
                num_spec = spec.num_speculative_tokens if spec is not None else 0
                decode_tokens = min(
                    cfg.scheduler_config.max_num_seqs * (num_spec + 1),
                    cfg.scheduler_config.max_num_batched_tokens,
                )
                b_sz = cfg.cache_config.block_size
                cols = cdiv(cfg.model_config.max_model_len, b_sz) * cdiv(b_sz, self.indexer.compress_ratio)
                logits_bytes = max(logits_bytes, decode_tokens * cols * 4)
            _ = torch.empty(logits_bytes + _TOPK_WORKSPACE_BYTES, dtype=torch.uint8, device=output.device)
            output.zero_()
            return

        leader_name = self.kv_sharing_target_layer_name or self.layer_name
        main_metadata = metadata.get(self.layer_name) or metadata[leader_name]
        if self.kv_cache.numel() == 0:
            raise RuntimeError(f"SoloKV shared paged cache not bound on {self.layer_name}")

        num_tokens = main_metadata.num_actual_tokens
        if num_tokens == 0:
            return

        rt.ensure_capacity(num_tokens)
        pos_idx = self._solokv_pos_idx
        layout = rt.layout

        # 1. Run QSAIndexer top-k block selection (`[num_tokens, block_topk=512]`)
        indexer_metadata = metadata[self.indexer.raw_key_cache.prefix]
        selected, _ = self.indexer(
            projected_qk,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
        )

        # 2. Accumulate pre-RoPE K & raw V into shared single-slot staging buffers `[num_tokens, d_slot]`
        d_rot = rt.codec.d_rot
        d_half = d_rot // 2
        kr_in = k_pre[:num_tokens, :, :d_rot].reshape(num_tokens, -1).to(rt.dt)
        kv_in = torch.cat(
            [
                k_pre[:num_tokens, :, d_rot:].reshape(num_tokens, -1),
                v_raw[:num_tokens].reshape(num_tokens, -1),
            ],
            dim=-1,
        ).to(rt.dt)
        sr = rt.stage_r[:num_tokens]
        sa = rt.stage_a[:num_tokens]
        if pos_idx == 0:
            torch.matmul(kr_in, rt.ek_r_l[0].t(), out=sr)
            torch.matmul(kv_in, rt.ekv_abs_l[0].t(), out=sa)
        else:
            sr.addmm_(kr_in, rt.ek_r_l[pos_idx].t())
            sa.addmm_(kv_in, rt.ekv_abs_l[pos_idx].t())

        G = self.num_kv_heads
        H = self.num_heads
        n_rep = H // G
        hd = self.head_dim
        d_nope = hd - d_rot
        d_abs = layout.d_abs

        kv_3d = self.kv_cache[:, 0, :, :]  # [num_blocks, PAGE_SIZE, ROW_BYTES] uint8
        num_blocks, page_size, _ = kv_3d.shape
        bt = main_metadata.block_table
        num_reqs, pt_width = bt.shape
        cos_sin = self.rotary_emb.cos_sin_cache
        gate_3d = gate[:num_tokens].view(num_tokens, H, hd)

        def _run_absorbed_slice(row_start: int, row_end: int) -> None:
            sl_len = row_end - row_start
            if sl_len <= 0:
                return
            q_nope_gn = (
                q_rot[row_start:row_end, :, d_rot:]
                .to(rt.dt)
                .view(sl_len, G, n_rep, d_nope)
                .permute(1, 0, 2, 3)
                .reshape(G, sl_len * n_rep, d_nope)
            )
            q_tilde = (
                torch.bmm(q_nope_gn, rt.dn_scaled_l[pos_idx])
                .view(G, sl_len, n_rep, d_abs)
                .permute(1, 0, 2, 3)
                .reshape(sl_len, H, d_abs)
                .contiguous()
            )
            if layout.qid_abs == 2:
                qv = q_tilde.view(sl_len, H, d_abs // 64, 2, 32)
                qlo_s = qv[:, :, :, 0, :].reshape(sl_len, H, d_abs // 2).contiguous()
                qhi_s = qv[:, :, :, 1, :].reshape(sl_len, H, d_abs // 2).contiguous()
            else:
                qlo_s = qhi_s = q_tilde

            n_col_tiles = triton.cdiv(rt.w_max, 64)
            ns_pv = rt.num_splits_pv
            n_d_tiles = triton.cdiv(d_abs // 2 if layout.qid_abs == 2 else d_abs, 128)
            ao_c = rt.ao_curr[:num_tokens]
            ao_hist_chunks: list[torch.Tensor] = []

            for off0 in range(0, sl_len, rt.chunk_m):
                off1 = min(sl_len, off0 + rt.chunk_m)
                n_sub = off1 - off0
                r0 = row_start + off0
                scores = rt.scores_buf[:n_sub]
                probs = rt.probs_buf[:n_sub]
                seltok = rt.seltok_buf[:n_sub]

                _solokv_qsa_score_kernel[(n_sub, n_col_tiles)](
                    q_rot[:num_tokens],
                    qlo_s[off0:off1],
                    qhi_s[off0:off1],
                    k_rot[:num_tokens],
                    rt.d1_l[pos_idx],
                    rt.d2_l[pos_idx],
                    cos_sin,
                    kv_3d,
                    selected,
                    bt,
                    indexer_metadata.token_to_req,
                    indexer_metadata.query_start_loc,
                    indexer_metadata.logical_positions,
                    scores,
                    seltok,
                    r0,
                    float(self.scaling),
                    num_tokens,
                    num_reqs,
                    num_blocks,
                    pt_width,
                    q_rot.stride(0), q_rot.stride(1),
                    qlo_s.stride(0), qlo_s.stride(1),
                    k_rot.stride(0), k_rot.stride(1),
                    rt.d1_l[pos_idx].stride(0), rt.d1_l[pos_idx].stride(1),
                    cos_sin.stride(0),
                    kv_3d.stride(0), kv_3d.stride(1),
                    selected.stride(0),
                    bt.stride(0),
                    scores.stride(0), scores.stride(1),
                    seltok.stride(0),
                    PAGE_SIZE=page_size,
                    BLOCK_TOPK=self.indexer.block_topk,
                    COMPRESS_RATIO=self.indexer.compress_ratio,
                    W_MAX=rt.w_max,
                    H=H,
                    G=G,
                    N_REP=n_rep,
                    HD=hd,
                    D_ROT=d_rot,
                    D_HALF=d_half,
                    R_DIM=layout.r_dim,
                    D_ABS=d_abs,
                    QUANT_ROPE=layout.qid_rope,
                    QUANT_ABS=layout.qid_abs,
                    OFF_CR=layout.off_cr,
                    OFF_CA=layout.off_ca,
                    OFF_CRS=layout.off_crs,
                    OFF_CAS=layout.off_cas,
                    USE_BF16=rt.use_bf16,
                    BLOCK_N=64,
                    num_warps=4,
                    num_stages=2,
                )

                _solokv_qsa_softmax_kernel[(n_sub * H,)](
                    scores,
                    probs,
                    indexer_metadata.token_to_req,
                    indexer_metadata.logical_positions,
                    r0,
                    num_reqs,
                    scores.stride(0), scores.stride(1),
                    probs.stride(0), probs.stride(1),
                    H=H,
                    BLOCK_TOPK=self.indexer.block_topk,
                    COMPRESS_RATIO=self.indexer.compress_ratio,
                    W_MAX=rt.w_max,
                    USE_BF16=rt.use_bf16,
                    BLOCK_W=triton.next_power_of_2(rt.w_max),
                    num_warps=8,
                )

                pv_lo = rt.pv_lo[:n_sub]
                pv_hi = rt.pv_hi[:n_sub]

                _solokv_qsa_pv_hist_kernel[(n_sub, n_d_tiles * ns_pv)](
                    probs,
                    seltok,
                    kv_3d,
                    bt,
                    indexer_metadata.token_to_req,
                    indexer_metadata.query_start_loc,
                    indexer_metadata.logical_positions,
                    pv_lo,
                    pv_hi,
                    r0,
                    num_reqs,
                    num_blocks,
                    pt_width,
                    probs.stride(0), probs.stride(1),
                    seltok.stride(0),
                    kv_3d.stride(0), kv_3d.stride(1),
                    bt.stride(0),
                    pv_lo.stride(0), pv_lo.stride(1), pv_lo.stride(2),
                    PAGE_SIZE=page_size,
                    BLOCK_TOPK=self.indexer.block_topk,
                    COMPRESS_RATIO=self.indexer.compress_ratio,
                    H=H,
                    D_ABS=d_abs,
                    QUANT_ABS=layout.qid_abs,
                    OFF_CA=layout.off_ca,
                    OFF_CAS=layout.off_cas,
                    USE_BF16=rt.use_bf16,
                    NUM_SPLITS=ns_pv,
                    BLOCK_N=64,
                    num_warps=4,
                    num_stages=2,
                )

                if layout.qid_abs == 2:
                    cb_lo = pv_lo.sum(dim=1).to(rt.dt)
                    cb_hi = pv_hi.sum(dim=1).to(rt.dt)
                    n_grp_a = d_abs // 64
                    c_bar = torch.stack(
                        [cb_lo.view(n_sub, H, n_grp_a, 32), cb_hi.view(n_sub, H, n_grp_a, 32)],
                        dim=3,
                    ).reshape(n_sub, H, d_abs)
                else:
                    c_bar = pv_lo.sum(dim=1).to(rt.dt)

                cbar_gn = c_bar.view(n_sub, G, n_rep, d_abs).permute(1, 0, 2, 3).reshape(G, n_sub * n_rep, d_abs)
                ao_h_sub = (
                    torch.bmm(cbar_gn, rt.dv_t_l[pos_idx])
                    .view(G, n_sub, n_rep, hd)
                    .permute(1, 0, 2, 3)
                    .reshape(n_sub, H, hd)
                )
                if rt.fast_decode and output.dtype == rt.dt:
                    ao_h_c = ao_h_sub.contiguous()
                    _solokv_qsa_pv_curr_gate_kernel[(n_sub, 2)](
                        probs,
                        seltok,
                        v_raw[:num_tokens],
                        ao_h_c,
                        gate_3d,
                        indexer_metadata.token_to_req,
                        indexer_metadata.query_start_loc,
                        indexer_metadata.logical_positions,
                        output,
                        r0,
                        num_tokens,
                        num_reqs,
                        probs.stride(0), probs.stride(1),
                        seltok.stride(0),
                        v_raw.stride(0), v_raw.stride(1),
                        ao_h_c.stride(0), ao_h_c.stride(1),
                        gate_3d.stride(0), gate_3d.stride(1),
                        output.stride(0), output.stride(1),
                        BLOCK_TOPK=self.indexer.block_topk,
                        COMPRESS_RATIO=self.indexer.compress_ratio,
                        H=H,
                        G=G,
                        N_REP=n_rep,
                        HD=hd,
                        USE_BF16=rt.use_bf16,
                        BLOCK_N=64,
                        num_warps=4,
                    )
                else:
                    ao_hist_chunks.append(ao_h_sub)
                    _solokv_qsa_pv_curr_kernel[(n_sub, 2)](
                        probs,
                        seltok,
                        v_raw[:num_tokens],
                        indexer_metadata.token_to_req,
                        indexer_metadata.query_start_loc,
                        indexer_metadata.logical_positions,
                        ao_c,
                        r0,
                        num_tokens,
                        num_reqs,
                        probs.stride(0), probs.stride(1),
                        seltok.stride(0),
                        v_raw.stride(0), v_raw.stride(1),
                        ao_c.stride(0), ao_c.stride(1),
                        BLOCK_TOPK=self.indexer.block_topk,
                        COMPRESS_RATIO=self.indexer.compress_ratio,
                        H=H,
                        G=G,
                        N_REP=n_rep,
                        HD=hd,
                        USE_BF16=rt.use_bf16,
                        BLOCK_N=64,
                        num_warps=4,
                    )

            if ao_hist_chunks:
                ao_hist = ao_hist_chunks[0] if len(ao_hist_chunks) == 1 else torch.cat(ao_hist_chunks, dim=0)
                ao_total = (ao_hist + ao_c[row_start:row_end]).float() * torch.sigmoid(gate_3d[row_start:row_end].float())
                output[row_start:row_end].copy_(ao_total.to(output.dtype))

        # 3 & 4. Dual-Path Dispatch:
        #   - Prefill (`max_query_len >= 32`): Fused Online-Softmax Flash-QSA in native `HD=256` space
        #     (tiling historical pages in zero-extra-VRAM `16K` windows via cuBLAS Tensor-Core GEMMs).
        #   - Decode / MTP (`max_query_len < 32`): Matrix-Absorbed `D_ABS` Split-PV path (zero KV expansion).
        meta_max_q = int(getattr(main_metadata, "max_query_len", 0) or 0)
        is_prefill_cand = (
            rt.dual_path_prefill
            and num_reqs > 0
            and num_tokens >= 32
            and (meta_max_q >= 32 or num_tokens > num_reqs * 8)
        )

        if is_prefill_cand:
            if pos_idx == 0 or rt._step_plan is None:
                actual_reqs = min(num_reqs, max(0, int(indexer_metadata.query_start_loc.shape[0]) - 1))
                if actual_reqs == 1:
                    starts = [0]
                    ends = [num_tokens]
                    past_lens = [int(indexer_metadata.logical_positions[0].item())] if num_tokens > 0 else [0]
                else:
                    qsl_cpu = indexer_metadata.query_start_loc[: actual_reqs + 1].cpu().tolist()
                    q_base0 = int(qsl_cpu[0]) if qsl_cpu else 0
                    starts = [max(0, min(num_tokens, int(x) - q_base0)) for x in qsl_cpu[:-1]]
                    ends = [max(0, min(num_tokens, int(x) - q_base0)) for x in qsl_cpu[1:]]
                    if actual_reqs > 0:
                        valid_starts = [min(s, max(num_tokens - 1, 0)) for s in starts]
                        start_idx_gpu = torch.tensor(valid_starts, dtype=torch.long, device=output.device)
                        fp_cpu = indexer_metadata.logical_positions.index_select(0, start_idx_gpu).cpu().tolist()
                        past_lens = [int(fp_cpu[i]) if ends[i] > starts[i] else 0 for i in range(actual_reqs)]
                    else:
                        past_lens = []
                rt._step_plan = {
                    "n_reqs": actual_reqs,
                    "starts": starts,
                    "ends": ends,
                    "past_lens": past_lens,
                    "all_fresh": (actual_reqs > 0) and all(pl == 0 for pl in past_lens) and all((e - s) >= 32 or (e == s) for s, e in zip(starts, ends)),
                    "has_prefill_req": any((e - s) >= 32 for s, e in zip(starts, ends)),
                }

            plan = rt._step_plan
            if not plan["has_prefill_req"]:
                _run_absorbed_slice(0, num_tokens)
            elif plan["all_fresh"]:
                dummy_h = rt.pf_k_hist[:1]
                _solokv_qsa_flash_hd256_step_kernel[(num_tokens,)](
                    q_rot[:num_tokens],
                    k_rot[:num_tokens],
                    v_raw[:num_tokens],
                    dummy_h,
                    dummy_h,
                    rt.pf_blk_map,
                    gate_3d,
                    selected,
                    indexer_metadata.token_to_req,
                    indexer_metadata.query_start_loc,
                    indexer_metadata.logical_positions,
                    rt.pf_m[:num_tokens],
                    rt.pf_l[:num_tokens],
                    rt.pf_acc[:num_tokens],
                    output[:num_tokens],
                    0,
                    0,
                    0,
                    0,
                    float(self.scaling),
                    num_tokens,
                    num_reqs,
                    q_rot.stride(0), q_rot.stride(1),
                    k_rot.stride(0), k_rot.stride(1),
                    v_raw.stride(0), v_raw.stride(1),
                    dummy_h.stride(0), dummy_h.stride(1),
                    dummy_h.stride(0), dummy_h.stride(1),
                    gate_3d.stride(0), gate_3d.stride(1),
                    selected.stride(0),
                    rt.pf_m.stride(0),
                    rt.pf_acc.stride(0), rt.pf_acc.stride(1),
                    output.stride(0), output.stride(1),
                    BLOCK_TOPK=self.indexer.block_topk,
                    COMPRESS_RATIO=self.indexer.compress_ratio,
                    H=H,
                    G=G,
                    N_REP=n_rep,
                    HD=hd,
                    FIRST_STEP=True,
                    HAS_HIST_WINDOW=False,
                    FINAL_STEP=True,
                    BATCHED_FRESH=True,
                    SPARSE_HIST=False,
                    USE_BF16=rt.use_bf16,
                    BLOCK_N=64,
                    num_warps=4,
                    num_stages=2,
                )
            else:
                # 1) Run all prefill requests (`q_len >= 32`) first using the prefill view of `_scratch_pool`
                decode_ranges: list[tuple[int, int]] = []
                dummy_h = rt.pf_k_hist[:1]
                cr = int(self.indexer.compress_ratio)
                btk = int(self.indexer.block_topk)
                for req_i in range(plan["n_reqs"]):
                    qs = plan["starts"][req_i]
                    qe = plan["ends"][req_i]
                    ql = qe - qs
                    if ql <= 0:
                        continue
                    if ql < 32:
                        decode_ranges.append((qs, qe))
                        continue
                    pl = plan["past_lens"][req_i]
                    m_sub = rt.pf_m[:ql]
                    l_sub = rt.pf_l[:ql]
                    acc_sub = rt.pf_acc[:ql]
                    if pl <= 0:
                        _solokv_qsa_flash_hd256_step_kernel[(ql,)](
                            q_rot[:num_tokens],
                            k_rot[:num_tokens],
                            v_raw[:num_tokens],
                            dummy_h,
                            dummy_h,
                            rt.pf_blk_map,
                            gate_3d,
                            selected,
                            indexer_metadata.token_to_req,
                            indexer_metadata.query_start_loc,
                            indexer_metadata.logical_positions,
                            m_sub,
                            l_sub,
                            acc_sub,
                            output[:num_tokens],
                            qs,
                            0,
                            0,
                            0,
                            float(self.scaling),
                            num_tokens,
                            num_reqs,
                            q_rot.stride(0), q_rot.stride(1),
                            k_rot.stride(0), k_rot.stride(1),
                            v_raw.stride(0), v_raw.stride(1),
                            dummy_h.stride(0), dummy_h.stride(1),
                            dummy_h.stride(0), dummy_h.stride(1),
                            gate_3d.stride(0), gate_3d.stride(1),
                            selected.stride(0),
                            m_sub.stride(0),
                            acc_sub.stride(0), acc_sub.stride(1),
                            output.stride(0), output.stride(1),
                            BLOCK_TOPK=btk,
                            COMPRESS_RATIO=cr,
                            H=H,
                            G=G,
                            N_REP=n_rep,
                            HD=hd,
                            FIRST_STEP=True,
                            HAS_HIST_WINDOW=False,
                            FINAL_STEP=True,
                            BATCHED_FRESH=False,
                            SPARSE_HIST=False,
                            USE_BF16=rt.use_bf16,
                            BLOCK_N=64,
                            num_warps=4,
                            num_stages=2,
                        )
                    else:
                        bt_row = bt[req_i]
                        n_hist_blks = (pl + cr - 1) // cr
                        sel_sub = selected[qs:qe, :btk]
                        vis_blks = ((indexer_metadata.logical_positions[qs:qe] + 1) // cr).clamp(0, btk).unsqueeze(1)
                        col_idx = torch.arange(btk, device=output.device, dtype=vis_blks.dtype).unsqueeze(0)
                        valid_hist = (col_idx < vis_blks) & (sel_sub >= 0) & (sel_sub < n_hist_blks)

                        active_mask = torch.zeros((n_hist_blks + 1,), dtype=torch.bool, device=output.device)
                        safe_blks = torch.where(valid_hist, sel_sub.to(torch.int64), n_hist_blks).reshape(-1)
                        active_mask.scatter_(0, safe_blks, True)
                        if (pl % cr) != 0:
                            active_mask[pl // cr] = True
                        hist_mask = active_mask[:n_hist_blks]
                        active_blks = torch.nonzero(hist_mask, as_tuple=False).squeeze(-1).to(torch.int32)
                        n_active = int(active_blks.numel())
                        u_len = n_active * cr

                        if n_active == 0:
                            _solokv_qsa_flash_hd256_step_kernel[(ql,)](
                                q_rot[:num_tokens],
                                k_rot[:num_tokens],
                                v_raw[:num_tokens],
                                dummy_h,
                                dummy_h,
                                rt.pf_blk_map,
                                gate_3d,
                                selected,
                                indexer_metadata.token_to_req,
                                indexer_metadata.query_start_loc,
                                indexer_metadata.logical_positions,
                                m_sub,
                                l_sub,
                                acc_sub,
                                output[:num_tokens],
                                qs,
                                pl,
                                0,
                                0,
                                float(self.scaling),
                                num_tokens,
                                num_reqs,
                                q_rot.stride(0), q_rot.stride(1),
                                k_rot.stride(0), k_rot.stride(1),
                                v_raw.stride(0), v_raw.stride(1),
                                dummy_h.stride(0), dummy_h.stride(1),
                                dummy_h.stride(0), dummy_h.stride(1),
                                gate_3d.stride(0), gate_3d.stride(1),
                                selected.stride(0),
                                m_sub.stride(0),
                                acc_sub.stride(0), acc_sub.stride(1),
                                output.stride(0), output.stride(1),
                                BLOCK_TOPK=btk,
                                COMPRESS_RATIO=cr,
                                H=H,
                                G=G,
                                N_REP=n_rep,
                                HD=hd,
                                FIRST_STEP=True,
                                HAS_HIST_WINDOW=False,
                                FINAL_STEP=True,
                                BATCHED_FRESH=False,
                                SPARSE_HIST=False,
                                USE_BF16=rt.use_bf16,
                                BLOCK_N=64,
                                num_warps=4,
                                num_stages=2,
                            )
                        elif u_len <= rt.hist_chunk:
                            # Fast Path (Sparse Union Gather): unpack & GEMM-reconstruct ONLY `u_len` unique tokens!
                            if rt.pf_blk_map.numel() < n_hist_blks:
                                rt.pf_blk_map = torch.empty((_round_up(n_hist_blks, 4096),), dtype=torch.int32, device=output.device)
                            bmap = rt.pf_blk_map[:n_hist_blks]
                            bmap.fill_(-1)
                            bmap.scatter_(
                                0,
                                active_blks.to(torch.int64),
                                torch.arange(n_active, device=output.device, dtype=torch.int32),
                            )

                            cr_h = rt.pf_c_rot[:u_len]
                            ca_h = rt.pf_c_abs[:u_len]
                            _solokv_unpack_paged_sparse_blocks_kernel[(u_len,)](
                                kv_3d,
                                bt_row,
                                active_blks,
                                cr_h,
                                ca_h,
                                pl,
                                num_blocks,
                                pt_width,
                                kv_3d.stride(0),
                                kv_3d.stride(1),
                                cr_h.stride(0),
                                ca_h.stride(0),
                                COMPRESS_RATIO=cr,
                                PAGE_SIZE=page_size,
                                R_DIM=layout.r_dim,
                                D_ABS=d_abs,
                                QUANT_ROPE=layout.qid_rope,
                                QUANT_ABS=layout.qid_abs,
                                OFF_CR=layout.off_cr,
                                OFF_CA=layout.off_ca,
                                OFF_CRS=layout.off_crs,
                                OFF_CAS=layout.off_cas,
                                USE_BF16=rt.use_bf16,
                                num_warps=4,
                            )

                            kr_pre_2d = rt.pf_v_hist.view(-1)[: u_len * G * d_rot].view(u_len, G * d_rot)
                            torch.matmul(cr_h, rt.dk_rope_sc_l[pos_idx].t(), out=kr_pre_2d)
                            kr_pre = kr_pre_2d.view(u_len, G, d_rot)

                            knv_h = rt.pf_knv[:u_len]
                            torch.matmul(ca_h, rt.d_knope_v_l[pos_idx].t(), out=knv_h)
                            kn_h = knv_h[:, : G * max(d_nope, 1)].view(u_len, G, max(d_nope, 1))
                            vh_w = knv_h[:, G * d_nope :].view(u_len, G, hd)
                            kh_w = rt.pf_k_hist[:u_len]

                            _solokv_fuse_rope_pack_kh_kernel[(u_len,)](
                                kr_pre,
                                kn_h,
                                cos_sin,
                                active_blks,
                                kh_w,
                                0,
                                pl,
                                kr_pre.stride(0), kr_pre.stride(1),
                                kn_h.stride(0), kn_h.stride(1),
                                cos_sin.stride(0),
                                kh_w.stride(0), kh_w.stride(1),
                                COMPRESS_RATIO=cr,
                                G=G,
                                D_ROT=d_rot,
                                D_HALF=d_half,
                                D_NOPE=d_nope,
                                IS_SPARSE=True,
                                USE_BF16=rt.use_bf16,
                                num_warps=4,
                            )

                            _solokv_qsa_flash_hd256_step_kernel[(ql,)](
                                q_rot[:num_tokens],
                                k_rot[:num_tokens],
                                v_raw[:num_tokens],
                                kh_w,
                                vh_w,
                                bmap,
                                gate_3d,
                                selected,
                                indexer_metadata.token_to_req,
                                indexer_metadata.query_start_loc,
                                indexer_metadata.logical_positions,
                                m_sub,
                                l_sub,
                                acc_sub,
                                output[:num_tokens],
                                qs,
                                pl,
                                0,
                                pl,
                                float(self.scaling),
                                num_tokens,
                                num_reqs,
                                q_rot.stride(0), q_rot.stride(1),
                                k_rot.stride(0), k_rot.stride(1),
                                v_raw.stride(0), v_raw.stride(1),
                                kh_w.stride(0), kh_w.stride(1),
                                vh_w.stride(0), vh_w.stride(1),
                                gate_3d.stride(0), gate_3d.stride(1),
                                selected.stride(0),
                                m_sub.stride(0),
                                acc_sub.stride(0), acc_sub.stride(1),
                                output.stride(0), output.stride(1),
                                BLOCK_TOPK=btk,
                                COMPRESS_RATIO=cr,
                                H=H,
                                G=G,
                                N_REP=n_rep,
                                HD=hd,
                                FIRST_STEP=True,
                                HAS_HIST_WINDOW=True,
                                FINAL_STEP=True,
                                BATCHED_FRESH=False,
                                SPARSE_HIST=True,
                                USE_BF16=rt.use_bf16,
                                BLOCK_N=64,
                                num_warps=4,
                                num_stages=2,
                            )
                        else:
                            # Fallback Path (`u_len > rt.hist_chunk`): skip empty historical windows + fused RoPE/pack!
                            hist_mask_cpu = hist_mask.cpu()
                            active_wins: list[tuple[int, int]] = []
                            for h0 in range(0, pl, rt.hist_chunk):
                                h1 = min(pl, h0 + rt.hist_chunk)
                                b0 = h0 // cr
                                b1 = min(n_hist_blks, (h1 + cr - 1) // cr)
                                if b0 < b1 and bool(hist_mask_cpu[b0:b1].any().item()):
                                    active_wins.append((h0, h1))

                            for win_idx, (h0, h1) in enumerate(active_wins):
                                hlen = h1 - h0
                                cr_h = rt.pf_c_rot[:hlen]
                                ca_h = rt.pf_c_abs[:hlen]
                                _solokv_unpack_paged_range_kernel[(hlen,)](
                                    kv_3d,
                                    bt_row,
                                    cr_h,
                                    ca_h,
                                    h0,
                                    num_blocks,
                                    pt_width,
                                    kv_3d.stride(0),
                                    kv_3d.stride(1),
                                    cr_h.stride(0),
                                    ca_h.stride(0),
                                    PAGE_SIZE=page_size,
                                    R_DIM=layout.r_dim,
                                    D_ABS=d_abs,
                                    QUANT_ROPE=layout.qid_rope,
                                    QUANT_ABS=layout.qid_abs,
                                    OFF_CR=layout.off_cr,
                                    OFF_CA=layout.off_ca,
                                    OFF_CRS=layout.off_crs,
                                    OFF_CAS=layout.off_cas,
                                    USE_BF16=rt.use_bf16,
                                    num_warps=4,
                                )

                                kr_pre_2d = rt.pf_v_hist.view(-1)[: hlen * G * d_rot].view(hlen, G * d_rot)
                                torch.matmul(cr_h, rt.dk_rope_sc_l[pos_idx].t(), out=kr_pre_2d)
                                kr_pre = kr_pre_2d.view(hlen, G, d_rot)

                                knv_h = rt.pf_knv[:hlen]
                                torch.matmul(ca_h, rt.d_knope_v_l[pos_idx].t(), out=knv_h)
                                kn_h = knv_h[:, : G * max(d_nope, 1)].view(hlen, G, max(d_nope, 1))
                                vh_w = knv_h[:, G * d_nope :].view(hlen, G, hd)
                                kh_w = rt.pf_k_hist[:hlen]

                                _solokv_fuse_rope_pack_kh_kernel[(hlen,)](
                                    kr_pre,
                                    kn_h,
                                    cos_sin,
                                    bt_row,
                                    kh_w,
                                    h0,
                                    pl,
                                    kr_pre.stride(0), kr_pre.stride(1),
                                    kn_h.stride(0), kn_h.stride(1),
                                    cos_sin.stride(0),
                                    kh_w.stride(0), kh_w.stride(1),
                                    COMPRESS_RATIO=cr,
                                    G=G,
                                    D_ROT=d_rot,
                                    D_HALF=d_half,
                                    D_NOPE=d_nope,
                                    IS_SPARSE=False,
                                    USE_BF16=rt.use_bf16,
                                    num_warps=4,
                                )

                                is_first = (win_idx == 0)
                                is_final = (win_idx == len(active_wins) - 1)
                                _solokv_qsa_flash_hd256_step_kernel[(ql,)](
                                    q_rot[:num_tokens],
                                    k_rot[:num_tokens],
                                    v_raw[:num_tokens],
                                    kh_w,
                                    vh_w,
                                    rt.pf_blk_map,
                                    gate_3d,
                                    selected,
                                    indexer_metadata.token_to_req,
                                    indexer_metadata.query_start_loc,
                                    indexer_metadata.logical_positions,
                                    m_sub,
                                    l_sub,
                                    acc_sub,
                                    output[:num_tokens],
                                    qs,
                                    pl,
                                    h0,
                                    h1,
                                    float(self.scaling),
                                    num_tokens,
                                    num_reqs,
                                    q_rot.stride(0), q_rot.stride(1),
                                    k_rot.stride(0), k_rot.stride(1),
                                    v_raw.stride(0), v_raw.stride(1),
                                    kh_w.stride(0), kh_w.stride(1),
                                    vh_w.stride(0), vh_w.stride(1),
                                    gate_3d.stride(0), gate_3d.stride(1),
                                    selected.stride(0),
                                    m_sub.stride(0),
                                    acc_sub.stride(0), acc_sub.stride(1),
                                    output.stride(0), output.stride(1),
                                    BLOCK_TOPK=btk,
                                    COMPRESS_RATIO=cr,
                                    H=H,
                                    G=G,
                                    N_REP=n_rep,
                                    HD=hd,
                                    FIRST_STEP=is_first,
                                    HAS_HIST_WINDOW=True,
                                    FINAL_STEP=is_final,
                                    BATCHED_FRESH=False,
                                    SPARSE_HIST=False,
                                    USE_BF16=rt.use_bf16,
                                    BLOCK_N=64,
                                    num_warps=4,
                                    num_stages=2,
                                )

                # 2) Run any piggybacking decode requests (`q_len < 32`) sequentially after prefill scratch is free
                for ds, de in decode_ranges:
                    _run_absorbed_slice(ds, de)

            if self._solokv_is_last_fa:
                rt._step_plan = None
        else:
            _run_absorbed_slice(0, num_tokens)

        # 5. On the last full-attention layer, quantize-pack & scatter `[stage_r, stage_a]` into the shared paged slot.
        if self._solokv_is_last_fa:
            _solokv_paged_pack_scatter_kernel[(num_tokens,)](
                sr,
                sa,
                main_metadata.slot_mapping,
                kv_3d,
                sr.stride(0),
                sa.stride(0),
                kv_3d.stride(0),
                kv_3d.stride(1),
                num_blocks,
                PAGE_SIZE=page_size,
                R_DIM=layout.r_dim,
                D_ABS=d_abs,
                QUANT_ROPE=layout.qid_rope,
                QUANT_ABS=layout.qid_abs,
                OFF_CR=layout.off_cr,
                OFF_CA=layout.off_ca,
                OFF_CRS=layout.off_crs,
                OFF_CAS=layout.off_cas,
                USE_BF16=rt.use_bf16,
                NATIVE_FP8=rt.native_fp8,
                num_warps=4,
            )

    def _patched_qsa_forward(self: Any, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_solokv_enabled", False):
            return orig_qsa_fwd(self, positions, hidden_states)

        qkv, _ = self.qkv_proj(hidden_states)
        if self.fuse_indexer_projection:
            qkv, projected_qk = qkv.split([2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1)
        else:
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)

        n_rows = hidden_states.shape[0]
        q_gate, k_lin, v_lin = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        q_raw, gate = torch.chunk(q_gate.view(n_rows, self.num_heads, self.head_dim * 2), 2, dim=-1)

        # Post-norm, pre-RoPE `q_pre` & `k_pre` (input space of calibrated `SoloKVCodec`)
        q_pre = self.q_norm(q_raw.contiguous())
        k_pre = self.k_norm(k_lin.view(n_rows, self.num_kv_heads, self.head_dim).contiguous())
        v_raw = v_lin.view(n_rows, self.num_kv_heads, self.head_dim).contiguous()

        # Apply vLLM's fused CUDA rotary_emb for current-step query & exact self/chunk keys
        q_rot_flat, k_rot_flat = self.rotary_emb(
            positions,
            q_pre.view(n_rows, self.q_size),
            k_pre.view(n_rows, self.kv_size),
        )
        q_rot = q_rot_flat.view(n_rows, self.num_heads, self.head_dim)
        k_rot = k_rot_flat.view(n_rows, self.num_kv_heads, self.head_dim)

        attn_output = qkv.new_empty(n_rows, self.num_heads, self.head_dim)
        _run_solokv_qsa(
            self,
            projected_qk,
            positions,
            q_pre,
            k_pre,
            v_raw,
            q_rot,
            k_rot,
            gate,
            attn_output,
        )
        output, _ = self.o_proj(attn_output.view(n_rows, -1))
        return output

    QSACls.__init__ = _patched_qsa_init  # type: ignore[assignment]
    QSACls.get_kv_cache_config = _patched_get_kv_cache_config  # type: ignore[assignment]
    QSACls.forward = _patched_qsa_forward  # type: ignore[assignment]
    return True


ADAPTERS = VLLMAdapterRegistry()
ADAPTERS.register(
    VLLMAdapter(
        name="qwen4_qsa",
        architectures=("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"),
        model_types=("qwen4_moe", "qwen4_exp"),
        install=_install_vllm_patches,
    )
)


def register() -> None:
    """`vllm.general_plugins` entrypoint, run by vLLM in every process.

    Installs the SoloKV hooks for every registered architecture whose vLLM modules import. The hooks
    stay inert unless the served model matches an adapter and ships `solokv_v2` caches with a matching
    fingerprint, so non-SoloKV models run unchanged. Never raises.

    Optional overrides: `SOLOKV_DISABLE=1`, `SOLOKV_TIER=<tier>`, `SOLOKV_CACHES=<dir|file|repo>`.
    Legacy: `SOLOKV_VLLM_ENABLE=1` + `SOLOKV_VLLM_SAFETENSORS=<file>` pins one tier file.
    """
    if os.environ.get("SOLOKV_DISABLE") == "1" or _ACTIVE_STATE["installed"]:
        return
    try:
        _ACTIVE_STATE["installed"] = bool(ADAPTERS.install_all())
        if not _ACTIVE_STATE["installed"]:
            return
        if os.environ.get("SOLOKV_VLLM_ENABLE") == "1":
            st_path = os.environ.get("SOLOKV_VLLM_SAFETENSORS")
            if st_path and Path(st_path).exists():
                codec = SoloKVCodec.from_safetensors(st_path)
                _ACTIVE_STATE["codec"] = codec
                _ACTIVE_STATE["layout"] = SoloKVPagedLayout.from_codec(codec)
                _ACTIVE_STATE["explicit"] = True
    except Exception as exc:
        _log(f"plugin disabled ({exc}); running plain vLLM.")


# Backwards-compatible name of the old entrypoint.
activate_from_env = register
