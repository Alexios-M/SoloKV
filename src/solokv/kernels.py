"""Cross-platform Split-KV Decode Kernels (Triton CUDA fast-path + Pure PyTorch portable path).

Supports all 4 SoloKV shared-KV cache tiers (`bf16` 5x, `fp8` 10x, `int4` 20x, `extreme` 40x)
across Volta/Turing (`sm_70/75` FP16 + software FP8), Ampere (`sm_80/86`), Ada (`sm_89`), and Blackwell (`sm_120`).
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

QUANT_MODE_TO_ID = {"bf16": 0, "fp8_e4m3": 1, "int4_g64": 2}
TIER_TO_QUANT_MODE = {
    "bf16": "bf16",
    "fp8": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "int4": "int4_g64",
    "int4_g64": "int4_g64",
    "extreme": "int4_g64",
}

TIER_DEFAULT_SLICE_QUANTS: dict[str, tuple[str, str]] = {
    "bf16": ("bf16", "bf16"),
    "fp8": ("bf16", "fp8_e4m3"),       # Wide-slot flagship: exact BF16 rotary phase + Hadamard FP8 absorbed slice (~10x)
    "fp8_e4m3": ("fp8_e4m3", "fp8_e4m3"),
    "int4": ("fp8_e4m3", "int4_g64"),  # Wide-slot high-compression: FP8 rotary phase + Hadamard INT4 absorbed slice (~18x)
    "int4_g64": ("int4_g64", "int4_g64"),
    "extreme": ("fp8_e4m3", "int4_g64"),
}


def resolve_slice_quants(
    tier: str, quant_rope: str | None = None, quant_abs: str | None = None
) -> tuple[str, str]:
    t = str(tier or "fp8").strip().lower()
    def_r, def_a = TIER_DEFAULT_SLICE_QUANTS.get(t, ("bf16", "fp8_e4m3"))
    qr = normalize_quant_mode(quant_rope) if quant_rope else def_r
    qa = normalize_quant_mode(quant_abs) if quant_abs else def_a
    return qr, qa


def normalize_quant_mode(tier: str) -> str:
    key = str(tier or "fp8").strip().lower()
    if key not in TIER_TO_QUANT_MODE:
        raise ValueError(f"Unsupported SoloKV cache tier '{tier}'. Choose from: bf16, fp8, int4, extreme.")
    return TIER_TO_QUANT_MODE[key]


def can_use_triton_decode(
    is_cuda: bool, compute_dtype: torch.dtype, r_dim: int, d_abs: int, d_rot: int
) -> bool:
    """Checks Triton tensor-core `tl.dot` & power-of-2 `tl.arange(0, D_HALF)` prerequisites."""
    d_half = d_rot // 2
    return (
        HAS_TRITON
        and is_cuda
        and compute_dtype in (torch.bfloat16, torch.float16)
        and (r_dim % 64 == 0)
        and (d_abs % 64 == 0)
        and (d_half >= 16)
        and ((d_half & (d_half - 1)) == 0)
    )


def rotate_half_hf(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def apply_partial_rope_hf(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies RoPE strictly to the leading `d_rot = cos.shape[-1]` channels of `x` `[B, H_or_G, S, hd]`."""
    d_rot = cos.shape[-1]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    if d_rot == x.shape[-1]:
        return (x * c) + (rotate_half_hf(x) * s)
    x_rot, x_pass = x[..., :d_rot], x[..., d_rot:]
    return torch.cat([(x_rot * c) + (rotate_half_hf(x_rot) * s), x_pass], dim=-1)


# ==============================================================================
# 1. Exact Pack / Unpack Helpers (Works on CPU, MPS, and CUDA)
# ==============================================================================

def f32_to_fp8e4m3_u8_torch(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact IEEE-754 RNE float32 -> float8_e4m3fn (stored as uint8) for GPUs without native FP8 (`sm_70..86`)."""
    xc = x.float().clamp(-448.0, 448.0)
    bits = xc.view(torch.int32)
    sign = ((bits >> 31) & 1) << 7
    ax = xc.abs()
    abits = ax.view(torch.int32)
    f_exp = (abits >> 23) & 0xFF
    f_mant = abits & 0x7FFFFF
    sub_q = torch.round(ax * 512.0).to(torch.int32)
    odd = (f_mant >> 20) & 1
    m_rounded = f_mant + 0x7FFFF + odd
    carry = m_rounded >> 23
    e_fp8 = (f_exp - 120) + carry
    m_fp8 = (m_rounded >> 20) & 0x7
    norm_byte = torch.clamp((e_fp8 << 3) | m_fp8, 0, 0x7E)
    mag = torch.where(ax < 0.015625, sub_q, norm_byte)
    return (sign | mag).to(torch.uint8)


def fp8e4m3_u8_to_f32_torch(u8: torch.Tensor) -> torch.Tensor:
    """Bit-exact uint8 (float8_e4m3fn) -> float32 software decoder."""
    u = u8.to(torch.int32) & 0xFF
    sign = (u & 0x80) << 24
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    norm_bits = sign | ((exp + 120) << 23) | (mant << 20)
    norm_f = norm_bits.view(torch.float32)
    sub_f = mant.to(torch.float32) * (1.0 / 512.0)
    sub_f = torch.where((u & 0x80) != 0, -sub_f, sub_f)
    return torch.where(exp == 0, sub_f, norm_f)


def quantize_pack_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs `[..., D]` -> `(q_fp8 [..., D] float8_e4m3fn or uint8 on sm<89, scale [...] float16)`."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1).clamp_min(1e-8)
    scale = (amax / 448.0).to(torch.float16)
    inv_s = 1.0 / scale.float().clamp_min(1e-12)
    scaled = (xf * inv_s.unsqueeze(-1)).clamp(-448.0, 448.0)
    if x.is_cuda and torch.cuda.get_device_capability(x.device) < (8, 9):
        q_u8 = f32_to_fp8e4m3_u8_torch(scaled)
        try:
            return q_u8.view(torch.float8_e4m3fn).contiguous(), scale.contiguous()
        except Exception:
            return q_u8.contiguous(), scale.contiguous()
    try:
        q = scaled.to(torch.float8_e4m3fn)
    except Exception:
        q = f32_to_fp8e4m3_u8_torch(scaled)
    return q.contiguous(), scale.contiguous()


def dequantize_unpack_fp8(q_fp8: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    if q_fp8.dtype == torch.uint8 or (q_fp8.is_cuda and torch.cuda.get_device_capability(q_fp8.device) < (8, 9)):
        qf = fp8e4m3_u8_to_f32_torch(q_fp8.view(torch.uint8))
    else:
        try:
            qf = q_fp8.float()
        except Exception:
            qf = fp8e4m3_u8_to_f32_torch(q_fp8.view(torch.uint8))
    return (qf * scale.float().unsqueeze(-1)).to(dtype)


def quantize_pack_int4_g64(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs `[..., D]` (`D % 64 == 0`) into symmetric signed INT4 `[-7, 7]` stored as `uint8 [..., D // 2]`."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % 64 == 0, f"int4_g64 requires D % 64 == 0, got D={D}"
    n_grp = D // 64
    xf = x.float().view(*orig_shape[:-1], n_grp, 64)
    amax = xf.abs().amax(dim=-1).clamp_min(1e-8)
    scale = (amax / 7.0).to(torch.float16)
    inv_s = 1.0 / scale.float().clamp_min(1e-12)
    q = torch.clamp(torch.round(xf * inv_s.unsqueeze(-1)), -7.0, 7.0).to(torch.int32) + 8
    q_lo = q[..., :32].to(torch.uint8)
    q_hi = q[..., 32:].to(torch.uint8)
    packed = (q_lo | (q_hi << 4)).reshape(*orig_shape[:-1], D // 2).contiguous()
    return packed, scale.contiguous()


def dequantize_unpack_int4_g64(
    packed_u8: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    orig_shape = packed_u8.shape
    n_grp = scales.shape[-1]
    if HAS_TRITON and packed_u8.is_cuda and dtype in (torch.bfloat16, torch.float16) and packed_u8.is_contiguous() and scales.is_contiguous():
        rows = packed_u8.numel() // (n_grp * 32)
        out = torch.empty((*orig_shape[:-1], n_grp * 64), dtype=dtype, device=packed_u8.device)
        _dequant_unpack_int4_g64_kernel[(rows, n_grp)](
            packed_u8, scales, out,
            n_grp * 32, n_grp, n_grp * 64,
            USE_BF16=(dtype == torch.bfloat16),
            num_warps=1,
        )
        return out
    p = packed_u8.view(*orig_shape[:-1], n_grp, 32)
    lo = (p & 0x0F).to(torch.float32) - 8.0
    hi = (p >> 4).to(torch.float32) - 8.0
    x = torch.cat([lo, hi], dim=-1) * scales.float().unsqueeze(-1)
    return x.reshape(*orig_shape[:-1], n_grp * 64).to(dtype)


def permute_qtilde_for_int4_lo_hi(q_tilde: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, D = q_tilde.shape
    qv = q_tilde.view(B, H, D // 64, 2, 32)
    return qv[:, :, :, 0, :].reshape(B, H, D // 2).contiguous(), qv[:, :, :, 1, :].reshape(B, H, D // 2).contiguous()


def unpermute_cbar_from_int4_lo_hi(cb_lo: torch.Tensor, cb_hi: torch.Tensor) -> torch.Tensor:
    B, H, Dh = cb_lo.shape
    n_grp = Dh // 32
    return torch.stack([cb_lo.view(B, H, n_grp, 32), cb_hi.view(B, H, n_grp, 32)], dim=3).reshape(B, H, Dh * 2)


# ==============================================================================
# 2. Optional Triton CUDA Fast-Path Kernels
# ==============================================================================

if HAS_TRITON:
    @triton.jit
    def _quant_pack_row_fp8_kernel(
        X_ptr, Q_ptr, S_ptr,
        stride_xb, stride_qb, stride_sb,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        amax = tl.full((), 1e-8, tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
            mk = offs < D
            v = tl.load(X_ptr + pid_b * stride_xb + offs, mask=mk, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
        sc_f16 = (amax / 448.0).to(tl.float16)
        tl.store(S_ptr + pid_b * stride_sb, sc_f16)
        inv_s = 1.0 / tl.maximum(sc_f16.to(tl.float32), 1e-12)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
            mk = offs < D
            v = tl.load(X_ptr + pid_b * stride_xb + offs, mask=mk, other=0.0).to(tl.float32)
            q = tl.minimum(tl.maximum(v * inv_s, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(Q_ptr + pid_b * stride_qb + offs, q, mask=mk)

    @triton.jit
    def _quant_pack_row_int4_g64_kernel(
        X_ptr, Q_ptr, S_ptr,
        stride_xb, stride_qb, stride_sb,
    ):
        pid_b = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        offs32 = tl.arange(0, 32).to(tl.int64)
        x_base = pid_b * stride_xb + pid_g * 64
        v_lo = tl.load(X_ptr + x_base + offs32).to(tl.float32)
        v_hi = tl.load(X_ptr + x_base + 32 + offs32).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(v_lo), axis=0), tl.max(tl.abs(v_hi), axis=0))
        amax = tl.maximum(amax, 1e-8)
        sc_f16 = (amax / 7.0).to(tl.float16)
        tl.store(S_ptr + pid_b * stride_sb + pid_g, sc_f16)
        inv_s = 1.0 / tl.maximum(sc_f16.to(tl.float32), 1e-12)
        q_lo = tl.extra.cuda.libdevice.rint(v_lo * inv_s)
        q_hi = tl.extra.cuda.libdevice.rint(v_hi * inv_s)
        q_lo = (tl.minimum(tl.maximum(q_lo, -7.0), 7.0).to(tl.int32) + 8).to(tl.uint8)
        q_hi = (tl.minimum(tl.maximum(q_hi, -7.0), 7.0).to(tl.int32) + 8).to(tl.uint8)
        packed = q_lo | (q_hi << 4)
        tl.store(Q_ptr + pid_b * stride_qb + pid_g * 32 + offs32, packed)

    @triton.jit
    def _dequant_unpack_int4_g64_kernel(
        P_ptr, S_ptr, Out_ptr,
        stride_pr, stride_sr, stride_or,
        USE_BF16: tl.constexpr = True,
    ):
        OUT_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        pid_r = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        offs32 = tl.arange(0, 32).to(tl.int64)
        sg = tl.load(S_ptr + pid_r * stride_sr + pid_g).to(tl.float32)
        p_u8 = tl.load(P_ptr + pid_r * stride_pr + pid_g * 32 + offs32)
        v_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(OUT_DT)
        v_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(OUT_DT)
        out_base = Out_ptr + pid_r * stride_or + pid_g * 64
        tl.store(out_base + offs32, v_lo)
        tl.store(out_base + 32 + offs32, v_hi)

    @triton.jit
    def _online_softmax_block_kernel(
        Sc_ptr, M_ptr, L_ptr, Alpha_ptr, P_ptr,
        K, stride_sc, stride_p,
        BLOCK_K: tl.constexpr,
        FIRST_STEP: tl.constexpr = True,
        USE_BF16: tl.constexpr = True,
    ):
        OUT_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_K).to(tl.int64)
        mk = offs < K
        v = tl.load(Sc_ptr + row * stride_sc + offs, mask=mk, other=-1.0e30).to(tl.float32)
        v = tl.where(mk, v, -1.0e30)
        m_blk = tl.max(v, axis=0)
        if FIRST_STEP:
            m_new = m_blk
            p = tl.where(mk, tl.exp(v - m_new), 0.0)
            l_new = tl.sum(p, axis=0)
        else:
            m_prev = tl.load(M_ptr + row).to(tl.float32)
            l_prev = tl.load(L_ptr + row).to(tl.float32)
            m_new = tl.maximum(m_prev, m_blk)
            alpha = tl.exp(m_prev - m_new)
            p = tl.where(mk, tl.exp(v - m_new), 0.0)
            l_new = l_prev * alpha + tl.sum(p, axis=0)
            tl.store(Alpha_ptr + row, alpha)
        tl.store(M_ptr + row, m_new)
        tl.store(L_ptr + row, l_new)
        tl.store(P_ptr + row * stride_p + offs, p.to(OUT_DT), mask=mk)

    @triton.jit
    def _fp8e4m3fn_u8_to_float_dt(u8, USE_BF16: tl.constexpr = True):
        u = u8.to(tl.int32) & 0xFF
        sign = (u & 0x80) << 24
        exp = (u >> 3) & 0x0F
        mant = u & 0x07
        norm_f = (sign | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
        sub_f = mant.to(tl.float32) * (1.0 / 512.0)
        sub_f = tl.where((u & 0x80) != 0, -sub_f, sub_f)
        res = tl.where(exp == 0, sub_f, norm_f)
        return res.to(tl.bfloat16) if USE_BF16 else res.to(tl.float16)

    @triton.jit
    def _solokv_decode_score_tile(
        Cr_ptr, CrS_ptr,
        Ca_ptr, CaS_ptr,
        D1_ptr, D2_ptr, Q1m_ptr, Q2m_ptr,
        Qlo_ptr, Qhi_ptr,
        Cos_ptr, Sin_ptr,
        pid_b, pid_hb, t0, t_end, scale,
        stride_crb, stride_crt, stride_crsb, stride_crst,
        stride_cab, stride_cat, stride_casb, stride_cast,
        stride_dg, stride_dr,
        stride_qmb, stride_qmhb, stride_qmg, stride_qmd,
        stride_qtb, stride_qth,
        H: tl.constexpr, G: tl.constexpr, N_REP: tl.constexpr, G_PER_BLK: tl.constexpr, H_BLK: tl.constexpr,
        R_DIM: tl.constexpr, D_ABS: tl.constexpr, D_HALF: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        HAS_NOPE: tl.constexpr, QUANT_ROPE: tl.constexpr, QUANT_ABS: tl.constexpr,
        FP8_AS_U8: tl.constexpr = False,
        USE_BF16: tl.constexpr = True,
    ):
        DOT_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        offs_t = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
        mask_t = offs_t < t_end
        offs_h = tl.arange(0, H_BLK).to(tl.int64)
        h_abs = pid_hb * H_BLK + offs_h
        mask_h = h_abs < H
        g_base = (pid_hb * H_BLK) // N_REP

        offs_dh = tl.arange(0, D_HALF).to(tl.int64)
        offs64 = tl.arange(0, 64).to(tl.int64)
        offs32 = tl.arange(0, 32).to(tl.int64)
        offs4 = tl.arange(0, 4).to(tl.int64)

        cs_ptrs = offs_t[:, None] * D_HALF + offs_dh[None, :]
        cos_t = tl.load(Cos_ptr + cs_ptrs, mask=mask_t[:, None], other=1.0).to(tl.float32)
        sin_t = tl.load(Sin_ptr + cs_ptrs, mask=mask_t[:, None], other=0.0).to(tl.float32)
        if QUANT_ROPE == 1:
            cr_sc = tl.load(
                CrS_ptr + pid_b * stride_crsb + offs_t * stride_crst,
                mask=mask_t, other=0.0, eviction_policy="evict_first",
            ).to(tl.float32)

        s_tot = tl.zeros((BLOCK_T, H_BLK), dtype=tl.float32)
        for gl in tl.static_range(G_PER_BLK):
            g = tl.minimum(g_base + gl, G - 1)
            k1 = tl.zeros((BLOCK_T, D_HALF), dtype=tl.float32)
            k2 = tl.zeros((BLOCK_T, D_HALF), dtype=tl.float32)
            if QUANT_ROPE == 2:
                for r0 in range(0, R_DIM, 64):
                    grp = r0 // 64
                    p_u8 = tl.load(
                        Cr_ptr + pid_b * stride_crb + offs_t[:, None] * stride_crt + grp * 32 + offs32[None, :],
                        mask=mask_t[:, None], other=136, eviction_policy="evict_first",
                    )
                    sg = tl.load(
                        CrS_ptr + pid_b * stride_crsb + offs_t * stride_crst + grp,
                        mask=mask_t, other=0.0, eviction_policy="evict_first",
                    ).to(tl.float32)[:, None]
                    c_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(DOT_DT)
                    c_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(DOT_DT)
                    d_lo = g * stride_dg + (r0 + offs32[:, None]) * stride_dr + offs_dh[None, :]
                    d_hi = g * stride_dg + (r0 + 32 + offs32[:, None]) * stride_dr + offs_dh[None, :]
                    k1 += tl.dot(c_lo, tl.load(D1_ptr + d_lo).to(DOT_DT)) + tl.dot(c_hi, tl.load(D1_ptr + d_hi).to(DOT_DT))
                    k2 += tl.dot(c_lo, tl.load(D2_ptr + d_lo).to(DOT_DT)) + tl.dot(c_hi, tl.load(D2_ptr + d_hi).to(DOT_DT))
            else:
                for r0 in range(0, R_DIM, 64):
                    offs_r = r0 + offs64
                    mk_r = offs_r < R_DIM
                    if QUANT_ROPE == 1 and FP8_AS_U8:
                        c_r_raw = tl.load(
                            Cr_ptr + pid_b * stride_crb + offs_t[:, None] * stride_crt + offs_r[None, :],
                            mask=mask_t[:, None] & mk_r[None, :], other=0, eviction_policy="evict_first",
                        )
                        c_r = _fp8e4m3fn_u8_to_float_dt(c_r_raw, USE_BF16)
                    else:
                        c_r = tl.load(
                            Cr_ptr + pid_b * stride_crb + offs_t[:, None] * stride_crt + offs_r[None, :],
                            mask=mask_t[:, None] & mk_r[None, :], other=0.0, eviction_policy="evict_first",
                        ).to(DOT_DT)
                    d_p = g * stride_dg + offs_r[:, None] * stride_dr + offs_dh[None, :]
                    k1 += tl.dot(c_r, tl.load(D1_ptr + d_p, mask=mk_r[:, None], other=0.0).to(DOT_DT))
                    k2 += tl.dot(c_r, tl.load(D2_ptr + d_p, mask=mk_r[:, None], other=0.0).to(DOT_DT))
                if QUANT_ROPE == 1:
                    k1 *= cr_sc[:, None]
                    k2 *= cr_sc[:, None]
            kr1 = (k1 * cos_t - k2 * sin_t).to(DOT_DT)
            kr2 = (k2 * cos_t + k1 * sin_t).to(DOT_DT)
            qm_off = pid_b * stride_qmb + pid_hb * stride_qmhb + gl * stride_qmg + offs_dh[:, None] * stride_qmd + offs_h[None, :]
            s_tot += (tl.dot(kr1, tl.load(Q1m_ptr + qm_off).to(DOT_DT)) + tl.dot(kr2, tl.load(Q2m_ptr + qm_off).to(DOT_DT))) * scale

        if HAS_NOPE:
            if QUANT_ABS == 2:
                D_HALF_ABS: tl.constexpr = D_ABS // 2
                N_GRP: tl.constexpr = D_ABS // 64
                offs_p = tl.arange(0, 128).to(tl.int64)
                qlo_base = Qlo_ptr + pid_b * stride_qtb + h_abs[None, :] * stride_qth
                qhi_base = Qhi_ptr + pid_b * stride_qtb + h_abs[None, :] * stride_qth
                for p0 in range(0, D_HALF_ABS, 128):
                    op = p0 + offs_p
                    mp = op < D_HALF_ABS
                    g_offs = (p0 // 32) + offs4
                    mg = g_offs < N_GRP
                    sg4 = tl.load(
                        CaS_ptr + pid_b * stride_casb + offs_t[:, None] * stride_cast + g_offs[None, :],
                        mask=mask_t[:, None] & mg[None, :], other=0.0, eviction_policy="evict_last",
                    ).to(tl.float32)
                    sg = tl.reshape(tl.broadcast_to(sg4[:, :, None], (BLOCK_T, 4, 32)), (BLOCK_T, 128))
                    p_u8 = tl.load(
                        Ca_ptr + pid_b * stride_cab + offs_t[:, None] * stride_cat + op[None, :],
                        mask=mask_t[:, None] & mp[None, :], other=136, eviction_policy="evict_last",
                    )
                    c_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(DOT_DT)
                    c_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(DOT_DT)
                    s_tot += tl.dot(c_lo, tl.load(qlo_base + op[:, None], mask=mp[:, None] & mask_h[None, :], other=0.0).to(DOT_DT))
                    s_tot += tl.dot(c_hi, tl.load(qhi_base + op[:, None], mask=mp[:, None] & mask_h[None, :], other=0.0).to(DOT_DT))
            else:
                offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
                qt_base = Qlo_ptr + pid_b * stride_qtb + h_abs[None, :] * stride_qth
                if QUANT_ABS == 1:
                    ca_sc = tl.load(
                        CaS_ptr + pid_b * stride_casb + offs_t * stride_cast,
                        mask=mask_t, other=0.0, eviction_policy="evict_last",
                    ).to(tl.float32)
                    s_abs = tl.zeros((BLOCK_T, H_BLK), dtype=tl.float32)
                    for d0 in range(0, D_ABS, BLOCK_D):
                        od = d0 + offs_d
                        md = od < D_ABS
                        if FP8_AS_U8:
                            c_a_raw = tl.load(
                                Ca_ptr + pid_b * stride_cab + offs_t[:, None] * stride_cat + od[None, :],
                                mask=mask_t[:, None] & md[None, :], other=0, eviction_policy="evict_last",
                            )
                            c_a = _fp8e4m3fn_u8_to_float_dt(c_a_raw, USE_BF16)
                        else:
                            c_a = tl.load(
                                Ca_ptr + pid_b * stride_cab + offs_t[:, None] * stride_cat + od[None, :],
                                mask=mask_t[:, None] & md[None, :], other=0.0, eviction_policy="evict_last",
                            ).to(DOT_DT)
                        q_a = tl.load(qt_base + od[:, None], mask=md[:, None] & mask_h[None, :], other=0.0).to(DOT_DT)
                        s_abs += tl.dot(c_a, q_a)
                    s_tot += s_abs * ca_sc[:, None]
                else:
                    for d0 in range(0, D_ABS, BLOCK_D):
                        od = d0 + offs_d
                        md = od < D_ABS
                        c_a = tl.load(
                            Ca_ptr + pid_b * stride_cab + offs_t[:, None] * stride_cat + od[None, :],
                            mask=mask_t[:, None] & md[None, :], other=0.0, eviction_policy="evict_last",
                        ).to(DOT_DT)
                        q_a = tl.load(qt_base + od[:, None], mask=md[:, None] & mask_h[None, :], other=0.0).to(DOT_DT)
                        s_tot += tl.dot(c_a, q_a)
        return s_tot

    @triton.jit
    def _solokv_decode_pv_int4_tile(
        Ca_ptr, CaS_ptr, p_dt,
        pid_b, t0, t_end, p0_d,
        stride_cab, stride_cat, stride_casb, stride_cast,
        D_ABS: tl.constexpr, BLOCK_T: tl.constexpr,
        USE_BF16: tl.constexpr = True,
    ):
        DOT_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        D_HALF_ABS: tl.constexpr = D_ABS // 2
        N_GRP: tl.constexpr = D_ABS // 64
        offs_t = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
        mt = offs_t < t_end
        offs_p = p0_d + tl.arange(0, 128).to(tl.int64)
        mp = offs_p < D_HALF_ABS
        g_offs = (p0_d // 32) + tl.arange(0, 4).to(tl.int64)
        mg = g_offs < N_GRP
        sg4 = tl.load(
            CaS_ptr + pid_b * stride_casb + offs_t[:, None] * stride_cast + g_offs[None, :],
            mask=mt[:, None] & mg[None, :], other=0.0, eviction_policy="evict_first",
        ).to(tl.float32)
        sg = tl.reshape(tl.broadcast_to(sg4[:, :, None], (BLOCK_T, 4, 32)), (BLOCK_T, 128))
        p_u8 = tl.load(
            Ca_ptr + pid_b * stride_cab + offs_t[:, None] * stride_cat + offs_p[None, :],
            mask=mt[:, None] & mp[None, :], other=136, eviction_policy="evict_first",
        )
        c_lo = (((p_u8 & 0x0F).to(tl.float32) - 8.0) * sg).to(DOT_DT)
        c_hi = (((p_u8 >> 4).to(tl.float32) - 8.0) * sg).to(DOT_DT)
        return tl.dot(p_dt, c_lo), tl.dot(p_dt, c_hi)

    @triton.jit
    def _solokv_decode_pv_dense_tile(
        Ca_ptr, CaS_ptr, p_dt,
        pid_b, t0, t_end, d0,
        stride_cab, stride_cat, stride_casb, stride_cast,
        D_ABS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        QUANT_ABS: tl.constexpr, FP8_AS_U8: tl.constexpr = False,
        USE_BF16: tl.constexpr = True,
    ):
        DOT_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        offs_t = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
        mt = offs_t < t_end
        offs_d = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
        md = offs_d < D_ABS
        if QUANT_ABS == 1 and FP8_AS_U8:
            c_a_raw = tl.load(
                Ca_ptr + pid_b * stride_cab + offs_t[:, None] * stride_cat + offs_d[None, :],
                mask=mt[:, None] & md[None, :], other=0, eviction_policy="evict_first",
            )
            c_a = _fp8e4m3fn_u8_to_float_dt(c_a_raw, USE_BF16)
        else:
            c_a = tl.load(
                Ca_ptr + pid_b * stride_cab + offs_t[:, None] * stride_cat + offs_d[None, :],
                mask=mt[:, None] & md[None, :], other=0.0, eviction_policy="evict_first",
            ).to(DOT_DT)
        if QUANT_ABS == 1 and (not USE_BF16):
            sc = tl.load(CaS_ptr + pid_b * stride_casb + offs_t * stride_cast, mask=mt, other=0.0).to(tl.float32)
            c_a = (c_a.to(tl.float32) * sc[:, None]).to(DOT_DT)
        return tl.dot(p_dt, c_a)

    @triton.jit
    def _solokv_flash_decode_split_kernel(
        Cr_ptr, CrS_ptr,
        Ca_ptr, CaS_ptr,
        D1_ptr, D2_ptr, Q1m_ptr, Q2m_ptr,
        Qlo_ptr, Qhi_ptr,
        Cos_ptr, Sin_ptr,
        M_ptr, L_ptr, OutLo_ptr, OutHi_ptr,
        T, NUM_SPLITS, scale,
        stride_crb, stride_crt, stride_crsb, stride_crst,
        stride_cab, stride_cat, stride_casb, stride_cast,
        stride_dg, stride_dr,
        stride_qmb, stride_qmhb, stride_qmg, stride_qmd,
        stride_qtb, stride_qth,
        stride_mb, stride_ms,
        stride_ob, stride_os, stride_oh,
        H: tl.constexpr, G: tl.constexpr, N_REP: tl.constexpr, G_PER_BLK: tl.constexpr, H_BLK: tl.constexpr,
        R_DIM: tl.constexpr, D_ABS: tl.constexpr, D_HALF: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
        HAS_NOPE: tl.constexpr, QUANT_ROPE: tl.constexpr, QUANT_ABS: tl.constexpr,
        FP8_AS_U8: tl.constexpr = False,
        USE_BF16: tl.constexpr = True,
    ):
        """High-occupancy Split-KV FlashDecode kernel:
        keeps `p_dt [16, 64]` directly in registers (4 regs/thread) with zero `[B, H, max_t]` score/prob buffers,
        reusing `C_abs[t0:t0+64]` hot from L1/L2 cache while `OutPart` (`<= 5 MB`) stays pinned in L2.
        """
        DOT_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hb = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)

        offs_h = tl.arange(0, H_BLK).to(tl.int64)
        h_abs = pid_hb * H_BLK + offs_h
        mask_h = h_abs < H

        tiles_total = tl.cdiv(T, BLOCK_T)
        tiles_per_split = tl.cdiv(tiles_total, NUM_SPLITS)
        split_len = tiles_per_split * BLOCK_T
        t_start = pid_s * split_len
        t_end = tl.minimum(T, t_start + split_len)

        ml_ptrs = pid_b * stride_mb + pid_s * stride_ms + h_abs
        if t_start >= T:
            tl.store(M_ptr + ml_ptrs, -1.0e30, mask=mask_h)
            tl.store(L_ptr + ml_ptrs, 0.0, mask=mask_h)
            return

        m_i = tl.full((H_BLK,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((H_BLK,), dtype=tl.float32)

        for t0 in range(t_start, t_end, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
            mt = offs_t < t_end
            s_tile = _solokv_decode_score_tile(
                Cr_ptr, CrS_ptr, Ca_ptr, CaS_ptr,
                D1_ptr, D2_ptr, Q1m_ptr, Q2m_ptr, Qlo_ptr, Qhi_ptr,
                Cos_ptr, Sin_ptr,
                pid_b, pid_hb, t0, t_end, scale,
                stride_crb, stride_crt, stride_crsb, stride_crst,
                stride_cab, stride_cat, stride_casb, stride_cast,
                stride_dg, stride_dr,
                stride_qmb, stride_qmhb, stride_qmg, stride_qmd,
                stride_qtb, stride_qth,
                H=H, G=G, N_REP=N_REP, G_PER_BLK=G_PER_BLK, H_BLK=H_BLK,
                R_DIM=R_DIM, D_ABS=D_ABS, D_HALF=D_HALF,
                BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
                HAS_NOPE=HAS_NOPE, QUANT_ROPE=QUANT_ROPE, QUANT_ABS=QUANT_ABS,
                FP8_AS_U8=FP8_AS_U8, USE_BF16=USE_BF16,
            )
            s_m = tl.where(mt[:, None] & mask_h[None, :], s_tile, -1.0e30)
            m_blk = tl.max(s_m, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_i > -1.0e29, tl.exp(m_i - m_new), 0.0)
            p = tl.where(mt[:, None] & mask_h[None, :], tl.exp(s_tile - m_new[None, :]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

            if QUANT_ABS == 1 and USE_BF16:
                sc = tl.load(CaS_ptr + pid_b * stride_casb + offs_t * stride_cast, mask=mt, other=0.0).to(tl.float32)
                p_dt = (tl.trans(p) * sc[None, :]).to(DOT_DT)
            else:
                p_dt = tl.trans(p).to(DOT_DT)

            if QUANT_ABS == 2:
                D_HALF_ABS: tl.constexpr = D_ABS // 2
                for p0_d in range(0, D_HALF_ABS, 128):
                    acc_lo, acc_hi = _solokv_decode_pv_int4_tile(
                        Ca_ptr, CaS_ptr, p_dt, pid_b, t0, t_end, p0_d,
                        stride_cab, stride_cat, stride_casb, stride_cast,
                        D_ABS=D_ABS, BLOCK_T=BLOCK_T, USE_BF16=USE_BF16,
                    )
                    offs_p = p0_d + tl.arange(0, 128).to(tl.int64)
                    mp = offs_p < D_HALF_ABS
                    o_ptrs = pid_b * stride_ob + pid_s * stride_os + h_abs[:, None] * stride_oh + offs_p[None, :]
                    omk = mask_h[:, None] & mp[None, :]
                    if t0 > t_start:
                        acc_lo += tl.load(OutLo_ptr + o_ptrs, mask=omk, other=0.0, eviction_policy="evict_last") * alpha[:, None]
                        acc_hi += tl.load(OutHi_ptr + o_ptrs, mask=omk, other=0.0, eviction_policy="evict_last") * alpha[:, None]
                    tl.store(OutLo_ptr + o_ptrs, acc_lo, mask=omk, eviction_policy="evict_last")
                    tl.store(OutHi_ptr + o_ptrs, acc_hi, mask=omk, eviction_policy="evict_last")
            else:
                for d0 in range(0, D_ABS, BLOCK_D):
                    acc = _solokv_decode_pv_dense_tile(
                        Ca_ptr, CaS_ptr, p_dt, pid_b, t0, t_end, d0,
                        stride_cab, stride_cat, stride_casb, stride_cast,
                        D_ABS=D_ABS, BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
                        QUANT_ABS=QUANT_ABS, FP8_AS_U8=FP8_AS_U8, USE_BF16=USE_BF16,
                    )
                    offs_d = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    md = offs_d < D_ABS
                    o_ptrs = pid_b * stride_ob + pid_s * stride_os + h_abs[:, None] * stride_oh + offs_d[None, :]
                    omk = mask_h[:, None] & md[None, :]
                    if t0 > t_start:
                        acc += tl.load(OutLo_ptr + o_ptrs, mask=omk, other=0.0, eviction_policy="evict_last") * alpha[:, None]
                    tl.store(OutLo_ptr + o_ptrs, acc, mask=omk, eviction_policy="evict_last")

        tl.store(M_ptr + ml_ptrs, m_i, mask=mask_h)
        tl.store(L_ptr + ml_ptrs, l_i, mask=mask_h)

    @triton.jit
    def _solokv_flash_decode_reduce_kernel(
        M_ptr, L_ptr, PartLo_ptr, PartHi_ptr,
        Sself_ptr, Pself_ptr, Out_ptr,
        num_splits,
        stride_mb, stride_ms,
        stride_pb, stride_ps, stride_ph,
        stride_ob, stride_oh,
        H: tl.constexpr, D_ABS: tl.constexpr, QUANT_ABS: tl.constexpr,
        MAX_SPLITS: tl.constexpr = 128,
        BLOCK_S_RED: tl.constexpr = 16,
        USE_BF16: tl.constexpr = True,
    ):
        """Online LSE combine across `num_splits` + exact `s_self_bh` integration (+ fused INT4 lo/hi unpermute)."""
        OUT_DT: tl.constexpr = tl.bfloat16 if USE_BF16 else tl.float16
        bh = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        pid_b = bh // H
        pid_h = bh % H

        offs_all = tl.arange(0, MAX_SPLITS).to(tl.int64)
        mk_all = offs_all < num_splits
        ml_all = pid_b * stride_mb + offs_all * stride_ms + pid_h
        m_all = tl.load(M_ptr + ml_all, mask=mk_all, other=-1.0e30).to(tl.float32)
        l_all = tl.load(L_ptr + ml_all, mask=mk_all, other=0.0).to(tl.float32)
        s_self = tl.load(Sself_ptr + bh).to(tl.float32)

        act_all = mk_all & (l_all > 0.0)
        m_hist = tl.max(tl.where(act_all, m_all, -1.0e30), axis=0)
        m_glob = tl.maximum(s_self, m_hist)
        e_self = tl.exp(s_self - m_glob)
        w_all = tl.where(act_all, tl.exp(m_all - m_glob), 0.0)
        l_glob = e_self + tl.sum(l_all * w_all, axis=0)
        inv_l = 1.0 / tl.maximum(l_glob, 1.0e-30)

        if pid_g == 0:
            tl.store(Pself_ptr + bh, (e_self * inv_l).to(OUT_DT))

        if QUANT_ABS == 2:
            offs32 = tl.arange(0, 32).to(tl.int64)
            col_lo = pid_g * 32 + offs32
            acc_lo = tl.zeros((32,), dtype=tl.float32)
            acc_hi = tl.zeros((32,), dtype=tl.float32)
            p_base = pid_b * stride_pb + pid_h * stride_ph
            for s0 in range(0, num_splits, BLOCK_S_RED):
                os = s0 + tl.arange(0, BLOCK_S_RED).to(tl.int64)
                ms = os < num_splits
                ml_sub = pid_b * stride_mb + os * stride_ms + pid_h
                m_sub = tl.load(M_ptr + ml_sub, mask=ms, other=-1.0e30).to(tl.float32)
                l_sub = tl.load(L_ptr + ml_sub, mask=ms, other=0.0).to(tl.float32)
                sc_s = tl.where(ms & (l_sub > 0.0), tl.exp(m_sub - m_glob) * inv_l, 0.0)[:, None]
                ptrs = p_base + os[:, None] * stride_ps + col_lo[None, :]
                v_lo = tl.load(PartLo_ptr + ptrs, mask=ms[:, None], other=0.0).to(tl.float32)
                v_hi = tl.load(PartHi_ptr + ptrs, mask=ms[:, None], other=0.0).to(tl.float32)
                acc_lo += tl.sum(v_lo * sc_s, axis=0)
                acc_hi += tl.sum(v_hi * sc_s, axis=0)
            out_base = Out_ptr + pid_b * stride_ob + pid_h * stride_oh + pid_g * 64
            tl.store(out_base + offs32, acc_lo.to(OUT_DT))
            tl.store(out_base + 32 + offs32, acc_hi.to(OUT_DT))
        else:
            offs64 = tl.arange(0, 64).to(tl.int64)
            cols = pid_g * 64 + offs64
            acc = tl.zeros((64,), dtype=tl.float32)
            p_base = pid_b * stride_pb + pid_h * stride_ph
            for s0 in range(0, num_splits, BLOCK_S_RED):
                os = s0 + tl.arange(0, BLOCK_S_RED).to(tl.int64)
                ms = os < num_splits
                ml_sub = pid_b * stride_mb + os * stride_ms + pid_h
                m_sub = tl.load(M_ptr + ml_sub, mask=ms, other=-1.0e30).to(tl.float32)
                l_sub = tl.load(L_ptr + ml_sub, mask=ms, other=0.0).to(tl.float32)
                sc_s = tl.where(ms & (l_sub > 0.0), tl.exp(m_sub - m_glob) * inv_l, 0.0)[:, None]
                ptrs = p_base + os[:, None] * stride_ps + cols[None, :]
                v = tl.load(PartLo_ptr + ptrs, mask=ms[:, None], other=0.0).to(tl.float32)
                acc += tl.sum(v * sc_s, axis=0)
            out_base = Out_ptr + pid_b * stride_ob + pid_h * stride_oh + cols
            tl.store(out_base, acc.to(OUT_DT))


def quant_write_row_fp8(src_bd: torch.Tensor, dst_q_slice: torch.Tensor, dst_s_slice: torch.Tensor) -> None:
    if (not HAS_TRITON) or (not src_bd.is_cuda) or (torch.cuda.get_device_capability(src_bd.device) < (8, 9)):
        q, s = quantize_pack_fp8(src_bd)
        dst_q_slice.view(torch.uint8).copy_(q.view(torch.uint8))
        dst_s_slice.copy_(s)
        return
    B, D = src_bd.shape
    _quant_pack_row_fp8_kernel[(B,)](
        src_bd, dst_q_slice, dst_s_slice,
        src_bd.stride(0), dst_q_slice.stride(0), dst_s_slice.stride(0),
        D=D, BLOCK_D=256, num_warps=4,
    )


def quant_write_row_int4_g64(src_bd: torch.Tensor, dst_q_slice: torch.Tensor, dst_s_slice: torch.Tensor) -> None:
    if (not HAS_TRITON) or (not src_bd.is_cuda):
        q, s = quantize_pack_int4_g64(src_bd)
        dst_q_slice.copy_(q)
        dst_s_slice.copy_(s)
        return
    B, D = src_bd.shape
    n_grp = D // 64
    _quant_pack_row_int4_g64_kernel[(B, n_grp)](
        src_bd, dst_q_slice, dst_s_slice,
        src_bd.stride(0), dst_q_slice.stride(0), dst_s_slice.stride(0),
        num_warps=1,
    )


def fused_online_softmax_block(
    sc_2d: torch.Tensor,
    m_vec: torch.Tensor,
    l_vec: torch.Tensor,
    alpha_vec: torch.Tensor,
    p_out_2d: torch.Tensor,
    is_first: bool,
) -> None:
    """Fused 1-pass online-softmax over `sc_2d [Rows, K]` (`K <= 4096`) on CUDA; portable in-place fallback on CPU."""
    rows, K = sc_2d.shape
    if HAS_TRITON and sc_2d.is_cuda and K <= 4096 and p_out_2d.dtype in (torch.bfloat16, torch.float16):
        blk_k = max(64, triton.next_power_of_2(K))
        nw = 4 if blk_k <= 1024 else 8
        _online_softmax_block_kernel[(rows,)](
            sc_2d, m_vec, l_vec, alpha_vec, p_out_2d,
            K, sc_2d.stride(0), p_out_2d.stride(0),
            BLOCK_K=blk_k, FIRST_STEP=is_first, USE_BF16=(p_out_2d.dtype == torch.bfloat16),
            num_warps=nw,
        )
        return
    sc_f = sc_2d.float()
    m_blk = sc_f.amax(dim=-1)
    if is_first:
        m_vec.copy_(m_blk)
        sc_f.sub_(m_blk.unsqueeze(-1)).exp_()
        l_vec.copy_(sc_f.sum(dim=-1))
    else:
        m_new = torch.maximum(m_vec, m_blk)
        torch.exp(m_vec - m_new, out=alpha_vec)
        m_vec.copy_(m_new)
        sc_f.sub_(m_new.unsqueeze(-1)).exp_()
        l_vec.mul_(alpha_vec).add_(sc_f.sum(dim=-1))
    p_out_2d.copy_(sc_f.to(p_out_2d.dtype))


@dataclass
class SplitKVScratch:
    q1_m: torch.Tensor
    q2_m: torch.Tensor
    s_buf: torch.Tensor
    p_self: torch.Tensor
    part_pv_lo: torch.Tensor
    part_pv_hi: torch.Tensor | None
    dummy_s: torch.Tensor
    max_t: int
    max_splits_pv: int
    d_abs: int
    quant_abs: str
    part_m: torch.Tensor | None = None
    part_l: torch.Tensor | None = None


def allocate_splitkv_scratch(
    B: int,
    H: int,
    G: int,
    d_rot: int,
    d_abs: int,
    max_t: int,
    quant_abs: str,
    device: torch.device,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> SplitKVScratch:
    h_blks = (H + 15) // 16
    n_rep = H // G
    g_per_blk = max(
        ((min(H, (hb + 1) * 16) - 1) // n_rep) - ((hb * 16) // n_rep) + 1
        for hb in range(h_blks)
    )
    d_half = d_rot // 2
    if device.type == "cuda":
        n_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        target_ctas = (n_sms * 2) if (n_sms * 2 <= 256) else n_sms
    else:
        target_ctas = 128
    max_splits_pv = max(1, min(256, target_ctas // max(B * h_blks, 1)))
    if quant_abs == "int4_g64":
        p_lo = torch.empty((B, max_splits_pv, H, d_abs // 2), dtype=torch.float32, device=device)
        p_hi = torch.empty((B, max_splits_pv, H, d_abs // 2), dtype=torch.float32, device=device)
    else:
        p_lo = torch.empty((B, max_splits_pv, H, d_abs), dtype=torch.float32, device=device)
        p_hi = None
    dt = torch.float16 if compute_dtype == torch.float16 else torch.bfloat16
    return SplitKVScratch(
        q1_m=torch.zeros((B, h_blks, g_per_blk, d_half, 16), dtype=dt, device=device),
        q2_m=torch.zeros((B, h_blks, g_per_blk, d_half, 16), dtype=dt, device=device),
        # Fused Split-KV FlashDecode eliminates [B, H, max_t] score/prob HBM buffers completely.
        s_buf=torch.empty((1,), dtype=torch.float16, device=device),
        p_self=torch.empty((B, H), dtype=dt, device=device),
        part_pv_lo=p_lo,
        part_pv_hi=p_hi,
        dummy_s=torch.ones((1,), dtype=torch.float16, device=device),
        max_t=max_t,
        max_splits_pv=max_splits_pv,
        d_abs=d_abs,
        quant_abs=quant_abs,
        part_m=torch.empty((B, max_splits_pv, H), dtype=torch.float32, device=device),
        part_l=torch.empty((B, max_splits_pv, H), dtype=torch.float32, device=device),
    )


def pack_q_rot_masked(q_rot_bgnh: torch.Tensor, q1_m_out: torch.Tensor, q2_m_out: torch.Tensor) -> None:
    B, G, n_rep, d_rot = q_rot_bgnh.shape
    H = G * n_rep
    d_half = d_rot // 2
    h_blks = q1_m_out.shape[1]
    g_per_blk = q1_m_out.shape[2]
    if 16 % n_rep == 0 and H % 16 == 0:
        q_view = q_rot_bgnh.view(B, h_blks, g_per_blk, n_rep, d_rot)
        q1 = q_view[..., :d_half].transpose(-1, -2)
        q2 = q_view[..., d_half:].transpose(-1, -2)
        for gl in range(g_per_blk):
            c0 = gl * n_rep
            q1_m_out[:, :, gl, :, c0 : c0 + n_rep].copy_(q1[:, :, gl])
            q2_m_out[:, :, gl, :, c0 : c0 + n_rep].copy_(q2[:, :, gl])
    else:
        q1_m_out.zero_()
        q2_m_out.zero_()
        q_flat = q_rot_bgnh.reshape(B, H, d_rot)
        q1_t = q_flat[..., :d_half].transpose(-1, -2)
        q2_t = q_flat[..., d_half:].transpose(-1, -2)
        for hb in range(h_blks):
            h0 = hb * 16
            h1 = min(H, h0 + 16)
            g_base = h0 // n_rep
            for gl in range(g_per_blk):
                g = g_base + gl
                if g >= G:
                    break
                gh0 = max(h0, g * n_rep)
                gh1 = min(h1, (g + 1) * n_rep)
                if gh0 < gh1:
                    q1_m_out[:, hb, gl, :, gh0 - h0 : gh1 - h0].copy_(q1_t[:, :, gh0:gh1])
                    q2_m_out[:, hb, gl, :, gh0 - h0 : gh1 - h0].copy_(q2_t[:, :, gh0:gh1])


def solokv_decode_attn(
    C_rope: torch.Tensor,
    C_rope_scale: torch.Tensor | None,
    C_abs: torch.Tensor,
    C_abs_scale: torch.Tensor | None,
    d1: torch.Tensor,
    d2: torch.Tensor,
    dk_r_full: torch.Tensor,
    q_rot_bgnh: torch.Tensor,
    q_tilde_bhd: torch.Tensor | None,
    cos_full_t: torch.Tensor,
    sin_full_t: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    s_self_bh: torch.Tensor,
    T: int,
    scale: float,
    r_dim: int,
    d_abs: int,
    quant_mode: str | None = None,
    quant_rope: str | None = None,
    quant_abs: str | None = None,
    scratch: SplitKVScratch | None = None,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unified Split-KV Decode Attention with Heterogeneous Slice Precision (`quant_rope` x `quant_abs`).
    Returns `(c_bar [B, H, d_abs], p_self [B, H])` in `compute_dtype`.
    """
    q_rope_mode = normalize_quant_mode(quant_rope or quant_mode or "bf16")
    q_abs_mode = normalize_quant_mode(quant_abs or quant_mode or "bf16")
    use_triton = can_use_triton_decode(
        is_cuda=q_rot_bgnh.is_cuda,
        compute_dtype=compute_dtype,
        r_dim=r_dim,
        d_abs=d_abs,
        d_rot=q_rot_bgnh.shape[-1],
    )
    if T <= 0:
        B, G, n_rep, _ = q_rot_bgnh.shape
        H = G * n_rep
        c_zero = torch.zeros((B, H, d_abs), dtype=compute_dtype, device=q_rot_bgnh.device)
        if scratch is not None and scratch.p_self.shape == (B, H) and scratch.p_self.dtype == compute_dtype:
            scratch.p_self.fill_(1.0)
            return c_zero, scratch.p_self
        return c_zero, torch.ones((B, H), dtype=compute_dtype, device=q_rot_bgnh.device)

    if use_triton:
        B, G, n_rep, d_rot = q_rot_bgnh.shape
        H = G * n_rep
        h_blks = (H + 15) // 16
        d_half = d_rot // 2
        has_nope = q_tilde_bhd is not None
        qid_r = QUANT_MODE_TO_ID[q_rope_mode]
        qid_a = QUANT_MODE_TO_ID[q_abs_mode]

        use_bf16 = compute_dtype != torch.float16
        out_dt = torch.bfloat16 if use_bf16 else torch.float16
        if (
            scratch is None
            or scratch.part_m is None
            or scratch.part_l is None
            or scratch.q1_m.shape[0] != B
            or scratch.q1_m.shape[1] != h_blks
            or scratch.q1_m.dtype != out_dt
            or scratch.d_abs != d_abs
            or scratch.quant_abs != q_abs_mode
        ):
            scratch = allocate_splitkv_scratch(
                B, H, G, d_rot, d_abs, max(T, 256), q_abs_mode, q_rot_bgnh.device, compute_dtype=out_dt
            )

        g_per_blk = scratch.q1_m.shape[2]
        pack_q_rot_masked(q_rot_bgnh, scratch.q1_m, scratch.q2_m)

        crs = C_rope_scale if C_rope_scale is not None else scratch.dummy_s
        cas = C_abs_scale if C_abs_scale is not None else scratch.dummy_s
        crs_sb = crs.stride(0) if crs.ndim >= 2 else 0
        crs_st = crs.stride(1) if crs.ndim >= 2 else 0
        cas_sb = cas.stride(0) if cas.ndim >= 2 else 0
        cas_st = cas.stride(1) if cas.ndim >= 2 else 0

        if has_nope and qid_a == 2:
            qlo, qhi = permute_qtilde_for_int4_lo_hi(q_tilde_bhd)
        elif has_nope:
            qlo = qhi = q_tilde_bhd
        else:
            qlo = qhi = scratch.p_self

        fp8_as_u8 = (qid_r == 1 or qid_a == 1) and (torch.cuda.get_device_capability(C_abs.device) < (8, 9))
        Cr_in = C_rope.view(torch.uint8) if (fp8_as_u8 and qid_r == 1) else C_rope
        Ca_in = C_abs.view(torch.uint8) if (fp8_as_u8 and qid_a == 1) else C_abs

        num_splits = min(scratch.max_splits_pv, max(1, triton.cdiv(T, 64)))
        part_hi = scratch.part_pv_hi if (qid_a == 2 and scratch.part_pv_hi is not None) else scratch.part_pv_lo

        _solokv_flash_decode_split_kernel[(B, h_blks, num_splits)](
            Cr_in, crs, Ca_in, cas,
            d1, d2, scratch.q1_m, scratch.q2_m,
            qlo, qhi, cos_half, sin_half,
            scratch.part_m, scratch.part_l, scratch.part_pv_lo, part_hi,
            T, num_splits, float(scale),
            Cr_in.stride(0), Cr_in.stride(1), crs_sb, crs_st,
            Ca_in.stride(0), Ca_in.stride(1), cas_sb, cas_st,
            d1.stride(0), d1.stride(1),
            scratch.q1_m.stride(0), scratch.q1_m.stride(1), scratch.q1_m.stride(2), scratch.q1_m.stride(3),
            qlo.stride(0) if has_nope else 0, qlo.stride(1) if has_nope else 0,
            scratch.part_m.stride(0), scratch.part_m.stride(1),
            scratch.part_pv_lo.stride(0), scratch.part_pv_lo.stride(1), scratch.part_pv_lo.stride(2),
            H=H, G=G, N_REP=n_rep, G_PER_BLK=g_per_blk, H_BLK=16,
            R_DIM=r_dim, D_ABS=d_abs, D_HALF=d_half,
            BLOCK_T=64, BLOCK_D=128,
            HAS_NOPE=has_nope, QUANT_ROPE=qid_r, QUANT_ABS=qid_a,
            FP8_AS_U8=fp8_as_u8,
            USE_BF16=use_bf16,
            num_warps=4, num_stages=2,
        )

        c_bar = torch.empty((B, H, d_abs), dtype=out_dt, device=q_rot_bgnh.device)
        _solokv_flash_decode_reduce_kernel[(B * H, d_abs // 64)](
            scratch.part_m, scratch.part_l, scratch.part_pv_lo, part_hi,
            s_self_bh.contiguous(), scratch.p_self, c_bar,
            num_splits,
            scratch.part_m.stride(0), scratch.part_m.stride(1),
            scratch.part_pv_lo.stride(0), scratch.part_pv_lo.stride(1), scratch.part_pv_lo.stride(2),
            c_bar.stride(0), c_bar.stride(1),
            H=H, D_ABS=d_abs, QUANT_ABS=qid_a,
            MAX_SPLITS=256, BLOCK_S_RED=16,
            USE_BF16=use_bf16,
            num_warps=4,
        )
        return c_bar, scratch.p_self

    # ---- Portable Vectorized PyTorch Matrix-Absorbed Path (Heterogeneous `q_rope_mode` x `q_abs_mode`) ----
    B, G, n_rep, d_rot = q_rot_bgnh.shape
    H = G * n_rep
    if q_rope_mode == "fp8_e4m3":
        Cr = dequantize_unpack_fp8(C_rope[:, :T, :], C_rope_scale[:, :T], dtype=compute_dtype)
    elif q_rope_mode == "int4_g64":
        Cr = dequantize_unpack_int4_g64(C_rope[:, :T, :], C_rope_scale[:, :T, :], dtype=compute_dtype)
    else:
        Cr = C_rope[:, :T, :].to(compute_dtype)

    if q_abs_mode == "fp8_e4m3":
        Ca = dequantize_unpack_fp8(C_abs[:, :T, :], C_abs_scale[:, :T], dtype=compute_dtype)
    elif q_abs_mode == "int4_g64":
        Ca = dequantize_unpack_int4_g64(C_abs[:, :T, :], C_abs_scale[:, :T, :], dtype=compute_dtype)
    else:
        Ca = C_abs[:, :T, :].to(compute_dtype)

    kr_pre = F.linear(Cr, dk_r_full.to(compute_dtype)).view(B, T, G, d_rot).transpose(1, 2)
    kr_rot = apply_partial_rope_hf(kr_pre, cos_full_t.to(compute_dtype), sin_full_t.to(compute_dtype))
    sc_rot = torch.matmul(q_rot_bgnh.float() * scale, kr_rot.float().transpose(-1, -2)).reshape(B, H, T)
    if q_tilde_bhd is not None:
        sc_abs = torch.bmm(q_tilde_bhd.float(), Ca.float().transpose(1, 2))
        sc_far = sc_rot + sc_abs
    else:
        sc_far = sc_rot

    p_all = F.softmax(torch.cat([sc_far, s_self_bh.float().unsqueeze(-1)], dim=-1), dim=-1).to(compute_dtype)
    p_far = p_all[..., :T]
    p_self = p_all[..., T]
    c_bar = torch.bmm(p_far, Ca)
    return c_bar, p_self
