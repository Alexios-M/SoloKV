#!/usr/bin/env python3
"""Deterministic Golden Reference Generator & Numerical Verifier for SoloKV Ports.

Covers universal SoloKV / DELOS architectural branches without requiring large model downloads:
  1. Partial-RoPE GQA (`0 < d_rot < hd`, e.g. Qwen4 / Qwen3.8 / DeepSeek-style hybrid backbones)
  2. Full-RoPE GQA    (`d_rot == hd`, `d_nope == 0`, e.g. Llama / Qwen3 dense-style backbones)
  3. All 4 tiers (`bf16`, `fp8`, `int4`, `extreme`) + 16-byte aligned paged row pack/unpack
  4. NeoX half-split vs. adjacent interleaved RoPE load-time permutation equivalence
  5. Path A (Explicit KV Reconstruction) vs. Path B (Matrix-Absorbed Decode) equivalence across
     short and long historical positions (`pos = 0 .. 65536`) + current-token causal attention
  6. `.safetensors` (`solokv_v2`) and `.gguf` v3 (`solokv.*`) export & external `.npz` verification

Usage:
  python scripts/verify_reference.py
  python scripts/verify_reference.py --out-dir ./tmp_solokv_ref
  python scripts/verify_reference.py --ref ./tmp_solokv_ref --check ./candidate_dump.npz
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from solokv.codec import SoloKVCodec
from solokv.gguf_export import export_safetensors_to_gguf
from solokv.kernels import (
    apply_partial_rope_hf,
    dequantize_unpack_fp8,
    dequantize_unpack_int4_g64,
    quantize_pack_fp8,
    quantize_pack_int4_g64,
    resolve_slice_quants,
)
from solokv.vllm_plugin import SoloKVPagedLayout


def build_rope_cache(positions: torch.Tensor, d_rot: int, theta: float = 1_000_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds NeoX half-split `(cos, sin)` of shape `[1, len(positions), d_rot]` in float32."""
    d2 = d_rot // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, d2, dtype=torch.float64) / float(d2)))
    angles = positions.to(torch.float64).unsqueeze(-1) * inv_freq.unsqueeze(0)
    ang_full = torch.cat([angles, angles], dim=-1)
    return ang_full.cos().float().unsqueeze(0), ang_full.sin().float().unsqueeze(0)


def apply_interleaved_rope(x: torch.Tensor, cos_half: torch.Tensor, sin_half: torch.Tensor) -> torch.Tensor:
    """Applies adjacent-pair `[2i, 2i+1]` RoPE to the leading `d_rot = 2 * cos_half.shape[-1]` channels."""
    d_rot = cos_half.shape[-1] * 2
    xr = x[..., :d_rot]
    x_even = xr[..., 0::2]
    x_odd = xr[..., 1::2]
    c = cos_half.unsqueeze(1)
    s = sin_half.unsqueeze(1)
    y_even = x_even * c - x_odd * s
    y_odd = x_odd * c + x_even * s
    yr = torch.stack([y_even, y_odd], dim=-1).reshape(*xr.shape)
    return yr if d_rot == x.shape[-1] else torch.cat([yr, x[..., d_rot:]], dim=-1)


def pack_paged_row(c_r: torch.Tensor, c_a: torch.Tensor, layout: SoloKVPagedLayout) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packs `c_r [T, r_dim]` and `c_a [T, d_abs]` into a 16B-aligned `[T, layout.row_bytes]` uint8 row buffer
    and unpacks back to `(c_r_hat, c_a_hat)` in float32."""
    T = c_r.shape[0]
    row = torch.zeros((T, layout.row_bytes), dtype=torch.uint8)

    if layout.qid_rope == 0:
        cr_bf16 = c_r.to(torch.bfloat16).contiguous()
        row[:, layout.off_cr : layout.off_cr + layout.r_dim * 2] = cr_bf16.view(torch.uint8)
        cr_hat = row[:, layout.off_cr : layout.off_cr + layout.r_dim * 2].contiguous().view(torch.bfloat16).float()
    elif layout.qid_rope == 1:
        qr, sr = quantize_pack_fp8(c_r)
        row[:, layout.off_cr : layout.off_cr + layout.r_dim] = qr.view(torch.uint8)
        row[:, layout.off_crs : layout.off_crs + 2] = sr.view(torch.uint8).reshape(T, 2)
        cr_hat = dequantize_unpack_fp8(
            row[:, layout.off_cr : layout.off_cr + layout.r_dim],
            row[:, layout.off_crs : layout.off_crs + 2].contiguous().view(torch.float16).reshape(T),
            dtype=torch.float32,
        )
    else:
        qr, sr = quantize_pack_int4_g64(c_r)
        nb = layout.r_dim // 2
        ns = (layout.r_dim // 64) * 2
        row[:, layout.off_cr : layout.off_cr + nb] = qr
        row[:, layout.off_crs : layout.off_crs + ns] = sr.view(torch.uint8).reshape(T, ns)
        cr_hat = dequantize_unpack_int4_g64(
            row[:, layout.off_cr : layout.off_cr + nb],
            row[:, layout.off_crs : layout.off_crs + ns].contiguous().view(torch.float16).reshape(T, layout.r_dim // 64),
            dtype=torch.float32,
        )

    if layout.qid_abs == 0:
        ca_bf16 = c_a.to(torch.bfloat16).contiguous()
        row[:, layout.off_ca : layout.off_ca + layout.d_abs * 2] = ca_bf16.view(torch.uint8)
        ca_hat = row[:, layout.off_ca : layout.off_ca + layout.d_abs * 2].contiguous().view(torch.bfloat16).float()
    elif layout.qid_abs == 1:
        qa, sa = quantize_pack_fp8(c_a)
        row[:, layout.off_ca : layout.off_ca + layout.d_abs] = qa.view(torch.uint8)
        row[:, layout.off_cas : layout.off_cas + 2] = sa.view(torch.uint8).reshape(T, 2)
        ca_hat = dequantize_unpack_fp8(
            row[:, layout.off_ca : layout.off_ca + layout.d_abs],
            row[:, layout.off_cas : layout.off_cas + 2].contiguous().view(torch.float16).reshape(T),
            dtype=torch.float32,
        )
    else:
        qa, sa = quantize_pack_int4_g64(c_a)
        nb = layout.d_abs // 2
        ns = (layout.d_abs // 64) * 2
        row[:, layout.off_ca : layout.off_ca + nb] = qa
        row[:, layout.off_cas : layout.off_cas + ns] = sa.view(torch.uint8).reshape(T, ns)
        ca_hat = dequantize_unpack_int4_g64(
            row[:, layout.off_ca : layout.off_ca + nb],
            row[:, layout.off_cas : layout.off_cas + ns].contiguous().view(torch.float16).reshape(T, layout.d_abs // 64),
            dtype=torch.float32,
        )

    return row, cr_hat, ca_hat


def make_synthetic_codec(
    *,
    L_fa: int,
    G: int,
    hd: int,
    d_rot: int,
    r_dim: int,
    d_abs: int,
    tier: str,
    seed: int = 20261230,
) -> SoloKVCodec:
    """Builds a well-conditioned orthogonal-subspace `SoloKVCodec` for deterministic testing."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    d_nope = hd - d_rot
    D_kr = G * d_rot
    D_kn = G * d_nope
    D_kv = G * hd
    qr, qa = resolve_slice_quants(tier)

    # Orthogonal cross-layer subspaces so E_l @ D_l ≈ I and cross-layer interference is small
    u_r, _ = torch.linalg.qr(torch.randn((r_dim, L_fa * D_kr), generator=gen, dtype=torch.float32).t())
    E_kr = u_r.t().reshape(r_dim, L_fa, D_kr).permute(1, 0, 2).contiguous()
    D_kr = E_kr.transpose(1, 2).contiguous()

    init: dict[str, torch.Tensor] = {
        "E_k_rope": E_kr,
        "D_k_rope": D_kr,
        "far_k_log_scale": torch.linspace(-0.08, 0.08, steps=L_fa * G, dtype=torch.float32).reshape(L_fa, G),
    }

    u_a, _ = torch.linalg.qr(torch.randn((d_abs, L_fa * (D_kn + D_kv)), generator=gen, dtype=torch.float32).t())
    u_a_t = u_a.t()
    if d_nope > 0:
        ekn = u_a_t[:, : L_fa * D_kn].reshape(d_abs, L_fa, D_kn).permute(1, 0, 2).contiguous()
        init["E_k_nope"] = ekn
        init["D_k_nope"] = ekn.transpose(1, 2).contiguous()
    ev = u_a_t[:, L_fa * D_kn :].reshape(d_abs, L_fa, D_kv).permute(1, 0, 2).contiguous()
    init["E_v"] = ev
    init["D_v"] = ev.transpose(1, 2).contiguous()

    return SoloKVCodec(
        L_fa=L_fa,
        G=G,
        hd=hd,
        d_rot=d_rot,
        d_slot=r_dim + d_abs,
        block_rope_dims=r_dim,
        tier=tier,
        quant_rope=qr,
        quant_abs=qa,
        model_id=f"solokv/ref-{ 'partial' if d_nope > 0 else 'full' }-rope",
        init_tensors=init,
        meta={"hadamard_rope": qr != "bf16", "hadamard_abs": qa != "bf16", "hadamard_folded": (qr != "bf16" or qa != "bf16")},
    )


def run_case(
    name: str,
    *,
    L_fa: int,
    H: int,
    G: int,
    hd: int,
    d_rot: int,
    r_dim: int,
    d_abs: int,
    tier: str = "int4",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20270101 + (17 if d_rot < hd else 31))
    d_nope = hd - d_rot
    n_rep = H // G
    sm_scale = 1.0 / math.sqrt(hd)

    codec = make_synthetic_codec(L_fa=L_fa, G=G, hd=hd, d_rot=d_rot, r_dim=r_dim, d_abs=d_abs, tier=tier)
    # Include both short and long historical positions (0..65536) to catch RoPE ordering / phase drift bugs
    pos_hist = torch.tensor([0, 1, 2, 7, 64, 1024, 4096, 65536], dtype=torch.int64)
    pos_cur = torch.tensor([65537], dtype=torch.int64)
    T = pos_hist.shape[0]

    k_hist_pre = torch.randn((L_fa, T, G, hd), generator=gen, dtype=torch.float32) * 0.6
    v_hist_raw = torch.randn((L_fa, T, G, hd), generator=gen, dtype=torch.float32) * 0.6
    q_cur_pre = torch.randn((L_fa, 1, H, hd), generator=gen, dtype=torch.float32) * 0.6
    k_cur_pre = torch.randn((L_fa, 1, G, hd), generator=gen, dtype=torch.float32) * 0.6
    v_cur_raw = torch.randn((L_fa, 1, G, hd), generator=gen, dtype=torch.float32) * 0.6

    # Stage 4: FP32 cross-layer accumulation before quantization
    stage_r = torch.zeros((T, r_dim), dtype=torch.float32)
    stage_a = torch.zeros((T, d_abs), dtype=torch.float32)
    for l in range(L_fa):
        dc = codec.encode_layer(l, k_hist_pre[l].unsqueeze(0), v_hist_raw[l].unsqueeze(0), torch.float32).squeeze(0)
        stage_r += dc[:, :r_dim]
        stage_a += dc[:, r_dim:]

    qr, qa = resolve_slice_quants(tier)
    layout = SoloKVPagedLayout._from_parts(tier, qr, qa, r_dim, d_abs)
    packed_rows, cr_hat, ca_hat = pack_paged_row(stage_r, stage_a, layout)

    cos_hist, sin_hist = build_rope_cache(pos_hist, d_rot)
    cos_cur, sin_cur = build_rope_cache(pos_cur, d_rot)

    # Verify NeoX half-split vs. interleaved RoPE load-time permutation equivalence on layer 0
    d2 = d_rot // 2
    idx_int = torch.tensor([j for i in range(d2) for j in (i, i + d2)], dtype=torch.int64)
    ek_int = codec.E_k_rope.view(L_fa, r_dim, G, d_rot)[:, :, :, idx_int].reshape(L_fa, r_dim, G * d_rot)
    dk_int = codec.D_k_rope.view(L_fa, G, d_rot, r_dim)[:, :, idx_int, :].reshape(L_fa, G * d_rot, r_dim)
    k0_int = k_hist_pre[0, :, :, :d_rot][:, :, idx_int].reshape(T, G * d_rot)
    c0_neox = k_hist_pre[0, :, :, :d_rot].reshape(T, G * d_rot) @ codec.E_k_rope[0].t()
    c0_int = k0_int @ ek_int[0].t()
    rope_enc_diff = float((c0_neox - c0_int).abs().max().item())
    assert rope_enc_diff < 1e-5, f"Interleaved load-time E_k_rope permutation mismatch: {rope_enc_diff}"

    kr0_neox = apply_partial_rope_hf(
        (c0_neox @ codec.D_k_rope[0].t()).view(1, T, G, d_rot).transpose(1, 2), cos_hist, sin_hist
    )
    kr0_int = apply_interleaved_rope(
        (c0_int @ dk_int[0].t()).view(1, T, G, d_rot).transpose(1, 2), cos_hist[..., :d2], sin_hist[..., :d2]
    )
    q0_neox = apply_partial_rope_hf(q_cur_pre[0, :, :, :d_rot].unsqueeze(0).transpose(1, 2), cos_cur, sin_cur)
    q0_int_pre = q_cur_pre[0, :, :, :d_rot][:, :, idx_int].unsqueeze(0).transpose(1, 2)
    q0_int = apply_interleaved_rope(q0_int_pre, cos_cur[..., :d2], sin_cur[..., :d2])
    score_neox = torch.einsum("bghd,bgtd->bght", q0_neox.view(1, G, n_rep, d_rot), kr0_neox)
    score_int = torch.einsum("bghd,bgtd->bght", q0_int.view(1, G, n_rep, d_rot), kr0_int)
    rope_score_diff = float((score_neox - score_int).abs().max().item())
    assert rope_score_diff < 1e-4, f"Interleaved RoPE dot-product mismatch: {rope_score_diff}"

    # Stage 5: Path A (Explicit Reconstruction) vs. Path B (Matrix-Absorbed Decode) across all L_fa layers
    out_a_layers = []
    out_b_layers = []
    max_path_diff = 0.0
    min_path_cos = 1.0

    for l in range(L_fa):
        k_sc = torch.exp(codec.far_k_log_scale[l].clamp(-1.5, 1.5)).float()  # [G]
        dkr_sc = codec.D_k_rope[l].float().view(G, d_rot, r_dim) * k_sc.view(G, 1, 1)
        dkn_sc = (
            codec.D_k_nope[l].float().view(G, d_nope, d_abs) * k_sc.view(G, 1, 1)
            if (d_nope > 0 and codec.D_k_nope is not None)
            else None
        )
        dv_g = codec.D_v[l].float().view(G, hd, d_abs)

        q_rot = apply_partial_rope_hf(q_cur_pre[l].unsqueeze(0).transpose(1, 2), cos_cur, sin_cur).view(G, n_rep, hd)
        k_cur_rot = apply_partial_rope_hf(k_cur_pre[l].unsqueeze(0).transpose(1, 2), cos_cur, sin_cur).view(G, 1, hd)
        v_cur_g = v_cur_raw[l].transpose(0, 1).contiguous()  # [G, 1, hd]

        # Path A: Explicit KV reconstruction + historical RoPE at pos_hist
        kr_hist_pre = torch.einsum("tr,gdr->gtd", cr_hat, dkr_sc).unsqueeze(0)  # [1, G, T, d_rot]
        kr_hist_rot = apply_partial_rope_hf(kr_hist_pre, cos_hist, sin_hist).squeeze(0)  # [G, T, d_rot]
        if dkn_sc is not None:
            kn_hist = torch.einsum("ta,gda->gtd", ca_hat, dkn_sc)
            k_hist_full = torch.cat([kr_hist_rot, kn_hist], dim=-1)
        else:
            k_hist_full = kr_hist_rot
        v_hist_full = torch.einsum("ta,gda->gtd", ca_hat, dv_g)

        k_all = torch.cat([k_hist_full, k_cur_rot], dim=1)  # [G, T+1, hd]
        v_all = torch.cat([v_hist_full, v_cur_g], dim=1)    # [G, T+1, hd]
        logits_a = torch.einsum("grh,gth->grt", q_rot, k_all) * sm_scale
        probs_a = torch.softmax(logits_a, dim=-1)
        out_a = torch.einsum("grt,gth->grh", probs_a, v_all).reshape(H, hd)

        # Path B: Matrix-absorbed decode (zero materialization of [G, T, d_nope] or [G, T, hd] V)
        logits_hist_r = torch.einsum("grd,gtd->grt", q_rot[:, :, :d_rot], kr_hist_rot)
        if dkn_sc is not None:
            q_tilde = torch.einsum("grd,gda->gra", q_rot[:, :, d_rot:], dkn_sc)
            logits_hist_n = torch.einsum("gra,ta->grt", q_tilde, ca_hat)
        else:
            logits_hist_n = 0.0
        logits_hist_b = (logits_hist_r + logits_hist_n) * sm_scale
        logits_cur_b = (torch.einsum("grh,gh->gr", q_rot, k_cur_rot[:, 0, :]).unsqueeze(-1)) * sm_scale
        probs_b = torch.softmax(torch.cat([logits_hist_b, logits_cur_b], dim=-1), dim=-1)

        c_bar = torch.einsum("grt,ta->gra", probs_b[:, :, :T], ca_hat)
        out_hist_b = torch.einsum("gra,gha->grh", c_bar, dv_g)
        out_b = (out_hist_b + probs_b[:, :, T:] * v_cur_g).reshape(H, hd)

        diff = float((out_a - out_b).abs().max().item())
        cos_sim = float(torch.nn.functional.cosine_similarity(out_a.flatten(), out_b.flatten(), dim=0).item())
        max_path_diff = max(max_path_diff, diff)
        min_path_cos = min(min_path_cos, cos_sim)
        assert diff < 1e-5 and cos_sim > 0.999999, f"[{name}] Path A vs B mismatch on layer {l}: diff={diff}, cos={cos_sim}"
        out_a_layers.append(out_a)
        out_b_layers.append(out_b)

    attn_out = torch.stack(out_b_layers, dim=0)  # [L_fa, H, hd]

    if out_dir is not None:
        case_dir = out_dir / name
        case_dir.mkdir(parents=True, exist_ok=True)
        st_path = case_dir / f"solokv_{tier}.safetensors"
        gguf_path = case_dir / f"solokv_{tier}.gguf"
        codec.save_safetensors(st_path, save_dtype=torch.bfloat16)
        export_safetensors_to_gguf(st_path, gguf_path, dtype="f32")
        np.savez(
            case_dir / "golden_vectors.npz",
            pos_hist=pos_hist.numpy(),
            pos_cur=pos_cur.numpy(),
            k_hist_pre=k_hist_pre.numpy(),
            v_hist_raw=v_hist_raw.numpy(),
            q_cur_pre=q_cur_pre.numpy(),
            k_cur_pre=k_cur_pre.numpy(),
            v_cur_raw=v_cur_raw.numpy(),
            stage_r_fp32=stage_r.numpy(),
            stage_a_fp32=stage_a.numpy(),
            packed_rows_u8=packed_rows.numpy(),
            slot_cr_unpacked=cr_hat.numpy(),
            slot_ca_unpacked=ca_hat.numpy(),
            attn_out=attn_out.numpy(),
        )

    return {
        "case": name,
        "tier": tier,
        "L_fa": L_fa,
        "H": H,
        "G": G,
        "hd": hd,
        "d_rot": d_rot,
        "d_nope": d_nope,
        "r_dim": r_dim,
        "d_abs": d_abs,
        "row_bytes_aligned16": layout.row_bytes,
        "rope_interleaved_enc_diff": rope_enc_diff,
        "rope_interleaved_score_diff": rope_score_diff,
        "path_a_vs_b_max_abs_diff": max_path_diff,
        "path_a_vs_b_min_cosine": min_path_cos,
    }


def check_candidate_dump(ref_dir: Path, cand_npz: Path, cos_threshold: float = 0.995) -> int:
    """Validates an external engine's `.npz` dump (`attn_out`, optional `slot_cr_unpacked`, `slot_ca_unpacked`)."""
    ref_npz = ref_dir / "golden_vectors.npz" if (ref_dir / "golden_vectors.npz").is_file() else (ref_dir / "partial_rope_int4" / "golden_vectors.npz")
    if not ref_npz.is_file():
        print(f"[FAIL] Reference golden_vectors.npz not found under {ref_dir}", file=sys.stderr)
        return 1

    ref = np.load(ref_npz)
    cand = np.load(cand_npz)
    if "attn_out" not in cand:
        print(f"[FAIL] Candidate dump {cand_npz} must contain 'attn_out' of shape {ref['attn_out'].shape}", file=sys.stderr)
        return 1

    r_out = ref["attn_out"].astype(np.float64).ravel()
    c_out = cand["attn_out"].astype(np.float64).ravel()
    if r_out.shape != c_out.shape:
        print(f"[FAIL] Shape mismatch: candidate {cand['attn_out'].shape} vs reference {ref['attn_out'].shape}", file=sys.stderr)
        return 1

    denom = max(float(np.linalg.norm(r_out) * np.linalg.norm(c_out)), 1e-12)
    cos = float(np.dot(r_out, c_out) / denom)
    max_diff = float(np.max(np.abs(r_out - c_out)))

    for opt_key in ("slot_cr_unpacked", "slot_ca_unpacked"):
        if opt_key in cand:
            ro = ref[opt_key].astype(np.float64).ravel()
            co = cand[opt_key].astype(np.float64).ravel()
            scos = float(np.dot(ro, co) / max(float(np.linalg.norm(ro) * np.linalg.norm(co)), 1e-12))
            print(f"[CHECK] {opt_key}: cosine={scos:.6f}, max_abs_diff={float(np.max(np.abs(ro - co))):.6f}")
            if scos < cos_threshold:
                print(f"[FAIL] {opt_key} cosine {scos:.6f} < threshold {cos_threshold}", file=sys.stderr)
                return 1

    print(f"[CHECK] attn_out: cosine={cos:.6f}, max_abs_diff={max_diff:.6f} (threshold={cos_threshold})")
    if not np.isfinite(cos) or cos < cos_threshold:
        print(f"[FAIL] Candidate attention output cosine {cos:.6f} < {cos_threshold}", file=sys.stderr)
        return 1
    print("[PASS] Candidate engine output matches SoloKV golden reference.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SoloKV golden reference vector generator and parity verifier.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory to export golden .safetensors, .gguf, and .npz vectors.")
    ap.add_argument("--ref", type=Path, default=None, help="Reference directory previously created with --out-dir.")
    ap.add_argument("--check", type=Path, default=None, help="Candidate .npz file dumped by a target engine port.")
    ap.add_argument("--cos-threshold", type=float, default=0.995, help="Minimum cosine similarity for --check (default: 0.995).")
    args = ap.parse_args()

    if args.check is not None:
        if args.ref is None:
            print("[ERROR] --check requires --ref <reference_dir>", file=sys.stderr)
            return 2
        return check_candidate_dump(args.ref, args.check, cos_threshold=args.cos_threshold)

    results = []
    for tier in ("bf16", "fp8", "int4", "extreme"):
        r_dim, d_abs = (64, 192) if tier == "extreme" else (128, 384)
        results.append(
            run_case(
                f"partial_rope_{tier}",
                L_fa=4, H=8, G=2, hd=128, d_rot=32, r_dim=r_dim, d_abs=d_abs, tier=tier, out_dir=args.out_dir,
            )
        )
    results.append(
        run_case(
            "full_rope_int4",
            L_fa=4, H=8, G=2, hd=64, d_rot=64, r_dim=128, d_abs=128, tier="int4", out_dir=args.out_dir,
        )
    )

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "manifest.json").write_text(json.dumps({"cases": results}, indent=2), encoding="utf-8")

    for r in results:
        print(
            f"[OK] {r['case']:<20} row={r['row_bytes_aligned16']:>4}B | "
            f"RoPE-perm diff={r['rope_interleaved_score_diff']:.2e} | "
            f"Path A vs B max_diff={r['path_a_vs_b_max_abs_diff']:.2e} (cos={r['path_a_vs_b_min_cosine']:.7f})"
        )
    print(f"[ALL {len(results)}/{len(results)} SOLOKV GOLDEN REFERENCE CHECKS PASSED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
