"""SoloKV Codec: Sensitivity-Weighted Closed-Form SVD, Hadamard Low-Bit Folding & Safetensors I/O.

Exports 4 calibrated `.safetensors` shared-KV tiers from frozen pretrained backbones:
  - `solokv_bf16.safetensors`    : 16-bit shared KV cache (`5x` on Qwen4-35B-A3B)
  - `solokv_fp8.safetensors`     : BF16 rotary + Hadamard-folded FP8 absorbed slice (`10x`)
  - `solokv_int4.safetensors`    : Hadamard-folded FP8 rotary + group-64 INT4 absorbed slice (`20x`)
  - `solokv_extreme.safetensors` : Compact-width FP8 rotary + group-64 INT4 absorbed slice (`40x`)
"""
from __future__ import annotations

import copy
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .backbone import SoloKVBackbone
from .kernels import normalize_quant_mode, resolve_slice_quants

_HF_CACHE_RE = re.compile(r"models--([^/\\]+?)--([^/\\]+)")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*/[\w.\-]+$")


def sanitize_model_id(model_id: str | Path | None) -> str:
    """Returns a portable model id: `org/repo` for hub ids, the folder name for local paths.

    Never returns absolute paths such as `/content/...` or `E:\\...` (they leak into published headers).
    HF cache paths (`.../models--org--repo/snapshots/<sha>`) map back to `org/repo`.
    """
    if model_id is None:
        return ""
    s = str(model_id).strip()
    if not s:
        return ""
    norm = s.replace("\\", "/")
    m = _HF_CACHE_RE.search(norm)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    is_drive = len(norm) > 1 and norm[1] == ":" and norm[0].isalpha()
    looks_path = is_drive or norm.startswith(("/", "~", "./", "../")) or norm in (".", "..")
    if not looks_path and _REPO_ID_RE.match(norm) and not Path(s).exists():
        return norm
    name = [p for p in norm.rstrip("/").split("/") if p and p not in (".", "..")]
    if not name:
        return Path(s).resolve().name
    return name[-1] if not (is_drive and len(name) == 1) else ""


def _package_version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except Exception:
        try:
            from importlib.metadata import version

            return version("solokv")
        except Exception:
            return "0.0.0"


def _top_k_eigh_sym(G_sym: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    ev_all, V_all = torch.linalg.eigh(G_sym.double())
    k_eff = min(int(k), ev_all.shape[0])
    idx = torch.arange(ev_all.shape[0] - 1, ev_all.shape[0] - 1 - k_eff, -1, device=G_sym.device)
    return ev_all[idx].clamp_min(0.0).float(), V_all[:, idx].float().contiguous()


def _fit_pos0_dir(p0_mat: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Extracts unit Top-1 first-token sink direction `e0 [D]` in fp64."""
    _, S0, Vh0 = torch.linalg.svd(p0_mat.double(), full_matrices=False)
    tot = float(S0.pow(2).sum().clamp_min(1e-12).item())
    top1_pct = round(100.0 * float(S0[0].pow(2).item()) / tot, 3)
    return Vh0[0].contiguous(), top1_pct


class SoloKVCodec(nn.Module):
    """Unified orthogonal slice-partitioned single-slot KV projection module (`c_t = [c_t^rot; c_t^abs]`)."""

    def __init__(
        self,
        L_fa: int,
        G: int,
        hd: int,
        d_slot: int,
        d_rot: int,
        block_rope_dims: int,
        tier: str = "fp8",
        quant_rope: str | None = None,
        quant_abs: str | None = None,
        model_id: str = "",
        init_tensors: dict[str, torch.Tensor] | None = None,
        meta: dict[str, Any] | None = None,
    ):
        super().__init__()
        assert d_slot % 64 == 0 and block_rope_dims % 64 == 0, (
            f"d_slot ({d_slot}) and block_rope_dims ({block_rope_dims}) must be multiples of 64."
        )
        assert 0 < block_rope_dims < d_slot, f"Invalid block_rope_dims={block_rope_dims} for d_slot={d_slot}"

        self.L_fa = int(L_fa)
        self.G = int(G)
        self.hd = int(hd)
        self.D_kv = self.G * self.hd
        self.d_slot = int(d_slot)
        self.d_rot = int(d_rot)
        self.d_nope = self.hd - self.d_rot
        self.block_rope_dims = int(block_rope_dims)
        self.d_abs = self.d_slot - self.block_rope_dims
        self.tier = str(tier).lower()
        self.quant_rope, self.quant_abs = resolve_slice_quants(self.tier, quant_rope, quant_abs)
        self.quant_mode = self.quant_abs
        self.model_id = sanitize_model_id(model_id)
        self.meta: dict[str, Any] = dict(meta or {})

        D_kr = self.G * self.d_rot
        D_kn = self.G * self.d_nope

        self.E_k_rope = nn.Parameter(torch.empty((self.L_fa, self.block_rope_dims, D_kr), dtype=torch.float32))
        self.D_k_rope = nn.Parameter(torch.empty((self.L_fa, D_kr, self.block_rope_dims), dtype=torch.float32))
        if D_kn > 0:
            self.E_k_nope = nn.Parameter(torch.empty((self.L_fa, self.d_abs, D_kn), dtype=torch.float32))
            self.D_k_nope = nn.Parameter(torch.empty((self.L_fa, D_kn, self.d_abs), dtype=torch.float32))
        else:
            self.register_parameter("E_k_nope", None)
            self.register_parameter("D_k_nope", None)
        self.E_v = nn.Parameter(torch.empty((self.L_fa, self.d_abs, self.D_kv), dtype=torch.float32))
        self.D_v = nn.Parameter(torch.empty((self.L_fa, self.D_kv, self.d_abs), dtype=torch.float32))
        self.far_k_log_scale = nn.Parameter(torch.zeros((self.L_fa, self.G), dtype=torch.float32))

        if init_tensors is not None:
            self.E_k_rope.data.copy_(init_tensors["E_k_rope"].float())
            self.D_k_rope.data.copy_(init_tensors["D_k_rope"].float())
            if D_kn > 0 and "E_k_nope" in init_tensors and init_tensors["E_k_nope"] is not None:
                self.E_k_nope.data.copy_(init_tensors["E_k_nope"].float())
                self.D_k_nope.data.copy_(init_tensors["D_k_nope"].float())
            self.E_v.data.copy_(init_tensors["E_v"].float())
            self.D_v.data.copy_(init_tensors["D_v"].float())
            if "far_k_log_scale" in init_tensors:
                self.far_k_log_scale.data.copy_(init_tensors["far_k_log_scale"].float())

        for p in self.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _slice_bytes(dim: int, qmode: str) -> float:
        if qmode == "bf16":
            return float(dim * 2)
        if qmode == "fp8_e4m3":
            return float(dim * 1 + 2)
        return float((dim // 2) + (dim // 64) * 2)

    @staticmethod
    def _slice_bits(qmode: str) -> float:
        return 16.0 if qmode == "bf16" else (8.0 if qmode == "fp8_e4m3" else 4.0)

    def bytes_per_token(self) -> float:
        """Exact resident memory bytes per token of the heterogeneous single SoloKV slot (incl. scales)."""
        return self._slice_bytes(self.block_rope_dims, self.quant_rope) + self._slice_bytes(self.d_abs, self.quant_abs)

    def baseline_bytes_per_token(self) -> float:
        return float(2 * self.L_fa * self.D_kv * 2)

    def nominal_compression_ratio(self) -> float:
        slot_bits = (
            self.block_rope_dims * self._slice_bits(self.quant_rope)
            + self.d_abs * self._slice_bits(self.quant_abs)
        )
        return round((2.0 * self.L_fa * self.D_kv * 16.0) / max(slot_bits, 1.0), 2)

    def effective_compression_ratio(self) -> float:
        return round(self.baseline_bytes_per_token() / max(self.bytes_per_token(), 1.0), 2)

    def encode_layer(self, l: int, k_pre_4d: torch.Tensor, v_raw_4d: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        B, S = k_pre_4d.shape[0], k_pre_4d.shape[1]
        kr_f = k_pre_4d[..., : self.d_rot].reshape(B, S, -1).to(dt)
        vf = v_raw_4d.reshape(B, S, -1).to(dt)
        dc_r = F.linear(kr_f, self.E_k_rope[l].to(dt))
        if self.d_nope > 0 and self.E_k_nope is not None:
            kn_f = k_pre_4d[..., self.d_rot :].reshape(B, S, -1).to(dt)
            dc_a = F.linear(kn_f, self.E_k_nope[l].to(dt)) + F.linear(vf, self.E_v[l].to(dt))
        else:
            dc_a = F.linear(vf, self.E_v[l].to(dt))
        return torch.cat([dc_r, dc_a], dim=-1)

    def decode_layer(self, l: int, c_btd: torch.Tensor, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable layer reconstruction `c_t -> (k_pre [B, G, S, hd], v [B, G, S, hd])` for calibration."""
        B, S, _ = c_btd.shape
        c_cast = c_btd.to(dt)
        c_r = c_cast[..., : self.block_rope_dims]
        c_a = c_cast[..., self.block_rope_dims :]
        k_sc = torch.exp(self.far_k_log_scale[l].clamp(-1.5, 1.5)).to(dt)
        kr = F.linear(c_r, self.D_k_rope[l].to(dt)).view(B, S, self.G, self.d_rot) * k_sc.view(1, 1, self.G, 1)
        if self.d_nope > 0 and self.D_k_nope is not None:
            kn = F.linear(c_a, self.D_k_nope[l].to(dt)).view(B, S, self.G, self.d_nope) * k_sc.view(1, 1, self.G, 1)
            k_full = torch.cat([kr, kn], dim=-1).transpose(1, 2)
        else:
            k_full = kr.transpose(1, 2)
        v_full = F.linear(c_a, self.D_v[l].to(dt)).view(B, S, self.G, self.hd).transpose(1, 2)
        return k_full, v_full

    def make_optimizer(self, rel_lr: float = 2.0e-3, scale_lr: float = 3.0e-3) -> torch.optim.AdamW:
        """RMS-adaptive AdamW optimizer over the SoloKV projection matrices."""
        groups: list[dict[str, Any]] = []
        for name, p in self.named_parameters():
            if p is None or p.numel() == 0:
                continue
            p.requires_grad_(True)
            if name == "far_k_log_scale":
                lr = float(scale_lr)
                groups.append({"params": [p], "lr": lr, "base_lr": lr, "weight_decay": 0.0, "max_gn": 1.0})
            else:
                rms = float(p.detach().float().pow(2).mean().sqrt().clamp_min(1e-4).item())
                lr = float(rel_lr) * rms
                groups.append({"params": [p], "lr": lr, "base_lr": lr, "weight_decay": 0.0, "max_gn": 1.0})
        return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    @torch.no_grad()
    def fold_offline_hadamard(
        self,
        backbone: SoloKVBackbone,
        cal_seqs: torch.Tensor,
        target_tier: str = "fp8",
        quant_rope: str | None = None,
        quant_abs: str | None = None,
        block_size: int = 64,
    ) -> "SoloKVCodec":
        """Folds `R = diag(R_rot, R_abs) = (I \\otimes H_64) diag(1/rms)` offline into quantized slice(s) at 0 runtime FLOPs.
        Idempotent on already-folded slices so involutory `H_64 @ H_64 = I` never cancels out a prior Hadamard fold.
        """
        qr, qa = resolve_slice_quants(target_tier, quant_rope, quant_abs)
        already_rope = bool(self.meta.get("hadamard_rope", False))
        already_abs = bool(self.meta.get("hadamard_abs", False))
        need_fold_rope = (qr != "bf16") and (not already_rope)
        need_fold_abs = (qa != "bf16") and (not already_abs)

        c_new = copy.deepcopy(self)
        c_new.tier = str(target_tier).lower()
        c_new.quant_rope = qr
        c_new.quant_abs = qa
        c_new.quant_mode = qa
        c_new.meta = dict(self.meta)

        if not need_fold_rope and not need_fold_abs:
            c_new.meta["hadamard_rope"] = already_rope or (qr != "bf16")
            c_new.meta["hadamard_abs"] = already_abs or (qa != "bf16")
            c_new.meta["hadamard_folded"] = bool(c_new.meta["hadamard_rope"] or c_new.meta["hadamard_abs"])
            c_new.meta["hadamard_block_size"] = block_size
            for p in c_new.parameters():
                p.requires_grad_(False)
            return c_new

        dev = backbone.device
        idx_to_pos = {li: idx for idx, li in enumerate(backbone.full_attn_idxs)}
        L = self.L_fa

        def _walsh_h(n: int) -> torch.Tensor:
            H = torch.tensor([[1.0]], dtype=torch.float64, device=dev)
            while H.shape[0] < n:
                H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
            return H / math.sqrt(n)

        def _make_R(s_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            d = s_vec.shape[0]
            inv_s = 1.0 / s_vec
            if d % block_size == 0:
                H = _walsh_h(block_size)
                R = torch.zeros((d, d), dtype=torch.float64, device=dev)
                Ri = torch.zeros((d, d), dtype=torch.float64, device=dev)
                for b in range(0, d, block_size):
                    R[b : b + block_size, b : b + block_size] = H * inv_s[b : b + block_size].unsqueeze(0)
                    Ri[b : b + block_size, b : b + block_size] = s_vec[b : b + block_size].unsqueeze(1) * H
                return R.float(), Ri.float()
            return torch.diag(inv_s).float(), torch.diag(s_vec).float()

        cur_k: list[torch.Tensor | None] = [None] * L
        cur_v: list[torch.Tensor | None] = [None] * L

        def _hk(pi: int):
            def _fn(mod, args, kwargs):
                hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                _, _, k_p, v_r = backbone.project_qkv(mod, hs)
                cur_k[pi] = k_p.detach()
                cur_v[pi] = v_r.detach()
            return _fn

        handles = [
            backbone.layers[li].self_attn.register_forward_pre_hook(_hk(idx_to_pos[li]), with_kwargs=True)
            for li in backbone.full_attn_idxs
        ]
        sq = torch.zeros(self.d_slot, dtype=torch.float64, device=dev)
        nt = 0
        self.to(dev)
        embed_dev = next(backbone.embed_tokens.parameters()).device
        try:
            for i in range(min(16, cal_seqs.shape[0])):
                xb = cal_seqs[i : i + 1].to(embed_dev)
                _ = backbone.core(input_ids=xb, use_cache=False)
                dt = cur_k[0].dtype
                C = torch.zeros((xb.shape[0], xb.shape[1], self.d_slot), dtype=dt, device=dev)
                for l in range(L):
                    C = C + self.encode_layer(l, cur_k[l].to(dev), cur_v[l].to(dev), dt)
                sq += C.float().pow(2).sum(dim=(0, 1)).double()
                nt += C.shape[1]
                del xb, C
                for l in range(L):
                    cur_k[l] = None
                    cur_v[l] = None
        finally:
            for h in handles:
                h.remove()

        s_raw = (sq / max(nt, 1)).sqrt()
        s_med = float(s_raw.median().item())
        s_all = s_raw.clamp(min=max(1e-3, 0.1 * s_med))

        c_new.to(dev)
        if need_fold_rope:
            R_r, Ri_r = _make_R(s_all[: self.block_rope_dims])
            c_new.E_k_rope.data.copy_(torch.einsum("ij,ljk->lik", R_r, self.E_k_rope.float()))
            c_new.D_k_rope.data.copy_(torch.einsum("lkj,ji->lki", self.D_k_rope.float(), Ri_r))
        if need_fold_abs:
            R_a, Ri_a = _make_R(s_all[self.block_rope_dims :])
            if self.d_nope > 0 and self.E_k_nope is not None:
                c_new.E_k_nope.data.copy_(torch.einsum("ij,ljk->lik", R_a, self.E_k_nope.float()))
                c_new.D_k_nope.data.copy_(torch.einsum("lkj,ji->lki", self.D_k_nope.float(), Ri_a))
            c_new.E_v.data.copy_(torch.einsum("ij,ljk->lik", R_a, self.E_v.float()))
            c_new.D_v.data.copy_(torch.einsum("lkj,ji->lki", self.D_v.float(), Ri_a))

        c_new.meta["hadamard_rope"] = already_rope or need_fold_rope
        c_new.meta["hadamard_abs"] = already_abs or need_fold_abs
        c_new.meta["hadamard_folded"] = bool(c_new.meta["hadamard_rope"] or c_new.meta["hadamard_abs"])
        c_new.meta["hadamard_block_size"] = block_size
        for p in c_new.parameters():
            p.requires_grad_(False)
        return c_new

    def save_safetensors(self, path: str | Path, save_dtype: torch.dtype = torch.bfloat16) -> Path:
        """Saves compact `.safetensors` projection pack (~33 MB on Qwen4-35B-A3B) with complete header metadata."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {
            "E_k_rope": self.E_k_rope.detach().to(save_dtype).cpu().contiguous(),
            "D_k_rope": self.D_k_rope.detach().to(save_dtype).cpu().contiguous(),
            "E_v": self.E_v.detach().to(save_dtype).cpu().contiguous(),
            "D_v": self.D_v.detach().to(save_dtype).cpu().contiguous(),
            "far_k_log_scale": self.far_k_log_scale.detach().float().cpu().contiguous(),
        }
        if self.d_nope > 0 and self.E_k_nope is not None:
            tensors["E_k_nope"] = self.E_k_nope.detach().to(save_dtype).cpu().contiguous()
            tensors["D_k_nope"] = self.D_k_nope.detach().to(save_dtype).cpu().contiguous()

        header_meta = {
            "format": "solokv_v2",
            "solokv_version": _package_version(),
            "model_id": sanitize_model_id(self.model_id),
            "tier": self.tier,
            "quant_mode": self.quant_mode,
            "quant_rope": self.quant_rope,
            "quant_abs": self.quant_abs,
            "L_fa": str(self.L_fa),
            "G": str(self.G),
            "hd": str(self.hd),
            "d_rot": str(self.d_rot),
            "d_slot": str(self.d_slot),
            "block_rope_dims": str(self.block_rope_dims),
            "d_abs": str(self.d_abs),
            "bytes_per_token": str(self.bytes_per_token()),
            "nominal_compression_ratio": str(self.nominal_compression_ratio()),
            "effective_compression_ratio": str(self.effective_compression_ratio()),
            "extra_json": json.dumps(self.meta, ensure_ascii=False),
        }
        tmp = dst.with_suffix(".tmp.safetensors")
        save_file(tensors, str(tmp), metadata=header_meta)
        tmp.replace(dst)
        return dst

    @classmethod
    def from_safetensors(cls, path: str | Path, override_tier: str | None = None) -> "SoloKVCodec":
        src = Path(path)
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src), framework="pt", device="cpu") as f:
            md = f.metadata() or {}
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        extra = json.loads(md.get("extra_json", "{}"))
        file_tier = md.get("tier", "fp8")
        tier = override_tier or file_tier
        if override_tier is None or str(override_tier).lower() == str(file_tier).lower():
            qr = md.get("quant_rope") or md.get("quant_mode")
            qa = md.get("quant_abs") or md.get("quant_mode")
        else:
            qr, qa = resolve_slice_quants(tier)
        return cls(
            L_fa=int(md["L_fa"]),
            G=int(md["G"]),
            hd=int(md["hd"]),
            d_slot=int(md["d_slot"]),
            d_rot=int(md["d_rot"]),
            block_rope_dims=int(md["block_rope_dims"]),
            tier=tier,
            quant_rope=qr,
            quant_abs=qa,
            model_id=md.get("model_id", ""),
            init_tensors=tensors,
            meta=extra,
        )

    def export_three_tiers(
        self,
        out_dir: str | Path,
        backbone: SoloKVBackbone,
        cal_seqs: torch.Tensor,
        narrow_codec: "SoloKVCodec | None" = None,
        save_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, Any]:
        """Exports heterogeneous wide-slot tiers (`bf16`, `fp8` [BF16-RoPE + FP8-Abs], `int4` [FP8-RoPE + INT4-Abs],
        and optional narrow-slot `extreme` [~36x]) + `solokv_manifest.json`.
        """
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        bf16_codec = copy.deepcopy(self)
        bf16_codec.tier = "bf16"
        bf16_codec.quant_rope = "bf16"
        bf16_codec.quant_abs = "bf16"
        bf16_codec.quant_mode = "bf16"
        p_bf16 = bf16_codec.save_safetensors(out_p / "solokv_bf16.safetensors", save_dtype=save_dtype)

        # Flagship `fp8`: exact BF16 rotary phase + Hadamard-folded FP8 absorbed slice (~10x on Wide-Slot!)
        fp8_codec = self.fold_offline_hadamard(
            backbone, cal_seqs, target_tier="fp8", quant_rope="bf16", quant_abs="fp8_e4m3", block_size=64
        )
        p_fp8 = fp8_codec.save_safetensors(out_p / "solokv_fp8.safetensors", save_dtype=save_dtype)

        # High-compression `int4`: Hadamard-folded FP8 rotary phase + Hadamard-folded INT4 absorbed slice (~18x on Wide-Slot!)
        int4_codec = self.fold_offline_hadamard(
            backbone, cal_seqs, target_tier="int4", quant_rope="fp8_e4m3", quant_abs="int4_g64", block_size=64
        )
        p_int4 = int4_codec.save_safetensors(out_p / "solokv_int4.safetensors", save_dtype=save_dtype)

        def _tier_card(c: SoloKVCodec, fp: Path) -> dict[str, Any]:
            bpt = c.bytes_per_token()
            base_bpt = c.baseline_bytes_per_token()
            return {
                "file": fp.name,
                "file_size_mb": round(fp.stat().st_size / (1024 ** 2), 2),
                "tier": c.tier,
                "quant_rope": c.quant_rope,
                "quant_abs": c.quant_abs,
                "quant_mode": c.quant_mode,
                "d_slot": c.d_slot,
                "d_rot_slice": c.block_rope_dims,
                "d_abs_slice": c.d_abs,
                "calibrated": bool(c.meta.get("calibrated", False)),
                "nominal_compression": f"{c.nominal_compression_ratio()}x",
                "effective_compression": f"{c.effective_compression_ratio()}x",
                "bytes_per_token": bpt,
                "baseline_bytes_per_token": base_bpt,
                "kv_vram_at_128k_gb": round(131072 * bpt / (1024 ** 3), 3),
                "baseline_kv_at_128k_gb": round(131072 * base_bpt / (1024 ** 3), 3),
                "kv_vram_at_1m_gb": round(1048576 * bpt / (1024 ** 3), 3),
                "baseline_kv_at_1m_gb": round(1048576 * base_bpt / (1024 ** 3), 3),
            }

        tiers_dict: dict[str, Any] = {
            "bf16": _tier_card(bf16_codec, p_bf16),
            "fp8": _tier_card(fp8_codec, p_fp8),
            "int4": _tier_card(int4_codec, p_int4),
        }
        if narrow_codec is not None:
            ext_codec = narrow_codec.fold_offline_hadamard(
                backbone, cal_seqs, target_tier="extreme", quant_rope="fp8_e4m3", quant_abs="int4_g64", block_size=64
            )
            p_ext = ext_codec.save_safetensors(out_p / "solokv_extreme.safetensors", save_dtype=save_dtype)
            tiers_dict["extreme"] = _tier_card(ext_codec, p_ext)

        manifest = {
            "engine": "SoloKV",
            "version": _package_version(),
            "base_model": sanitize_model_id(self.model_id),
            "architecture": {**backbone.arch_summary(), "model_id": sanitize_model_id(backbone.arch_summary().get("model_id", self.model_id))},
            "fit_diagnostics": self.meta,
            "default_tier": "fp8",
            "tiers": tiers_dict,
        }
        (out_p / "solokv_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest


@torch.no_grad()
def fit_solokv_codec(
    backbone: SoloKVBackbone,
    cal_seqs: torch.Tensor,
    d_slot: int | None = None,
    block_rope_dims: int = -1,
    batch_size: int = 1,
    tier: str = "fp8",
) -> SoloKVCodec:
    """Two-pass streaming sensitivity-weighted closed-form SVD fit (~35-60s on a single GPU, 0 gradient steps)."""
    t0 = time.perf_counter()
    dev = backbone.device
    L, G, hd, n_rep = backbone.L_fa, backbone.G, backbone.hd, backbone.n_rep
    d_rot, d_nope, D_kv = backbone.d_rot, backbone.d_nope, backbone.D_kv

    if d_slot is None:
        d_slot = backbone.default_slot_dim()
    assert d_slot >= 128 and d_slot % 64 == 0, f"d_slot must be >=128 and divisible by 64, got {d_slot}"

    N_seq, S_c = cal_seqs.shape
    assert S_c >= 8, f"Calibration sequences must have length >= 8, got S={S_c}"
    idx_to_pos = {li: idx for idx, li in enumerate(backbone.full_attn_idxs)}

    # ---- Pass 1: Sensitivity weights (w_K = 0.5 * RMS(Q), w_V = 1 / RMS(V)) + first-token sink e0 ----
    sq2 = torch.zeros((L, G), dtype=torch.float64, device=dev)
    sv2 = torch.zeros(L, dtype=torch.float64, device=dev)
    p0_k_chunks: list[list[torch.Tensor]] = [[] for _ in range(L)]
    p0_v_chunks: list[list[torch.Tensor]] = [[] for _ in range(L)]

    def _make_p1_hook(pos_i: int):
        def _hook(mod, args, kwargs):
            hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
            B = hs.shape[0]
            q_pre, _, k_pre, v_raw = backbone.project_qkv(mod, hs)
            q_pre_d = q_pre.detach().to(dev)
            k_pre_d = k_pre.detach().to(dev)
            v_raw_d = v_raw.detach().to(dev)
            p0_k_chunks[pos_i].append(k_pre_d[:, 0, :, :].double())
            p0_v_chunks[pos_i].append(v_raw_d[:, 0, :, :].double())
            q5 = q_pre_d[:, 1:, :, :].reshape(B, hs.shape[1] - 1, G, n_rep, hd).double()
            sq2[pos_i] += q5.pow(2).sum(dim=(0, 1, 3, 4))
            sv2[pos_i] += v_raw_d[:, 1:, :, :].double().pow(2).sum()
        return _hook

    handles = [
        backbone.layers[li].self_attn.register_forward_pre_hook(_make_p1_hook(idx_to_pos[li]), with_kwargs=True)
        for li in backbone.full_attn_idxs
    ]
    embed_dev = next(backbone.embed_tokens.parameters()).device
    try:
        for i in range(0, N_seq, batch_size):
            xb = cal_seqs[i : i + batch_size].to(embed_dev)
            _ = backbone.core(input_ids=xb, use_cache=False)
            del xb
    finally:
        for h in handles:
            h.remove()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    n_nb = N_seq * (S_c - 1)
    rms_q = torch.sqrt((sq2 / (n_nb * n_rep * hd)).clamp_min(1e-12))
    rms_v = torch.sqrt((sv2 / (n_nb * D_kv)).clamp_min(1e-12))
    wk_g = 0.50 * rms_q
    wv_g = (1.0 / rms_v).unsqueeze(1).expand(L, G)
    wk_f, wv_f = wk_g.float(), wv_g.float()

    D_kr = G * d_rot
    D_kn = G * d_nope
    D_r_tot = L * D_kr
    D_kn_tot = L * D_kn
    D_a_tot = D_kn_tot + L * D_kv

    P0_r = torch.cat(
        [(torch.cat(p0_k_chunks[l], 0)[:, :, :d_rot] * wk_g[l].view(1, G, 1)).reshape(N_seq, D_kr) for l in range(L)],
        dim=-1,
    )
    P0_kn = (
        [((torch.cat(p0_k_chunks[l], 0)[:, :, d_rot:]) * wk_g[l].view(1, G, 1)).reshape(N_seq, D_kn) for l in range(L)]
        if D_kn > 0
        else []
    )
    P0_v = [(torch.cat(p0_v_chunks[l], 0) * wv_g[l].view(1, G, 1)).reshape(N_seq, D_kv) for l in range(L)]
    P0_a = torch.cat(P0_kn + P0_v, dim=-1)
    del p0_k_chunks, p0_v_chunks, P0_kn, P0_v

    e0_r, pos0_r_pct = _fit_pos0_dir(P0_r)
    e0_a, pos0_a_pct = _fit_pos0_dir(P0_a)
    e0_rf, e0_af = e0_r.float(), e0_a.float()
    del P0_r, P0_a

    # ---- Pass 2: Streaming Primal Covariance across orthogonal slices ----
    G_r = torch.zeros((D_r_tot, D_r_tot), dtype=torch.float32, device=dev)
    G_a = torch.zeros((D_a_tot, D_a_tot), dtype=torch.float32, device=dev)
    b_ks: list[torch.Tensor | None] = [None] * L
    b_vs: list[torch.Tensor | None] = [None] * L

    def _make_p2_hook(pos_i: int):
        def _hook(mod, args, kwargs):
            hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
            _, _, k_pre, v_raw = backbone.project_qkv(mod, hs)
            b_ks[pos_i] = k_pre[:, 1:, :, :].detach().to(dev)
            b_vs[pos_i] = v_raw[:, 1:, :, :].detach().to(dev)
        return _hook

    handles = [
        backbone.layers[li].self_attn.register_forward_pre_hook(_make_p2_hook(idx_to_pos[li]), with_kwargs=True)
        for li in backbone.full_attn_idxs
    ]
    try:
        for i in range(0, N_seq, batch_size):
            xb = cal_seqs[i : i + batch_size].to(embed_dev)
            _ = backbone.core(input_ids=xb, use_cache=False)
            n_b = xb.shape[0] * (xb.shape[1] - 1)
            u_r = torch.cat(
                [(b_ks[l][..., :d_rot].float() * wk_f[l].view(1, 1, G, 1)).reshape(n_b, D_kr) for l in range(L)],
                dim=-1,
            )
            u_r = u_r - (u_r @ e0_rf).unsqueeze(-1) * e0_rf.unsqueeze(0)
            G_r.addmm_(u_r.T, u_r)
            del u_r

            u_a_parts = (
                [(b_ks[l][..., d_rot:].float() * wk_f[l].view(1, 1, G, 1)).reshape(n_b, D_kn) for l in range(L)]
                if D_kn > 0
                else []
            ) + [(b_vs[l].float() * wv_f[l].view(1, 1, G, 1)).reshape(n_b, D_kv) for l in range(L)]
            u_a = torch.cat(u_a_parts, dim=-1)
            del u_a_parts
            u_a = u_a - (u_a @ e0_af).unsqueeze(-1) * e0_af.unsqueeze(0)
            G_a.addmm_(u_a.T, u_a)
            del u_a, xb
            for l in range(L):
                b_ks[l] = None
                b_vs[l] = None
    finally:
        for h in handles:
            h.remove()

    G_r.mul_(1.0 / max(n_nb, 1))
    G_r = 0.5 * (G_r + G_r.T)
    G_a.mul_(1.0 / max(n_nb, 1))
    G_a = 0.5 * (G_a + G_a.T)
    tr_r = float(G_r.diagonal().sum().clamp_min(1e-12).item())
    tr_a = float(G_a.diagonal().sum().clamp_min(1e-12).item())

    auto_rp = block_rope_dims <= 0
    if auto_rp:
        k_r_max = min(D_r_tot - 1, d_slot - 64)
        k_a_max = min(D_a_tot - 1, d_slot - 64)
        ev_r_all, U_r_all = _top_k_eigh_sym(G_r, max(1, k_r_max))
        del G_r
        ev_a_all, U_a_all = _top_k_eigh_sym(G_a, max(1, k_a_max))
        del G_a
        max_r_cand = min(D_r_tot, d_slot - 64)
        cands = [
            r for r in range(64, max_r_cand + 1, 64)
            if (r - 1) <= ev_r_all.shape[0] and (d_slot - r - 1) <= ev_a_all.shape[0]
        ]
        if not cands:
            cands = [64]
        best_r, best_var = cands[0], -1.0
        for r_c in cands:
            tot_v = float(ev_r_all[: r_c - 1].sum().item()) + float(ev_a_all[: d_slot - r_c - 1].sum().item())
            if tot_v > best_var:
                best_var = tot_v
                best_r = r_c
        r_p = int(best_r)
        d_abs = d_slot - r_p
        ev_r, U_rt = ev_r_all[: r_p - 1], U_r_all[:, : r_p - 1].contiguous()
        ev_a, U_at = ev_a_all[: d_abs - 1], U_a_all[:, : d_abs - 1].contiguous()
        rope_ret_pct = round(100.0 * float(ev_r.sum().item()) / tr_r, 2)
        abs_ret_pct = round(100.0 * float(ev_a.sum().item()) / tr_a, 2)
        del ev_r_all, U_r_all, ev_a_all, U_a_all, ev_r, ev_a
    else:
        r_p = int(block_rope_dims)
        d_abs = d_slot - r_p
        ev_r, U_rt = _top_k_eigh_sym(G_r, r_p - 1)
        rope_ret_pct = round(100.0 * float(ev_r.sum().item()) / tr_r, 2)
        del G_r, ev_r
        ev_a, U_at = _top_k_eigh_sym(G_a, d_abs - 1)
        abs_ret_pct = round(100.0 * float(ev_a.sum().item()) / tr_a, 2)
        del G_a, ev_a

    U_rd = U_rt.double()
    del U_rt
    U_rd = U_rd - e0_r.unsqueeze(1) @ (e0_r.unsqueeze(0) @ U_rd)
    U_rd, _ = torch.linalg.qr(U_rd)
    P_r = torch.cat([e0_r.unsqueeze(1), U_rd], dim=1)
    del U_rd

    U_ad = U_at.double()
    del U_at
    U_ad = U_ad - e0_a.unsqueeze(1) @ (e0_a.unsqueeze(0) @ U_ad)
    U_ad, _ = torch.linalg.qr(U_ad)
    P_a = torch.cat([e0_a.unsqueeze(1), U_ad], dim=1)
    del U_ad

    E_kr = torch.empty((L, r_p, D_kr), dtype=torch.float32, device=dev)
    D_kr_m = torch.empty((L, D_kr, r_p), dtype=torch.float32, device=dev)
    E_kn = torch.empty((L, d_abs, D_kn), dtype=torch.float32, device=dev) if D_kn > 0 else None
    D_kn_m = torch.empty((L, D_kn, d_abs), dtype=torch.float32, device=dev) if D_kn > 0 else None
    E_v = torch.empty((L, d_abs, D_kv), dtype=torch.float32, device=dev)
    D_v = torch.empty((L, D_kv, d_abs), dtype=torch.float32, device=dev)

    wk_r_exp = wk_g.repeat_interleave(d_rot, dim=1)
    wk_n_exp = wk_g.repeat_interleave(d_nope, dim=1) if D_kn > 0 else None
    wv_exp = wv_g.repeat_interleave(hd, dim=1)

    for l in range(L):
        Pkr = P_r[l * D_kr : (l + 1) * D_kr, :]
        Pv = P_a[D_kn_tot + l * D_kv : D_kn_tot + (l + 1) * D_kv, :]
        E_kr[l] = (Pkr.T * wk_r_exp[l].unsqueeze(0)).float()
        D_kr_m[l] = (Pkr / wk_r_exp[l].unsqueeze(1)).float()
        if D_kn > 0 and E_kn is not None and D_kn_m is not None and wk_n_exp is not None:
            Pkn = P_a[l * D_kn : (l + 1) * D_kn, :]
            E_kn[l] = (Pkn.T * wk_n_exp[l].unsqueeze(0)).float()
            D_kn_m[l] = (Pkn / wk_n_exp[l].unsqueeze(1)).float()
        E_v[l] = (Pv.T * wv_exp[l].unsqueeze(0)).float()
        D_v[l] = (Pv / wv_exp[l].unsqueeze(1)).float()

    del P_r, P_a
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    fit_sec = round(time.perf_counter() - t0, 2)
    meta = {
        "n_cal_seqs": int(N_seq),
        "n_cal_tokens": int(n_nb),
        "rope_retained_energy_pct": rope_ret_pct,
        "abs_retained_energy_pct": abs_ret_pct,
        "pos0_top1_rope_pct": pos0_r_pct,
        "pos0_top1_abs_pct": pos0_a_pct,
        "fit_sec": fit_sec,
        "hadamard_folded": False,
        "hadamard_rope": False,
        "hadamard_abs": False,
    }
    init_tensors: dict[str, torch.Tensor] = {
        "E_k_rope": E_kr,
        "D_k_rope": D_kr_m,
        "E_v": E_v,
        "D_v": D_v,
    }
    if D_kn > 0 and E_kn is not None and D_kn_m is not None:
        init_tensors["E_k_nope"] = E_kn
        init_tensors["D_k_nope"] = D_kn_m

    codec = SoloKVCodec(
        L_fa=L,
        G=G,
        hd=hd,
        d_slot=d_slot,
        d_rot=d_rot,
        block_rope_dims=r_p,
        tier="bf16",
        model_id=backbone.model_id,
        init_tensors=init_tensors,
        meta=meta,
    )
    if normalize_quant_mode(tier) != "bf16":
        codec = codec.fold_offline_hadamard(backbone, cal_seqs, target_tier=tier, block_size=64)
    return codec
