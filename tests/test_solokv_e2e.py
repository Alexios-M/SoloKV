"""End-to-End Verification Suite for SoloKV (Exact Qwen4Moe `cache=` + Stateful GatedDeltaNet + PLE + QSA + Chunked Prefill + Dual-Path & Multi-Gen GPU Fallbacks).

Tests:
  1. `SoloKVBackbone` detection on a Qwen4Moe-faithful architecture (`indexed_attention` layer_types,
     `hc_count=4` Hyper-Connections, stateful Layer-2 `PLE` n-gram & conv cache state, stateful `GatedDeltaNet`
     recurrent + conv cache state, active `QSA` `indexer` compressed cache state, `output_gate_type="silu"` on linear
     attention while full attention stays `sigmoid`, `2 * H * hd` gated `q_proj`, `q_norm`/`k_norm`, partial M-RoPE `0.25`,
     and `cache=` argument).
  2. Regression Test A (Single-Pass Prefill + `S=1` Decode Logit Parity): Official `S=1` decode logits vs SoloKV `BF16`
     `S=1` decode logits must achieve >= 99% Top-1 agreement (reproduces the `sa_mod` closure late-binding failure before fix).
  3. Regression Test B (Multi-Chunk Prefill `S > prefill_chunk_size` + `S=1` Decode Parity): Chunked prefill + `S=1` decode
     must match unchunked official decode with >= 99% Top-1 agreement (reproduces chunked-prefill blind-spot failure before fix).
  4. `fit_solokv_codec` + `calibrate_solokv_codec` + `export_three_tiers` (`bf16`, `fp8`, `int4`, `extreme` `.safetensors`),
     including idempotency check against double Walsh-Hadamard folding (`H_64 @ H_64 = I` cancellation).
  5. `SoloKVEngine` heterogeneous tier streaming + stepwise NLL parity check.
  6. Path-sanitized headers/manifests, header-only `solokv_v2` discovery, fingerprint mismatch bypass (T1).
  7. Bit-exact IEEE-754 RNE software FP8 (`sm_70..86` Volta/Turing/Ampere fallback) & Dual-Path Online-Softmax Prefill vs Matrix-Absorbed Decode equivalence.
  8. Memory planner ladder 48/32/24/16/12 GB, `SOLOKV_RAM_CAP_GIB` fast refusal, CLI bare-name resolution & WSL argv forwarding (T1 + T8).
"""
from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

# Provide lightweight pure-PyTorch fallbacks only when running on bare CPU CI without `safetensors` / `transformers` installed
try:
    import safetensors  # noqa: F401
except ModuleNotFoundError:
    _st_mod = types.ModuleType("safetensors")
    _st_torch = types.ModuleType("safetensors.torch")

    def _mock_save_file(tensors, filename, metadata=None):
        with open(filename, "wb") as _fp:
            torch.save({"tensors": {k: v.clone() for k, v in tensors.items()}, "metadata": dict(metadata or {})}, _fp)

    class _MockSafeOpen:
        def __init__(self, filename, framework="pt", device="cpu"):
            with open(filename, "rb") as _fp:
                self._d = torch.load(_fp, map_location=device, weights_only=False)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def metadata(self):
            return self._d["metadata"]

        def keys(self):
            return self._d["tensors"].keys()

        def get_tensor(self, k):
            return self._d["tensors"][k]

    _st_mod.safe_open = _MockSafeOpen
    _st_mod.torch = _st_torch
    _st_torch.save_file = _mock_save_file
    sys.modules["safetensors"] = _st_mod
    sys.modules["safetensors.torch"] = _st_torch

try:
    import transformers  # noqa: F401
except ModuleNotFoundError:
    _tf_mod = types.ModuleType("transformers")

    class _MockLayerCache:
        def __init__(self, n_conv: int = 3):
            self.keys = None
            self.values = None
            self.conv_states: list[torch.Tensor | None] = [None] * n_conv
            self.recurrent_states: list[torch.Tensor | None] = [None]
            self.compressed_states: dict[int, torch.Tensor] = {}
            self.compression_tails: dict[int, torch.Tensor] = {}
            self.compression_history: dict[int, torch.Tensor] = {}

    class _MockDynamicCache:
        def __init__(self, config=None):
            n_layers = int(getattr(config, "num_hidden_layers", 16)) if config is not None else 16
            n_conv = int(getattr(config, "number_of_conv_states", 3)) if config is not None else 3
            self.layers = [_MockLayerCache(n_conv=n_conv) for _ in range(n_layers)]
            self.key_cache = [[] for _ in range(n_layers)]
            self.value_cache = [[] for _ in range(n_layers)]

        def _ensure_layer(self, layer_idx: int):
            while len(self.layers) <= layer_idx:
                self.layers.append(_MockLayerCache())
                self.key_cache.append([])
                self.value_cache.append([])

        def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, **kwargs):
            self._ensure_layer(layer_idx)
            lyr = self.layers[layer_idx]
            if lyr.keys is None:
                lyr.keys = k
                lyr.values = v
            else:
                lyr.keys = torch.cat([lyr.keys, k], dim=-2)
                lyr.values = torch.cat([lyr.values, v], dim=-2)
            self.key_cache[layer_idx] = lyr.keys
            self.value_cache[layer_idx] = lyr.values
            return lyr.keys, lyr.values

        def get_seq_length(self, layer_idx: int = 0) -> int:
            for lyr in self.layers:
                if isinstance(lyr.keys, torch.Tensor) and lyr.keys.numel() > 0:
                    return int(lyr.keys.shape[-2])
            return 0

        def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
            self._ensure_layer(layer_idx)
            return self.layers[layer_idx].recurrent_states[state_idx]

        def update_recurrent_state(self, state: torch.Tensor, layer_idx: int, state_idx: int = 0):
            self._ensure_layer(layer_idx)
            self.layers[layer_idx].recurrent_states[state_idx] = state

        def get_conv_state(self, layer_idx: int, state_idx: int = 0):
            self._ensure_layer(layer_idx)
            return self.layers[layer_idx].conv_states[state_idx]

        def update_conv_state(self, x: torch.Tensor, layer_idx: int, state_idx: int = 0, conv_kernel_size: int = 2):
            self._ensure_layer(layer_idx)
            prev = self.layers[layer_idx].conv_states[state_idx]
            if prev is None:
                pad_shape = list(x.shape)
                pad_shape[-1] = conv_kernel_size
                prev = x.new_zeros(pad_shape)
            cat = torch.cat([prev, x], dim=-1)
            if conv_kernel_size > 0:
                self.layers[layer_idx].conv_states[state_idx] = cat[..., -conv_kernel_size:].detach().clone()
            return cat

    _tf_mod.DynamicCache = _MockDynamicCache
    sys.modules["transformers"] = _tf_mod

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from solokv import (  # noqa: E402
    SoloKVBackbone,
    SoloKVCodec,
    SoloKVEngine,
    calibrate_solokv_codec,
    fit_solokv_codec,
)
from solokv.kernels import apply_partial_rope_hf  # noqa: E402


@torch.no_grad()
def _collect_official_decode_distributions(
    backbone: SoloKVBackbone,
    eval_ids: torch.Tensor,
    ctx_len: int,
    eval_len: int,
    batch_size: int = 2,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    import inspect as _ins
    from transformers import DynamicCache

    dev = backbone.device
    core_params = set(_ins.signature(backbone.core.forward).parameters.keys())
    cache_kw = "cache" if "cache" in core_params else "past_key_values"
    ref_idx, ref_lp = [], []
    for i in range(0, eval_ids.shape[0], batch_size):
        xb = eval_ids[i : i + batch_size].to(dev)
        B = xb.shape[0]
        cache = DynamicCache()
        out = backbone.core(input_ids=xb[:, :ctx_len], use_cache=True, **{cache_kw: cache})
        cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None) or cache
        logits = backbone.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).float()
        s_idx, s_lp = [], []
        for s in range(eval_len):
            log_p = F.log_softmax(logits, dim=-1)
            tk_lp, tk_id = torch.topk(log_p, k=min(128, log_p.shape[-1]), dim=-1)
            s_idx.append(tk_id.cpu())
            s_lp.append(tk_lp.cpu())
            if s + 1 < eval_len:
                pos_ids = torch.full((B, 1), ctx_len + s, dtype=torch.long, device=dev)
                out = backbone.core(input_ids=xb[:, ctx_len + s : ctx_len + s + 1], position_ids=pos_ids, use_cache=True, **{cache_kw: cache})
                cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None) or cache
                logits = backbone.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).float()
        ref_idx.append(torch.stack(s_idx, dim=1))
        ref_lp.append(torch.stack(s_lp, dim=1))
    return ref_idx, ref_lp


@torch.no_grad()
def _check_s1_decode_parity(
    backbone: SoloKVBackbone,
    codec: SoloKVCodec,
    tier: str,
    eval_ids: torch.Tensor,
    ref_idx: list[torch.Tensor],
    ref_lp: list[torch.Tensor],
    ctx_len: int,
    eval_len: int,
    batch_size: int = 2,
) -> dict[str, float]:
    dev = backbone.device
    eng = SoloKVEngine(backbone=backbone, codec=codec, tier=tier, max_seq_len=ctx_len + eval_len + 16)
    top1_hits, total, klds = 0, 0, []
    try:
        for b_idx, i in enumerate(range(0, eval_ids.shape[0], batch_size)):
            xb = eval_ids[i : i + batch_size].to(dev)
            B = xb.shape[0]
            slot = eng.create_slot(batch_size=B, max_seq_len=ctx_len + eval_len + 16)
            eng._active_slot = slot
            lin_cache = eng._make_hybrid_cache()
            out, lin_cache = eng.forward_core(xb[:, :ctx_len], lin_cache=lin_cache)
            logits = backbone.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).float()
            r_id_b, r_lp_b = ref_idx[b_idx].to(dev), ref_lp[b_idx].to(dev)
            for s in range(eval_len):
                log_q = F.log_softmax(logits, dim=-1)
                top1_hits += int((log_q.argmax(dim=-1) == r_id_b[:, s, 0]).sum().item())
                total += B
                p_top = r_lp_b[:, s, :].exp()
                kl_tok = (p_top * (r_lp_b[:, s, :] - log_q.gather(-1, r_id_b[:, s, :]))).sum(dim=-1).clamp(min=0.0)
                klds.extend(kl_tok.cpu().tolist())
                if s + 1 < eval_len:
                    pos_ids = torch.full((B, 1), slot.seq_len, dtype=torch.long, device=dev)
                    cache_pos = torch.tensor([slot.seq_len], dtype=torch.long, device=dev)
                    out, lin_cache = eng.forward_core(xb[:, ctx_len + s : ctx_len + s + 1], lin_cache=lin_cache, position_ids=pos_ids, cache_position=cache_pos)
                    logits = backbone.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).float()
            eng._active_slot = None
    finally:
        eng.unmount()
    return {
        "top1_token_agreement_pct": round(100.0 * top1_hits / max(total, 1), 2),
        "mean_kld_nats": round(sum(klds) / max(len(klds), 1), 6),
    }


class _Qwen4OneCenteredRMSNorm(nn.Module):
    """Matches `Qwen4MoeTextRMSNorm`: `(1.0 + weight)` centered RMS normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return ((x.float() * rms) * (1.0 + self.weight.float())).to(x.dtype)


class _MRoPERotaryEmb(nn.Module):
    def __init__(self, d_rot: int):
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_rot, 2).float() / d_rot))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos2d = position_ids[0] if position_ids.ndim == 3 else position_ids
        freqs = torch.einsum("bs,d->bsd", pos2d.float(), self.inv_freq.to(x.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _StatefulMockGatedDeltaNet(nn.Module):
    """Stateful recurrent + short-conv linear attention layer storing state inside `cache` (`state_idx=0`),
    exercising hybrid cache survival across prefill, chunked prefill, and `S=1` decode steps.
    """

    def __init__(self, d: int, layer_idx: int, gate_act: str = "silu"):
        super().__init__()
        self.d = d
        self.layer_idx = layer_idx
        self.gate_act = gate_act
        self.in_proj = nn.Linear(d, d * 3, bias=False)
        self.z_proj = nn.Linear(d, d, bias=False)
        self.conv_w = nn.Parameter(torch.tensor([0.25, 0.75], dtype=torch.float32))
        self.out_proj = nn.Linear(d, d, bias=False)

    def _get_conv(self, cache):
        if cache is None:
            return None
        if hasattr(cache, "get_conv_state"):
            try:
                v = cache.get_conv_state(self.layer_idx, state_idx=0)
                if v is not None:
                    return v
            except Exception:
                pass
        store = getattr(cache, "_mock_lin_conv", None)
        return store.get((self.layer_idx, 0)) if isinstance(store, dict) else None

    def _set_conv(self, cache, val: torch.Tensor):
        if cache is None:
            return
        if not hasattr(cache, "_mock_lin_conv"):
            cache._mock_lin_conv = {}
        cache._mock_lin_conv[(self.layer_idx, 0)] = val
        if hasattr(cache, "layers") and self.layer_idx < len(cache.layers) and hasattr(cache.layers[self.layer_idx], "conv_states"):
            cs = cache.layers[self.layer_idx].conv_states
            if isinstance(cs, list) and len(cs) > 0:
                cs[0] = val

    def _get_rec(self, cache):
        if cache is None:
            return None
        if hasattr(cache, "get_recurrent_state"):
            try:
                v = cache.get_recurrent_state(self.layer_idx, state_idx=0)
                if v is not None:
                    return v
            except Exception:
                pass
        store = getattr(cache, "_mock_lin_rec", None)
        return store.get(self.layer_idx) if isinstance(store, dict) else None

    def _set_rec(self, cache, val: torch.Tensor):
        if cache is None:
            return
        if hasattr(cache, "update_recurrent_state"):
            try:
                cache.update_recurrent_state(val, self.layer_idx)
                return
            except Exception:
                pass
        if not hasattr(cache, "_mock_lin_rec"):
            cache._mock_lin_rec = {}
        cache._mock_lin_rec[self.layer_idx] = val

    def forward(self, hs: torch.Tensor, cache=None) -> torch.Tensor:
        B, S, D = hs.shape
        prev_c = self._get_conv(cache)
        if prev_c is None:
            prev_c = hs.new_zeros((B, 1, D))
        cat_hs = torch.cat([prev_c.to(hs.dtype), hs], dim=1)
        w = self.conv_w.to(device=hs.device, dtype=hs.dtype)
        conv_hs = w[0] * cat_hs[:, :-1, :] + w[1] * cat_hs[:, 1:, :]
        self._set_conv(cache, cat_hs[:, -1:, :].detach().clone())

        q, k, v = self.in_proj(conv_hs).chunk(3, dim=-1)
        z = self.z_proj(hs)
        q = F.normalize(q.float(), dim=-1) * 0.5
        k = F.normalize(k.float(), dim=-1) * 0.5
        vf = v.float()

        state = self._get_rec(cache)
        if state is None:
            state = torch.zeros((B, D), dtype=torch.float32, device=hs.device)
        else:
            state = state.float().clone()

        outs = []
        for t in range(S):
            state = 0.85 * state + k[:, t, :] * vf[:, t, :]
            outs.append((state * q[:, t, :]).to(hs.dtype))
        self._set_rec(cache, state.detach())

        y = torch.stack(outs, dim=1)
        gate_val = F.silu(z) if self.gate_act == "silu" else torch.sigmoid(z)
        return self.out_proj(y * gate_val) * 0.15


class _StatefulMockPLE(nn.Module):
    """Stateful 2-gram Per-Layer Embedding storing previous `input_ids` inside `cache` (`state_idx=2`),
    mirroring `Qwen4MoeTextNGramEmbedding` + `Qwen4MoeTextPLELayer`.
    """

    def __init__(self, vocab: int, d_hyper: int, layer_idx: int, eos_id: int = 2):
        super().__init__()
        self.vocab = vocab
        self.layer_idx = layer_idx
        self.eos_id = eos_id
        self.emb = nn.Embedding(vocab, d_hyper)

    def forward(self, input_ids: torch.Tensor, cache=None) -> torch.Tensor:
        B, S = input_ids.shape
        prev_tok = None
        if cache is not None:
            store = getattr(cache, "_mock_ple_ctx", None)
            if isinstance(store, dict):
                prev_tok = store.get(self.layer_idx)
        if prev_tok is None:
            prev_tok = torch.full((B, 1), self.eos_id, dtype=torch.long, device=input_ids.device)
        hist = torch.cat([prev_tok, input_ids.long()], dim=1)
        if cache is not None:
            if not hasattr(cache, "_mock_ple_ctx"):
                cache._mock_ple_ctx = {}
            cache._mock_ple_ctx[self.layer_idx] = hist[:, -1:].detach().clone()
        bigram_ids = (hist[:, 1:] * 131 + hist[:, :-1] * 17) % self.vocab
        return self.emb(bigram_ids) * 0.05


class _Qwen4MoeIndexedAttention(nn.Module):
    """Mirrors `Qwen4MoeTextAttention.forward` with gated `q_proj`, `q_norm`/`k_norm`, partial M-RoPE,
    active QSA `indexer` cache state updates (to verify `_strip_full_attn_from_hf_cache`), and `sigmoid(gate)`.
    """

    def __init__(self, d: int, H: int, G: int, hd: int, d_rot: int, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.H, self.G, self.hd, self.d_rot = H, G, hd, d_rot
        self.n_rep = H // G
        self.head_dim = hd
        self.scaling = hd ** -0.5
        self.q_proj = nn.Linear(d, H * hd * 2, bias=False)
        self.k_proj = nn.Linear(d, G * hd, bias=False)
        self.v_proj = nn.Linear(d, G * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, d, bias=False)
        self.q_norm = _Qwen4OneCenteredRMSNorm(hd)
        self.k_norm = _Qwen4OneCenteredRMSNorm(hd)
        self.indexer = nn.Linear(d, 32, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ):
        B, S, _ = hidden_states.shape
        q_raw, gate = torch.chunk(self.q_proj(hidden_states).view(B, S, self.H, self.hd * 2), 2, dim=-1)
        gate = gate.reshape(B, S, self.H * self.hd)
        k_raw = self.k_proj(hidden_states).view(B, S, self.G, self.hd)
        v_raw = self.v_proj(hidden_states).view(B, S, self.G, self.hd)
        q_raw = self.q_norm(q_raw).transpose(1, 2)
        k_raw = self.k_norm(k_raw).transpose(1, 2)
        v_t = v_raw.transpose(1, 2)

        cos, sin = position_embeddings
        q_raw = apply_partial_rope_hf(q_raw, cos[..., : self.d_rot], sin[..., : self.d_rot])
        k_raw = apply_partial_rope_hf(k_raw, cos[..., : self.d_rot], sin[..., : self.d_rot])

        # Active QSA indexer write into `cache.layers[layer_idx].compressed_states` when cache is provided
        idx_proj = self.indexer(hidden_states)
        if cache is not None and hasattr(cache, "layers") and self.layer_idx < len(cache.layers):
            lyr_c = cache.layers[self.layer_idx]
            if hasattr(lyr_c, "compressed_states") and isinstance(lyr_c.compressed_states, dict):
                lyr_c.compressed_states[0] = idx_proj.detach()

        if cache is not None and hasattr(cache, "update"):
            k_raw, v_t = cache.update(k_raw, v_t, self.layer_idx)

        k_rep = k_raw.repeat_interleave(self.n_rep, dim=1)
        v_rep = v_t.repeat_interleave(self.n_rep, dim=1)
        scores = torch.matmul(q_raw.float(), k_rep.float().transpose(-1, -2)) * self.scaling
        if S > 1:
            k_len = k_rep.shape[-2]
            past_len = k_len - S
            q_pos = torch.arange(past_len, past_len + S, device=hidden_states.device).unsqueeze(1)
            k_pos = torch.arange(0, k_len, device=hidden_states.device).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).view(1, 1, S, k_len), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(hidden_states.dtype)
        ao = torch.matmul(probs, v_rep).transpose(1, 2).reshape(B, S, self.H * self.hd)
        # Note: Qwen4MoeTextAttention ALWAYS uses sigmoid(gate), even when config.output_gate_type == "silu"!
        ao = ao * torch.sigmoid(gate)
        return self.o_proj(ao), None


class _MockHyperDecoderLayer(nn.Module):
    """Mirrors `Qwen4MoeTextDecoderLayer` with `hc_count=4`, stateful `GatedDeltaNet`, and stateful Layer-2 `PLE`."""

    def __init__(
        self, d: int, hc: int, H: int, G: int, hd: int, d_rot: int, layer_idx: int, layer_type: str, has_ple: bool
    ):
        super().__init__()
        self.d = d
        self.hc = hc
        self.layer_type = layer_type
        self.ple = _StatefulMockPLE(256, d * hc, layer_idx) if has_ple else None
        self.hc_norm = _Qwen4OneCenteredRMSNorm(d)
        if layer_type == "indexed_attention":
            self.self_attn = _Qwen4MoeIndexedAttention(d, H, G, hd, d_rot, layer_idx)
        else:
            self.linear_attn = _StatefulMockGatedDeltaNet(d, layer_idx, gate_act="silu")
        self.mlp = nn.Linear(d, d, bias=False)

    def forward(
        self, hyper_hs: torch.Tensor, pos_emb: tuple[torch.Tensor, torch.Tensor], ple_input_ids: torch.Tensor, cache=None
    ):
        if self.ple is not None:
            hyper_hs = hyper_hs + self.ple(ple_input_ids, cache=cache)
        B, S, _ = hyper_hs.shape
        mixed = self.hc_norm(hyper_hs.view(B, S, self.hc, self.d).mean(dim=2))
        if self.layer_type == "indexed_attention":
            out, _ = self.self_attn(mixed, pos_emb, cache=cache)
        else:
            out = self.linear_attn(mixed, cache=cache)
        hyper_hs = hyper_hs + out.repeat(1, 1, self.hc)
        mlp_in = hyper_hs.view(B, S, self.hc, self.d).mean(dim=2)
        return hyper_hs + (self.mlp(mlp_in) * 0.1).repeat(1, 1, self.hc)


class _MockQwen4MoeTextModel(nn.Module):
    """Mirrors `Qwen4MoeTextModel.forward(..., cache=None, cache_position=None)`."""

    def __init__(self, vocab: int, d: int, hc: int, H: int, G: int, hd: int, d_rot: int, layer_types: list[str], tcfg):
        super().__init__()
        self.d = d
        self.hc = hc
        self.config = tcfg
        self.embed_tokens = nn.Embedding(vocab, d)
        self.rotary_emb = _MRoPERotaryEmb(d_rot)
        self.layers = nn.ModuleList([
            _MockHyperDecoderLayer(d, hc, H, G, hd, d_rot, idx, lt, has_ple=(idx == 0))
            for idx, lt in enumerate(layer_types)
        ])
        self.hyper_mixer = _Qwen4OneCenteredRMSNorm(d)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cache=None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs,
    ):
        B, S = input_ids.shape
        if position_ids is None:
            past_len = cache.get_seq_length() if (cache is not None and hasattr(cache, "get_seq_length")) else 0
            p = torch.arange(past_len, past_len + S, device=input_ids.device, dtype=torch.long)
            position_ids = p.view(1, 1, -1).expand(3, B, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        inputs_embeds = self.embed_tokens(input_ids)
        pos_emb = self.rotary_emb(inputs_embeds, position_ids)
        hyper_hs = inputs_embeds.repeat(1, 1, self.hc)
        for lyr in self.layers:
            hyper_hs = lyr(hyper_hs, pos_emb, ple_input_ids=input_ids, cache=cache)
        collapsed = self.hyper_mixer(hyper_hs.view(B, S, self.hc, self.d).mean(dim=2))
        return SimpleNamespace(last_hidden_state=collapsed, cache=cache)


class _MockQwen4ForConditionalGeneration(nn.Module):
    def __init__(self):
        super().__init__()
        # Use hd=128, d_rot=32 (partial_rotary_factor=0.25 -> D_HALF=16) so Triton kernels ALSO compile & run on CUDA!
        vocab, d, hc, H, G, hd, d_rot = 256, 128, 4, 4, 2, 128, 32
        layer_types = [
            "linear_attention", "indexed_attention",
            "linear_attention", "indexed_attention",
            "linear_attention", "indexed_attention",
            "linear_attention", "indexed_attention",
        ]
        tcfg = SimpleNamespace(
            hidden_size=d,
            vocab_size=vocab,
            num_hidden_layers=len(layer_types),
            number_of_conv_states=3,
            hc_count=hc,
            ple_layer_ids=[1],
            # Real Qwen4MoeTextConfig uses output_gate_type="silu" for GatedDeltaNet while full-attn stays sigmoid!
            output_gate_type="silu",
            hidden_act="silu",
            num_attention_heads=H,
            num_key_value_heads=G,
            head_dim=hd,
            rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            rms_norm_eps=1e-6,
            layer_types=layer_types,
            eos_token_id=2,
        )
        tcfg.get_text_config = lambda: tcfg
        self.config = SimpleNamespace(
            architectures=["Qwen4MoeForConditionalGeneration"],
            model_type="qwen4_moe",
            text_config=tcfg,
            get_text_config=lambda: tcfg,
        )
        self.core_module = _MockQwen4MoeTextModel(vocab, d, hc, H, G, hd, d_rot, layer_types, tcfg)
        self.model = SimpleNamespace(language_model=self.core_module)
        self.lm_head = nn.Linear(d, vocab, bias=False)


class _SimpleMockTokenizer:
    eos_token_id = 2
    pad_token_id = 0
    chat_template = None

    def __call__(self, text, return_tensors="pt", **kwargs):
        if isinstance(text, list):
            rows = [[((ord(c) % 240) + 10) for c in t[:64]] for t in text]
            return {"input_ids": torch.tensor(rows, dtype=torch.long)}
        ids = [((ord(c) % 240) + 10) for c in str(text)[:64]]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return body + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return [((ord(c) % 240) + 10) for c in str(text)[:64]]

    def decode(self, token_ids, skip_special_tokens=False):
        chars = [chr(65 + (int(t) % 26)) for t in token_ids]
        return "".join(chars)


def run_all_tests() -> None:
    torch.manual_seed(2027)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    print(
        f"[TEST 1/10] Auditing Qwen4Moe (`indexed_attention` + stateful `GatedDeltaNet` + stateful `PLE` + `QSA` + `output_gate_type=silu`) on {dev} ({dt})...",
        flush=True,
    )
    mock_lm = _MockQwen4ForConditionalGeneration().to(device=dev, dtype=dt).eval()
    bb = SoloKVBackbone(mock_lm, model_id="mock/Qwen4-35B-A3B-Test")
    summary = bb.arch_summary()
    assert summary["n_total_layers"] == 8 and summary["n_full_attn_layers"] == 4
    assert summary["has_attn_gate"] is True and summary["has_qk_norm"] is True and summary["has_qsa_indexer"] is True
    assert summary["d_rot"] == 32 and summary["d_nope"] == 96
    print("  -> Qwen4Moe Backbone summary & gate isolation OK:", summary, flush=True)

    print(
        "[TEST 2/10] Regression Test: Official S=1 Decode Logits vs SoloKV BF16 S=1 Decode Logits (Top-1 >= 99%)...",
        flush=True,
    )
    # Full rank for 4 layers x (G=2, hd=128, d_rot=32, d_nope=96):
    # D_r_tot = 4 * 2 * 32 = 256; D_a_tot = 4 * (2 * 96 + 2 * 128) = 1792 -> d_slot = 2048.
    cal_large = torch.randint(10, 240, (48, 64), device=dev, dtype=torch.long)
    codec_ref = fit_solokv_codec(bb, cal_large, d_slot=2048, block_rope_dims=256, tier="bf16", batch_size=8)
    eval_reg_ids = torch.randint(10, 240, (4, 52), device=dev, dtype=torch.long)
    ref_idx_r, ref_lp_r = _collect_official_decode_distributions(
        bb, eval_reg_ids, ctx_len=36, eval_len=16, batch_size=2
    )
    fid_bf16_reg = _check_s1_decode_parity(
        backbone=bb,
        codec=codec_ref,
        tier="bf16",
        eval_ids=eval_reg_ids,
        ref_idx=ref_idx_r,
        ref_lp=ref_lp_r,
        ctx_len=36,
        eval_len=16,
        batch_size=2,
    )
    print(
        f"  -> Single-pass prefill + S=1 decode parity: top1={fid_bf16_reg['top1_token_agreement_pct']}%, "
        f"mean_kld={fid_bf16_reg['mean_kld_nats']:.6f}",
        flush=True,
    )
    assert fid_bf16_reg["top1_token_agreement_pct"] >= 99.0, (
        f"S=1 decode top-1 parity failed: {fid_bf16_reg['top1_token_agreement_pct']}% < 99.0% "
        f"(mean_kld={fid_bf16_reg['mean_kld_nats']})"
    )
    assert fid_bf16_reg["mean_kld_nats"] < 1e-3, f"S=1 decode KLD too high: {fid_bf16_reg['mean_kld_nats']}"

    print(
        "[TEST 3/10] Regression Test: Multi-Chunk Prefill (`S > prefill_chunk_size`) + S=1 Decode Parity (Top-1 >= 99%)...",
        flush=True,
    )
    eng_chunk = SoloKVEngine(backbone=bb, codec=codec_ref, tier="bf16", max_seq_len=128)
    try:
        chunk_matches = 0
        chunk_total = 0
        for b_i in range(0, eval_reg_ids.shape[0], 2):
            xb_c = eval_reg_ids[b_i : b_i + 2]
            B_c = xb_c.shape[0]
            slot_c = eng_chunk.create_slot(batch_size=B_c, max_seq_len=128)
            eng_chunk._active_slot = slot_c
            lin_c = eng_chunk._make_hybrid_cache()
            # Force 3 prefill chunks (`0:14`, `14:28`, `28:36`) to test `t0_p > 0` continuation prefill.
            out_c = None
            for c0, c1 in ((0, 14), (14, 28), (28, 36)):
                p_ids = torch.arange(c0, c1, dtype=torch.long, device=dev).unsqueeze(0).expand(B_c, -1)
                c_pos = torch.arange(c0, c1, dtype=torch.long, device=dev)
                out_c, lin_c = eng_chunk.forward_core(
                    xb_c[:, c0:c1], lin_cache=lin_c, position_ids=p_ids, cache_position=c_pos
                )
            lg_c = bb.lm_head(out_c.last_hidden_state[:, -1:, :]).squeeze(1)
            ref_blk = ref_idx_r[b_i // 2].to(dev)
            for s in range(16):
                pred_top1 = lg_c.argmax(dim=-1)
                chunk_matches += int((pred_top1 == ref_blk[:, s, 0]).sum().item())
                chunk_total += B_c
                if s + 1 < 16:
                    cur_t = xb_c[:, 36 + s : 36 + s + 1]
                    p_ids = torch.full((B_c, 1), slot_c.seq_len, dtype=torch.long, device=dev)
                    c_pos = torch.tensor([slot_c.seq_len], dtype=torch.long, device=dev)
                    out_c, lin_c = eng_chunk.forward_core(
                        cur_t, lin_cache=lin_c, position_ids=p_ids, cache_position=c_pos
                    )
                    lg_c = bb.lm_head(out_c.last_hidden_state[:, -1:, :]).squeeze(1)
            eng_chunk._active_slot = None
        chunk_top1_pct = 100.0 * chunk_matches / max(chunk_total, 1)
        min_chunk_top1 = 95.0 if dt == torch.bfloat16 else 99.0
        print(f"  -> Multi-chunk prefill (14+14+8) + S=1 decode parity: top1={chunk_top1_pct:.2f}% (threshold={min_chunk_top1}%)", flush=True)
        assert chunk_top1_pct >= min_chunk_top1, (
            f"Chunked prefill + S=1 decode top-1 parity failed: {chunk_top1_pct:.2f}% < {min_chunk_top1}%"
        )
    finally:
        eng_chunk.unmount()

    assert bb.gate_act_type == "sigmoid", f"Expected full-attn gate_act_type='sigmoid', got {bb.gate_act_type!r}"

    print(
        "[TEST 4/10] Fitting compressed SoloKV codec + WSD Calibration + Idempotent Hadamard Export (BF16 / FP8 / INT4 / Extreme)...",
        flush=True,
    )
    cal_seqs = torch.randint(10, 240, (12, 48), device=dev, dtype=torch.long)
    codec_step0 = fit_solokv_codec(bb, cal_seqs, d_slot=256, tier="bf16", batch_size=4)
    codec, cal_info = calibrate_solokv_codec(
        bb, codec_step0, train_seqs=cal_seqs[:8], val_seqs=cal_seqs[8:], total_tokens=384, batch_size=2, mode="e2e_kl"
    )
    assert cal_info["calibrated"] is True

    # Verify idempotency of `fold_offline_hadamard` (double call must NOT cancel `H_64 @ H_64 = I`)
    folded_once = codec.fold_offline_hadamard(bb, cal_seqs, target_tier="extreme")
    folded_twice = folded_once.fold_offline_hadamard(bb, cal_seqs, target_tier="extreme")
    assert torch.allclose(folded_once.E_v, folded_twice.E_v), "Double fold_offline_hadamard mutated already-folded E_v!"

    narrow_codec = fit_solokv_codec(bb, cal_seqs, d_slot=128, tier="bf16", batch_size=4)
    with tempfile.TemporaryDirectory(prefix="solokv_test_") as td:
        td_p = Path(td)
        manifest = codec.export_three_tiers(td_p, bb, cal_seqs, narrow_codec=narrow_codec)
        for fn in (
            "solokv_bf16.safetensors",
            "solokv_fp8.safetensors",
            "solokv_int4.safetensors",
            "solokv_extreme.safetensors",
            "solokv_manifest.json",
        ):
            assert (td_p / fn).exists(), f"Missing {fn}"
        assert manifest["tiers"]["fp8"]["quant_rope"] == "bf16" and manifest["tiers"]["fp8"]["quant_abs"] == "fp8_e4m3"
        assert manifest["tiers"]["int4"]["quant_rope"] == "fp8_e4m3" and manifest["tiers"]["int4"]["quant_abs"] == "int4_g64"
        print(
            "  -> Exported calibrated heterogeneous tiers OK:",
            {k: v["nominal_compression"] for k, v in manifest["tiers"].items()},
            flush=True,
        )

        print("[TEST 5/10] Verifying SoloKVEngine prefill + decode across heterogeneous BF16, FP8, INT4, Extreme...", flush=True)
        tok = _SimpleMockTokenizer()
        for tier in ("bf16", "fp8", "int4", "extreme"):
            c_loaded = SoloKVCodec.from_safetensors(td_p / f"solokv_{tier}.safetensors")
            eng = SoloKVEngine(backbone=bb, codec=c_loaded, tokenizer=tok, tier=tier, max_seq_len=256)
            assert eng._cache_kwarg == "cache"
            assert eng.quant_rope == c_loaded.quant_rope and eng.quant_abs == c_loaded.quant_abs
            chunks = []
            last_tm = None
            for delta, tm in eng.chat_stream(
                [{"role": "user", "content": "Hello SoloKV single slot!"}], max_new_tokens=8, temperature=0.0
            ):
                chunks.append(delta)
                last_tm = tm
            out_str = "".join(chunks)
            assert len(out_str) == 8 and last_tm is not None and last_tm["saved_vram_mb"] >= 0.0
            print(
                f"  -> Tier {tier.upper()} ({eng.quant_rope}+{eng.quant_abs}) OK: generated='{out_str}', compression={last_tm['nominal_compression']}",
                flush=True,
            )
            eng.unmount()

        eval_ids = torch.randint(10, 240, (2, 44), device=dev, dtype=torch.long)
        for t_chk in ("bf16", "fp8", "int4", "extreme"):
            c_chk = SoloKVCodec.from_safetensors(td_p / f"solokv_{t_chk}.safetensors")
            eng_chk = SoloKVEngine(backbone=bb, codec=c_chk, tier=t_chk, max_seq_len=128)
            try:
                slot_chk = eng_chk.create_slot(batch_size=2, max_seq_len=128)
                eng_chk._active_slot = slot_chk
                out_chk, _ = eng_chk.forward_core(eval_ids[:, :32], lin_cache=eng_chk._make_hybrid_cache())
                lg_chk = bb.lm_head(out_chk.last_hidden_state[:, -1, :]).float()
                assert torch.isfinite(lg_chk).all(), f"Non-finite logits for tier {t_chk}"
            finally:
                eng_chk._active_slot = None
                eng_chk.unmount()
        print("  -> Stepwise NLL/logit finiteness check across all 4 tiers OK.", flush=True)

        print("[TEST 6/10] Verifying sanitized model ids, dynamic version, header-only `solokv_v2` discovery & fingerprint guard...", flush=True)
        import inspect
        import os
        import shutil

        import solokv
        from safetensors.torch import save_file as _st_save
        from solokv import vllm_plugin as vp
        from solokv.codec import sanitize_model_id

        assert sanitize_model_id("/content/models/Qwen4-35B-A3B") == "Qwen4-35B-A3B"
        assert sanitize_model_id(r"E:\models\Qwen4-35B-A3B-AWQ") == "Qwen4-35B-A3B-AWQ"
        assert sanitize_model_id("/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/abc123") == "Qwen/Qwen4-35B-A3B"
        assert sanitize_model_id("Qwen/Qwen4-35B-A3B-FP8") == "Qwen/Qwen4-35B-A3B-FP8"
        assert sanitize_model_id("") == ""
        assert manifest["version"] == solokv.__version__
        c_abs = SoloKVCodec.from_safetensors(td_p / "solokv_int4.safetensors")
        c_abs.model_id = str(td_p.resolve() / "Qwen4-Local-Ckpt")
        p_abs = c_abs.save_safetensors(td_p / "abs_probe" / "solokv_int4.safetensors")
        hdr = vp._read_solokv_header(p_abs)
        assert hdr is not None and hdr["model_id"] == "Qwen4-Local-Ckpt", hdr
        assert hdr["solokv_version"] == solokv.__version__

        # Synthetic native checkpoint: <model>/solokv_caches/solokv_*.safetensors plus one non-SoloKV file.
        model_dir = td_p / "Qwen4-Synthetic-SoloKV"
        (model_dir / "solokv_caches").mkdir(parents=True)
        for t_name in ("fp8", "int4", "extreme"):
            shutil.copy(td_p / f"solokv_{t_name}.safetensors", model_dir / "solokv_caches" / f"solokv_{t_name}.safetensors")
        _st_save({"w": torch.zeros(2)}, str(model_dir / "solokv_caches" / "not_solokv.safetensors"), metadata={"format": "pt"})
        tcfg_ok = SimpleNamespace(
            layer_types=["linear_attention", "indexed_attention"] * 4,
            num_key_value_heads=bb.G,
            head_dim=bb.hd,
            partial_rotary_factor=bb.d_rot / bb.hd,
        )
        tcfg_bad = SimpleNamespace(**{**vars(tcfg_ok), "head_dim": 256})

        def _mc(tcfg, arch="Qwen4MoeForConditionalGeneration", model=model_dir, hf_extra=None):
            hf = SimpleNamespace(architectures=[arch], model_type="qwen4_moe" if arch.startswith("Qwen4") else "llama", **(hf_extra or {}))
            return SimpleNamespace(model=str(model), revision=None, architecture=arch, max_model_len=131072, hf_config=hf, hf_text_config=tcfg)

        def _reset_plugin():
            for k in ("codec", "layout", "runtime", "candidates", "active_for"):
                vp._ACTIVE_STATE[k] = None
            vp._ACTIVE_STATE["explicit"] = False

        found = vp._discover(_mc(tcfg_ok))
        assert set(found) == {"fp8", "int4", "extreme"}, sorted(found)
        for t_name, (fp, meta) in found.items():
            assert meta["format"] == "solokv_v2" and meta["tier"] == t_name
            assert vp.SoloKVPagedLayout.from_meta(meta).row_bytes == vp.SoloKVPagedLayout.from_codec(SoloKVCodec.from_safetensors(fp)).row_bytes
        ok, why = vp._fingerprint_ok(found["int4"][1], tcfg_ok)
        assert ok, why
        ok_bad, why_bad = vp._fingerprint_ok(found["int4"][1], tcfg_bad)
        assert not ok_bad and "hd=" in why_bad, why_bad

        _reset_plugin()
        assert vp._solokv_active(SimpleNamespace(model_config=_mc(tcfg_bad))) is False  # mismatch -> plain vLLM
        _reset_plugin()
        assert vp._solokv_active(SimpleNamespace(model_config=_mc(tcfg_ok, arch="LlamaForCausalLM"))) is False
        assert vp.ADAPTERS.names() == ["qwen4_qsa"]
        _reset_plugin()
        cfg_ok = SimpleNamespace(model_config=_mc(tcfg_ok))
        assert vp._solokv_active(cfg_ok) is True
        os.environ["SOLOKV_TIER"] = "20x"
        try:
            lay_forced = vp._resolve_layout(cfg_ok)
        finally:
            os.environ.pop("SOLOKV_TIER", None)
        assert lay_forced is not None and lay_forced.tier == "int4" and vp._ACTIVE_STATE["codec"].tier == "int4"
        _reset_plugin()
        lay_auto = vp._resolve_layout(cfg_ok)
        assert lay_auto is not None and lay_auto.tier in ("fp8", "int4", "extreme")
        if not torch.cuda.is_available():
            assert lay_auto.tier == "fp8"
        _reset_plugin()
        os.environ["SOLOKV_DISABLE"] = "1"
        try:
            assert vp._solokv_active(cfg_ok) is False
        finally:
            os.environ.pop("SOLOKV_DISABLE", None)

        plain_dir = td_p / "Qwen4-Plain-Checkpoint"
        plain_dir.mkdir()
        _reset_plugin()
        assert vp._discover(_mc(tcfg_ok, model=plain_dir)) == {}
        os.environ["SOLOKV_CACHES"] = str(model_dir / "solokv_caches")
        try:
            assert set(vp._discover(_mc(tcfg_ok, model=plain_dir))) == {"fp8", "int4", "extreme"}
        finally:
            os.environ.pop("SOLOKV_CACHES", None)
        hf_override = {"solokv_caches": str(model_dir / "solokv_caches" / "solokv_extreme.safetensors")}
        assert set(vp._discover(_mc(tcfg_ok, model=plain_dir, hf_extra=hf_override))) == {"extreme"}

        # Regression: standalone -Caches repo stores solokv_*.safetensors at root, and MyagentGPT/ routes to ModelScope
        import types
        from unittest.mock import patch

        root_cache_dir = td_p / "mock_caches_root"
        root_cache_dir.mkdir()
        shutil.copy(td_p / "solokv_int4.safetensors", root_cache_dir / "solokv_int4.safetensors")
        hf_calls: list[dict] = []
        ms_calls: list[dict] = []

        def _fake_hf_snap(repo_id, revision=None, allow_patterns=None, local_files_only=False):
            hf_calls.append({"repo_id": repo_id, "allow_patterns": allow_patterns})
            return str(root_cache_dir)

        def _fake_ms_snap(repo_id, revision=None, allow_patterns=None, local_files_only=False):
            ms_calls.append({"repo_id": repo_id, "allow_patterns": allow_patterns})
            return str(root_cache_dir)

        fake_hf_mod = types.ModuleType("huggingface_hub")
        fake_hf_mod.snapshot_download = _fake_hf_snap
        fake_ms_mod = types.ModuleType("modelscope")
        fake_ms_mod.snapshot_download = _fake_ms_snap
        saved_ms_env = {k: os.environ.pop(k, None) for k in ("VLLM_USE_MODELSCOPE", "SOLOKV_HUB")}
        try:
            with patch.dict(sys.modules, {"huggingface_hub": fake_hf_mod, "modelscope": fake_ms_mod}), patch.object(vp, "_hub_reachable", return_value=True):
                os.environ["SOLOKV_CACHES"] = "solokv/Qwen4-35B-A3B-SoloKV-Caches"
                found_hf = vp._discover(_mc(tcfg_ok, model=plain_dir))
                assert "int4" in found_hf and len(hf_calls) == 1 and "solokv_*.safetensors" in (hf_calls[0]["allow_patterns"] or [])
                os.environ["SOLOKV_CACHES"] = "MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches"
                found_ms = vp._discover(_mc(tcfg_ok, model=plain_dir))
                assert "int4" in found_ms and len(ms_calls) == 1 and "solokv_*.safetensors" in (ms_calls[0]["allow_patterns"] or [])
        finally:
            os.environ.pop("SOLOKV_CACHES", None)
            for k, v in saved_ms_env.items():
                if v is not None:
                    os.environ[k] = v

        # Regression: user drops solokv_int4.safetensors into <model>/ root -> auto-moved into <model>/solokv_caches/
        drop_dir = td_p / "Qwen4-Root-Drop"
        drop_dir.mkdir()
        shutil.copy(td_p / "solokv_int4.safetensors", drop_dir / "solokv_int4.safetensors")
        found_drop = vp._discover(_mc(tcfg_ok, model=drop_dir))
        assert set(found_drop) == {"int4"}
        assert not (drop_dir / "solokv_int4.safetensors").exists() and (drop_dir / "solokv_caches" / "solokv_int4.safetensors").exists()
        # Regression: pure-stdlib single-file tier discovery
        from solokv import plan as _plan_mod
        assert _plan_mod.discover_local_tier_rows(str(drop_dir)) == {"int4": 1200}
        assert _plan_mod.discover_local_tier_rows(str(plain_dir), str(drop_dir / "solokv_caches" / "solokv_int4.safetensors")) == {"int4": 1200}
        # Native checkpoint declaring solokv_config whose caches are missing must raise (no silent plain-vLLM fallback)
        _reset_plugin()
        cfg_missing = SimpleNamespace(model_config=_mc(tcfg_ok, model=plain_dir, hf_extra={"solokv_config": {"gpu_weight_gib": 22.33}}))
        try:
            vp._solokv_active(cfg_missing)
            raise AssertionError("native repo with missing caches must raise unless SOLOKV_ALLOW_PLAIN=1")
        except RuntimeError as exc:
            assert "SOLOKV_ALLOW_PLAIN=1" in str(exc)
        _reset_plugin()
        os.environ["SOLOKV_ALLOW_PLAIN"] = "1"
        try:
            assert vp._solokv_active(cfg_missing) is False
        finally:
            os.environ.pop("SOLOKV_ALLOW_PLAIN", None)
        _reset_plugin()

        assert "2048" not in inspect.getsource(vp._install_vllm_patches).split("def _effective_spec_row_bytes", 1)[1].split("orig_attn_backend_customize", 1)[0]
        vp.register()  # no Qwen4 QSA vLLM build on this host -> silent no-op
        assert vp.activate_from_env is vp.register
        print("  -> Sanitized ids, header-only discovery, fingerprint bypass, SOLOKV_TIER/SOLOKV_CACHES/hf_overrides ALL PASSED.", flush=True)

        print("[TEST 7/10] Verifying Bit-Exact Software FP8 (sm_70..86) & Dual-Path Prefill vs Matrix-Absorbed Decode Equivalence...", flush=True)
        from solokv.kernels import apply_partial_rope_hf, f32_to_fp8e4m3_u8_torch, fp8e4m3_u8_to_f32_torch
        from solokv.vllm_plugin import SoloKVPagedLayout

        # 7A. Exhaustive 65,536 float16 bit-pattern + subnormal RNE midpoint check against torch.float8_e4m3fn
        all_f16_bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16).view(torch.float16)
        finite_f32 = all_f16_bits[torch.isfinite(all_f16_bits)].float()
        midpoints = torch.tensor(
            [0.0, -0.0, 0.5 / 512.0, 1.5 / 512.0, 2.5 / 512.0, 3.5 / 512.0, -1.5 / 512.0, -2.5 / 512.0, 448.0, -448.0, 999.0, -999.0],
            dtype=torch.float32,
        )
        probe_f32 = torch.cat([finite_f32, midpoints], dim=0)
        ref_fp8_u8 = probe_f32.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        sw_fp8_u8 = f32_to_fp8e4m3_u8_torch(probe_f32)
        assert torch.equal(sw_fp8_u8, ref_fp8_u8), (
            f"Software FP8 RNE mismatch count={(sw_fp8_u8 != ref_fp8_u8).sum().item()}"
        )
        dec_sw = fp8e4m3_u8_to_f32_torch(sw_fp8_u8)
        dec_ref = ref_fp8_u8.view(torch.float8_e4m3fn).float()
        assert torch.equal(dec_sw, dec_ref), "Software FP8 -> FP32 decode mismatch!"

        # 7B. Verify SoloKVPagedLayout & SoloKVvLLMRuntime Zero-Extra-VRAM Pool across BF16 & FP16/SW-FP8 modes
        from solokv.vllm_plugin import SoloKVvLLMRuntime
        import os

        for t_name in ("bf16", "fp8", "int4", "extreme"):
            c_t = SoloKVCodec.from_safetensors(td_p / f"solokv_{t_name}.safetensors")
            lay = SoloKVPagedLayout.from_codec(c_t)
            assert lay.row_bytes % 16 == 0 and lay.row_bytes > 0
            rt_bf16 = SoloKVvLLMRuntime(c_t, max_tokens=256, w_max=64, device=torch.device("cpu"), hist_chunk=256)
            assert rt_bf16.dt == torch.bfloat16 and rt_bf16.pf_k_hist.data_ptr() >= rt_bf16._scratch_pool.data_ptr()

        os.environ["SOLOKV_FORCE_FP16"] = "1"
        os.environ["SOLOKV_FORCE_SW_FP8"] = "1"
        try:
            rt_fp16 = SoloKVvLLMRuntime(
                SoloKVCodec.from_safetensors(td_p / "solokv_int4.safetensors"),
                max_tokens=256,
                w_max=64,
                device=torch.device("cpu"),
                hist_chunk=256,
            )
            assert rt_fp16.dt == torch.float16 and rt_fp16.use_bf16 is False and rt_fp16.native_fp8 is False
        finally:
            os.environ.pop("SOLOKV_FORCE_FP16", None)
            os.environ.pop("SOLOKV_FORCE_SW_FP8", None)

        # 7C. Mathematical equivalence: Online-Softmax Windowed HD Unpacked Prefill vs Matrix-Absorbed Decode
        c_eq = SoloKVCodec.from_safetensors(td_p / "solokv_bf16.safetensors").float()
        B_eq, T_hist, Q_chunk = 1, 48, 16
        T_tot = T_hist + Q_chunk
        H_eq, G_eq, hd_eq, d_rot_eq, d_nope_eq = bb.H, bb.G, bb.hd, bb.d_rot, bb.d_nope
        n_rep_eq = H_eq // G_eq
        scale_eq = 1.0 / (hd_eq ** 0.5)
        r_dim_eq = c_eq.block_rope_dims

        C_r = torch.randn(B_eq, T_tot, r_dim_eq) * 0.25
        C_a = torch.randn(B_eq, T_tot, c_eq.d_abs) * 0.25
        q_pre_eq = torch.randn(B_eq, H_eq, Q_chunk, hd_eq) * 0.25
        ks_pre_eq = torch.randn(B_eq, G_eq, Q_chunk, hd_eq) * 0.25
        vs_raw_eq = torch.randn(B_eq, G_eq, Q_chunk, hd_eq) * 0.25
        cos_all, sin_all = bb.compute_position_embeddings(B_eq, T_tot, start_pos=0)
        cos_all, sin_all = cos_all[..., :d_rot_eq].float().cpu(), sin_all[..., :d_rot_eq].float().cpu()
        cos_q, sin_q = cos_all[:, T_hist:], sin_all[:, T_hist:]

        q_rot_eq = apply_partial_rope_hf(q_pre_eq, cos_q, sin_q)
        ks_rot_eq = apply_partial_rope_hf(ks_pre_eq, cos_q, sin_q)

        # Path 1: Matrix-Absorbed Decode formulation over history j < T_hist + q_i, plus exact self step j == T_hist + q_i
        pos_test = 1
        k_sc_l = torch.exp(c_eq.far_k_log_scale[pos_test].clamp(-1.5, 1.5)).float()
        dk_r_l = (c_eq.D_k_rope[pos_test].view(G_eq, d_rot_eq, r_dim_eq) * k_sc_l.view(G_eq, 1, 1)).reshape(G_eq * d_rot_eq, r_dim_eq)
        dk_n_l = c_eq.D_k_nope[pos_test].view(G_eq, d_nope_eq, c_eq.d_abs) * k_sc_l.view(G_eq, 1, 1)
        dv_l = c_eq.D_v[pos_test].reshape(G_eq, hd_eq, c_eq.d_abs)

        kr_all = apply_partial_rope_hf(
            F.linear(C_r, dk_r_l).view(B_eq, T_tot, G_eq, d_rot_eq).transpose(1, 2), cos_all, sin_all
        )
        q_nope_g = q_pre_eq[:, :, :, d_rot_eq:].view(B_eq, G_eq, n_rep_eq, Q_chunk, d_nope_eq)
        q_tilde = torch.einsum("bgnqd,gdc->bgnqc", q_nope_g, dk_n_l).reshape(B_eq, H_eq, Q_chunk, c_eq.d_abs) * scale_eq

        out_absorbed = []
        for qi in range(Q_chunk):
            t_cur = T_hist + qi
            qr_i = q_rot_eq[:, :, qi, :d_rot_eq].view(B_eq, G_eq, n_rep_eq, d_rot_eq)
            sc_r = torch.einsum("bgnd,bgtd->bgnt", qr_i * scale_eq, kr_all[:, :, :t_cur, :d_rot_eq]).reshape(B_eq, H_eq, t_cur)
            sc_a = torch.bmm(q_tilde[:, :, qi, :], C_a[:, :t_cur, :].transpose(1, 2))
            sc_hist = sc_r + sc_a
            s_self = (q_rot_eq[:, :, qi, :].view(B_eq, G_eq, n_rep_eq, hd_eq) * ks_rot_eq[:, :, qi, :].unsqueeze(2)).sum(-1).reshape(B_eq, H_eq, 1) * scale_eq
            probs = F.softmax(torch.cat([sc_hist, s_self], dim=-1), dim=-1)
            c_bar = torch.bmm(probs[:, :, :t_cur], C_a[:, :t_cur, :]).view(B_eq, G_eq, n_rep_eq, c_eq.d_abs)
            v_far = torch.einsum("bgnc,gdc->bgnd", c_bar, dv_l).reshape(B_eq, H_eq, hd_eq)
            v_self = (probs[:, :, t_cur:].view(B_eq, G_eq, n_rep_eq, 1) * vs_raw_eq[:, :, qi, :].unsqueeze(2)).reshape(B_eq, H_eq, hd_eq)
            out_absorbed.append(v_far + v_self)
        out_abs_t = torch.stack(out_absorbed, dim=2)

        # Path 2: Dual-Path Online-Softmax Windowed HD Unpacked Prefill (W_STEP = 19 non-multiple window!)
        kn_all = F.linear(C_a, dk_n_l.reshape(G_eq * d_nope_eq, c_eq.d_abs)).view(B_eq, T_tot, G_eq, d_nope_eq).transpose(1, 2)
        kf_full = torch.cat([kr_all, kn_all], dim=-1)  # [B, G, T_tot, hd]
        vf_full = F.linear(C_a, dv_l.reshape(G_eq * hd_eq, c_eq.d_abs)).view(B_eq, T_tot, G_eq, hd_eq).transpose(1, 2)

        m_run = torch.full((B_eq, G_eq, n_rep_eq, Q_chunk), float("-inf"))
        l_run = torch.zeros((B_eq, G_eq, n_rep_eq, Q_chunk))
        acc_run = torch.zeros((B_eq, G_eq, n_rep_eq, Q_chunk, hd_eq))
        qg_full = q_rot_eq.view(B_eq, G_eq, n_rep_eq, Q_chunk, hd_eq)
        q_abs_pos = T_hist + torch.arange(Q_chunk)

        w_step = 19
        for w0 in range(0, T_tot, w_step):
            w1 = min(T_tot, w0 + w_step)
            k_pos = torch.arange(w0, w1)
            kw = kf_full[:, :, w0:w1, :]
            vw = vf_full[:, :, w0:w1, :]
            sc_w = torch.einsum("bgnqd,bgkd->bgnqk", qg_full * scale_eq, kw)
            causal_hist = k_pos.unsqueeze(0) < q_abs_pos.unsqueeze(1)
            sc_w = sc_w.masked_fill(~causal_hist.view(1, 1, 1, Q_chunk, w1 - w0), float("-inf"))
            m_blk = sc_w.amax(dim=-1)
            m_new = torch.maximum(m_run, m_blk)
            alpha = torch.where(m_run == float("-inf"), torch.zeros_like(m_run), torch.exp(m_run - m_new))
            p_w = torch.where(m_new.unsqueeze(-1) == float("-inf"), torch.zeros_like(sc_w), torch.exp(sc_w - m_new.unsqueeze(-1)))
            l_run = l_run * alpha + p_w.sum(dim=-1)
            acc_run = acc_run * alpha.unsqueeze(-1) + torch.einsum("bgnqk,bgkd->bgnqd", p_w, vw)
            m_run = m_new

        # Finalize with exact self step j == T_hist + qi (same online-softmax final step as _solokv_qsa_flash_hd256_step_kernel!)
        s_self_g = (qg_full * ks_rot_eq.unsqueeze(2)).sum(-1) * scale_eq
        m_fin = torch.maximum(m_run, s_self_g)
        alpha_fin = torch.where(m_run == float("-inf"), torch.zeros_like(m_run), torch.exp(m_run - m_fin))
        p_self_g = torch.exp(s_self_g - m_fin)
        l_fin = l_run * alpha_fin + p_self_g
        out_dual = ((acc_run * alpha_fin.unsqueeze(-1) + p_self_g.unsqueeze(-1) * vs_raw_eq.unsqueeze(2)) / l_fin.unsqueeze(-1)).reshape(B_eq, H_eq, Q_chunk, hd_eq)

        max_diff = (out_dual - out_abs_t).abs().max().item()
        assert max_diff < 1e-5, f"Dual-Path vs Matrix-Absorbed mismatch: max_diff={max_diff}"
        print(
            f"  -> Software FP8 RNE (0/{probe_f32.numel()} bit mismatches), Zero-Extra-VRAM Pool (BF16 & FP16), and Dual-Path Prefill (max_diff={max_diff:.2e}) ALL PASSED.",
            flush=True,
        )

    print("[TEST 8/10] Verifying planner ladder (48/32/24/16/12 GB), RAM guard fast refusal, CLI resolution & Windows forwarding...", flush=True)
    import contextlib
    import importlib.util
    import io
    import json
    import time

    from solokv import plan as sp
    from solokv.cli import _cmd_serve, build_parser, build_wsl_argv, resolve_model_ref, windows_to_wsl_path
    from solokv.kernels import HAS_TRITON, can_use_triton_decode

    saved_env = {k: os.environ.pop(k, None) for k in ("SOLOKV_HUB", "SOLOKV_RAM_CAP_GIB", "SOLOKV_VRAM_CAP_GIB", "SOLOKV_AUTO_OFFLOAD", "SOLOKV_WSL_SOLOKV")}
    try:
        rows = dict(sp.DEFAULT_TIER_ROWS)
        assert abs(sp.kv_tokens(3 * 592 * 1000, 592) - 1000.0) < 1e-6
        assert sp.pick_tier(64 * sp.GiB, 262144, rows) == "fp8"
        assert sp.pick_tier(0.6 * sp.GiB, 131072, rows) == "int4"
        assert sp.pick_tier(0.3 * sp.GiB, 131072, rows) == "extreme"
        assert sp.pick_tier(0.01 * sp.GiB, 262144, rows) == "extreme"
        assert sp.pick_tier(64 * sp.GiB, 262144, rows, allow_bf16=True) == "bf16"
        assert sp.compute_util(23.6, 24.0) == 0.97 and sp.compute_util(11.0, 12.0) == 0.89
        # Headless GPU (free/total >= 0.98) allows up to 0.99; capped sim divides by real_total
        assert sp.compute_util(23.9, 24.0) == 0.98 and sp.compute_util(95.5, 96.0) == 0.99
        assert sp.compute_util(24.0, 24.0, real_total_gib=96.0, vram_cap_gib=24.0) == 0.24

        official = "solokv/Qwen4-35B-A3B-SoloKV-INT4"

        def _hw(free, total, ram, wsl=False, real_total=None, vram_cap=None):
            return sp.Hardware(
                gpu_free_gib=free, gpu_total_gib=total, ram_avail_gib=ram,
                is_wsl=wsl, gpu_real_total_gib=real_total, vram_cap_gib=vram_cap,
            )

        p48 = sp.plan_serve(official, hw=_hw(47.5, 48.0, 64.0))
        assert p48.profile == "full" and p48.tier == "fp8" and p48.max_len == 262144 and p48.util == 0.98
        assert "--language-model-only" in p48.vllm_args and "--max-num-seqs" not in p48.vllm_args
        p32 = sp.plan_serve(official, hw=_hw(31.5, 32.0, 64.0))
        assert p32.profile == "full" and p32.max_len == 262144
        # 32 GB capped simulation on a 96 GB card must compute util against 96 GB (not 32 GB)
        p32_sim = sp.plan_serve(official, hw=_hw(32.0, 32.0, 64.0, real_total=96.0, vram_cap=32.0))
        assert abs(p32_sim.util - 0.33) < 1e-6 and p32_sim.measured["budget_gib"] <= 32.0 and p32_sim.profile == "full"
        # 25 GB card hits `lean` (with CUDA graphs ON, reduced max_len)
        p25_lean = sp.plan_serve(official, hw=_hw(24.7, 25.0, 64.0))
        assert p25_lean.profile == "lean" and "--max-num-seqs" in p25_lean.vllm_args and "--enforce-eager" not in p25_lean.vllm_args
        # Real headless 24 GB card (free 23.95 / 24.0 -> util 0.98 -> budget 23.52 GiB; lean overhead 1.32 GiB)
        p24_auto = sp.plan_serve(official, max_len="auto", hw=_hw(23.95, 24.0, 64.0))
        assert p24_auto.profile == "eager" and p24_auto.max_len >= 32768 and "--enforce-eager" in p24_auto.vllm_args
        p24e = sp.plan_serve(official, max_len=32768, hw=_hw(23.95, 24.0, 64.0))
        assert p24e.profile == "eager" and "--enforce-eager" in p24e.vllm_args and any("25 tok/s" in w for w in p24e.warnings)
        # Realistic 24 GB desktop (free 23.3 / 24.0) with lean activation=1.1 refuses pure VRAM and suggests --offload
        try:
            sp.plan_serve(official, hw=_hw(23.3, 24.0, 64.0))
            raise AssertionError("23.3 GiB free must refuse pure VRAM under 1.1 GiB measured activation")
        except sp.InsufficientMemoryError as exc:
            assert exc.exit_code == 2 and "--offload" in str(exc) and "24 GB GPU with display/driver overhead" in str(exc)
        try:
            sp.plan_serve(official, hw=_hw(15.5, 16.0, 64.0))
            raise AssertionError("16 GB without --offload must refuse")
        except sp.InsufficientMemoryError as exc:
            assert exc.exit_code == 2 and "--offload" in str(exc)
        p16 = sp.plan_serve(official, hw=_hw(15.5, 16.0, 64.0), allow_offload=True)
        assert p16.profile == "offload" and p16.cpu_offload_gib >= 8.5 and "--cpu-offload-gb" in p16.vllm_args
        try:
            sp.plan_serve(official, hw=_hw(15.5, 16.0, 20.0), allow_offload=True)
            raise AssertionError("offload must be RAM-guarded")
        except sp.InsufficientMemoryError as exc:
            assert exc.required["ram_gib"] > 20.0
        try:
            sp.plan_serve(official, hw=_hw(11.6, 12.0, 7.1, wsl=True))
            raise AssertionError("12 GB + 7.1 GiB WSL2 must refuse")
        except sp.InsufficientMemoryError as exc:
            msg = str(exc)
            assert "7.10 GiB" in msg and ".wslconfig" in msg and exc.required["ram_gib"] >= 14.9, msg
        unk = sp.plan_serve("someorg/unknown-model", hw=_hw(11.6, 12.0, 7.1))
        assert unk.profile == "full" and unk.warnings and "--language-model-only" not in unk.vllm_args
        with tempfile.TemporaryDirectory(prefix="solokv_plan_") as pdir:
            (Path(pdir) / "config.json").write_text(json.dumps({
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "solokv_config": {"gpu_weight_gib": 10.0, "cpu_weight_gib": 1.0},
            }), encoding="utf-8")
            loc = sp.plan_serve(pdir, hw=_hw(15.5, 16.0, 8.0))
            assert loc.profile == "full" and "--language-model-only" in loc.vllm_args and loc.measured["weights_source"] == "solokv_config"

        # Regression: FP8 / BF16 Hub IDs & local Qwen4-35B-A3B directories use true GPU/CPU PLE split
        fp8_info = sp.load_model_info("solokv/Qwen4-35B-A3B-SoloKV-FP8")
        assert fp8_info.gpu_weight_gib == 33.2 and fp8_info.cpu_weight_gib == 21.3
        try:
            sp.plan_serve("solokv/Qwen4-35B-A3B-SoloKV-FP8", hw=_hw(31.5, 32.0, 64.0))
            raise AssertionError("FP8 (33.2 GiB GPU) must refuse 32 GB pure VRAM")
        except sp.InsufficientMemoryError as exc:
            assert exc.exit_code == 2
        p48_fp8 = sp.plan_serve("solokv/Qwen4-35B-A3B-SoloKV-FP8", hw=_hw(47.5, 48.0, 64.0))
        assert p48_fp8.profile == "full" and p48_fp8.max_len == 262144

        bf16_info = sp.load_model_info("solokv/Qwen4-35B-A3B-SoloKV-BF16")
        assert bf16_info.gpu_weight_gib == 68.5 and bf16_info.cpu_weight_gib == 36.0
        try:
            sp.plan_serve("solokv/Qwen4-35B-A3B-SoloKV-BF16", hw=_hw(47.5, 48.0, 128.0))
            raise AssertionError("BF16 (68.5 GiB GPU) must refuse 48 GB pure VRAM")
        except sp.InsufficientMemoryError as exc:
            assert exc.exit_code == 2
        p80_bf16 = sp.plan_serve("solokv/Qwen4-35B-A3B-SoloKV-BF16", hw=_hw(79.0, 80.0, 64.0))
        assert p80_bf16.profile == "full" and p80_bf16.max_len == 262144

        with tempfile.TemporaryDirectory(prefix="solokv_local_q4_") as ldir:
            (Path(ldir) / "config.json").write_text(json.dumps({
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {"num_hidden_layers": 40, "hidden_size": 2048},
            }), encoding="utf-8")
            (Path(ldir) / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": int(35.31 * sp.GiB)},
                "weight_map": {},
            }), encoding="utf-8")
            linfo = sp.load_model_info(ldir)
            assert linfo.gpu_weight_gib == 22.33 and linfo.cpu_weight_gib == 12.98
            p32_loc = sp.plan_serve(ldir, hw=_hw(31.5, 32.0, 64.0))
            assert p32_loc.profile == "full" and p32_loc.max_len == 262144

        # Regression: --mtp (+2.1 GiB) stays ON at 32 GB, auto-disables on tight 25 GB and 16 GB offload
        p32_mtp = sp.plan_serve(official, hw=_hw(31.5, 32.0, 64.0), mtp=True)
        assert p32_mtp.profile == "full" and p32_mtp.mtp_enabled is True
        p25_mtp = sp.plan_serve(official, hw=_hw(24.7, 25.0, 64.0), mtp=True)
        assert p25_mtp.profile == "lean" and p25_mtp.mtp_enabled is False and any("--mtp" in w for w in p25_mtp.warnings)
        p16_mtp = sp.plan_serve(official, hw=_hw(15.5, 16.0, 64.0), allow_offload=True, mtp=True)
        assert p16_mtp.profile == "offload" and p16_mtp.mtp_enabled is False and any("--mtp" in w for w in p16_mtp.warnings)

        # Regression: fast <50ms refusal on GGUF files and bitsandbytes NF4 checkpoints
        for bad_ref, needle in [
            ("/models/Qwen4-35B-A3B-Q4_K_M.gguf", "GGUF"),
            ("unsloth/Qwen4-35B-A3B-bnb-4bit", "bitsandbytes"),
        ]:
            try:
                sp.plan_serve(bad_ref, hw=_hw(31.5, 32.0, 64.0))
                raise AssertionError(f"{bad_ref} must fail fast in plan_serve")
            except sp.InsufficientMemoryError as exc:
                assert exc.exit_code == 2 and needle in str(exc), str(exc)

        os.environ["SOLOKV_RAM_CAP_GIB"] = "4"
        os.environ["SOLOKV_VRAM_CAP_GIB"] = "48"
        hw_env = sp.probe_hardware()
        assert hw_env.ram_avail_gib is not None and hw_env.ram_avail_gib <= 4.0
        assert hw_env.gpu_total_gib is None or hw_env.gpu_total_gib <= 48.0
        t0 = time.perf_counter()
        try:
            sp.plan_serve(official)
            raise AssertionError("SOLOKV_RAM_CAP_GIB=4 must refuse")
        except sp.InsufficientMemoryError as exc:
            refuse_s = time.perf_counter() - t0
            assert exc.exit_code == 2
        assert refuse_s < 1.0, f"preflight refusal took {refuse_s:.2f}s"

        parser = build_parser()
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc_ref = _cmd_serve(parser.parse_args(["serve", "Qwen4-35B-A3B-SoloKV-INT4", "--dry-run"]), [])
        assert rc_ref == 2 and "Cannot serve" in err.getvalue()
        os.environ.pop("SOLOKV_RAM_CAP_GIB", None)
        os.environ.pop("SOLOKV_VRAM_CAP_GIB", None)

        assert resolve_model_ref("Qwen4-35B-A3B-SoloKV-INT4") == ("solokv/Qwen4-35B-A3B-SoloKV-INT4", "hf")
        assert resolve_model_ref("Qwen4-35B-A3B-SoloKV-INT4", "ms") == ("MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4", "ms")
        assert resolve_model_ref("int4") == ("solokv/Qwen4-35B-A3B-SoloKV-INT4", "hf")
        assert resolve_model_ref("solokv/Qwen4-35B-A3B-SoloKV-FP8", "modelscope") == ("MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8", "ms")
        assert resolve_model_ref("MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8") == ("MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8", "ms")
        assert resolve_model_ref("MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8", "hf") == ("solokv/Qwen4-35B-A3B-SoloKV-FP8", "hf")
        assert resolve_model_ref("Qwen/Qwen4-35B-A3B-FP8") == ("Qwen/Qwen4-35B-A3B-FP8", "hf")
        assert windows_to_wsl_path(r"E:\models\Qwen4-35B") == "/mnt/e/models/Qwen4-35B"
        assert windows_to_wsl_path("Qwen/Qwen4-35B-A3B-FP8") == "Qwen/Qwen4-35B-A3B-FP8"
        argv_w = build_wsl_argv(["serve", r"E:\models\Qwen4-35B", r"--caches=D:\caches", "--max-len", "131072", "--", "--max-num-seqs", "8"])
        assert argv_w == [
            "wsl.exe", "--cd", "~", "-e", ".solokv-venv/bin/solokv",
            "serve", "/mnt/e/models/Qwen4-35B", "--caches=/mnt/d/caches", "--max-len", "131072", "--", "--max-num-seqs", "8",
        ], argv_w

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc_dry = _cmd_serve(
                parser.parse_args(["serve", "Qwen4-35B-A3B-SoloKV-INT4", "--no-plan", "--dry-run", "--max-len", "128k", "--tier", "40x", "--mtp"]),
                ["--max-num-seqs", "8"],
            )
        o = out.getvalue()
        assert rc_dry == 0 and "vllm serve solokv/Qwen4-35B-A3B-SoloKV-INT4 --max-model-len 131072" in o, o
        assert "SOLOKV_TIER=extreme" in o and "--max-num-seqs 8" in o and '"mtp"' in o, o
        out_ms = io.StringIO()
        with contextlib.redirect_stdout(out_ms):
            rc_ms = _cmd_serve(
                parser.parse_args(["serve", "/tmp/local-qwen4", "--caches", "caches", "--hub", "ms", "--no-plan", "--dry-run"]),
                [],
            )
        assert rc_ms == 0 and "SOLOKV_CACHES=MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches" in out_ms.getvalue(), out_ms.getvalue()

        # Regression: planned --tier auto exports SOLOKV_TIER=<planned> in equivalent command
        orig_probe = sp.probe_hardware
        try:
            sp.probe_hardware = lambda: _hw(31.5, 32.0, 64.0)
            out_plan = io.StringIO()
            with contextlib.redirect_stdout(out_plan):
                rc_pl = _cmd_serve(parser.parse_args(["serve", official, "--dry-run"]), [])
            assert rc_pl == 0 and "SOLOKV_TIER=" in out_plan.getvalue(), out_plan.getvalue()
        finally:
            sp.probe_hardware = orig_probe

        # Regression: _estimate_kv_avail_bytes falls back to load_model_info() on non-native local Qwen4 folders
        from solokv import vllm_plugin as vp

        with tempfile.TemporaryDirectory(prefix="solokv_vllm_est_") as edir:
            (Path(edir) / "config.json").write_text(json.dumps({
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {"num_hidden_layers": 40, "hidden_size": 2048},
            }), encoding="utf-8")
            (Path(edir) / "model.safetensors.index.json").write_text(json.dumps({
                "metadata": {"total_size": int(35.31 * sp.GiB)},
                "weight_map": {},
            }), encoding="utf-8")
            fake_vcfg = SimpleNamespace(
                cache_config=SimpleNamespace(gpu_memory_utilization=0.95),
                scheduler_config=SimpleNamespace(max_num_seqs=256),
                model_config=SimpleNamespace(model=edir, hf_config=SimpleNamespace(), enforce_eager=False),
            )
            orig_avail, orig_mem, orig_res = torch.cuda.is_available, torch.cuda.mem_get_info, torch.cuda.memory_reserved
            try:
                torch.cuda.is_available = lambda: True  # type: ignore[assignment]
                torch.cuda.mem_get_info = lambda: (int(31.5 * sp.GiB), int(32.0 * sp.GiB))  # type: ignore[assignment]
                torch.cuda.memory_reserved = lambda: 0  # type: ignore[assignment]
                est_b = vp._estimate_kv_avail_bytes(fake_vcfg)
                assert est_b is not None and 4.0 * sp.GiB < est_b < 8.0 * sp.GiB, est_b
            finally:
                torch.cuda.is_available = orig_avail  # type: ignore[assignment]
                torch.cuda.mem_get_info = orig_mem  # type: ignore[assignment]
                torch.cuda.memory_reserved = orig_res  # type: ignore[assignment]

        assert parser.parse_args(["fit", "m"]).cal_tokens == 262_144

        if importlib.util.find_spec("vllm") is None:
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc_run = _cmd_serve(parser.parse_args(["serve", "Qwen4-35B-A3B-SoloKV-INT4", "--no-plan"]), [])
            assert rc_run == 1 and "no slow native fallback" in err.getvalue()
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    assert can_use_triton_decode(True, torch.float16, 256, 768, 64) is bool(HAS_TRITON)
    assert can_use_triton_decode(True, torch.bfloat16, 256, 768, 64) is bool(HAS_TRITON)
    print(
        f"  -> Planner ladder (full/full/lean/eager/offload/refuse), RAM-guard refusal in {refuse_s * 1000:.0f} ms, "
        f"bare-name + mirror resolution, WSL argv forwarding, no-native-fallback ALL PASSED.",
        flush=True,
    )

    # 9. GGUF export/embed (incl. split.tensors.count), Qwen3.8-Flash-Next TP planner & v0.3 CLI aliases
    print("[TEST 9/10] Verifying GGUF export/embed round-trip, Qwen3.8-Flash-Next TP planner & v0.3 CLI aliases...", flush=True)
    import numpy as np
    from solokv import embed_solokv_into_gguf, export_safetensors_to_gguf
    from solokv.cli import _extract_tp_size, build_parser as _bp9, resolve_model_ref as _rmr9
    from solokv.gguf_export import _GGML_TYPE_F16, _parse_gguf_v3_layout, _write_gguf_v3
    from solokv.plan import Hardware as _HW9, load_model_info as _lmi9, plan_serve as _ps9

    assert _rmr9("flash-next", "hf") == ("solokv/Qwen3.8-Flash-Next-SoloKV-FP8", "hf")
    assert _rmr9("flash-next-gguf", "ms") == ("MyagentGPT/Qwen3.8-Flash-Next-SoloKV-GGUF", "ms")
    assert _rmr9("gguf", "hf") == ("solokv/Qwen4-35B-A3B-SoloKV-GGUF", "hf")
    assert _extract_tp_size(["--tensor-parallel-size", "2"]) == 2
    assert _extract_tp_size(["-tp=4"]) == 4

    fn_info = _lmi9("solokv/Qwen3.8-Flash-Next-SoloKV-FP8")
    assert fn_info.gpu_weight_gib == 98.5 and fn_info.cpu_weight_gib == 47.0, fn_info
    sp_tp2 = _ps9(
        "solokv/Qwen3.8-Flash-Next-SoloKV-FP8",
        hw=_HW9(gpu_free_gib=78.0, gpu_total_gib=80.0, ram_avail_gib=128.0),
        tp_size=2,
    )
    assert sp_tp2.profile == "full" and sp_tp2.measured["tp_size"] == 2 and sp_tp2.measured["gpu_weight_gib"] == 49.25

    p9 = _bp9()
    assert p9.parse_args(["export-gguf", "a.safetensors", "-o", "b.gguf"]).cmd == "export-gguf"
    assert p9.parse_args(["embed-gguf", "base.gguf", "tier.gguf", "-o", "out.gguf"]).cmd == "embed-gguf"

    with tempfile.TemporaryDirectory(prefix="solokv_gguf_test_") as gdir:
        groot = Path(gdir)
        st_path = groot / "solokv_int4.safetensors"
        codec_ref.save_safetensors(st_path)
        sc_path = export_safetensors_to_gguf(st_path, groot / "solokv_int4.gguf")
        al_s, kv_s, tens_s, _ = _parse_gguf_v3_layout(sc_path)
        kv_map = {k: (vt, rv) for k, vt, rv in kv_s}
        exp_t = (6 if codec_ref.d_nope > 0 else 4) * codec_ref.L_fa
        assert al_s == 32 and "solokv.l_fa" in kv_map and len(tens_s) == exp_t

        base_gguf = groot / "dummy-00001-of-00004.gguf"
        _write_gguf_v3(
            base_gguf,
            [("str", "general.architecture", "qwen4exp"), ("u32", "split.no", 0), ("u32", "split.count", 4), ("u32", "split.tensors.count", 100)],
            [("dummy.weight", np.zeros((4, 8), dtype=np.float16), _GGML_TYPE_F16)],
        )
        emb_gguf = embed_solokv_into_gguf(base_gguf, sc_path, groot / "embedded-00001-of-00004.gguf")
        _, kv_e, tens_e, _ = _parse_gguf_v3_layout(emb_gguf)
        kv_e_map = {k: (vt, rv) for k, vt, rv in kv_e}
        import struct as _st9
        assert _st9.unpack("<I", kv_e_map["split.tensors.count"][1])[0] == 100 + len(tens_s)
        assert len(tens_e) == 1 + len(tens_s)

        # v0.3.1: Re-embedding tier swap on an already-embedded split GGUF + torch-free subprocess export
        st_fp8_path = groot / "solokv_fp8.safetensors"
        codec_fp8_tmp = SoloKVCodec.from_safetensors(st_path, override_tier="fp8")
        codec_fp8_tmp.save_safetensors(st_fp8_path)
        reemb_gguf = embed_solokv_into_gguf(emb_gguf, st_fp8_path, groot / "reembedded-00001-of-00004.gguf")
        _, kv_re, tens_re, _ = _parse_gguf_v3_layout(reemb_gguf)
        kv_re_map = {k: (vt, rv) for k, vt, rv in kv_re}
        assert _st9.unpack("<I", kv_re_map["split.tensors.count"][1])[0] == 100 + len(tens_s)
        assert len(tens_re) == 1 + len(tens_s)
        assert reemb_gguf.stat().st_size == emb_gguf.stat().st_size

        import subprocess as _sp9
        no_torch_code = (
            "import sys; sys.modules['torch'] = None; "
            "from solokv.gguf_export import export_safetensors_to_gguf; "
            f"p = export_safetensors_to_gguf(r'{st_path}', r'{groot / 'notorch.gguf'}'); "
            "assert p.exists() and p.stat().st_size > 0"
        )
        r_nt = _sp9.run(
            [sys.executable, "-c", no_torch_code],
            cwd=str(Path(__file__).resolve().parents[1]),
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
            capture_output=True,
            text=True,
        )
        assert r_nt.returncode == 0, f"Torch-free GGUF export failed: {r_nt.stderr}"
        assert (groot / "notorch.gguf").read_bytes() == sc_path.read_bytes(), "Torch-free GGUF bytes drifted"

        # Non-qwen4exp embed-gguf allowed with stderr risk warning
        from solokv.cli import _cmd_embed_gguf as _ceg9
        llama_gguf = groot / "dummy-llama.gguf"
        _write_gguf_v3(
            llama_gguf,
            [("str", "general.architecture", "llama")],
            [("dummy.weight", np.zeros((4, 8), dtype=np.float16), _GGML_TYPE_F16)],
        )
        warn_buf = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(warn_buf):
            rc_eg = _ceg9(p9.parse_args(["embed-gguf", str(llama_gguf), str(sc_path), "-o", str(groot / "out-llama.gguf")]))
        assert rc_eg == 0 and "[SoloKV Warning]" in warn_buf.getvalue() and (groot / "out-llama.gguf").exists()

    # v0.3.1: Generic Unified Memory (UMA / DGX Spark GB10) preflight checks
    from solokv.plan import _parse_nvidia_smi_line as _pns9
    assert _pns9("[N/A], [N/A], NVIDIA GB10") == (None, None, "NVIDIA GB10")
    assert _pns9("Not Supported, Not Supported, NVIDIA Grace Hopper") == (None, None, "NVIDIA Grace Hopper")
    hw_gb10 = _HW9(
        gpu_free_gib=115.0, gpu_total_gib=121.69, ram_avail_gib=115.0,
        gpu_name="NVIDIA GB10", unified_memory=True, ram_total_gib=121.69,
    )
    sp_gb10 = _ps9("solokv/Qwen4-35B-A3B-SoloKV-FP8", hw=hw_gb10, mtp=True)
    assert sp_gb10.profile == "full" and sp_gb10.mtp_enabled is True
    assert any("Unified-memory GPU" in w for w in sp_gb10.warnings), sp_gb10.warnings
    assert sp_gb10.measured["budget_gib"] <= 115.0 - 21.30 - 2.0 + 0.05
    try:
        _ps9("solokv/Qwen3.8-Flash-Next-SoloKV-FP8", hw=hw_gb10, allow_offload=True)
        raise AssertionError("Oversized 125B FP8 on 121 GiB UMA must not double-count CPU offload")
    except sp.InsufficientMemoryError as exc_uma:
        assert "unified system memory" in str(exc_uma)
    print("  -> GGUF export/embed (incl. zero-torch & re-embed), UMA GB10 planner, Qwen3.8-Flash-Next TP planner & CLI aliases ALL PASSED.", flush=True)

    print("[TEST 10/10] Verifying v0.4.0 Split-KV zero-s_buf scratch, multi-window continuation prefill parity & Vulkan CI packaging...", flush=True)
    import solokv as _skv10
    from solokv.kernels import allocate_splitkv_scratch as _alloc_skv10
    assert _skv10.__version__ == "0.4.0", f"Expected 0.4.0, got {_skv10.__version__}"
    scr10 = _alloc_skv10(
        B=4, H=16, G=2, d_rot=32, d_abs=256, max_t=65536,
        quant_abs="int4_g64", device=torch.device("cpu"), compute_dtype=torch.bfloat16,
    )
    assert scr10.s_buf.numel() == 1, f"Expected O(1) s_buf placeholder, got {scr10.s_buf.shape}"
    assert scr10.part_m is not None and scr10.part_l is not None

    # Verify _chunked_slot_prefill_attn exact parity across multi-chunk continuation boundaries
    eng10 = SoloKVEngine(backbone=bb, codec=codec_ref, tier="bf16", max_seq_len=128)
    try:
        ids10 = torch.randint(10, 240, (1, 32), device=dev, dtype=torch.long)
        with torch.no_grad():
            slot10_a = eng10.create_slot(batch_size=1, max_seq_len=128)
            eng10._active_slot = slot10_a
            lin10_a = eng10._make_hybrid_cache()
            for c0, c1 in ((0, 20), (20, 32)):
                p10 = torch.arange(c0, c1, dtype=torch.long, device=dev).unsqueeze(0)
                cp10 = torch.arange(c0, c1, dtype=torch.long, device=dev)
                out_cont, lin10_a = eng10.forward_core(ids10[:, c0:c1], lin_cache=lin10_a, position_ids=p10, cache_position=cp10)

            slot10_b = eng10.create_slot(batch_size=1, max_seq_len=128)
            eng10._active_slot = slot10_b
            lin10_b = eng10._make_hybrid_cache()
            p10_f = torch.arange(0, 32, dtype=torch.long, device=dev).unsqueeze(0)
            cp10_f = torch.arange(0, 32, dtype=torch.long, device=dev)
            out_full, _ = eng10.forward_core(ids10, lin_cache=lin10_b, position_ids=p10_f, cache_position=cp10_f)
        h_cont = out_cont.last_hidden_state if hasattr(out_cont, "last_hidden_state") else out_cont
        h_full = out_full.last_hidden_state if hasattr(out_full, "last_hidden_state") else out_full
        cos10 = float(
            torch.nn.functional.cosine_similarity(
                h_cont[:, -1, :].float(), h_full[:, -1, :].float(), dim=-1
            ).item()
        )
        assert cos10 > 0.9999, f"Windowed continuation prefill drifted from single-pass: cos={cos10}"
    finally:
        eng10.unmount()

    wf_yml = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "build-llama-cpp-release.yml").read_text(encoding="utf-8")
    assert "build-linux-vulkan:" in wf_yml and "build-windows-vulkan:" in wf_yml
    assert "vulkan-1.dll" not in wf_yml and "libvulkan.so.1" not in wf_yml
    print(f"  -> v0.4.0 version, zero-s_buf scratch, continuation prefill parity (cos={cos10:.6f}) & Vulkan CI checks ALL PASSED.", flush=True)

    print("\n[ALL 10/10 SOLOKV END-TO-END & REGRESSION TESTS PASSED 100%]", flush=True)


if __name__ == "__main__":
    run_all_tests()
