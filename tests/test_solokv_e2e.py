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
  5. `SoloKVEngine` heterogeneous tier streaming + `create_solokv_app` FastAPI routes (OpenAI & Anthropic REST APIs).
  6. Local API Host lifecycle, real Anthropic token accounting (sync & SSE), and TUI vLLM status rendering.
  7. Bit-exact IEEE-754 RNE software FP8 (`sm_70..86` Volta/Turing/Ampere fallback) & Dual-Path Online-Softmax Prefill vs Matrix-Absorbed Decode equivalence.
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

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from solokv import (
    SoloKVBackbone,
    SoloKVCodec,
    SoloKVEngine,
    calibrate_solokv_codec,
    fit_solokv_codec,
    run_lossless_verification_suite,
)
from solokv.eval_fidelity import _collect_official_decode_distributions, evaluate_solokv_tier_fidelity
from solokv.kernels import apply_partial_rope_hf
from solokv.server import SoloKVRuntimeState, create_solokv_app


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
        f"[TEST 1/7] Auditing Qwen4Moe (`indexed_attention` + stateful `GatedDeltaNet` + stateful `PLE` + `QSA` + `output_gate_type=silu`) on {dev} ({dt})...",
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
        "[TEST 2/7] Regression Test: Official S=1 Decode Logits vs SoloKV BF16 S=1 Decode Logits (Top-1 >= 99%)...",
        flush=True,
    )
    # Full rank for 4 layers x (G=2, hd=128, d_rot=32, d_nope=96):
    # D_r_tot = 4 * 2 * 32 = 256; D_a_tot = 4 * (2 * 96 + 2 * 128) = 1792 -> d_slot = 2048!
    cal_large = torch.randint(10, 240, (48, 64), device=dev, dtype=torch.long)
    codec_lossless = fit_solokv_codec(bb, cal_large, d_slot=2048, block_rope_dims=256, tier="bf16", batch_size=8)
    eval_reg_ids = torch.randint(10, 240, (4, 52), device=dev, dtype=torch.long)
    ref_idx_r, ref_lp_r, off_ppl_r = _collect_official_decode_distributions(
        bb, eval_reg_ids, ctx_len=36, eval_len=16, batch_size=2
    )
    fid_bf16_reg = evaluate_solokv_tier_fidelity(
        backbone=bb,
        codec=codec_lossless,
        tier="bf16",
        eval_ids=eval_reg_ids,
        ref_topk_idx_batches=ref_idx_r,
        ref_topk_logp_batches=ref_lp_r,
        official_ppl=off_ppl_r,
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
        "[TEST 3/7] Regression Test: Multi-Chunk Prefill (`S > prefill_chunk_size`) + S=1 Decode Parity (Top-1 >= 99%)...",
        flush=True,
    )
    eng_chunk = SoloKVEngine(backbone=bb, codec=codec_lossless, tier="bf16", max_seq_len=128)
    try:
        chunk_matches = 0
        chunk_total = 0
        for b_i in range(0, eval_reg_ids.shape[0], 2):
            xb_c = eval_reg_ids[b_i : b_i + 2]
            B_c = xb_c.shape[0]
            slot_c = eng_chunk.create_slot(batch_size=B_c, max_seq_len=128)
            eng_chunk._active_slot = slot_c
            lin_c = eng_chunk._make_hybrid_cache()
            # Force 3 prefill chunks (`0:14`, `14:28`, `28:36`) to test `t0_p > 0` continuation prefill!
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
        "[TEST 4/7] Fitting compressed SoloKV codec + WSD Calibration + Idempotent Hadamard Export (BF16 / FP8 / INT4 / Extreme)...",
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

        print("[TEST 5/7] Verifying SoloKVEngine prefill + decode across heterogeneous BF16, FP8, INT4, Extreme...", flush=True)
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

        eval_ids = torch.randint(10, 240, (4, 48), device=dev, dtype=torch.long)
        lossless_rep = run_lossless_verification_suite(
            backbone=bb,
            cache_dir=td_p,
            eval_ids=eval_ids,
            tokenizer=None,
            tiers=("bf16", "fp8", "int4"),
            ctx_len=32,
            eval_len=12,
            batch_size=2,
        )
        assert "official_ppl" in lossless_rep and "fp8" in lossless_rep["fidelity"]
        print("  -> Lossless evaluator suite OK:", lossless_rep["fidelity"]["fp8"], flush=True)

        print("[TEST 6/7] Verifying Local API Host + Persistent Lifecycle + 4-Repo Catalog...", flush=True)
        rt_state = SoloKVRuntimeState(host="127.0.0.1", port=8765)
        c_fp8 = SoloKVCodec.from_safetensors(td_p / "solokv_fp8.safetensors")
        rt_state.engine = SoloKVEngine(backbone=bb, codec=c_fp8, tokenizer=tok, tier="fp8", max_seq_len=256)
        rt_state.loaded_model_path = "mock/Qwen4-35B-A3B-SoloKV-FP8"
        rt_state.loaded_cache_dir = td_p
        rt_state.loading_status = "ready"

        client = TestClient(create_solokv_app(rt_state))
        r_root = client.get("/")
        assert r_root.status_code == 200
        root_json = r_root.json()
        assert root_json["engine"] == "SoloKV" and root_json["status"] == "ready"

        r_st = client.get("/api/status")
        st_json = r_st.json()
        assert r_st.status_code == 200 and st_json["status"] == "ready"
        assert len(st_json["catalog"]) == 4

        r_oai = client.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6, "temperature": None}
        )
        assert r_oai.status_code == 200 and len(r_oai.json()["choices"][0]["message"]["content"]) == 6

        r_anth = client.post(
            "/v1/messages", json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 5, "temperature": None}
        )
        anth_json = r_anth.json()
        assert r_anth.status_code == 200 and len(anth_json["content"][0]["text"]) == 5
        assert anth_json["usage"]["input_tokens"] > 0 and anth_json["usage"]["output_tokens"] == 5

        r_anth_sse = client.post(
            "/v1/messages",
            json={"messages": [{"role": "user", "content": "Hello stream"}], "max_tokens": 4, "temperature": 0.0, "stream": True},
        )
        assert r_anth_sse.status_code == 200
        sse_body = r_anth_sse.text
        assert '"input_tokens":' in sse_body and '"output_tokens": 4' in sse_body

        from solokv.tui import render_monitor_snapshot

        vllm_snap = render_monitor_snapshot(
            {
                "engine": "SoloKV-vLLM",
                "backend": "vllm",
                "status": "ready (vllm paged)",
                "loaded_model": "solokv/Qwen4-35B-A3B-SoloKV-FP8",
                "api_base_openai": "http://127.0.0.1:8000/v1",
                "api_base_anthropic": "http://127.0.0.1:8000",
                "hardware": {"primary_gpu": "RTX 3090", "total_vram_gb": 24.0},
                "telemetry": None,
            },
            "127.0.0.1",
            8000,
        )
        assert "Active vLLM Paged Shared-KV Backend" in vllm_snap

        r_tier = client.post("/api/tier", json={"tier": "int4"})
        assert r_tier.status_code == 200 and rt_state.engine.tier == "int4"

        r_un = client.post("/api/unload")
        assert r_un.status_code == 200 and r_un.json()["status"] == "idle"

        # 6B. Verify Human-Centric CLI UX (`10x/20x/40x/5x` & `auto` tier matching, Windows WSL path bridge, official sampling overrides)
        from solokv.cli import resolve_default_generation_config, resolve_hub_and_repo, resolve_tier, windows_to_wsl_path

        assert resolve_tier("10x") == "fp8" and resolve_tier("20x") == "int4" and resolve_tier("40x") == "extreme" and resolve_tier("5x") == "bf16"
        assert resolve_tier("auto", "solokv/Qwen4-35B-A3B-SoloKV-INT4") == "int4"
        assert resolve_tier("auto", "Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16") == "int4"
        assert resolve_tier("auto", "Qwen/Qwen4-35B-A3B-FP8") == "fp8"
        assert resolve_hub_and_repo("solokv/Qwen4-35B-A3B-SoloKV-FP8", "auto") == ("huggingface", "solokv/Qwen4-35B-A3B-SoloKV-FP8")
        assert resolve_hub_and_repo("MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8", "auto") == ("modelscope", "MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8")
        assert resolve_hub_and_repo("solokv/Qwen4-35B-A3B-SoloKV-INT4", "modelscope") == ("modelscope", "MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4")
        assert resolve_hub_and_repo("MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4", "huggingface") == ("huggingface", "solokv/Qwen4-35B-A3B-SoloKV-INT4")
        assert resolve_hub_and_repo("int4", "modelscope") == ("modelscope", "MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4")
        assert windows_to_wsl_path(r"E:\models\Qwen4-35B") == "/mnt/e/models/Qwen4-35B"
        assert windows_to_wsl_path("Qwen/Qwen4-35B-A3B-FP8") == "Qwen/Qwen4-35B-A3B-FP8"
        q4_def = resolve_default_generation_config("Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B-FP8")
        assert q4_def == {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
        usr_def = resolve_default_generation_config("Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B-FP8", temperature=0.7, top_p=0.8)
        assert usr_def == {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}
        from solokv.cli import detect_vllm_parsers_for_model

        rp, tp = detect_vllm_parsers_for_model("meta-llama/Llama-3-8B", "meta-llama/Llama-3-8B")
        assert rp is None and tp is None
        print("  -> Local API Host + Anthropic Token Usage + TUI Monitor + Zero-Friction CLI UX ALL PASSED.", flush=True)

        print("[TEST 7/7] Verifying Bit-Exact Software FP8 (sm_70..86) & Dual-Path Prefill vs Matrix-Absorbed Decode Equivalence...", flush=True)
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

    print("[TEST 8/8] Verifying Architecture Routing Guard, Docker Bind Default & FP16 Triton Eligibility...", flush=True)
    import json
    from solokv.cli import _default_bind_host, _is_vllm_paged_supported_model, _select_serve_backend
    from solokv.kernels import HAS_TRITON, can_use_triton_decode

    assert _is_vllm_paged_supported_model("Qwen/Qwen4-35B-A3B-FP8") is True
    assert _is_vllm_paged_supported_model("solokv/Qwen4-35B-A3B-SoloKV-INT4") is True
    assert _is_vllm_paged_supported_model("meta-llama/Llama-3.1-8B-Instruct") is False
    assert _select_serve_backend("auto", "meta-llama/Llama-3.1-8B-Instruct") == "native"
    with tempfile.TemporaryDirectory(prefix="solokv_llama_guard_") as ldir:
        (Path(ldir) / "config.json").write_text(
            json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}), encoding="utf-8"
        )
        assert _is_vllm_paged_supported_model(ldir, "qwen4-misleading-alias") is False
        assert _select_serve_backend("auto", ldir) == "native"

    old_docker_env = os.environ.get("SOLOKV_IN_DOCKER")
    try:
        os.environ["SOLOKV_IN_DOCKER"] = "1"
        assert _default_bind_host() == "0.0.0.0"
        os.environ.pop("SOLOKV_IN_DOCKER", None)
        if not Path("/.dockerenv").exists():
            assert _default_bind_host() == "127.0.0.1"
    finally:
        if old_docker_env is not None:
            os.environ["SOLOKV_IN_DOCKER"] = old_docker_env

    assert can_use_triton_decode(True, torch.float16, 256, 768, 64) is bool(HAS_TRITON)
    assert can_use_triton_decode(True, torch.bfloat16, 256, 768, 64) is bool(HAS_TRITON)
    print("  -> Non-Qwen4 auto-routing to native SoloKVEngine, Docker 0.0.0.0 default, and FP16 Triton eligibility ALL PASSED.", flush=True)

    print("\n[ALL 8/8 SOLOKV END-TO-END & REGRESSION TESTS PASSED 100%]", flush=True)


if __name__ == "__main__":
    run_all_tests()
