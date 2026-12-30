"""Universal Backbone Adapter for SoloKV.

Supports out-of-the-box:
  - `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` (`Qwen4MoeForConditionalGeneration` / `qwen4_moe`,
    including QSA sparse attention layers, gated query projections, and optional Host-RAM offload
    for the 20.5B Per-Layer Embedding (PLE) table)
  - `Qwen3.5` / `Qwen3-Next` Dense & MoE families (`4B / 9B / 27B / 35B-A3B`)
  - `Llama-3` / `Mistral` / Pure-RoPE or Partial-RoPE GQA CausalLMs
  - Community quantized checkpoints (`FP8`, `AWQ`, `GPTQ-Int4`, `NVFP4`)
"""
from __future__ import annotations

import gc
import math
from typing import Any

import torch
import torch.nn as nn


class SoloKVBackbone:
    """Zero-copy structural inspector & projection helper around any frozen HuggingFace model."""

    def __init__(self, hf_model: nn.Module, model_id: str = ""):
        self.hf_model = hf_model.eval()
        self.model_id = model_id
        for p in self.hf_model.parameters():
            p.requires_grad_(False)

        if hasattr(hf_model, "model") and hasattr(hf_model.model, "language_model"):
            self.core = hf_model.model.language_model
            self.tcfg = getattr(hf_model.config, "text_config", hf_model.config)
        elif hasattr(hf_model, "model") and hasattr(hf_model.model, "layers"):
            self.core = hf_model.model
            self.tcfg = getattr(hf_model.config, "text_config", hf_model.config)
        elif hasattr(hf_model, "layers"):
            self.core = hf_model
            self.tcfg = hf_model.config
        else:
            raise ValueError(f"Unsupported HuggingFace backbone structure: {type(hf_model).__name__}")

        self.embed_tokens = self.core.embed_tokens
        self.layers = self.core.layers
        self.norm = getattr(self.core, "norm", None)
        self.rotary_emb = getattr(self.core, "rotary_emb", None)
        self.lm_head = getattr(hf_model, "lm_head", None)

        self.n_total_layers = len(self.layers)
        layer_types = getattr(self.tcfg, "layer_types", None)
        if layer_types is not None:
            self.layer_types = list(layer_types)
            self.full_attn_idxs = [
                i for i, lt in enumerate(self.layer_types)
                if (
                    any(k in str(lt).lower() for k in ("full", "sparse", "qsa", "indexed", "compressed"))
                    or ("linear" not in str(lt).lower() and "conv" not in str(lt).lower() and "dummy" not in str(lt).lower())
                )
                and hasattr(self.layers[i], "self_attn")
            ]
        else:
            self.full_attn_idxs = [i for i, lyr in enumerate(self.layers) if hasattr(lyr, "self_attn")]
            self.layer_types = [
                "full_attention" if i in set(self.full_attn_idxs) else "linear_attention"
                for i in range(self.n_total_layers)
            ]

        if not self.full_attn_idxs:
            raise ValueError(f"No full/sparse self_attn layers detected in {model_id or type(hf_model).__name__}")

        self.L_fa = len(self.full_attn_idxs)
        self.is_hybrid = self.L_fa < self.n_total_layers
        self.d = int(self.tcfg.hidden_size)
        self.vocab_size = int(self.tcfg.vocab_size)
        self.H = int(self.tcfg.num_attention_heads)
        self.G = int(getattr(self.tcfg, "num_key_value_heads", self.H))
        self.n_rep = self.H // self.G

        sa0 = self.layers[self.full_attn_idxs[0]].self_attn
        cfg_hd = getattr(self.tcfg, "head_dim", None)
        if cfg_hd is not None:
            self.hd = int(cfg_hd)
        elif hasattr(sa0, "head_dim"):
            self.hd = int(sa0.head_dim)
        else:
            self.hd = int(sa0.k_proj.out_features // self.G)

        self.D_kv = self.G * self.hd
        self.scale = float(getattr(sa0, "scaling", 1.0 / math.sqrt(self.hd)))
        self.rms_eps = float(getattr(self.tcfg, "rms_norm_eps", 1e-6))

        rope_params = getattr(self.tcfg, "rope_parameters", None) or getattr(self.tcfg, "rope_scaling", None) or {}
        if isinstance(rope_params, dict) and "partial_rotary_factor" in rope_params:
            part_rot = rope_params["partial_rotary_factor"]
        else:
            part_rot = getattr(self.tcfg, "partial_rotary_factor", None)
        if part_rot is None and hasattr(self.tcfg, "rotary_dim"):
            part_rot = float(self.tcfg.rotary_dim) / float(self.hd)
        self.partial_rotary_factor = float(part_rot if part_rot is not None else 1.0)
        self.d_rot = int(round(self.hd * self.partial_rotary_factor))
        self.d_rot = max(2, (self.d_rot // 2) * 2)
        self.d_nope = self.hd - self.d_rot
        self.has_partial_rope = 0 < self.d_rot < self.hd

        q_out = int(getattr(sa0.q_proj, "out_features", self.H * self.hd))
        self.has_attn_gate = (q_out == 2 * self.H * self.hd)
        # NOTE: In Qwen4MoeTextConfig, `tcfg.output_gate_type` configures linear-attention `RMSNormGated` (defaults to `silu`),
        # whereas `Qwen4MoeTextAttention` and `Qwen3_5TextAttention` always apply `torch.sigmoid(gate)`.
        attn_gate_act = (
            getattr(sa0, "gate_activation", None)
            or getattr(sa0, "attn_gate_type", None)
            or getattr(self.tcfg, "attn_output_gate_type", None)
            or "sigmoid"
        )
        self.gate_act_type = str(attn_gate_act).lower()
        self.has_qk_norm = hasattr(sa0, "q_norm") and (sa0.q_norm is not None)
        self.has_qsa_indexer = hasattr(sa0, "indexer") and (sa0.indexer is not None)
        self.raw_kv_floats_per_tok = 2 * self.L_fa * self.D_kv
        self.raw_kv_bytes_per_tok_bf16 = 2 * self.raw_kv_floats_per_tok  # 16-bit baseline

    @property
    def device(self) -> torch.device:
        for li in self.full_attn_idxs:
            sa = self.layers[li].self_attn
            for p in sa.parameters():
                if p.device.type != "meta":
                    return p.device
        return next(self.hf_model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        # Prefer unquantized token embedding dtype so quantized 4-bit/FP8 layers with fp32 scales/norms
        # never misreport the model's activation compute dtype as float32 on GPU.
        emb_w = getattr(self.embed_tokens, "weight", None)
        if isinstance(emb_w, torch.Tensor) and emb_w.is_floating_point():
            if emb_w.dtype in (torch.bfloat16, torch.float16, torch.float32):
                return emb_w.dtype
        for li in self.full_attn_idxs:
            sa = self.layers[li].self_attn
            for p in sa.parameters():
                if p.is_floating_point() and p.dtype in (torch.bfloat16, torch.float16):
                    return p.dtype
        for li in self.full_attn_idxs:
            sa = self.layers[li].self_attn
            for p in sa.parameters():
                if p.is_floating_point() and p.dtype in (torch.bfloat16, torch.float16, torch.float32):
                    return p.dtype
        for p in self.hf_model.parameters():
            if p.is_floating_point() and p.dtype in (torch.bfloat16, torch.float16, torch.float32):
                return p.dtype
        return torch.bfloat16

    def default_slot_dim(self, wide: bool = True) -> int:
        """Default shared slot width: Wide-Slot `2 * (2 * G * hd)` (`2048` on Qwen4-35B-A3B -> `10x` in FP8)
        or Narrow-Slot `2 * G * hd` (`1024` on Qwen4-35B-A3B -> `20x` in FP8 / `~36x` in INT4).
        """
        one_l = max(128, ((2 * self.D_kv) // 64) * 64)
        if not wide or self.L_fa < 4:
            return one_l
        max_safe = max(128, (((self.L_fa - 1) * 2 * self.D_kv) // 64) * 64)
        return min(2 * one_l, max_safe)

    def arch_summary(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "arch_class": type(self.hf_model).__name__,
            "n_total_layers": self.n_total_layers,
            "n_full_attn_layers": self.L_fa,
            "n_linear_layers": self.n_total_layers - self.L_fa,
            "full_attn_idxs": self.full_attn_idxs,
            "is_hybrid": self.is_hybrid,
            "hidden_size": self.d,
            "vocab_size": self.vocab_size,
            "H": self.H,
            "G": self.G,
            "hd": self.hd,
            "d_rot": self.d_rot,
            "d_nope": self.d_nope,
            "partial_rotary_factor": self.partial_rotary_factor,
            "has_qk_norm": self.has_qk_norm,
            "has_attn_gate": self.has_attn_gate,
            "has_qsa_indexer": self.has_qsa_indexer,
            "raw_kv_bytes_per_tok_bf16": self.raw_kv_bytes_per_tok_bf16,
            "default_slot_dim": self.default_slot_dim(),
        }

    def project_qkv(
        self, sa_mod: nn.Module, hs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Projects `hs [B, S, d]` -> `(q_pre [B, S, H, hd], gate [B, S, H*hd] | None, k_pre [B, S, G, hd], v_raw [B, S, G, hd])`."""
        inp_sh = hs.shape[:-1]
        q_lin = sa_mod.q_proj(hs)
        if self.has_attn_gate:
            q_raw, gate = torch.chunk(q_lin.view(*inp_sh, self.H, self.hd * 2), 2, dim=-1)
            gate = gate.reshape(*inp_sh, self.H * self.hd)
        else:
            q_raw = q_lin.view(*inp_sh, self.H, self.hd)
            gate = None
        k_raw = sa_mod.k_proj(hs).view(*inp_sh, self.G, self.hd)
        v_raw = sa_mod.v_proj(hs).view(*inp_sh, self.G, self.hd)
        if self.has_qk_norm:
            q_raw = sa_mod.q_norm(q_raw)
            k_raw = sa_mod.k_norm(k_raw)
        return q_raw, gate, k_raw, v_raw

    def compute_position_embeddings(self, B: int, S: int, start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.device
        pos_ids = torch.arange(start_pos, start_pos + S, device=dev, dtype=torch.long).unsqueeze(0).expand(B, -1)
        dummy = torch.empty((B, S, self.d), device=dev, dtype=self.dtype)
        cos, sin = self.rotary_emb(dummy, pos_ids)
        return cos, sin

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str,
        device: str = "cuda",
        dtype: torch.dtype | str = "auto",
        offload_ple_to_cpu: bool = True,
        drop_vision_tower: bool = False,
        trust_remote_code: bool = True,
        local_files_only: bool = False,
    ) -> "SoloKVBackbone":
        """Loads any Qwen4 / Qwen3.5 / Qwen3-Next / Llama-3 checkpoint cleanly.

        When `offload_ple_to_cpu=True` on Qwen4 models containing large Per-Layer Embedding (PLE)
        tables (~20.5 GB), automatically places PLE embedding submodules on CPU RAM if VRAM is < 72 GB so
        32GB/48GB GPUs don't OOM on load.
        """
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(
            model_id_or_path, trust_remote_code=trust_remote_code, local_files_only=local_files_only
        )
        arch_names = list(getattr(cfg, "architectures", None) or [])
        mtype = str(getattr(cfg, "model_type", "") or "").lower()

        # Resolve appropriate multimodal ConditionalGeneration class when architecture is VLM (Qwen4 / Qwen3.5 / Qwen3-Next)
        model_cls = None
        for arch in arch_names:
            if hasattr(transformers, arch):
                model_cls = getattr(transformers, arch)
                break
        if model_cls is None:
            if "qwen4" in mtype and hasattr(transformers, "Qwen4MoeForConditionalGeneration"):
                model_cls = getattr(transformers, "Qwen4MoeForConditionalGeneration")
            elif "qwen3_5_moe" in mtype and hasattr(transformers, "Qwen3_5MoeForConditionalGeneration"):
                model_cls = getattr(transformers, "Qwen3_5MoeForConditionalGeneration")
            elif "qwen3_5" in mtype and hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
                model_cls = getattr(transformers, "Qwen3_5ForConditionalGeneration")
            elif hasattr(transformers, "AutoModelForImageTextToText") and any("ConditionalGeneration" in a for a in arch_names):
                model_cls = getattr(transformers, "AutoModelForImageTextToText")
            else:
                model_cls = AutoModelForCausalLM

        q_cfg = getattr(cfg, "quantization_config", None)
        has_quant_cfg = q_cfg is not None
        q_method = (
            str(q_cfg.get("quant_method", "") if isinstance(q_cfg, dict) else getattr(q_cfg, "quant_method", "")).lower()
            if has_quant_cfg
            else ""
        )
        is_bnb = "bitsandbytes" in q_method
        load_dtype = "auto" if (dtype == "auto" or has_quant_cfg) else dtype

        total_vram_gb = 0.0
        if str(device).startswith("cuda") and torch.cuda.is_available():
            idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
            total_vram_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)

        # Smart device_map: avoid injecting `"cpu"` entries into `device_map` for quantized (`bitsandbytes` / `FP8`)
        # checkpoints where `BitsAndBytesHfQuantizer.validate_environment` rejects CPU device_map entries.
        # On Qwen4, `_no_placement_params` already skips `ple.ple_embedding.ngram_embedding.weight` automatically
        # when using `device_map="auto"` on 24GB-48GB GPUs, and `del lm.model.visual` reclaims vision VRAM cleanly.
        max_memory: dict[Any, str] | None = None
        if str(device).startswith("cuda") and total_vram_gb >= 75.0:
            tcfg_chk = getattr(cfg, "text_config", cfg)
            has_ple = bool(getattr(tcfg_chk, "ple_layer_ids", None))
            # Full BF16 Qwen4-35B-A3B is ~106 GiB (with 41 GiB PLE table), so use auto+max_memory if unquantized BF16 + PLE
            if is_bnb:
                dev_map: Any = "auto"
            elif not has_quant_cfg and has_ple and total_vram_gb < 115.0:
                dev_map: Any = "auto"
                gpu_idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
                max_memory = {gpu_idx: f"{int(total_vram_gb - 6)}GiB", "cpu": "160GiB"}
            else:
                dev_map = {"": str(device)}
        elif str(device).startswith("cuda"):
            if is_bnb and total_vram_gb >= 22.0:
                # Qwen4 4-bit core weights (~18.5 GiB) fit on 24GB+ GPU while `_no_placement_params` keeps PLE on CPU
                dev_map = "auto"
            else:
                dev_map = "auto"
                if offload_ple_to_cpu and total_vram_gb > 8.0 and not is_bnb:
                    gpu_idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
                    max_memory = {gpu_idx: f"{max(4, int(total_vram_gb - 3))}GiB", "cpu": "160GiB"}
        else:
            dev_map = {"": str(device)}

        load_kwargs: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
            "device_map": dev_map,
        }
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
        # Support both `dtype=` (transformers >= 4.49 / 5.x) and `torch_dtype=`
        import transformers.modeling_utils as _hf_mu
        _orig_warmup = getattr(_hf_mu, 'caching_allocator_warmup', None)
        if _orig_warmup is not None and (has_quant_cfg or total_vram_gb < 115.0):
            _hf_mu.caching_allocator_warmup = lambda *a, **kw: None
        try:
            try:
                lm = model_cls.from_pretrained(model_id_or_path, dtype=load_dtype, **load_kwargs).eval()
            except TypeError:
                lm = model_cls.from_pretrained(model_id_or_path, torch_dtype=load_dtype, **load_kwargs).eval()
        finally:
            if _orig_warmup is not None:
                _hf_mu.caching_allocator_warmup = _orig_warmup

        if drop_vision_tower and hasattr(lm, "model") and hasattr(lm.model, "visual"):
            del lm.model.visual
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Optional Per-Layer Embedding (PLE) CPU offload for consumer 24GB-48GB GPUs if loaded fully on single device
        if offload_ple_to_cpu and str(device).startswith("cuda") and 0 < total_vram_gb < 70.0:
            for name, sub in lm.named_modules():
                lname = name.lower()
                if any(tag in lname for tag in ("ple_embed", "ngram_embed", "engram", "per_layer_embed")):
                    try:
                        sub.to("cpu")
                    except Exception:
                        pass

        return cls(lm, model_id=str(model_id_or_path))
