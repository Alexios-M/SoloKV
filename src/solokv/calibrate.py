"""Lightweight Frozen-Backbone Calibration (`Cal`) for SoloKV Single-Slot Projections.

Optimizes ONLY the `~33-65 MB` single-slot projection matrices `(E, D, far_k_log_scale)` while keeping
100% of the base LLM weights frozen (`0` base gradients, `0` base weight modifications).

Supports ANY architecture out-of-the-box (including `Qwen4Moe` with `hc_count=4` Hyper-Connections,
Layer-2 `PLE`, `GatedDeltaNet`, and `FineGrainedFP8` / `4-bit` quantized MoE backbones):
  1. End-to-End Closed-Loop KL + Focal-Attention + Subspace + Step-0 Anchor Distillation
     (patches `self_attn.forward` non-invasively while executing the native `backbone.core` forward pass).
  2. Fast Layerwise Exact Teacher-State Attention-Output + Subspace Distillation fallback
     (if an environment's quantized operator lacks input-grad support or when `mode="layerwise"`).
"""
from __future__ import annotations

import copy
import gc
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import SoloKVBackbone
from .codec import SoloKVCodec
from .kernels import apply_partial_rope_hf


def _wsd_lr_multiplier(step: int, total_steps: int) -> float:
    """Warmup-Stable-Decay schedule: 5% warmup -> 70% stable -> 25% cosine cooldown to 0.1x."""
    warmup = max(2, int(round(total_steps * 0.05)))
    decay_start = max(warmup + 1, int(round(total_steps * 0.75)))
    if step <= warmup:
        return step / float(warmup)
    if step < decay_start:
        return 1.0
    prog = (step - decay_start) / float(max(1, total_steps - decay_start))
    return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _diff_exact_d0_gqa_attn(
    q_rot: torch.Tensor,
    kf_rot: torch.Tensor,
    vf: torch.Tensor,
    ks_rot: torch.Tensor,
    vs: torch.Tensor,
    scale: float,
    q_chunk: int = 256,
) -> torch.Tensor:
    """Memory-efficient differentiable exact `D=0` self + strictly-causal compressed-slot GQA attention.

    Shapes:
      `q_rot`: `[B, H, S, hd]`
      `kf_rot`, `vf`, `ks_rot`, `vs`: `[B, G, S, hd]`
    Returns:
      `ao`: `[B, H, S, hd]` where diagonal `(t, t)` uses exact `(ks_rot_t, vs_t)` and strictly causal `(t, j < t)`
      uses decoded single-slot `(kf_rot_j, vf_j)`.
    """
    B, H, S, hd = q_rot.shape
    G = kf_rot.shape[1]
    n_rep = H // G
    orig_dt = q_rot.dtype

    qg = q_rot.view(B, G, n_rep, S, hd).float()
    kf_f = kf_rot.float()
    vf_f = vf.float()
    ks_f = ks_rot.unsqueeze(2).float()  # [B, G, 1, S, hd]
    vs_f = vs.unsqueeze(2).float()      # [B, G, 1, S, hd]

    s_self_all = (qg * ks_f).sum(dim=-1) * scale  # [B, G, n_rep, S]
    out_chunks: list[torch.Tensor] = []

    for q0 in range(0, S, q_chunk):
        q1 = min(S, q0 + q_chunk)
        q_blk = qg[:, :, :, q0:q1, :]                     # [B, G, n_rep, Q_c, hd]
        # Only need keys 0 .. q1-1 for strictly causal j < t!
        kf_sub = kf_f[:, :, :q1, :]                       # [B, G, q1, hd]
        vf_sub = vf_f[:, :, :q1, :]                       # [B, G, q1, hd]

        scores_far = torch.einsum("bgnqd,bgkd->bgnqk", q_blk, kf_sub) * scale  # [B, G, n_rep, Q_c, q1]
        q_idx = torch.arange(q0, q1, device=q_rot.device).unsqueeze(1)
        k_idx = torch.arange(0, q1, device=q_rot.device).unsqueeze(0)
        strict_past_mask = k_idx < q_idx                  # strictly j < t (diagonal j == t is handled by s_self!)
        scores_far = scores_far.masked_fill(~strict_past_mask.view(1, 1, 1, q1 - q0, q1), -1.0e9)

        s_self_blk = s_self_all[:, :, :, q0:q1].unsqueeze(-1)  # [B, G, n_rep, Q_c, 1]
        probs_all = F.softmax(torch.cat([scores_far, s_self_blk], dim=-1), dim=-1)
        p_far = probs_all[..., :q1]
        p_self = probs_all[..., q1:]

        ao_far = torch.einsum("bgnqk,bgkd->bgnqd", p_far, vf_sub)
        ao_blk = ao_far + p_self * vs_f[:, :, :, q0:q1, :]
        out_chunks.append(ao_blk.to(orig_dt))

    ao_full = torch.cat(out_chunks, dim=3)  # [B, G, n_rep, S, hd]
    return ao_full.reshape(B, H, S, hd)


@torch.no_grad()
def _collect_teacher_batch_targets(
    backbone: SoloKVBackbone,
    xb: torch.Tensor,
    top_k: int = 64,
    chunk_tok: int = 512,
) -> dict[str, Any]:
    B, S = xb.shape
    L = backbone.L_fa
    idx_to_pos = {li: idx for idx, li in enumerate(backbone.full_attn_idxs)}
    tch_hs_in: list[torch.Tensor | None] = [None] * L
    tch_pos_emb: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * L
    tch_ks: list[torch.Tensor | None] = [None] * L
    tch_vs: list[torch.Tensor | None] = [None] * L
    tch_da: list[torch.Tensor | None] = [None] * L
    handles = []

    def _make_pre(pos_i: int):
        def _hk(mod, args, kwargs):
            hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
            pe = kwargs.get("position_embeddings", None)
            if pe is None and len(args) > 1 and isinstance(args[1], tuple):
                pe = args[1]
            tch_hs_in[pos_i] = hs.detach()
            tch_pos_emb[pos_i] = (pe[0].detach(), pe[1].detach()) if pe is not None else None
            _, _, k_pre, v_raw = backbone.project_qkv(mod, hs)
            tch_ks[pos_i] = k_pre.detach()
            tch_vs[pos_i] = v_raw.detach()
        return _hk

    def _make_post(pos_i: int):
        def _hk(mod, args, out):
            tch_da[pos_i] = (out[0] if isinstance(out, tuple) else out).detach()
        return _hk

    for li in backbone.full_attn_idxs:
        sa = backbone.layers[li].self_attn
        handles.append(sa.register_forward_pre_hook(_make_pre(idx_to_pos[li]), with_kwargs=True))
        handles.append(sa.register_forward_hook(_make_post(idx_to_pos[li])))
    try:
        out_core = backbone.core(input_ids=xb, use_cache=False)
        hs_post = out_core.last_hidden_state[:, :-1, :].detach()
    finally:
        for h in handles:
            h.remove()

    N = B * (S - 1)
    hf_flat = hs_post.reshape(N, backbone.d)
    k_eff = min(top_k, backbone.vocab_size)
    ti_l, tp_l, pt_l = [], [], []
    for s0 in range(0, N, chunk_tok):
        s1 = min(N, s0 + chunk_tok)
        lg = backbone.lm_head(hf_flat[s0:s1]).float()
        lse = torch.logsumexp(lg, dim=-1)
        tv, ti = torch.topk(lg, k=k_eff, dim=-1)
        tp = torch.exp(tv - lse.unsqueeze(-1))
        pt = (1.0 - tp.sum(dim=-1)).clamp_min(0.0)
        ti_l.append(ti)
        tp_l.append(tp.to(torch.float16))
        pt_l.append(pt.to(torch.float16))
        del lg, lse, tv, ti, tp, pt

    return {
        "hs_in": tch_hs_in,
        "pos_emb": tch_pos_emb,
        "ks": tch_ks,
        "vs": tch_vs,
        "da": tch_da,
        "top_idx": torch.cat(ti_l, dim=0).view(B, S - 1, k_eff),
        "top_p": torch.cat(tp_l, dim=0).view(B, S - 1, k_eff),
        "p_tail": torch.cat(pt_l, dim=0).view(B, S - 1),
    }


def _chunked_tail_kl(
    z_post: torch.Tensor,
    top_idx: torch.Tensor,
    top_p: torch.Tensor,
    p_tail: torch.Tensor,
    lm_head: nn.Module,
    chunk_tok: int = 512,
) -> tuple[torch.Tensor, float]:
    B, S, d = z_post.shape
    N = B * (S - 1)
    zf = z_post[:, :-1, :].reshape(N, d)
    ti_f, tp_f, pt_f = top_idx.reshape(N, -1), top_p.reshape(N, -1), p_tail.reshape(N)
    loss_sum = zf.new_zeros((), dtype=torch.float32)
    kl_sum = 0.0
    for s0 in range(0, N, chunk_tok):
        s1 = min(N, s0 + chunk_tok)
        lg = lm_head(zf[s0:s1]).float()
        lse = torch.logsumexp(lg, dim=-1)
        ti_c, tp_c, pt_c = ti_f[s0:s1], tp_f[s0:s1].float(), pt_f[s0:s1].float()
        log_qk = lg.gather(-1, ti_c) - lse.unsqueeze(-1)
        lg_tail = lg.masked_fill(torch.zeros_like(lg, dtype=torch.bool).scatter(-1, ti_c, True), float("-inf"))
        log_qt = torch.logsumexp(lg_tail, dim=-1) - lse
        kl_v = (
            (tp_c * (torch.log(tp_c.clamp_min(1e-12)) - log_qk)).sum(dim=-1)
            + pt_c * (torch.log(pt_c.clamp_min(1e-12)) - log_qt)
        ).clamp_min(0.0)
        fw_c = 1.0 + 0.25 * kl_v.detach().clamp(0.0, 4.0)
        loss_sum = loss_sum + (fw_c * kl_v).sum()
        kl_sum += float(kl_v.detach().sum().item())
    return loss_sum / float(max(N, 1)), kl_sum / float(max(N, 1))


def _run_patched_student_sweep(
    backbone: SoloKVBackbone,
    codec: SoloKVCodec,
    xb: torch.Tensor,
    C_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Non-invasively patches `self_attn.forward` for one closed-loop differentiable student sweep."""
    B, S = xb.shape
    dt = backbone.dtype
    dev = backbone.device
    orig_fwds: dict[int, Any] = {}
    student_da: list[torch.Tensor | None] = [None] * backbone.L_fa
    c_pieces: list[torch.Tensor | None] = [None] * backbone.L_fa

    for pi, li in enumerate(backbone.full_attn_idxs):
        sa_mod = backbone.layers[li].self_attn
        orig_fwds[li] = sa_mod.forward

        def _make_student_fwd(layer_idx: int, pos_idx: int, mod_ref: nn.Module, orig_fn: Any):
            def _fwd(*args: Any, **kwargs: Any):
                hs = args[0] if len(args) > 0 else kwargs["hidden_states"]
                pe = kwargs.get("position_embeddings", None)
                if pe is None and len(args) > 1 and isinstance(args[1], tuple):
                    pe = args[1]
                if pe is None:
                    pe = backbone.compute_position_embeddings(B, S, start_pos=0)
                cos, sin = pe[0][..., : backbone.d_rot], pe[1][..., : backbone.d_rot]

                q_pre, gate, k_self_pre, v_self_raw = backbone.project_qkv(mod_ref, hs)
                dc_l = codec.encode_layer(pos_idx, k_self_pre, v_self_raw, dt)
                c_pieces[pos_idx] = dc_l
                kf_pre, vf = codec.decode_layer(pos_idx, C_in, dt)

                q_rot = apply_partial_rope_hf(q_pre.transpose(1, 2).to(dt), cos.to(dt), sin.to(dt))
                kf_rot = apply_partial_rope_hf(kf_pre.to(dt), cos.to(dt), sin.to(dt))
                ks_rot = apply_partial_rope_hf(k_self_pre.transpose(1, 2).to(dt), cos.to(dt), sin.to(dt))
                vs = v_self_raw.transpose(1, 2).to(dt)

                ao = _diff_exact_d0_gqa_attn(q_rot, kf_rot, vf, ks_rot, vs, backbone.scale)
                ao_flat = ao.transpose(1, 2).reshape(B, S, backbone.H * backbone.hd)
                if gate is not None:
                    g_cast = gate.to(ao_flat.dtype)
                    ao_flat = ao_flat * (F.silu(g_cast) if backbone.gate_act_type == "silu" else torch.sigmoid(g_cast))
                d_attn = mod_ref.o_proj(ao_flat.to(hs.dtype))
                student_da[pos_idx] = d_attn
                return d_attn, None

            return _fwd

        sa_mod.forward = _make_student_fwd(li, pi, sa_mod, orig_fwds[li])

    try:
        out = backbone.core(input_ids=xb, use_cache=False)
        z_post = out.last_hidden_state
    finally:
        for li, fn in orig_fwds.items():
            backbone.layers[li].self_attn.forward = fn

    C_out = torch.stack([c for c in c_pieces if c is not None], dim=0).sum(dim=0)
    return z_post, C_out, [d for d in student_da if d is not None]


def _compute_layerwise_distill_loss(
    backbone: SoloKVBackbone,
    codec: SoloKVCodec,
    targets: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fast exact per-layer attention-output + KV subspace distillation using ONLY unquantized BF16 `self_attn`."""
    dt = backbone.dtype
    L = backbone.L_fa
    B, S = targets["ks"][0].shape[:2]

    C1 = torch.stack(
        [codec.encode_layer(l, targets["ks"][l], targets["vs"][l], dt) for l in range(L)], dim=0
    ).sum(dim=0)

    la_sum = C1.new_zeros((), dtype=torch.float32)
    lkv_sum = C1.new_zeros((), dtype=torch.float32)

    for pi, li in enumerate(backbone.full_attn_idxs):
        sa_mod = backbone.layers[li].self_attn
        hs = targets["hs_in"][pi]
        pe = targets["pos_emb"][pi]
        if pe is None:
            pe = backbone.compute_position_embeddings(B, S, start_pos=0)
        cos, sin = pe[0][..., : backbone.d_rot].to(dt), pe[1][..., : backbone.d_rot].to(dt)

        q_pre, gate, k_self_pre, v_self_raw = backbone.project_qkv(sa_mod, hs)
        kf_pre, vf = codec.decode_layer(pi, C1, dt)

        q_rot = apply_partial_rope_hf(q_pre.transpose(1, 2).to(dt), cos, sin)
        kf_rot = apply_partial_rope_hf(kf_pre.to(dt), cos, sin)
        ks_rot = apply_partial_rope_hf(k_self_pre.transpose(1, 2).to(dt), cos, sin)
        vs = v_self_raw.transpose(1, 2).to(dt)

        ao = _diff_exact_d0_gqa_attn(q_rot, kf_rot, vf, ks_rot, vs, backbone.scale)
        ao_flat = ao.transpose(1, 2).reshape(B, S, backbone.H * backbone.hd)
        if gate is not None:
            g_cast = gate.to(ao_flat.dtype)
            ao_flat = ao_flat * (F.silu(g_cast) if backbone.gate_act_type == "silu" else torch.sigmoid(g_cast))
        d_attn = sa_mod.o_proj(ao_flat.to(hs.dtype))

        tch_d = targets["da"][pi].float()
        la_sum = la_sum + (d_attn.float() - tch_d).pow(2).mean() / tch_d.pow(2).mean().clamp_min(1e-6)

        kt = targets["ks"][pi][:, 1:, :, :].transpose(1, 2).float()
        vt = targets["vs"][pi][:, 1:, :, :].transpose(1, 2).float()
        lkv_sum = lkv_sum + 0.5 * (
            (kf_pre[:, :, 1:, :].float() - kt).pow(2).mean() / kt.pow(2).mean().clamp_min(1e-6)
            + (vf[:, :, 1:, :].float() - vt).pow(2).mean() / vt.pow(2).mean().clamp_min(1e-6)
        )

    l_attn = la_sum / float(L)
    l_kv = lkv_sum / float(L)
    return l_attn + 0.5 * l_kv, {"kl": 0.0, "attn_mse": float(l_attn.detach().item()), "kv_mse": float(l_kv.detach().item())}


def calibrate_solokv_codec(
    backbone: SoloKVBackbone,
    codec: SoloKVCodec,
    train_seqs: torch.Tensor,
    val_seqs: torch.Tensor | None = None,
    total_tokens: int = 1_000_000,
    batch_size: int = 2,
    rel_lr: float = 2.0e-3,
    w_anc: float = 0.01,
    mode: str = "auto",  # "auto" | "e2e_kl" | "layerwise"
    log_fn: Any = print,
) -> tuple[SoloKVCodec, dict[str, Any]]:
    """Lightweight Frozen-Backbone WSD Calibration (`Cal`) with Step-0 Frobenius Anchor and Best-Val Selection."""
    t0 = time.perf_counter()
    dev = backbone.device
    dt = backbone.dtype
    codec = copy.deepcopy(codec).to(dev)
    N_tr, S = train_seqs.shape
    tok_per_step = max(S, batch_size * S)
    total_steps = max(4, int(round(total_tokens / float(tok_per_step))))

    step0_anchor = {
        nm: p.detach().float().clone()
        for nm, p in codec.named_parameters()
        if p is not None and nm != "far_k_log_scale" and p.numel() > 0
    }
    opt = codec.make_optimizer(rel_lr=rel_lr, scale_lr=3.0e-3)

    # Enable gradient checkpointing on core if available to bound VRAM during e2e_kl
    had_gc = bool(getattr(backbone.core, "gradient_checkpointing", False))
    if mode in ("auto", "e2e_kl") and hasattr(backbone.core, "gradient_checkpointing_enable"):
        try:
            backbone.core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass

    active_mode = "layerwise" if mode == "layerwise" else "e2e_kl"
    best_state = copy.deepcopy(codec.state_dict())

    @torch.no_grad()
    def _eval_val_loss() -> float:
        v_src = val_seqs if (val_seqs is not None and val_seqs.shape[0] > 0) else train_seqs[: min(4, N_tr)]
        tot_v = 0.0
        n_v = min(4, v_src.shape[0])
        for vi in range(n_v):
            xb_v = v_src[vi : vi + 1].to(dev)
            tg = _collect_teacher_batch_targets(backbone, xb_v, top_k=64)
            C1_v = torch.stack([codec.encode_layer(l, tg["ks"][l], tg["vs"][l], dt) for l in range(codec.L_fa)], dim=0).sum(dim=0)
            zp_v, _, da_v = _run_patched_student_sweep(backbone, codec, xb_v, C1_v)
            _, kl_v = _chunked_tail_kl(zp_v, tg["top_idx"], tg["top_p"], tg["p_tail"], backbone.lm_head)
            tot_v += kl_v
            del xb_v, tg, C1_v, zp_v, da_v
        return tot_v / float(max(n_v, 1))

    val_kl_step0 = _eval_val_loss()
    best_val_kl = val_kl_step0
    best_step = 0
    log_fn(f"[SoloKV Cal] Step-0 baseline val_kl={val_kl_step0:.5f} | steps={total_steps} (S={S}, B={batch_size})")

    g_rng = torch.Generator(device="cpu")
    g_rng.manual_seed(2027)
    eval_every = max(4, total_steps // 5)
    toks_seen = 0

    try:
        for step in range(1, total_steps + 1):
            lr_mul = _wsd_lr_multiplier(step, total_steps)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mul

            perm = torch.randint(0, N_tr, (batch_size,), generator=g_rng)
            xb = train_seqs[perm].to(dev)
            opt.zero_grad(set_to_none=True)

            targets = _collect_teacher_batch_targets(backbone, xb, top_k=64)

            if active_mode == "e2e_kl":
                try:
                    C1 = torch.stack(
                        [codec.encode_layer(l, targets["ks"][l], targets["vs"][l], dt) for l in range(codec.L_fa)],
                        dim=0,
                    ).sum(dim=0)
                    z1, C2, da1 = _run_patched_student_sweep(backbone, codec, xb, C1)
                    l_kl1, kl_val = _chunked_tail_kl(z1, targets["top_idx"], targets["top_p"], targets["p_tail"], backbone.lm_head)

                    la_sum = z1.new_zeros((), dtype=torch.float32)
                    for l in range(codec.L_fa):
                        td_l = targets["da"][l][:, :-1, :].float()
                        la_sum = la_sum + (da1[l][:, :-1, :].float() - td_l).pow(2).mean() / td_l.pow(2).mean().clamp_min(1e-6)
                    l_attn = la_sum / float(codec.L_fa)

                    anc = z1.new_zeros((), dtype=torch.float32)
                    for nm, p in codec.named_parameters():
                        if nm in step0_anchor:
                            p0 = step0_anchor[nm]
                            anc = anc + (p.float() - p0).pow(2).mean() / p0.pow(2).mean().clamp_min(1e-8)
                    loss = l_kl1 + 0.25 * l_attn + float(w_anc) * (anc / float(max(len(step0_anchor), 1)))
                    loss.backward()
                    metric_str = f"kl={kl_val:.5f} attn={float(l_attn.detach().item()):.5f}"
                except Exception as exc:
                    if mode == "e2e_kl":
                        raise
                    log_fn(f"[SoloKV Cal] Switching to fast layerwise BF16 attention distillation ({exc})")
                    opt.zero_grad(set_to_none=True)
                    active_mode = "layerwise"

            if active_mode == "layerwise":
                l_main, m_dict = _compute_layerwise_distill_loss(backbone, codec, targets)
                anc = l_main.new_zeros((), dtype=torch.float32)
                for nm, p in codec.named_parameters():
                    if nm in step0_anchor:
                        p0 = step0_anchor[nm]
                        anc = anc + (p.float() - p0).pow(2).mean() / p0.pow(2).mean().clamp_min(1e-8)
                loss = l_main + float(w_anc) * (anc / float(max(len(step0_anchor), 1)))
                loss.backward()
                metric_str = f"attn={m_dict['attn_mse']:.5f} kv={m_dict['kv_mse']:.5f}"

            for pg in opt.param_groups:
                torch.nn.utils.clip_grad_norm_(pg["params"], float(pg["max_gn"]))
            opt.step()
            toks_seen += int(xb.numel())
            del xb, targets, loss

            if step == 1 or step % max(1, total_steps // 10) == 0 or step == total_steps:
                el = max(time.perf_counter() - t0, 1e-3)
                log_fn(
                    f"  [Cal {step:3d}/{total_steps} | mode={active_mode} | {toks_seen/1e6:.2f}M tok | "
                    f"lr_mul={lr_mul:.2f} | {toks_seen/el:6.0f} tok/s] {metric_str}"
                )

            if step % eval_every == 0 or step == total_steps:
                v_kl = _eval_val_loss()
                if v_kl < best_val_kl:
                    best_val_kl = v_kl
                    best_step = step
                    best_state = copy.deepcopy(codec.state_dict())
                log_fn(f"  >>> [Cal Eval step {step:3d}] val_kl={v_kl:.5f} (best={best_val_kl:.5f} @ step {best_step})")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        if not had_gc and hasattr(backbone.core, "gradient_checkpointing_disable"):
            try:
                backbone.core.gradient_checkpointing_disable()
            except Exception:
                pass

    codec.load_state_dict(best_state)
    for p in codec.parameters():
        p.requires_grad_(False)
    codec.eval()

    cal_info = {
        "calibrated": True,
        "calibration_mode": active_mode,
        "tokens_seen": toks_seen,
        "total_steps": total_steps,
        "best_step": best_step,
        "step0_val_kl": round(val_kl_step0, 6),
        "best_val_kl": round(best_val_kl, 6),
        "cal_sec": round(time.perf_counter() - t0, 2),
    }
    codec.meta = dict(codec.meta)
    codec.meta.update(cal_info)
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return codec, cal_info
