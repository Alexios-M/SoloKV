# SoloKV Universal Porting & Model Adaptation Guide

This specification defines the engine-agnostic contract for adapting new model architectures to **SoloKV** ([*SoloKV: Depth-Independent KV Caching for Pretrained Language Models*](https://doi.org/10.5281/zenodo.25897010)) and integrating SoloKV shared-KV projections into external inference runtimes (C++, CUDA, ROCm/HIP, Metal/MLX, Rust, or Python).

For deterministic golden test vectors (`.safetensors`, `.gguf`, and `.npz` inputs/outputs) and automated numerical verification, use [`scripts/verify_reference.py`](../scripts/verify_reference.py).

---

## 1. End-to-End Porting & Adaptation Workflow

| Stage | Scope | Inputs & Branch Conditions | Standard Specification | Verification Gate |
| :--- | :--- | :--- | :--- | :--- |
| **1. Architecture Topology Audit** | New model family or runtime loader | Model config: `n_layers`, shared attention layer indices `full_attn_idxs` (`L_fa`), `n_heads (H)`, `n_kv_heads (G)`, `head_dim (hd)`, rotary width `d_rot` | **Layer topology**: On hybrid backbones, intercept only `full_attn_idxs` (`L_fa` full/sparse attention layers); leave linear/recurrent layers (`GatedDeltaNet`, `Mamba`, `KDA`), `PLE` n-gram states, and sparse top-k indexers (`QSAIndexer`) untouched. Deep pure-attention models map to `S = 1` global slot or `S > 1` depth-grouped slots.<br>**Rotary split**: Distinguish **partial RoPE** (`0 < d_rot < hd`, `d_nope = hd - d_rot > 0`) from **full RoPE** (`d_rot == hd`, `d_nope == 0`, where `E_k_nope` and `D_k_nope` are omitted). | Header fingerprint (`L_fa, G, hd, d_rot`) matches the loaded model; loader aborts cleanly or falls back to baseline on mismatch. |
| **2. Subspace Fit & Export** | Generating projections for a new or fine-tuned model | Frozen base weights + optional calibration JSONL (`--corpus-jsonl`) | Run `solokv fit <model> -o <dir> --calibrate` (plus `--export-extreme` if needed) to produce `solokv_v2` `.safetensors` tiers; optionally run `solokv export-gguf` or `solokv embed-gguf` for `ggml`-family runtimes. Base model weights remain unmodified. | Exported tensors contain no `NaN`/`Inf`; `S=1` decode parity against the frozen teacher satisfies `docs/BENCHMARKS.md` thresholds. |
| **3. Container & Layout Mapping** | Any inference runtime (C++ / CUDA / HIP / Metal / Python) | `.safetensors` `solokv_v2` header JSON or `.gguf` `solokv.*` KV metadata (`r_dim`, `d_abs`, `quant_rope`, `quant_abs`) | **Scale folding**: In `.safetensors`, apply `k_sc = exp(clamp(far_k_log_scale[l], -1.5, 1.5))` (`[G]`) to `D_k_rope[l]` and `D_k_nope[l]` at load time; in `.gguf`, `k_sc` is already pre-folded.<br>**RoPE channel order**: SoloKV projections are fitted in Hugging Face NeoX half-split order (`[0..d_rot/2, d_rot/2..d_rot]`). If the target engine uses adjacent interleaved RoPE (`[2i, 2i+1]`), permute the `d_rot` axis of `E_k_rope` and `D_k_rope` once at load time (`0` runtime overhead). | Single-token pack -> unpack round-trip matches `scripts/verify_reference.py` within quantization tolerance. |
| **4. Pre-RoPE Cross-Layer Encode** | Forward pass across the `L_fa` shared layers | Per-layer projected `K` and `V` tensors (`[N, G, hd]`) | **Interception point**: Capture `k_pre` **after** any pre-RoPE normalization (`k_norm` / bias) and **before** applying positional RoPE; capture `v_raw` directly after `v_proj`.<br>**Staging precision**: Accumulate `stage_r += E_k_rope[l] @ k_pre_rot` and `stage_a += E_k_nope[l] @ k_pre_nope + E_v[l] @ v_raw` across `l = 0 .. L_fa - 1` in **`FP32`**, then quantize and write to the shared slot once at `l == L_fa - 1`. | Sealed slot values after layer `L_fa - 1` match the reference encoder output across all 4 tiers. |
| **5. Attention Execution (Path A / Path B)** | Prefill & decode kernels (implement Path A, Path B, or hybrid dual-path) | Rotated query `q_rot` at current position, sealed historical slot `[0 : T)`, current-chunk `(k_cur_rot, v_cur)` at `[T : T + S)` | **Current-step causality**: Historical tokens `[0 : T)` read from the sealed shared slot; unsealed current-step/chunk tokens `[T : T + S)` attend causally to exact current-layer `(k_cur_rot, v_cur)`.<br>**Path A (Explicit Reconstruction)**: Reconstruct `k_hist_rot = RoPE(D_k_rope[l] C_rope, pos_hist)`, optional `k_hist_nope = D_k_nope[l] C_abs`, and `v_hist = D_v[l] C_abs`, then feed existing FlashAttention / PagedAttention.<br>**Path B (Matrix-Absorbed Decode)**: Pre-multiply `q_tilde = q_nope @ D_k_nope[l]`, score directly against `C_abs` and rotated `C_rope`, aggregate `c_bar = probs_hist @ C_abs`, and project output once via `c_bar @ D_v[l]^T`. | Path A and Path B `S=1` decode outputs match within `max_abs_diff < 1e-5` (FP32) and cosine similarity `> 0.99` against reference vectors at `pos = 0, 4096, 65536`. |
| **6. Native KV Reclamation & Gate** | Production engine integration | Runtime memory allocator + end-to-end benchmarks | Allocate physical KV storage **only** for the shared slot (`1` slot per group instead of `L_fa` per-layer KV buffers) across standard decode, chunked prefill, prefix caching, and speculative/MTP branches. Honor `SOLOKV_DISABLE=1` to restore baseline allocation. | Process VRAM/RAM slope vs. context length matches single-slot byte size (zero duplicate per-layer KV leak); NIAH and PPL pass `docs/BENCHMARKS.md`. |

---

## 2. Container Schemas (`.safetensors` & `.gguf`)

SoloKV uses standard public container formats rather than a custom file format. All structural metadata lives in the container header.

### 2.1 `.safetensors` Schema (`format = "solokv_v2"`)

Header `__metadata__` keys (all stored as UTF-8 strings per the safetensors specification):

| Key | Example (`Qwen4-35B-A3B` INT4) | Description |
| :--- | :--- | :--- |
| `format` | `"solokv_v2"` | Schema identifier (used for header-only auto-discovery). |
| `tier` | `"int4"` | Nominal tier name (`bf16`, `fp8`, `int4`, `extreme`). |
| `quant_rope` / `quant_abs` | `"fp8_e4m3"` / `"int4_g64"` | Quantization mode of `C_rope` and `C_abs` (`bf16`, `fp8_e4m3`, `int4_g64`). |
| `L_fa`, `G`, `hd`, `d_rot` | `"10"`, `"2"`, `"256"`, `"64"` | Shared attention layer count, KV head count, head dim, rotary dim (`d_nope = hd - d_rot`). |
| `d_slot`, `block_rope_dims`, `d_abs` | `"2048"`, `"512"`, `"1536"` | Total slot width `d_slot = r_dim + d_abs`, rotary slot width `r_dim`, absorbed slot width `d_abs`. |
| `hadamard_rope`, `hadamard_abs` | `"True"`, `"True"` | Indicates offline block-64 Walsh-Hadamard + RMS equalization is already folded into `(E, D)`. |

Stored tensors (`BF16` weights, `FP32` log-scale):

| Tensor Name | Shape (Row-Major) | Present When | Load-Time Preparation |
| :--- | :--- | :---: | :--- |
| `E_k_rope` | `[L_fa, r_dim, G * d_rot]` | Always | Optional RoPE channel column permutation if engine uses interleaved RoPE. |
| `D_k_rope` | `[L_fa, G * d_rot, r_dim]` | Always | Multiply head `g` rows by `k_sc[l, g] = exp(clamp(far_k_log_scale[l, g], -1.5, 1.5))`. |
| `E_k_nope` | `[L_fa, d_abs, G * d_nope]` | `d_nope > 0` | Omit / skip when `d_rot == hd`. |
| `D_k_nope` | `[L_fa, G * d_nope, d_abs]` | `d_nope > 0` | Multiply head `g` rows by `k_sc[l, g] = exp(clamp(far_k_log_scale[l, g], -1.5, 1.5))`. |
| `E_v` | `[L_fa, d_abs, G * hd]` | Always | May be concatenated with `E_k_nope` along input dim into `[L_fa, d_abs, G * (d_nope + hd)]`. |
| `D_v` | `[L_fa, G * hd, d_abs]` | Always | Reshape as `[L_fa, G, hd, d_abs]` for per-KV-group projection. |
| `far_k_log_scale` | `[L_fa, G]` (`FP32`) | Always | Fold into `D_k_rope` and `D_k_nope` once at load time (`0` runtime ops). |

### 2.2 `.gguf` v3 Schema (`solokv export-gguf` / `solokv embed-gguf`)

- **KV Metadata**: `solokv.version` (`uint32 = 2`), `solokv.tier`, `solokv.quant_rope`, `solokv.quant_abs`, `solokv.model_id` (`string`), and `uint32` dimensions `solokv.l_fa`, `solokv.n_head_kv`, `solokv.head_dim`, `solokv.d_rot`, `solokv.d_nope`, `solokv.d_slot`, `solokv.block_rope_dims`, `solokv.d_abs`.
- **Tensors** (`F16` or `F32`, `ggml` layout `ne[0] = in_dim` contiguous, `ne[1] = out_dim`):
  - `solokv.fa.{l}.e_k_rope` (`ne = [G * d_rot, r_dim]`), `solokv.fa.{l}.d_k_rope` (`ne = [r_dim, G * d_rot]`)
  - `solokv.fa.{l}.e_k_nope` (`ne = [G * d_nope, d_abs]`), `solokv.fa.{l}.d_k_nope` (`ne = [d_abs, G * d_nope]`) *(present iff `d_nope > 0`)*
  - `solokv.fa.{l}.e_v` (`ne = [G * hd, d_abs]`), `solokv.fa.{l}.d_v` (`ne = [d_abs, G * hd]`)
- **Pre-folded scale note**: `solokv export-gguf` **already multiplies `exp(clamp(far_k_log_scale[l], -1.5, 1.5))` into `d_k_rope` and `d_k_nope`**. Do not apply `far_k_log_scale` a second time when loading `.gguf`.

---

## 3. Slot Quantization & Memory Layout

Because offline block-64 Hadamard rotation and channel RMS equalization are pre-folded into `(E, D)`, `c_t^rot` and `c_t^abs` have uniform sub-Gaussian channel variance and support two interchangeable storage strategies:

### Strategy 1: SoloKV Native Packed Row (`vLLM` / Triton / Custom CUDA & HIP)

For a slice `x` of width `D` (`D % 64 == 0`):
- **`bf16` (`qid = 0`)**: `D * 2` bytes (`BF16` or `FP16` on `sm < 80`), `0` scale bytes.
- **`fp8_e4m3` (`qid = 1`)**: `scale = fp16(max(|x|) / 448.0)` (`2` bytes/token); payload is `D` bytes of `float8_e4m3fn` (`clamp(x / scale, -448, 448)`, using IEEE-754 RNE software encoding on non-native-FP8 hardware).
- **`int4_g64` (`qid = 2`)**: Partition `x` into `D / 64` groups of `64` elements. For each group `g`:
  - `scale[g] = fp16(max(|x_g|) / 7.0)` (`(D / 64) * 2` bytes total);
  - `q = clamp(round(x_g / scale[g]), -7, 7) + 8` in `[1, 15]`;
  - Pack half-split nibbles into `32` `uint8` bytes: `packed[i] = q[i] | (q[i + 32] << 4)` for `i = 0 .. 31` (`D / 2` payload bytes total). Unpack via `lo = (packed & 0x0F) - 8`, `hi = (packed >> 4) - 8`, `x_g = concat(lo, hi) * scale[g]`.
- **16-Byte Aligned Paged Row (`SoloKVPagedLayout`)**:
  `off_cr = 0`, `off_ca = align16(cr_bytes)`, `off_crs = align16(off_ca + ca_bytes)`, `off_cas = align16(off_crs + crs_bytes)`, `row_bytes = align16(off_cas + cas_bytes)`.

### Strategy 2: Engine-Native Block-Quantized Buffers (`ggml` / `llama.cpp` / `MLX`)

Engines with existing quantized KV cache allocators may store `C_rope` and `C_abs` directly in native block types without custom bit-packing kernels:
- `bf16` -> `F16` / `BF16`
- `fp8_e4m3` -> `Q8_0` (or native 8-bit group quant)
- `int4_g64` -> `Q4_0` / `Q4_1` (or native 4-bit group-32/64 quant)

---

## 4. Load-Time RoPE Pairing Permutation (NeoX Half-Split vs. Interleaved)

Hugging Face checkpoints (Qwen, Llama, Mistral, Gemma) apply NeoX half-split RoPE pairing `(x[i], x[i + d_rot/2])`, whereas some C++ runtimes permute `W_q` / `W_k` at load time into adjacent interleaved pairs `(x_int[2i], x_int[2i + 1])`.

If your engine's `k_pre` before RoPE uses interleaved pairs:
1. Build the per-head index map of length `d_rot` (`d2 = d_rot // 2`):
   `idx = [0, d2, 1, d2 + 1, ..., d2 - 1, d_rot - 1]` (so `x_int[2i] = x_neox[i]` and `x_int[2i + 1] = x_neox[i + d2]`).
2. Permute `E_k_rope` and `D_k_rope` **once at model load**:
   - `E_k_rope_int = E_k_rope.reshape(L_fa, r_dim, G, d_rot)[:, :, :, idx].reshape(L_fa, r_dim, G * d_rot)`
   - `D_k_rope_int = D_k_rope.reshape(L_fa, G, d_rot, r_dim)[:, :, idx, :].reshape(L_fa, G * d_rot, r_dim)`

Because `idx` is an orthogonal permutation (`P^T P = I`), `E_k_rope_int @ k_int == E_k_rope @ k_neox` produces the identical latent `C_rope`, and `D_k_rope_int @ C_rope` reconstructs interleaved keys ready for the engine's native interleaved RoPE kernel at zero runtime cost.

---

## 5. Canonical CLI Naming, Direct Weight Loading & Attribution

To keep checkpoints interoperable across engines and preserve clean provenance under Apache-2.0:

1. **Direct container consumption**: Load unmodified `solokv_v2` `.safetensors` (`solokv_{bf16,fp8,int4,extreme}.safetensors`) or `.gguf` v3 (`solokv.*` metadata/tensors) directly at model load time rather than requiring proprietary repacked binary formats, so users can drop official `huggingface.co/solokv/*` or `solokv fit` outputs straight into any supporting engine.
2. **Canonical flags & toggle**: Use `--solokv` / `--solokv-caches <path>` (or auto-discover `<model_dir>/solokv_caches/` and embedded `solokv.*` GGUF tensors) for enabling shared-KV execution, and honor `SOLOKV_DISABLE=1` to restore unmodified per-layer KV allocation for A/B benchmarking.
3. **Attribution**: Retain the attribution notice in [`NOTICE`](../NOTICE) and cite *SoloKV: Depth-Independent KV Caching for Pretrained Language Models* (`DOI: 10.5281/zenodo.25897010`) in engine documentation or release notes when redistributing kernels, schemas, or calibrated projections.
