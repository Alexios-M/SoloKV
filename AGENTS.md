# AGENTS.md

Operational reference for developers and AI coding agents working on **SoloKV** — the official library and inference runtime for ***SoloKV: Depth-Independent KV Caching for Pretrained Language Models*** (`DOI: 10.5281/zenodo.25897010`).

SoloKV stores cross-layer shared-KV subspace projections inside standard public container formats (`.safetensors` with `format = "solokv_v2"` header metadata, and `.gguf` v3 with `solokv.*` metadata/tensors) so any Python, C++, CUDA, ROCm/HIP, Metal/MLX, or Rust inference engine can mount the same calibrated projections without modifying base model weights.

---

## 1. Repository Map

| Path | Responsibility |
| :--- | :--- |
| `src/solokv/codec.py` | `SoloKVCodec`: closed-form sensitivity-weighted SVD, offline Hadamard low-bit folding, and `solokv_v2` `.safetensors` serialization. |
| `src/solokv/calibrate.py` | Frozen-backbone WSD distillation (`e2e_kl` and `layerwise`) over `(E, D, far_k_log_scale)`. |
| `src/solokv/kernels.py` | Pack/unpack codecs (`bf16`, bit-exact software/hardware `fp8_e4m3`, `int4_g64`), partial/full RoPE helpers, and wave-aligned Split-KV Online-Softmax FlashDecode kernels (zero `[B, H, max_t]` score buffer). |
| `src/solokv/backbone.py` | Architecture inspection (`full_attn_idxs`, partial vs. full RoPE, `QK-Norm`, hybrid linear/recurrent & MoE layer isolation). |
| `src/solokv/engine.py` | Reference PyTorch/Triton runtime (`SoloKVSlotBuffer`, `SoloKVEngine`) covering Tensor-Core windowed continuation prefill ($O(1)$ peak VRAM) and matrix-absorbed decode. |
| `src/solokv/vllm_plugin.py` | Zero-patch `vLLM >= 0.36` paged backend (`SoloKVPagedLayout`, dual-path Flash-QSA prefill, Sparse Union Gather continuation prefill, matrix-absorbed decode, prefix caching, MTP). |
| `src/solokv/gguf_export.py` | Torch-free pure-NumPy `.safetensors` -> `.gguf` v3 sidecar exporter (`export-gguf`) and zero-flag shard-1 embedder (`embed-gguf`). |
| `src/solokv/plan.py` & `cli.py` | Hardware VRAM/RAM/UMA hybrid offload planner (`solokv serve`) and CLI entrypoints (`serve`, `fit`, `export-gguf`, `embed-gguf`). |
| `integrations/llama.cpp/` | Native C++ / CUDA 12.8 & Cross-Vendor Vulkan `ggml` integration (`src/solokv-delos.{h,cpp}` and unified patch: cold-prefill bypass, single-GEMM fusion, matrix-absorbed decode `S <= 16`). |
| `docs/PORTING_GUIDE.md` | Universal 6-stage specification for adapting new model architectures and porting SoloKV into external inference engines. |
| `scripts/verify_reference.py` | Deterministic golden test-vector generator and numerical parity verifier across partial/full RoPE, quantization tiers, and execution paths. |
| `tests/test_solokv_e2e.py` | Full end-to-end regression suite (10 test stages). |

---

## 2. Verification & Test Commands

Run all commands from the repository root (`SoloKV/`):

```bash
# 1. Run the deterministic mathematical & binary-layout reference self-check (< 3s on CPU):
python scripts/verify_reference.py

# 2. Export loadable golden artifacts (.safetensors, .gguf, and golden_vectors.npz) for an external C++/CUDA/HIP/Metal port:
python scripts/verify_reference.py --out-dir ./tmp_solokv_ref

# 3. Validate an external engine's dumped tensors (.npz) against the golden reference directory:
python scripts/verify_reference.py --ref ./tmp_solokv_ref --check ./my_engine_dump.npz

# 4. Run the full 10-stage SoloKV end-to-end regression test suite:
python tests/test_solokv_e2e.py
```

---

## 3. Workflow for Porting to a New Engine or Model Family

Before writing or reviewing a port (e.g., `Strata`, `SGLang`, `llama.cpp`, `MLX`, `Mistral.rs`, `ExLlamaV3`, `Basalt`, `Radiance/Brilliance`) or adding a new model family:

1. **Read [`docs/PORTING_GUIDE.md`](docs/PORTING_GUIDE.md) first.** Follow its 6-stage specification table covering:
   - Layer topology detection (hybrid linear/recurrent/indexed attention vs. deep full-attention single- or multi-slot grouping);
   - Partial RoPE (`0 < d_rot < hd`) vs. full RoPE (`d_rot == hd`, where `E_k_nope` / `D_k_nope` are absent);
   - Container differences (`far_k_log_scale` is stored separately in `.safetensors` `solokv_v2`, whereas `solokv export-gguf` pre-folds `exp(clamp(far_k_log_scale, -1.5, 1.5))` into `d_k_rope` and `d_k_nope` inside `.gguf`);
   - Load-time column/row permutation when the target engine uses interleaved (`[2i, 2i+1]`) rather than NeoX half-split (`[0..d/2, d/2..d]`) RoPE pairing;
   - Pre-RoPE key interception (after `k_norm`, before positional rotation), `FP32` cross-layer staging accumulation, and native per-layer KV buffer reclamation.
2. **Verify against [`scripts/verify_reference.py`](scripts/verify_reference.py) before running full 30B–125B checkpoints.** Every port must pass numerical parity at short and long positions (`pos = 0`, `4096`, `65536`) and pass the tiered end-to-end evaluation protocol in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).
3. **Preserve canonical container compatibility & CLI naming in external ports.** External runtimes should load standard `solokv_v2` `.safetensors` or `solokv.*` `.gguf` projections directly (avoiding custom closed binary repacking so users can mount official `solokv/*` weights out of the box), expose canonical `--solokv` / `--solokv-caches` CLI flags and `SOLOKV_DISABLE=1`, and retain [`NOTICE`](NOTICE) attribution per Apache-2.0.
4. **Keep core dependencies lightweight.** Do not add `torch` or CUDA-only packages to `[project.dependencies]` in `pyproject.toml`; `torch` belongs strictly under `[project.optional-dependencies]` (`fit` / `vllm`) so preflight planning and CLI forwarding work in minimal environments.
