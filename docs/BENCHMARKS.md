# SoloKV Benchmark & Fidelity Reference

This document details the throughput, single-GPU capacity, long-context retrieval, and autoregressive distribution fidelity measurements for **SoloKV**, evaluated with frozen base weights across vLLM 0.36.0, native `llama.cpp` CUDA, and step-by-step `S=1` teacher-student verification.

**Tiered Evaluation Protocol**: Full downstream task suites (`GSM8K`, `HumanEval`, and multi-depth `8K–256K` NIAH matrices) establish cross-scale architectural baselines on anchor models (`Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` 125B-A5B); subsequent routine model adaptations report standardized fast-verification metrics (`PPL / KLD` fidelity, long-context passkey check, and physical KV footprint).

For the complete algorithmic formulation and theoretical analysis, please refer to ***DELOS: Depth-Independent KV Caching for Pretrained Language Models*** ([DOI: 10.5281/zenodo.25782297](https://doi.org/10.5281/zenodo.25782297)).

---

## 1. vLLM 0.36.0 Decode Throughput · `Qwen/Qwen4-35B-A3B-FP8`

Measured on a single NVIDIA RTX PRO 6000 Blackwell (96 GB) GPU running vLLM 0.36.0 from local NVMe storage with identical frozen `Qwen/Qwen4-35B-A3B-FP8` weights across all runs.

### 1.1 Native Multi-Token Prediction (MTP, `num_speculative_tokens=2`)

| Configuration | `B=1` | `B=4` | `B=8` |
| :--- | :---: | :---: | :---: |
| Official 10-Layer KV (1×) | 276.9 tok/s | 762.1 tok/s | 1,175.2 tok/s |
| `SoloKV-FP8` (10×) | 223.6 tok/s | 617.1 tok/s | 1,027.5 tok/s |
| `SoloKV-INT4` (20×) | 212.8 tok/s | 568.9 tok/s | 1,005.6 tok/s |

### 1.2 Standard Paged Decode (MTP Disabled)

| Configuration | `B=1` | `B=16` | `B=32` | `B=64` |
| :--- | :---: | :---: | :---: | :---: |
| Official 10-Layer KV (1×) | 159.7 tok/s | 952.3 tok/s | 1,427.1 tok/s | 2,099.7 tok/s |
| `SoloKV-FP8` (10×) | 122.5 tok/s | 839.2 tok/s | 1,474.8 tok/s | 1,954.0 tok/s |
| `SoloKV-INT4` (20×) | 120.6 tok/s | 828.9 tok/s | 1,474.2 tok/s | 1,937.4 tok/s |

### 1.3 Dual-Path Prefill Throughput & Automatic Prefix Caching Parity

SoloKV dispatches prefill chunks (`q_len >= 32`) through a zero-extra-VRAM online-softmax Flash-QSA kernel in native `HD=256` space while keeping `S=1` decode in matrix-absorbed `D_ABS` space, nearly doubling 64K–256K prefill throughput (from 12.2K to 23.4K tok/s at 256K) and aligning hybrid prefix-cache block granularity (`<= 1,088` tokens) with native 1×:

| Shared Prefix Scale | Prompt Tokens | Official (1×) Hit Rate & Speedup | SoloKV-FP8 (10×) Hit Rate & Speedup | SoloKV-INT4 (20×) Hit Rate & Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **1.5K** | 1,282 | 84.87% · 2.2× TTFT (73 → 34 ms) | 79.88% · 100% recall | **84.87%** · 100% recall |
| **4K** | 3,549 | 91.97% · 3.5× TTFT (143 → 40 ms) | 86.56% · **2.6× TTFT** (142 → 53 ms) | **91.97%** · **3.1× TTFT** (147 → 47 ms) |
| **16K** | 14,395 | 98.26% · 9.7× TTFT (518 → 52 ms) | **99.59%** · **8.4× TTFT** (479 → 57 ms) | **98.26%** · **7.8× TTFT** (487 → 62 ms) |
| **64K** | 57,760 | 99.83% · 20.9× TTFT (2,184 → 103 ms) | **99.72%** · **15.3× TTFT** (2,120 → 139 ms) | **99.83%** · **16.5× TTFT** (2,053 → 125 ms) |
| **256K Cold Prefill** | 262,144 | 25,634 tok/s (9.49 s TTFT) | **23,368 tok/s (10.41 s TTFT)** | **23,232 tok/s (10.47 s TTFT)** |

---

## 2. 8K–256K Multi-Distractor NIAH Retrieval (25-Cell Matrix)

Evaluated with `enable_prefix_caching=False` across 8,192, 32,768, 65,536, 131,072, and 262,144 tokens at five insertion depths (0.1, 0.3, 0.5, 0.7, 0.9), embedding 6-digit passkeys amidst multiple distracting audit records:

| Context Length | Depths Tested | Official (1×) | SoloKV-FP8 (10×) | SoloKV-INT4 (20×) |
| :--- | :---: | :---: | :---: | :---: |
| 8K | 0.1, 0.3, 0.5, 0.7, 0.9 | 5 / 5 | 5 / 5 | 5 / 5 |
| 32K | 0.1, 0.3, 0.5, 0.7, 0.9 | 5 / 5 | 5 / 5 | 5 / 5 |
| 64K | 0.1, 0.3, 0.5, 0.7, 0.9 | 5 / 5 | 5 / 5 | 5 / 5 |
| 128K | 0.1, 0.3, 0.5, 0.7, 0.9 | 5 / 5 | 5 / 5 | 5 / 5 |
| 256K | 0.1, 0.3, 0.5, 0.7, 0.9 | 5 / 5 | 5 / 5 | 5 / 5 |
| **Overall** | **25 cells** | **25 / 25 (100%)** | **25 / 25 (100%)** | **25 / 25 (100%)** |
| **Max KV Pool on 96 GB GPU** | — | 2,059,449 tok | **12,844,403 tok** | **18,434,551 tok** |

---

## 3. Consumer 24.0 GiB & 32.0 GiB Hard-Capped GPU Capacity

Evaluated under strict GPU memory ceilings using 4-bit AWQ-W4A16 weights (`Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16`), compatible across NVIDIA Ampere (`sm_80+`), Ada, Hopper, and Blackwell GPUs (SoloKV's bit-exact IEEE-754 RNE software FP8 automatically activates on `sm_80..86` cards such as RTX 3090 and A100). Note that SoloKV compresses the 10 full/sparse attention KV caches (`20,480 B → 1,180 B / 576 B` per token, `20× / 40×` attention KV tiers) while leaving Qwen4's lightweight `QSAIndexer` keys and 30 `GatedDeltaNet` recurrent state buffers untouched — expanding the end-to-end vLLM hybrid token pool on 32 GiB from `0.42M` to `3.81M–5.71M` tokens (`9.1×–13.6×`):

| Hard VRAM Cap | KV Configuration | Max Resident KV Tokens | 256K Capacity Multiple | Verified Concurrent Resident Workload |
| :---: | :--- | :---: | :---: | :--- |
| 32.0 GiB | Standard 10-Layer KV (1×) | 418,565 | 1.60× | 1 × 256K stream inside 31.97 GiB |
| 32.0 GiB | `SoloKV-INT4` (20×) | **3,805,533** | **14.52×** | **14 × 256K (8,195.8 tok/s prefill) · 8 × 48K multi-session prefix cache (99.34% hit, 5.62 s → 0.22 s)** |
| 32.0 GiB | `SoloKV-Extreme` (40×) | **5,707,937** | **21.77×** | **16 × 256K (3.93M tokens simultaneously · 8,673.4 tok/s prefill)** |
| 24.0 GiB | Standard 10-Layer KV (1×) | 40,256 | 0.15× | Fails to allocate 64K–256K context |
| 24.0 GiB | `SoloKV-INT4` (20×) | **166,531** | **0.64×** | Sustains 128K–164K single-stream context (7,013.1 tok/s prefill) |
| 24.0 GiB | `SoloKV-Extreme` (40×) | **398,022** | **1.52×** | Sustains 256K+ single-stream context (6,583.4 tok/s prefill) |

---

## 4. Autoregressive `S=1` Teacher-Student Fidelity & Storage Layout

Measured over 1,024 step-by-step `S=1` decode tokens conditioned on a 1,024-token prefix against the unmodified `Qwen/Qwen4-35B-A3B-FP8` teacher. Nominal 5×, 10×, 20×, and 40× tiers correspond to 16-bit, 8-bit, 4-bit, and half-width 4-bit shared KV representations; exact per-token byte counts include group-64 scales and higher-precision rotary channels. `Top-5 Overlap` denotes teacher Top-1 token containment within the student's Top-5 logits (`P(arg max p_teacher ∈ Top-5(p_student))`):

| Tier | Tier Class | Raw Bytes / Token | 16B-Aligned vLLM Row | Autoregressive PPL | Mean Stepwise KLD | Top-1 Agreement | Top-5 Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard 10-Layer KV | 1× | 20,480 | 20,480 | 3.0807 | — | — | — |
| `SoloKV-BF16` | 5× | 4,096 | 4,096 | 3.0573 | 0.0247 | 93.55% | 99.32% |
| `SoloKV-FP8` | 10× | 2,242 | 2,256 | 3.0202 | 0.0273 | 93.16% | 99.22% |
| `SoloKV-INT4` | 20× | 1,180 | 1,200 | 3.0548 | 0.0292 | 92.97% | 99.51% |
| `SoloKV-Extreme` | 40× | 576 | 592 | 3.0845 | 0.0369 | 91.89% | 98.93% |

---

## 5. Native `llama.cpp` / GGUF Verification (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next` 125B-A5B)

Evaluated end-to-end on `NVIDIA A100-SXM4-40GB` using SoloKV's native `ggml` / `llama.cpp` CUDA integration ([`integrations/llama.cpp/`](../integrations/llama.cpp/README.md)).

### 5.1 `Qwen4-35B-A3B` (`UD-Q4_K_M`, 10 QSA Layers -> 1 Shared KV Slot)

| Configuration | Nominal KV Ratio | WikiText-2 PPL | GSM8K (100) | HumanEval (64) | 8K–256K NIAH (15 Cells) | 256K Attention KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official 10-Layer KV | 1× | 6.4656 | 96/100 (96.0%) | 59/64 (92.2%) | 15/15 (100%) | 5,140.0 MiB |
| `SoloKV-FP8` (`Q8_0` slot) | 10× | **6.4025** | **96/100 (96.0%)** | **60/64 (93.8%)** | **15/15 (100%)** | **591.3 MiB** |
| `SoloKV-INT4` (`Q4_0` slot, embedded) | 20× | **6.4226** | **95/100 (95.0%)** | **60/64 (93.8%)** | **15/15 (100%)** | **313.2 MiB (16.4×)** |

- **Under 8 GB GPU VRAM at Full `256K` Context**: Loading embedded `Qwen4-35B-A3B-UD-Q4_K_M-SoloKV-INT4` with `-c 262144 -ngl 99 -ncmoe 40` (zero `--solokv-caches` flag) auto-activates SoloKV and holds total GPU VRAM at **`7,818–7,850 MiB` (`7.63–7.67 GiB < 8 GB`)** at full `256K` context (`18.1 tok/s`).

### 5.2 `Qwen3.8-Flash-Next` (`125B-A5B`, `UD-IQ4_XS`, 12 QSA Layers -> 1 Shared KV Slot)

| Configuration | Nominal KV Ratio | WikiText-2 PPL | GSM8K (60) | HumanEval (64) | 8K–256K NIAH | 256K Attention KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official 12-Layer KV | 1× | 2.9330 | 52/60 (86.7%) | 61/64 (95.3%) | 5/5 (100%) | 6,168.0 MiB |
| `SoloKV-FP8` (`Q8_0` slot) | 12× | **3.0688** | **54/60 (90.0%)** | **61/64 (95.3%)** | **10/10 (100%)** | **591.3 MiB (10.4×)** |
| `SoloKV-INT4` (`Q4_0` slot) | 24× | **3.0859** | **56/60 (93.3%)** | **62/64 (96.9%)** | **10/10 (100%)** | **313.2 MiB (19.7×)** |

---

## 6. v0.4 Operator Hot-Path Speedups

SoloKV v0.4 introduces three mathematically lossless ($A(BC) = (AB)C$, cosine similarity `>= 0.999996` against dense/unabsorbed baselines) operator optimizations across `llama.cpp`, `vLLM`, and the Triton/PyTorch runtime:

### 6.1 Native `llama.cpp` / GGML Matrix-Absorbed Decode & Zero-Overhead Cold Prefill

Measured on `Qwen4-35B-A3B` exact QSA attention dimensions (`H=16, G=2, hd=256, d_rot=64, d_nope=192, d_abs=1024, top_k=4096`) comparing `SOLOKV_DISABLE=1` native multi-layer KV against SoloKV embedded GGUF (`Path A` cold-prefill native FlashAttention when `!has_hist`, pre-packed single-GEMM `e_kv_abs` / `d_knope_v`, and `Path C` DELOS matrix-absorbed latent decode for `S <= 16` across CUDA, Vulkan, Metal, ROCm/HIP, SYCL, and CPU):

| Execution Stage | Native Multi-Layer KV (`SOLOKV_DISABLE=1`) | SoloKV v0.4 Shared Single-Slot | Relative Speed / Overhead |
| :--- | :---: | :---: | :---: |
| **Single-Ubatch Cold Prefill (`4,096` tok)** | 1,713.0 ms (2,391 tok/s) | **1,732.2 ms (2,365 tok/s)** | **98.9% of native (`+1.1%` encode overhead)** |
| **Matrix-Absorbed `S=1` Decode (`top_k=4096`)** | 9.923 ms/tok (100.8 tok/s) | **10.022 ms/tok (99.8 tok/s)** | **99.0% of native (`256×` fewer projection FLOPs)** |
| **Runtime Compute Scratch Buffer** | 676.00 MiB | **676.00 MiB** | **0.00 MiB extra runtime scratch** |

> *Note on multi-ubatch ultra-long cold prefill in `llama.cpp`*: `Path A` zero-overhead bypass applies to the initial history-free ubatch (`!has_hist`); for 64K–256K cold prompts exceeding `-ub`, raising `-b 4096 -ub 4096` minimizes subsequent `Path B` single-GEMM continuation reconstructions.

### 6.2 `vLLM` Sparse Union Gather Continuation Prefill (Blackwell `sm_120`)

Measured across 10 QSA layers (`H=16, G=2, hd=256`, `SoloKV-INT4` 20× tier, new query chunk `ql = 128` tokens, unique active QSA union `u_len = 6,144` tokens) on an NVIDIA Blackwell (`sm_120`) GPU:

| Cached History Length `pl` | v0.3 Dense Window Sweep (10 Layers) | v0.4 Sparse Union Gather (10 Layers) | Measured Speedup |
| :--- | :---: | :---: | :---: |
| **64K (`65,536` tok)** | 71.20 ms | **13.82 ms** | **5.15×** |
| **128K (`131,072` tok)** | 141.33 ms | **13.71 ms** | **10.31×** |
| **256K (`262,144` tok)** | 276.43 ms | **13.60 ms** | **20.33× ($O(1)$ in `pl`)** |

### 6.3 Wave-Aligned Split-KV FlashDecode & Windowed `SoloKVEngine` Prefill (Blackwell `sm_120`)

- **Fused Split-KV Online-Softmax FlashDecode (`kernels.py`, dense full-history `T = 262,144`, `B=1`)**: Eliminates the `[B, H, max_t]` `s_buf` score tensor (`536 MB → 0 B` at `B=64, 256K`), keeping block probabilities in registers with L2 residency hints and accelerating `SoloKV-Extreme (40×)` dense `256K` decode by **`1.55×–1.63×`** (`1.885 → 1.218 ms/layer`, `198.4 GB/s` payload bandwidth) and `SoloKV-INT4 (20×)` by **`1.24×–1.33×`** (`2.761 → 2.219 ms/layer`, `187.4 GB/s`), reaching **`333.5 GB/s`** on `SoloKV-BF16`.
- **Tensor-Core Windowed Continuation Prefill (`engine.py`, `S = 512`, `SoloKV-INT4`)**: Cuts `64K` continuation latency by **`2.75×`** (`214.5 → 78.0 ms`) while bounding peak VRAM strictly to $O(1)$ (`6,280 MB → 894.5 MB`, **`7.0×` lower**), enabling `128K` (`154.4 ms`) and `256K` (`307.1 ms`) continuation prefill inside a constant `894.5 MB` peak workspace.
