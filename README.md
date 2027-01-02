<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-lockup-dark.svg">
  <img alt="SoloKV" src="docs/media/solokv-lockup-light.svg" width="340">
</picture>

<p><strong>Official cross-layer shared KV caching library &amp; runtime for pretrained language models</strong></p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#news">News</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#official-model-releases">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#community-ecosystem--hardware-reports">Ecosystem</a> ·
  <a href="#supported-architectures--contributing">Architectures</a> ·
  <a href="#contributors">Contributors</a> ·
  <a href="#citation">Citation</a>
</p>

<p>
  <a href="https://doi.org/10.5281/zenodo.25897010"><img src="https://img.shields.io/badge/Paper-Preprint-1f2937?style=flat-square" alt="Paper"></a>
  <a href="https://huggingface.co/solokv"><img src="https://img.shields.io/badge/Hugging%20Face-solokv-f59e0b?style=flat-square" alt="Hugging Face"></a>
  <a href="https://modelscope.cn/profile/MyagentGPT"><img src="https://img.shields.io/badge/ModelScope-MyagentGPT-4f46e5?style=flat-square" alt="ModelScope"></a>
  <a href="https://github.com/vllm-project/vllm"><img src="https://img.shields.io/badge/vLLM-%E2%89%A5%200.36-2563eb?style=flat-square" alt="vLLM"></a>
  <a href="integrations/llama.cpp/README.md"><img src="https://img.shields.io/badge/llama.cpp%20%2F%20GGUF-CUDA%20%26%20Vulkan-16a34a?style=flat-square" alt="llama.cpp / GGUF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square" alt="License"></a>
  <a href="https://ifdian.net/a/1024M"><img src="https://img.shields.io/badge/Afdian%20%2F%20%E7%88%B1%E5%8F%91%E7%94%B5-1024M-946ce6?style=flat-square" alt="Afdian / 爱发电"></a>
</p>

<p><strong>English</strong> · <a href="README_ZH.md">简体中文</a></p>

</div>

---

## Overview

Running long-context agents or concurrent sessions on modern large models like `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` (`125B-A5B`) quickly hits a KV cache wall: every full-attention layer allocates its own separate K/V history buffer (`20–24 GB` at 1M tokens), competing directly with MoE experts for VRAM and forcing single 8–32 GB GPUs to OOM or spill over PCIe long before weights run out of room.

**SoloKV** is the official open-source library and inference runtime for [***SoloKV: Depth-Independent KV Caching for Pretrained Language Models***](https://doi.org/10.5281/zenodo.25897010) ([DOI: 10.5281/zenodo.25897010](https://doi.org/10.5281/zenodo.25897010)). Instead of quantizing 10–12 separate caches independently or retraining backbone weights, SoloKV fits compact (`~65–81 MB`) per-layer linear projections with folded Hadamard variance equalization onto the **frozen** checkpoint — either in closed form with zero gradients on interleaved hybrids or via brief frozen-backbone calibration — consolidating all full-attention layers from token one into **one partitioned pre-rotary shared latent cache** (`1.15 GB` at 20× INT4, `0.56 GB` at 40× Extreme for 1M tokens) with **zero post-training weight edits, zero uncompressed recent-token window (`W = 0`), zero sliding-window eviction, and 100% historical token retention**.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-overview-dark.svg">
  <img alt="SoloKV Capacity and Fidelity Overview" src="docs/media/solokv-overview-light.svg" width="100%">
</picture>
</div>

SoloKV provides a modular cross-architecture library and two production runtimes alongside a reference engine:

- **Zero-Patch `vLLM 0.36+` Backend (`vllm.general_plugins`)**: Activates automatically on plain `vllm serve` with zero source edits or C++ compilation, combining Online-Softmax Flash-QSA cold prefill, **Sparse Union Gather** $O(1)$ multi-turn continuation prefill (`20.3×` faster at 256K), matrix-absorbed decode, automatic prefix caching, and Multi-Token Prediction (`--mtp`) across NVIDIA Ampere, Ada, Hopper, and Blackwell GPUs.
- **Native `llama.cpp / GGUF` Runtime (Prebuilt CUDA 12.8 & Cross-Vendor Vulkan)**: Single-slot `ggml` integration ([`integrations/llama.cpp/`](integrations/llama.cpp/README.md)) with prebuilt Windows & Linux **CUDA 12.8 (`sm_70..120`, V100 & RTX 20/30/40/50)** and **cross-vendor Vulkan (NVIDIA / AMD / Intel Arc)** binaries, zero-flag embedded `.gguf` checkpoints, `--solokv-caches` sidecars, `< 8 GB` GPU VRAM `256K` hybrid `-ncmoe` offload, and backend-agnostic **matrix-absorbed latent decode** (`~99%` of native multi-layer attention speed).
- **Offline Shared-KV Extraction (`solokv fit`) & Reversible Sidecars**: Extracts and calibrates four shared-KV `.safetensors` / `.gguf` tiers (`5× BF16`, `10–12× FP8`, `20–24× INT4`, `40× Extreme`) from frozen checkpoints in ~1–5 minutes without touching backbone parameters; delete the sidecar folder or set `SOLOKV_DISABLE=1` anytime to restore the unmodified per-layer baseline.
- **PyTorch & Triton Reference Runtime**: Standalone `mount_solokv` and `SoloKVEngine` APIs with wave-aligned Split-KV Online-Softmax FlashDecode (zero `[B, H, max_t]` score buffer) and $O(1)$-VRAM windowed continuation prefill for offline calibration and custom model families.

---

## News

- **[2027-01] SoloKV v0.4 · Matrix-Absorbed `llama.cpp` Decode, `20×` Faster `vLLM` Continuation & Cross-Vendor Vulkan Prebuilts**: Landed matrix-absorbed latent decode (`S <= 16`) + cold-prefill zero-overhead bypass + pre-packed single-GEMM fusion in `llama.cpp` (closing attention decode & single-ubatch cold prefill to **`~99%` of native multi-layer speed** with `0 MiB` extra compute scratch), added **Windows & Linux Vulkan** prebuilt release binaries alongside CUDA 12.8 (`sm_120`) and multi-architecture hybrid GQA wiring (`qwen4exp`, `qwen3next`, hybrid GQA), accelerated `vLLM` 256K multi-turn continuation prefill by **`20.3×`** ($O(1)$ latency via Sparse Union Gather), and upgraded Triton Split-KV Online-Softmax FlashDecode (`1.24×–1.63×` faster on INT4/Extreme, `0 B` score scratch).
- **[2027-01] SoloKV v0.3 · `Qwen3.8-Flash-Next` (125B-A5B) & Native `llama.cpp / GGUF` Support**: Added native `ggml` / `llama.cpp` single-slot KV integration ([`integrations/llama.cpp/`](integrations/llama.cpp/README.md)), torch-free `solokv export-gguf` / `solokv embed-gguf` CLI tools, generic unified-memory (`DGX Spark GB10`) preflight planning, and calibrated four-tier `Qwen3.8-Flash-Next` (`125B-A5B`, 12 full-attention layers merged into 1 shared slot: `100%` 8K–256K NIAH, `93.3%` GSM8K, `96.9%` HumanEval, `256K` attention KV compressed from `6,168 MiB` to `313.2 MiB`). On `Qwen4-35B-A3B` embedded GGUF, full `256K` context runs inside **`7.63 GiB` (`< 8 GB`) GPU VRAM** with `-ncmoe 40`.
- **[2026-12] Flagship Native Release · Qwen4-35B-A3B**: Released standalone shared-KV weights alongside Official SoloKV Native Models for vLLM 0.36+ Dual-Path and MTP serving. Shrinks 1M-token KV cache from 20.00 GB down to **1.15 GB (20×) and 0.56 GB (40×)** across RTX 30 / 40 / 50, A100, L4, H100, and Blackwell GPUs, unlocking 256K+ context on a single 24 GB GPU and 16 × 256K concurrent streams on 32 GB.
- **[2026-12] Preprint & General Library · SoloKV v0.2**: Released the SoloKV preprint alongside the general `solokv fit` frozen-backbone extraction pipeline and zero-config `vllm.general_plugins` runtime.

---

## Quick Start

### 1. Install · Linux & Windows

```bash
# Linux or Windows WSL2 (recommended inside a Python >= 3.10 venv / conda environment):
pip install "solokv[vllm]"
# Add ModelScope support for fast downloads in China:
# pip install "solokv[vllm,modelscope]"

# Windows One-Line Setup (run in PowerShell — installs WSL2 venv + `solokv` Windows shim):
irm https://raw.githubusercontent.com/Alexios-M/SoloKV/main/install.ps1 | iex

# Official Docker (binds 0.0.0.0:8000 automatically inside container):
git clone https://github.com/Alexios-M/SoloKV.git && cd SoloKV
docker build -t solokv .
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface solokv solokv/Qwen4-35B-A3B-SoloKV-INT4
```

### 2. Serve in One Command (Plain `vllm serve` or `solokv serve`)

Once installed, **plain `vllm serve` automatically activates SoloKV via `vllm.general_plugins`** with zero source-file patching. Using `solokv serve` additionally probes your free VRAM and host RAM, dynamically selects the best fit profile and tier, and prints the exact equivalent `vllm serve` command:

```bash
# Option A — Official SoloKV Native Models (fresh download, built-in four-tier shared KV cache):
solokv serve solokv/Qwen4-35B-A3B-SoloKV-INT4              # 24–32 GB single GPU (add --mtp on 32 GB+; add --offload on 24 GB desktop w/ monitor)
solokv serve solokv/Qwen4-35B-A3B-SoloKV-FP8 --mtp         # 48 GB+ workstation GPU · 10x + Native MTP

# Or run standard native vLLM directly (auto-discovers solokv_caches/ with zero env vars):
vllm serve solokv/Qwen4-35B-A3B-SoloKV-INT4 --language-model-only --gpu-memory-utilization 0.95

# Option B1 — Drop-In ~65 MB Retrofit onto Existing Local Qwen4-35B-A3B (zero weight edits, delete anytime to restore):
# 1) Download a single ~65 MB projection into <your_model>/solokv_caches/ (use solokv_fp8.safetensors on 36 GB+, solokv_extreme.safetensors for tight 24 GB):
hf download solokv/Qwen4-35B-A3B-SoloKV-Caches solokv_int4.safetensors \
  --local-dir /path/to/your/Qwen4-35B-A3B/solokv_caches
# 2) Serve with solokv serve OR your existing vllm serve command (add --mtp on 32 GB+):
solokv serve /path/to/your/Qwen4-35B-A3B                   # or plain: vllm serve /path/to/your/Qwen4-35B-A3B --language-model-only --gpu-memory-utilization 0.95
# 12 GB – 16 GB GPU (+ >=48 GB System RAM; PCIe MoE offload at reduced decode speed):
solokv serve /path/to/your/Qwen4-35B-A3B-4bit --offload --max-len 65536
# 3) Restore 100% unmodified original model anytime — just delete the folder (or run with SOLOKV_DISABLE=1):
rm -rf /path/to/your/Qwen4-35B-A3B/solokv_caches

# Option B2 — Zero-Touch On-the-Fly Overlay (also works on HF repos already cached in ~/.cache/huggingface):
solokv serve /path/to/your/Qwen4-35B-A3B --caches solokv/Qwen4-35B-A3B-SoloKV-Caches
solokv serve Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16 --caches solokv/Qwen4-35B-A3B-SoloKV-Caches

# Tip: override tiers via --tier fp8 | int4 | extreme | bf16, or pass --dry-run to inspect the memory plan
```

- **Checkpoint Compatibility**: `solokv serve` works directly on Hugging Face / vLLM `.safetensors` checkpoints (`BF16`, `FP8`, `INT8`, `AWQ`, `GPTQ`, `compressed-tensors`) across both `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` (`125B-A5B`), including automatic VRAM + system-RAM hybrid offload (`--offload`) and unified-memory (`DGX Spark GB10`) preflight sizing. On Windows WSL2, raise the default 50% RAM cap in `%UserProfile%\.wslconfig` (`[wsl2]` → `memory=48GB`, then `wsl --shutdown`) before running 35B+ models with `--offload`.
- **Automatic Prefix Caching & `v0.4` Sparse Union Gather**: Enabled by default across all tiers with native-equivalent hit rates (`99.3%` revisit hit rate across 8 × 48K concurrent coding sessions on 32 GB, `5.62 s → 0.22 s`), while `v0.4` Sparse Union Gather keeps multi-turn continuation prefill at $O(1)$ (`~13.6 ms` across 10 layers even at `256K` history).
- **Native `--mtp` Guidance**: Accelerates interactive 1–8 stream chat and coding-agent decode by 40%–85% on 32 GB+ GPUs (+~2.1 GiB draft-layer VRAM; `solokv serve` automatically disables `--mtp` on tight 24 GB or PCIe `--offload` setups to prevent OOM).

### 3. Native `llama.cpp / GGUF` (Zero-Compile Windows & Linux CUDA 12.8 / Vulkan)

Download a prebuilt **`CUDA 12.8`** (NVIDIA V100, RTX 20/30/40/50 & datacenter) or **`Vulkan`** (AMD Radeon, Intel Arc, NVIDIA) archive from [**GitHub Releases**](https://github.com/Alexios-M/SoloKV/releases) — no Python, WSL2, or C++ compilation required (build-from-source guide in [`integrations/llama.cpp/`](integrations/llama.cpp/README.md)):

```bash
# Qwen4-35B-A3B embedded GGUF — runs full 256K context in < 8 GB GPU VRAM via -ncmoe 40 (or drop -ncmoe on 24 GB+ GPUs):
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-SoloKV-INT4-00001-of-00002.gguf -c 262144 -ngl 99 -ncmoe 40 --port 8000

# Qwen3.8-Flash-Next (125B-A5B) embedded GGUF — 256K attention KV 6,168 MiB -> 313.2 MiB (19.7x), zero extra flags:
llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS-SoloKV-INT4-00001-of-00004.gguf -c 262144 -ngl 99 -ncmoe 34 --port 8000

# Or mount a ~33–81 MB .gguf sidecar onto your existing unmodified Unsloth / community .gguf:
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --solokv-caches solokv_int4.gguf -c 262144 -ngl 99 --port 8000
```

### 4. Adapt Custom Fine-Tunes & Other Architectures

```bash
pip install "solokv[fit]"

# Extract & calibrate 5x / 10x / 20x / 40x shared-KV .safetensors weights from any frozen checkpoint
# (models outside official pre-calibrated releases are open for adaptation and emit a [SoloKV Warning] risk notice)
solokv fit /path/to/your-model -o ./solokv_caches --calibrate --export-extreme

# Optional: export torch-free .gguf sidecars or embed directly into a local .gguf checkpoint
solokv export-gguf ./solokv_caches -o ./caches_gguf
solokv embed-gguf base_model.gguf ./caches_gguf/solokv_int4.gguf -o base_model-SoloKV-INT4.gguf
```

### 5. Local Agent & Client Integration

The server exposes a standard OpenAI-compatible API at `http://127.0.0.1:8000/v1`:

- **Desktop Clients (Cherry Studio, Open WebUI, Chatbox)**: Provider `OpenAI Compatible`, Base URL `http://127.0.0.1:8000/v1`, API Key `solokv`.
- **Coding Agents (OpenCode, Cline, Roo Code, Cursor)**: Select `OpenAI Compatible`, point Base URL to `http://127.0.0.1:8000/v1`, and set the served model ID.

---

## Official Model Releases

SoloKV merges all 10 full-attention KV caches on `Qwen4-35B-A3B` and all 12 full-attention KV caches on `Qwen3.8-Flash-Next` (`125B-A5B`) into a single shared KV cache. Both standalone `SoloKV-Caches` weights and Official SoloKV Native Models are hosted on Hugging Face and ModelScope.

| Repository | Base Weights | Size | Recommended Setup | Default Tier | Links |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **`Qwen4-35B-A3B-SoloKV-Caches`** | Any same-lineage Qwen4-35B-A3B | ~65 MB/tier (.safetensors + .gguf) | Zero-redownload mount onto local BF16, FP8, INT8, 4-bit, FP8-KV, or GGUF weights | 10× / 20× | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches) |
| **`Qwen4-35B-A3B-SoloKV-INT4`** | Qwen4-35B-A3B 4-bit AWQ | 35.3 GiB | 24–32 GB single consumer GPU (or 12–16 GB GPU + >=48 GB RAM offload) | 20× INT4 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-INT4) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4) |
| **`Qwen4-35B-A3B-SoloKV-FP8`** | `Qwen/Qwen4-35B-A3B-FP8` | 56.3 GiB | 36–48 GB+ with host-RAM PLE, or 80 GB+ full VRAM | 10× FP8 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-FP8) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8) |
| **`Qwen4-35B-A3B-SoloKV-BF16`** | `Qwen/Qwen4-35B-A3B` | 106.1 GiB | 80 GB+ workstation or server GPU | 10× FP8 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-BF16) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-BF16) |
| **`Qwen4-35B-A3B-SoloKV-GGUF`** | `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` | 32.8 GiB | `llama.cpp` CUDA & Vulkan · runs `256K` inside **`< 8 GB` GPU VRAM** (`-ncmoe 40`) or 24 GB+ GPU | 20× INT4 (embedded) | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-GGUF) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-GGUF) |
| **`Qwen3.8-Flash-Next-SoloKV-Caches`** | Any same-lineage `Qwen3.8-Flash-Next` (125B-A5B) | ~81 MB/tier (.safetensors + .gguf) | Zero-redownload mount onto local FP8 / BF16 / GGUF (12 layers -> 1 shared slot) | 12× / 24× | [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-Caches) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-Caches) |
| **`Qwen3.8-Flash-Next-SoloKV-GGUF`** | `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-IQ4_XS` | 87.3 GiB | `llama.cpp` CUDA & Vulkan · `256K` KV `6,168 MiB → 313.2 MiB` (`19.7×`), zero extra flags | 24× INT4 (embedded) | [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-GGUF) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-GGUF) |
| **`Qwen3.8-Flash-Next-SoloKV-FP8`** | `Qwen/Qwen3.8-Flash-Next-FP8` | 172.8 GiB | `vLLM 0.36+` · High-VRAM with host-RAM PLE, or GPU + system RAM hybrid offload (`--offload`) | 12× FP8 | [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-FP8) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-FP8) |

- **In-Place Shared-KV Weights (`SoloKV-Caches`)**: Checkpoints quantized from the same pretrained base share the attention activation subspace. SoloKV intercepts pre-cache attention activations right after `qkv_proj` and replaces per-layer KV storage directly, working out of the box on existing local BF16, FP8, INT8, AWQ / GPTQ 4-bit, and pre-quantized FP8-KV checkpoints without modifying files on disk.
- **Official SoloKV Native Models (`SoloKV-INT4`, `FP8`, `BF16`, `GGUF`)**: Recommended for fresh downloads — ready-to-run models with built-in shared-KV projections tuned directly on the corresponding base weights for out-of-the-box accuracy and throughput (upstream model notices in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

---

## Benchmarks

Evaluated on frozen `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` (`125B-A5B`) weights across vLLM 0.36.0 and native `llama.cpp` (`CUDA & Vulkan`). Full measurement protocols, `B=1..64` throughput breakdowns, and `v0.4` hot-path operator benchmarks are documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### 1. Consumer GPU Capacity & Cross-Generation Footprint

Unlike Blackwell-only NVFP4 KV caching (~8.0 GB at 1M tokens), SoloKV compresses 1M-token KV storage from `20.00–24.00 GB` down to **1.15 GB (20–24×) and 0.56 GB (40×)** across NVIDIA Ampere (RTX 30 / A100), Ada (RTX 40 / L4), Hopper (H100), Blackwell (RTX 50 / B200), and cross-vendor Vulkan GPUs:

| Hardware / Scale | Standard Multi-Layer KV | SoloKV Shared KV | Practical Impact |
| :--- | :---: | :---: | :--- |
| **1M-Token KV Footprint** (`Qwen4` / `Qwen3.8-FN`) | 20.00 – 24.00 GB (~8.0 GB NVFP4) | **1.15 GB (20–24×) · 0.56 GB (40×)** | **7×–14× smaller than NVFP4 across CUDA & Vulkan GPUs** |
| **`< 8 GB` GPU + Host RAM** · `llama.cpp -ncmoe 40` | OOM well below 64K | **7.63 GiB total VRAM @ 256K** | **Full `256K` `Qwen4-35B-A3B` on an 8 GB GPU (`18.1 tok/s`)** |
| **24 GiB GPU** · RTX 3090 / 4090 (`vLLM`) | 40K max (OOM at 64K+) | **167K – 398K token pool** | **Unlocks 166K – 256K+ context on a single 24 GB GPU** |
| **32 GiB GPU** · RTX 5090 (`vLLM`) | 0.42M (1 × 256K stream) | **3.81M – 5.71M token pool** | **14–16 × 256K concurrent streams · 8 × 48K agent sessions cached** |

### 2. Retrieval, Distribution Fidelity & Serving Throughput · `Qwen/Qwen4-35B-A3B-FP8`

| Metric | Official 10-Layer KV | SoloKV-FP8 (10×) | SoloKV-INT4 (20×) |
| :--- | :---: | :---: | :---: |
| **8K–256K Multi-Distractor NIAH (25 Cells)** | 100% (25/25) | **100% (25/25)** | **100% (25/25)** |
| **Autoregressive Perplexity** | 3.08 | **3.02** | **3.05** |
| **Top-5 Token Overlap / Stepwise KL Drift** | — | **99.2% / 0.027** | **99.5% / 0.029** |
| **Long-Context Prefill (64K)** | 27.4K tok/s | **27.8K tok/s** | **28.2K tok/s** |
| **Paged Batch Decode Throughput (`B=32`)** | 1,427 tok/s | **1,475 tok/s** | **1,474 tok/s** |

Interactive single-stream generation with native MTP reaches 213–224 tok/s, automatic prefix caching maintains native-level hit rates out of the box, and `v0.4` Sparse Union Gather accelerates `256K`-history multi-turn continuation prefill by **`20.3×`** (`276.4 ms → 13.6 ms` across 10 QSA layers on Blackwell `sm_120`).

### 3. Native `llama.cpp / GGUF` Accuracy & `v0.4` Matrix-Absorbed Speed (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next 125B`)

| Model & Configuration | WikiText-2 PPL | GSM8K | HumanEval | 8K–256K NIAH | 256K Attention KV |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B` (`UD-Q4_K_M`) · 10-Layer Baseline | 6.47 | 96.0% | 92.2% | 100% (15/15) | 5,140.0 MiB |
| **`Qwen4-35B-A3B` · `SoloKV-INT4` (20× embedded)** | **6.42** | **95.0%** | **93.8%** | **100% (15/15)** | **313.2 MiB (16.4×)** |
| `Qwen3.8-Flash-Next` (`125B`, `UD-IQ4_XS`) · 12-Layer Baseline | 2.93 | 86.7% | 95.3% | 100% (5/5) | 6,168.0 MiB |
| **`Qwen3.8-Flash-Next` (`125B`) · `SoloKV-INT4` (24× embedded)** | **3.09** | **93.3%** | **96.9%** | **100% (10/10)** | **313.2 MiB (19.7×)** |

With `v0.4` matrix-absorbed latent decode (`S <= 16`, projecting 16 query heads instead of reconstructing 4,104 selected keys — `256×` fewer projection FLOPs) and zero-overhead cold-prefill bypass, `llama.cpp` attention execution runs at **`99.0%` (decode) and `98.9%` (single-ubatch cold prefill)** of native multi-layer speed with `0.00 MiB` extra compute scratch.

<details>
<summary><strong>Storage layout &amp; four-tier fidelity breakdown</strong></summary>

<br>

Nominal 5×, 10×, 20×, and 40× tiers correspond to 16-bit, 8-bit, 4-bit, and half-width 4-bit shared KV representations across Qwen4's 10 full/sparse attention layers (`20,480 B → 1,180 B / 576 B` per token, including group-64 scales and higher-precision rotary channels). Qwen4's lightweight `QSAIndexer` keys and 30 `GatedDeltaNet` recurrent state buffers remain unmodified, expanding the end-to-end vLLM hybrid token pool on 32 GiB from `0.42M` to `3.81M–5.71M` tokens (`9.1×–13.6×`). `Top-5 Overlap` denotes teacher Top-1 token containment within the student's Top-5 predictions (`P(arg max p_teacher ∈ Top-5(p_student))`):

| Tier | Tier Class | Raw Row Size | Resident KV at 128K | Resident KV at 1M | Autoregressive PPL | Top-1 Agreement | Top-5 Overlap | Stepwise KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard 10-Layer KV | 1× | 20,480 B | 2.50 GB | 20.00 GB | 3.0807 | — | — | — |
| `SoloKV-BF16` | 5× | 4,096 B | 512 MB | 4.00 GB | 3.0573 | 93.6% | 99.3% | 0.0247 |
| `SoloKV-FP8` | 10× | 2,242 B | 280 MB | 2.19 GB | 3.0202 | 93.2% | 99.2% | 0.0273 |
| `SoloKV-INT4` | 20× | 1,180 B | 148 MB | 1.15 GB | 3.0548 | 93.0% | 99.5% | 0.0292 |
| `SoloKV-Extreme` | 40× | 576 B | 72 MB | 0.56 GB | 3.0845 | 91.9% | 98.9% | 0.0369 |

</details>

---

## Community Ecosystem & Hardware Reports

SoloKV separates portable `.safetensors` shared-KV subspace weights from engine-specific attention kernels, allowing third-party C++/CUDA runtimes to mount the same calibrated projections alongside official backends:

### Official Runtimes
- **vLLM 0.36+ (`vllm.general_plugins`)**: Zero-patch paged dual-path prefill, $O(1)$ Sparse Union Gather continuation prefill, matrix-absorbed decode, automatic prefix caching, hybrid VRAM/RAM/UMA offload planning, and native MTP (`RTX 30 / 40 / 50`, `A100`, `L4`, `H100`, Blackwell, `DGX Spark GB10`).
- **`llama.cpp` / GGUF ([`integrations/llama.cpp/`](integrations/llama.cpp/README.md))**: Native C++ / **CUDA 12.8 & Cross-Vendor Vulkan** single-slot KV caching with prebuilt Windows/Linux release binaries, backend-agnostic matrix-absorbed latent decode (`S <= 16`), zero-flag embedded `.gguf` checkpoints, `--solokv-caches` sidecars (`solokv export-gguf` / `solokv embed-gguf`), `< 8 GB` GPU + RAM hybrid `-ncmoe` offload at `256K`, and `SOLOKV_DISABLE=1` baseline toggle.
- **PyTorch & Triton (`SoloKVEngine` / `solokv fit`)**: Reference cross-layer shared-KV runtime (wave-aligned Split-KV FlashDecode + $O(1)$-VRAM windowed prefill) and offline subspace extraction / calibration pipeline.

### Community Engine Ports & Hardware Benchmarks

| Runtime / Engine | Hardware & OS | Model & Tier | Verified Context & Measured Impact | Contributor & Report |
| :--- | :--- | :--- | :--- | :--- |
| **Basalt** (`qwen4exp` Blackwell CUDA, experimental) | Windows 11 · RTX 5080 16 GB + 64 GB RAM | `Qwen4-35B-A3B` NVFP4 + `SoloKV-FP8` | **509K (512K) context verified** · 2-turn passkey recall passed · host working-set RAM reduced **`28.58 GiB → 18.00 GiB` (`-10.59 GiB`)** | [@CarlosLiu-1](https://github.com/CarlosLiu-1) · [Issue #1](https://github.com/Alexios-M/SoloKV/issues/1) |
| **Radiance / Brilliance** (`qwen4exp` AMD ROCm/HIP) | Windows 11 · AMD RX 7900 XT 20 GB (`gfx1100`) & R9700 (`gfx1201`) | `Qwen4-35B-A3B` + `SoloKV-INT4` (all 4 tiers supported) | **500K context decode `114.8 tok/s`** (vs `122.4 tok/s` native 4-bit KV) · 5/5 `ctest` passed · hand-integrated upstream for RDNA 3 & RDNA 4 (8K–512K verified) | [@a935027590](https://github.com/a935027590) · [Issue #3](https://github.com/Alexios-M/SoloKV/issues/3) · [PR #76](https://github.com/adamczhang/Brilliance/pull/76) |
| **Strata** (`q4_lite` Ada CUDA, community local port) | Windows 11 · RTX 4090 24 GB + 64 GB RAM | `Qwen4-35B-A3B` (`q4_lite` + PLE + Vision + `DFlash2`) + `SoloKV-INT4` | **512K & 1M (`1,048,576`) context verified** (`4` sessions) · **405K prompt decode `71.9 tok/s` (512K) / `60.7 tok/s` (1M)** · 3/3 passkey, 200/200 counting & 3/3 vision passed (`12.51 / 8.42 GiB` VRAM left for MoE experts) | [@kohaku505](https://github.com/kohaku505) · [Issue #6](https://github.com/Alexios-M/SoloKV/issues/6) |

Community engine ports and hardware measurement reports (including `llama.cpp`, `SGLang`, `Basalt`, AMD ROCm/HIP, and Apple Silicon MLX/Metal) are welcome via GitHub Issues.

---

## Supported Architectures & Contributing

Single-slot cross-layer shared KV caching is naturally suited to modern hybrid architectures that interleave linear, recurrent, or sparse layers with global attention across dense and MoE backbones, while `solokv fit` also supports subspace extraction on standard full-attention transformers:

| Architecture Family | Representative Models | Offline Extraction (`solokv fit`) | Inference Runtime |
| :--- | :--- | :---: | :---: |
| **Hybrid Interleaved · Official Releases** | Qwen4-35B-A3B, Qwen3.8-Flash-Next (125B-A5B) | Official calibrated weights released | vLLM 0.36+ Paged Dual-Path + MTP · Native `llama.cpp / GGUF` (CUDA & Vulkan) |
| **Hybrid Linear & GQA Attention** | Qwen4 series, Qwen3-Next, Kimi Linear, MiniMax, Nemotron-H, Jamba | Supported (`--calibrate`) | Native `llama.cpp / GGUF` (`qwen3next` & hybrid GQA) · PyTorch / Triton `SoloKVEngine` |
| **Sparse & Latent Hybrid Attention** | GLM-5 series, DeepSeek series | Planned (latent-adapter) | Community engine ports welcome |
| **Standard Full-Attention** | Llama, Mistral, Gemma, Qwen3 dense | Supported (multi-slot extensible) | PyTorch / Triton `SoloKVEngine` |

GitHub Issues, hardware benchmark reports, model adaptation requests, and standalone community runtime ports or forks (across vLLM, SGLang, llama.cpp, Strata, Basalt, ROCm/HIP, and MLX — featured directly in the Community Ecosystem list above) are warmly welcome. During this early architecture iteration phase, the core SoloKV repository is temporarily maintained in-house by the author to keep the core design and provenance unified before opening broader community co-maintenance in a later phase. For developers and AI coding agents (Claude Code, Cursor, Codex) building standalone ports or integrations, the universal cross-model / cross-engine porting specification and golden reference verifier are provided in [`docs/PORTING_GUIDE.md`](docs/PORTING_GUIDE.md), [`AGENTS.md`](AGENTS.md), and [`scripts/verify_reference.py`](scripts/verify_reference.py). More Official SoloKV Native Models are in active preparation.

For research collaboration, custom model adaptation, or production deployment inquiries, feel free to open a GitHub Issue or reach out at [solokv.ai@outlook.com](mailto:solokv.ai@outlook.com). If you would like to support ongoing multi-architecture calibration and open-source compute costs, you can also sponsor the project on [Afdian (爱发电)](https://ifdian.net/a/1024M).

---

## Contributors

Thank you to everyone who has contributed community engine ports, multi-vendor hardware benchmarks, and platform diagnostics to the SoloKV ecosystem:

| Contributor | Contribution |
| :---: | :--- |
| <a href="https://github.com/CarlosLiu-1"><img src="https://github.com/CarlosLiu-1.png?size=80" width="40" height="40" alt=""><br>CarlosLiu-1</a> | Built the experimental **Basalt** (`qwen4exp` Blackwell CUDA) SoloKV integration and shared paired 512K (`509K` tokens) A/B measurements and memory profiles (`28.58 → 18.00 GiB` host working set) on Windows 11 + RTX 5080 16 GB. [Issue #1](https://github.com/Alexios-M/SoloKV/issues/1) |
| <a href="https://github.com/a935027590"><img src="https://github.com/a935027590.png?size=80" width="40" height="40" alt=""><br>a935027590</a> | Ported all four SoloKV tiers (`BF16`, `FP8`, `INT4`, `Extreme`) to **Radiance / Brilliance** (`gfx1100` ROCm/HIP) on Windows 11 + RX 7900 XT 20 GB, passing 5/5 golden reference checks and 30K/500K long-context recall tests (subsequently hand-integrated upstream into [Brilliance](https://github.com/adamczhang/Brilliance) across RDNA 3 `gfx1100` and RDNA 4 `gfx1201`). [Issue #3](https://github.com/Alexios-M/SoloKV/issues/3) · [Brilliance PR #76](https://github.com/adamczhang/Brilliance/pull/76) |
| <a href="https://github.com/chiparon"><img src="https://github.com/chiparon.png?size=80" width="40" height="40" alt=""><br>chiparon</a> | Diagnosed and reported `[N/A]` `nvidia-smi` framebuffer counter behavior on physical **NVIDIA DGX Spark (`GB10`)** Linux `aarch64` unified-memory hardware, motivating generic unified-memory preflight sizing in `solokv serve`. [PR #5](https://github.com/Alexios-M/SoloKV/pull/5) |
| <a href="https://github.com/kohaku505"><img src="https://github.com/kohaku505.png?size=80" width="40" height="40" alt=""><br>kohaku505</a> | Built an experimental **Strata** (`q4_lite` + `DFlash2` speculative decoding) SoloKV `INT4` CUDA integration on Windows 11 + single RTX 4090 24 GB, verifying 512K and 1M context budgets and 405K-token long-context recall, counting, and vision benchmarks at `60.7–71.9 tok/s`. [Issue #6](https://github.com/Alexios-M/SoloKV/issues/6) |

---

## Citation

If SoloKV is helpful in your research or engineering workflows, please consider citing our paper:

```bibtex
@misc{ma2027solokv,
  title     = {SoloKV: Depth-Independent KV Caching for Pretrained Language Models},
  author    = {Ma, Alexios},
  month     = jan,
  year      = {2027},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25897010},
  url       = {https://doi.org/10.5281/zenodo.25897010}
}
```

## License

SoloKV is licensed under the [Apache License 2.0](LICENSE). Please retain the attribution notice in [`NOTICE`](NOTICE) when redistributing source code, kernels, or calibrated shared-KV subspace weights. Upstream model notices are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
