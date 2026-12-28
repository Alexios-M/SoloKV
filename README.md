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
  <a href="#flagship-release--qwen4-35b-a3b">Qwen4-35B-A3B</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#supported-architectures--contributing">Architectures</a> ·
  <a href="#citation">Citation</a>
</p>

<p>
  <a href="https://doi.org/10.5281/zenodo.PENDING"><img src="https://img.shields.io/badge/Paper-DELOS-1f2937?style=flat-square" alt="Paper"></a>
  <a href="https://huggingface.co/solokv"><img src="https://img.shields.io/badge/Hugging%20Face-solokv-f59e0b?style=flat-square" alt="Hugging Face"></a>
  <a href="https://modelscope.cn/profile/MyagentGPT"><img src="https://img.shields.io/badge/ModelScope-MyagentGPT-4f46e5?style=flat-square" alt="ModelScope"></a>
  <a href="https://github.com/vllm-project/vllm"><img src="https://img.shields.io/badge/vLLM-%E2%89%A5%200.36-2563eb?style=flat-square" alt="vLLM"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square" alt="License"></a>
</p>

<p><strong>English</strong> · <a href="README_ZH.md">简体中文</a></p>

</div>

---

## Overview

**SoloKV** is the official open-source library and inference runtime for ***DELOS: Depth-Independent KV Caching for Pretrained Language Models***, [DOI: 10.5281/zenodo.PENDING](https://doi.org/10.5281/zenodo.PENDING). Without modifying base model weights, SoloKV extracts compact safetensors subspace projections from frozen pretrained checkpoints and merges multi-layer attention KV caches into one single shared KV cache at inference time.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-overview-dark.svg">
  <img alt="SoloKV Capacity and Fidelity Overview" src="docs/media/solokv-overview-light.svg" width="100%">
</picture>
</div>

SoloKV provides a modular cross-architecture toolkit:

- **Offline Shared-KV Extraction · solokv fit**: Extracts and calibrates four shared-KV safetensors tiers — 5× BF16, 10× FP8, 20× INT4, and 40× Extreme — from frozen pretrained checkpoints in about 2 minutes without touching backbone parameters.
- **Zero-Risk Reversible Loading**: Apply calibrated shared-KV projections onto existing local weights on demand, or stop the server anytime to restore the unmodified per-layer baseline with zero duplicate model storage on disk.
- **Paged vLLM Backend with Dual-Path Prefill & Native MTP**: Integrates with vLLM 0.36+ through standard Python entry points with zero custom C++ compilation, combining Online-Softmax Flash-QSA prefill, matrix-absorbed decode, automatic prefix caching, structured reasoning and tool-call parsing, and Multi-Token Prediction across NVIDIA Ampere, Ada, Hopper, and Blackwell GPUs.
- **PyTorch & Triton Reference Runtime**: Standalone mount_solokv and solokv bench interfaces for offline calibration, autoregressive fidelity verification, and rapid adaptation to new model families.

---

## News

- **[2027-01] Flagship Native Release · Qwen4-35B-A3B**: Released standalone shared-KV subspace weights alongside 1:1 co-calibrated native checkpoints with vLLM 0.36+ Dual-Path and MTP serving. Shrinks 1M-token KV cache from 20.00 GB down to **1.15 GB at 20× and 0.56 GB at 40×** across RTX 30 / 40 / 50, A100, L4, H100, and Blackwell GPUs, unlocking 256K+ context on a single 24 GB GPU and 16 × 256K concurrent streams on 32 GB.
- **[2027-01] Paper & General Library · DELOS & SoloKV v0.2**: Released the DELOS preprint alongside the general solokv fit and solokv bench frozen-backbone extraction and calibration pipeline.

---

## Quick Start

### 1. Install · Linux & Windows

```bash
# Linux or Windows WSL2 — 1-line install from PyPI with vLLM >= 0.36 and ModelScope support
pip install "solokv[vllm,modelscope]"

# Or install the latest main branch directly from GitHub:
# pip install "solokv[vllm,modelscope] @ git+https://github.com/Alexios-M/SoloKV.git"

# Windows PowerShell — 100% pure Python + Triton with zero C++ compilation:
#   1. Native Windows : install a prebuilt wheel from SystemPanic/vllm-windows, then run pip install --no-deps solokv
#   2. WSL2 Bridge    : install once in WSL2 above, then run solokv serve E:\models\... directly in PowerShell
#   3. Official Docker: git clone https://github.com/Alexios-M/SoloKV.git && cd SoloKV && docker build -t solokv .
```

### 2. Pick Your Setup — Serve in One Command

Running **solokv serve** automatically activates the vLLM paged backend, matches the 10× or 20× tier to your checkpoint, enables automatic prefix caching, registers reasoning and tool-call parsers, and applies official non-greedy sampling defaults:

```bash
# Option A — Already have Qwen4-35B-A3B locally in BF16, FP8, INT8, AWQ, 4-bit, or FP8-KV?
# Zero weight redownload: applies matching shared-KV projections in memory; stop anytime to restore original weights
solokv serve /path/to/your/local/Qwen4-35B-A3B --mtp

# Option B — Pull 1:1 co-calibrated Official Native Models for RTX 30 / 40 / 50, A100, L4, H100 & Blackwell:
solokv serve Qwen4-35B-A3B-SoloKV-INT4               # 24 GB / 32 GB single GPU · 20x auto-matched
solokv serve Qwen4-35B-A3B-SoloKV-FP8 --mtp          # 48 GB+ workstation GPU · 10x + Native MTP

# 8 GB – 16 GB GPU + System RAM Hybrid Inference · auto-enables CPU weight offload on 8–18 GB GPUs:
solokv serve Qwen4-35B-A3B-SoloKV-INT4 --max-len 65536

# Stream chat in a second terminal anytime at zero extra VRAM:
solokv chat

# Tip: switch tiers anytime via --tier 10x | 20x | 40x | 5x
```

- **Automatic Prefix Caching**: Enabled by default across all tiers with native-equivalent hit rates, reaching 99.3% revisit hit rate across 8 × 48K concurrent coding sessions on a single 32 GB GPU and cutting response latency from 5.62 s to 0.22 s.
- **Official Sampling Defaults, Fully Adjustable**: Uses official Qwen4 Thinking sampling values — temperature 1.0, top_p 0.95, and top_k 20 — when client requests omit sampling fields, while remaining freely adjustable in any client UI or via --temperature, --top-p, and --top-k.
- **Native MTP Guidance**: Passing --mtp accelerates interactive 1–8 stream chat and coding-agent decode by 40%–85% on 24 GB+ GPUs; omit --mtp for 16+ high-concurrency batching or 8–16 GB memory-constrained setups.

### 3. Adapt Custom Fine-Tunes & New Models

Use the standalone PyTorch and Triton library to extract and verify shared-KV subspace weights for custom checkpoints or new architectures without vLLM:

```bash
# Extract & calibrate 5x / 10x / 20x / 40x shared-KV .safetensors weights from a frozen model
# Pass --corpus-jsonl your_texts.jsonl with diverse samples for optimal calibration alignment
solokv fit /path/to/your-model -o ./solokv_caches --calibrate --export-extreme

# Verify autoregressive PPL, stepwise KL drift, Top-1 / Top-5 overlap, and passkey retrieval
solokv bench /path/to/your-model --cache-dir ./solokv_caches
```

### 4. Local Agent & Client Integration

The local server exposes OpenAI /v1/chat/completions with automatic reasoning folding and tool calling alongside Anthropic /v1/messages on http://127.0.0.1:8000. Run **solokv connect** to print ready-to-copy client snippets:

- **Desktop Clients · Cherry Studio, Open WebUI, Chatbox**: Select OpenAI Compatible provider, set Base URL to http://127.0.0.1:8000/v1, and set API Key to solokv.
- **Coding Agents · Claude Code, Cursor, Cline, OpenCode**:
  ```bash
  # Linux / macOS
  ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=solokv claude

  # Windows PowerShell
  $env:ANTHROPIC_BASE_URL="http://127.0.0.1:8000"; $env:ANTHROPIC_API_KEY="solokv"; claude
  ```

---

## Flagship Release · Qwen4-35B-A3B

On Qwen4-35B-A3B, SoloKV merges all 10 attention KV caches into one shared KV cache. Both standalone SoloKV-Caches subspace weights and 1:1 co-calibrated native checkpoints are hosted on Hugging Face and ModelScope.

| Repository | Base Weights | Size | Recommended Setup | Default Tier | Links |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Qwen4-35B-A3B-SoloKV-Caches** | Any same-lineage Qwen4-35B-A3B | 226 MB · ~65 MB/tier | Zero-download load onto local BF16, FP8, INT8, 4-bit, or FP8-KV weights | 10× / 20× | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches) |
| **Qwen4-35B-A3B-SoloKV-INT4** | Qwen4-35B-A3B 4-bit AWQ | 35.3 GiB | 24–32 GB single consumer GPU, or 8–16 GB GPU + RAM hybrid | 20× INT4 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-INT4) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4) |
| **Qwen4-35B-A3B-SoloKV-FP8** | Official Qwen4-35B-A3B-FP8 | 56.3 GiB | 36–48 GB+ with host-RAM PLE, or 80 GB+ full VRAM | 10× FP8 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-FP8) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8) |
| **Qwen4-35B-A3B-SoloKV-BF16** | Official Qwen4-35B-A3B BF16 | 106.1 GiB | 80 GB+ workstation or server GPU | 10× FP8 | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-BF16) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-BF16) |

- **In-Place Subspace Loading · SoloKV-Caches**: Checkpoints quantized from the same pretrained base share the attention activation subspace. SoloKV intercepts pre-cache attention activations right after qkv_proj and replaces per-layer KV storage directly, working out of the box on existing local BF16, FP8, INT8, AWQ / GPTQ 4-bit, and pre-quantized FP8-KV checkpoints without modifying files on disk.
- **Co-Calibrated Native Checkpoints · SoloKV-INT4, FP8 & BF16**: Recommended for fresh downloads, pairing base weights and four pre-calibrated shared-KV tiers matched to the exact same weight distribution.

---

## Benchmarks

Evaluated on Qwen4-35B-A3B with frozen base weights under vLLM 0.36.0. Complete measurement protocols and per-batch breakdowns across B=1..64 are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 1. Consumer GPU Capacity & Cross-Generation Footprint

Unlike Blackwell-only NVFP4 KV caching, which still consumes about 8.0 GB at 1M tokens, SoloKV compresses 1M-token KV storage down to **1.15 GB at 20× and 0.56 GB at 40×** across NVIDIA Ampere RTX 30 and A100, Ada RTX 40 and L4, Hopper H100, and Blackwell RTX 50 and B200 GPUs:

| Hardware / Scale | Standard 10-Layer KV | SoloKV Shared KV | Practical Impact |
| :--- | :---: | :---: | :--- |
| **1M-Token KV Footprint** | 20.00 GB · ~8.0 GB NVFP4 | **1.15 GB at 20× · 0.56 GB at 40×** | **7×–14× smaller than NVFP4 across RTX 30 / 40 / 50+** |
| **24 GiB GPU** · RTX 3090 / 4090 | 40K max · OOM at 64K+ | **167K – 398K token pool** | **Unlocks 166K – 256K+ context on a single 24 GB GPU** |
| **32 GiB GPU** · RTX 5090 | 0.42M · 1 × 256K stream | **3.81M – 5.71M token pool** | **14–16 × 256K concurrent streams · 8 × 48K agent sessions cached** |

### 2. Retrieval, Distribution Fidelity & Serving Throughput · Qwen/Qwen4-35B-A3B-FP8

| Metric | Official 10-Layer KV | SoloKV-FP8 · 10× | SoloKV-INT4 · 20× |
| :--- | :---: | :---: | :---: |
| **8K–256K Multi-Distractor NIAH · 25 Cells** | 100% · 25/25 | **100% · 25/25** | **100% · 25/25** |
| **Autoregressive Perplexity** | 3.08 | **3.02** | **3.05** |
| **Top-5 Token Overlap / Stepwise KL Drift** | — | **99.2% / 0.027** | **99.5% / 0.029** |
| **Long-Context Prefill · 64K** | 27.4K tok/s | **27.8K tok/s** | **28.2K tok/s** |
| **Paged Batch Decode Throughput · B=32** | 1,427 tok/s | **1,475 tok/s** | **1,474 tok/s** |

Interactive single-stream generation with native MTP reaches 213–224 tok/s, and automatic prefix caching maintains native-level hit rates out of the box.

<details>
<summary><strong>Storage layout &amp; four-tier fidelity breakdown</strong></summary>

<br>

Nominal 5×, 10×, 20×, and 40× tiers correspond to 16-bit, 8-bit, 4-bit, and half-width 4-bit shared KV representations. Exact per-token byte counts include group-64 quantization scales and higher-precision rotary position channels:

| Tier | Tier Class | Raw Row Size | Resident KV at 128K | Resident KV at 1M | Autoregressive PPL | Top-1 Agreement | Top-5 Overlap | Stepwise KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard 10-Layer KV | 1× | 20,480 B | 2.50 GB | 20.00 GB | 3.0807 | — | — | — |
| **SoloKV-BF16** | 5× | 4,096 B | 512 MB | 4.00 GB | 3.0573 | 93.6% | 99.3% | 0.0247 |
| **SoloKV-FP8** | 10× | 2,242 B | 280 MB | 2.19 GB | 3.0202 | 93.2% | 99.2% | 0.0273 |
| **SoloKV-INT4** | 20× | 1,180 B | 148 MB | 1.15 GB | 3.0548 | 93.0% | 99.5% | 0.0292 |
| **SoloKV-Extreme** | 40× | 576 B | 72 MB | 0.56 GB | 3.0845 | 91.9% | 98.9% | 0.0369 |

</details>

---

## Supported Architectures & Contributing

Single-slot cross-layer shared KV caching is naturally suited to modern hybrid architectures that interleave linear, recurrent, or sparse layers with global attention across dense and MoE backbones, while solokv fit also supports subspace extraction on standard full-attention transformers:

| Architecture Family | Representative Models | Offline Extraction | Paged High-Speed Runtime |
| :--- | :--- | :---: | :---: |
| **Hybrid Interleaved · Flagship** | Qwen4-35B-A3B | Official calibrated weights released | vLLM 0.36+ Dual-Path + MTP |
| **Hybrid Linear & GQA Attention** | Qwen4 series, Qwen3-Next, Kimi Linear, MiniMax, Nemotron-H, Jamba | Supported via solokv fit | PyTorch / Triton · Community vLLM PRs welcome |
| **Sparse & Latent Hybrid Attention** | GLM-5 series, DeepSeek series | Open for latent-adapter PRs | Community runtime PRs welcome |
| **Standard Full-Attention** | Llama, Mistral, Gemma, Qwen3 dense | Supported · Multi-slot extensible | PyTorch / Triton Reference |

Pull requests and Issues are welcome for new calibrated model adaptations, latent and grouped multi-slot extensions, and runtime integrations across vLLM, SGLang, and llama.cpp. More official co-calibrated native models are in active preparation.

### Enterprise & Multi-GPU Deployment

For multi-GPU tensor-parallel TP=2/4/8 cluster deployment, production vLLM or SGLang paged-kernel adaptation onto custom fine-tuned models, and hardware-specific inference optimization, contact [solokv.ai@outlook.com](mailto:solokv.ai@outlook.com).

---

## Citation

If SoloKV is helpful in your research or engineering workflows, please consider citing our paper:

```bibtex
@misc{delos2027,
  title  = {DELOS: Depth-Independent KV Caching for Pretrained Language Models},
  author = {The DELOS and SoloKV Authors},
  year   = {2027},
  doi    = {10.5281/zenodo.PENDING},
  url    = {https://doi.org/10.5281/zenodo.PENDING},
  note   = {Zenodo Preprint}
}
```

## License

SoloKV is licensed under the [Apache License 2.0](LICENSE). Please retain the attribution notice in [NOTICE](NOTICE) when redistributing source code, kernels, or calibrated shared-KV projection artifacts. Upstream model notices are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
