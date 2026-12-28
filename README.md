<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-lockup-dark.svg">
  <img alt="SoloKV" src="docs/media/solokv-lockup-light.svg" width="340">
</picture>

<p><strong>Official cross-layer shared KV caching framework &amp; runtime for pretrained language models</strong></p>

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

**SoloKV** is the official open-source engineering framework and inference runtime for ***DELOS: Depth-Independent KV Caching for Pretrained Language Models***, `DOI: 10.5281/zenodo.PENDING`. Without modifying base model weights, SoloKV extracts compact `.safetensors` subspace projections from frozen pretrained checkpoints and collapses multi-layer attention KV caches into a single shared KV cache at inference time.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-overview-dark.svg">
  <img alt="SoloKV Capacity and Fidelity Overview" src="docs/media/solokv-overview-light.svg" width="100%">
</picture>
</div>

SoloKV is built as a general modular toolkit:

- **General Offline Shared-KV Extraction · `solokv fit`**: Extracts and calibrates four shared-KV `.safetensors` tiers (`SoloKV-BF16` · `5×`, `SoloKV-FP8` · `10×`, `SoloKV-INT4` · `20×`, and `SoloKV-Extreme` · `40×`) from frozen pretrained checkpoints in ~2 minutes without touching backbone parameters.
- **Zero-Risk Reversible Mounting**: Mount a compact projection pack (`~35–65 MB` per tier) onto existing local weights on demand, or omit `--cache` to restore the unmodified per-layer baseline immediately with zero duplicate model storage on disk.
- **Paged `vLLM` Backend with Dual-Path Prefill & Native `MTP`**: Integrates with `vLLM >= 0.36` via standard Python entry points with zero custom C++ compilation, combining `HD=256` Online-Softmax Flash-QSA prefill, matrix-absorbed decode, automatic prefix caching, structured reasoning and tool-call parsing, and Multi-Token Prediction across NVIDIA Ampere, Ada, Hopper, and Blackwell GPUs.
- **PyTorch / Triton Reference Runtime**: Standalone `mount_solokv` and `solokv bench` interfaces for offline calibration, autoregressive fidelity verification, and rapid adaptation to new model families.

---

## News

- **`[2027-01]` Flagship Adaptation · `Qwen4-35B-A3B`**: Released pre-calibrated `~65 MB` zero-download projection packs and `vLLM >= 0.36` Dual-Path + `MTP` serving. Shrinks `1M`-token KV cache from `20.0 GB` (`~8.0 GB` on Blackwell-only `NVFP4`) down to **`1.15 GB` (`20×`) – `0.56 GB` (`40×`)** across `RTX 30 / 40 / 50`, `A100`, `L4`, `H100`, and `Blackwell`, unlocking `256K+` context on a single `24 GB` GPU and `16 × 256K` concurrent streams on `32 GB`.
- **`[2027-01]` Paper & General Toolkit · `DELOS` & `SoloKV v0.2`**: Released the `DELOS` preprint alongside the general `solokv fit` / `solokv bench` frozen-backbone extraction and calibration pipeline.

---

## Quick Start

### 1. Install · Linux & Windows

```bash
# Linux or Windows WSL2: 1-line install from PyPI (with official vLLM >= 0.36 and ModelScope support)
pip install "solokv[vllm,modelscope]"
# Or install the latest main branch directly from GitHub:
# pip install "solokv[vllm,modelscope] @ git+https://github.com/Alexios-M/SoloKV.git"

# Windows PowerShell options (SoloKV is 100% pure Python + Triton with zero C++ compilation):
#   1) Native Windows : install a prebuilt wheel from SystemPanic/vllm-windows, then `pip install --no-deps solokv`
#   2) WSL2 Bridge    : install once in WSL2 above; running `solokv serve E:\models\...` in PowerShell bridges to WSL2 automatically
#   3) Official Docker: git clone https://github.com/Alexios-M/SoloKV.git && cd SoloKV && docker build -t solokv .
```

### 2. Pick Your Setup — Serve in One Command

`solokv serve` automatically selects the `vLLM` paged backend, matches `10×` (`fp8`) or `20×` (`int4`) to your checkpoint, enables automatic prefix caching, registers structured reasoning and tool-call parsers when available, and sets official non-greedy default sampling:

```bash
# Option A — Already have Qwen4-35B-A3B locally? (BF16 / FP8 / INT8 / AWQ / 4-bit / FP8-KV)
# Zero weight redownload: auto-mounts the ~65 MB shared-KV pack in memory; stop anytime to restore original weights
solokv serve /path/to/your/local/Qwen4-35B-A3B --mtp

# Option B — Fresh download of 1:1 co-calibrated Official Native Models (RTX 30 / 40 / 50, A100, L4, H100 & Blackwell):
solokv serve Qwen4-35B-A3B-SoloKV-INT4               # 24 GB / 32 GB single GPU (20x auto-matched)
solokv serve Qwen4-35B-A3B-SoloKV-FP8 --mtp          # 48 GB+ / Workstation GPU (10x + Native MTP)

# 8 GB – 16 GB GPU + System RAM Hybrid Inference (auto-enables CPU weight offload on 8–18 GB GPUs):
solokv serve Qwen4-35B-A3B-SoloKV-INT4 --max-len 65536

# Open a second terminal anytime to stream chat with the running server at 0 extra VRAM:
solokv chat

# Tip: Override tier anytime via --tier 10x | 20x | 40x | 5x
#      24 GB desktop GPU driving a monitor: add --gpu-util 0.94 --cpu-offload-gb 2
```

- **Automatic Prefix Caching**: Enabled by default across all tiers with native-equivalent hit rates (`99.3%` revisit hit rate across `8 × 48K` concurrent coding sessions on a single `32 GB` GPU, cutting response latency from `5.62 s` to `0.22 s`).
- **Official Sampling Defaults, Fully Adjustable**: Uses official `Qwen4` Thinking recommendations (`temperature=1.0, top_p=0.95, top_k=20`) as a server fallback when client fields are omitted, while remaining 100% adjustable per request in any client UI or at launch via `--temperature`, `--top-p`, and `--top-k`.
- **Native `--mtp` Guidance**: Accelerates interactive `1–8` stream chat and coding-agent decode by `40%–85%` on `>= 24 GB` GPUs; leave off for `16+` high-concurrency batching or `12–16 GB` memory-constrained setups.

### 3. General Offline Extraction for Custom & New Models

Use the standalone PyTorch / Triton toolkit to extract and verify shared-KV projection packs for custom checkpoints or new architectures without `vLLM`:

```bash
# Extract & calibrate 5x / 10x / 20x / 40x shared-KV .safetensors packs from a frozen model
# Pass --corpus-jsonl your_texts.jsonl with diverse samples for optimal calibration alignment
solokv fit /path/to/your-model -o ./solokv_caches --calibrate --export-extreme

# Evaluate autoregressive PPL, stepwise KL drift, Top-1 / Top-5 overlap, and passkey retrieval
solokv bench /path/to/your-model --cache-dir ./solokv_caches
```

### 4. Client & Agent Integration

`solokv serve` exposes OpenAI `/v1/chat/completions` (with automatic reasoning folding and `tool_calls` support) and Anthropic `/v1/messages` on `http://127.0.0.1:8000`. Run `solokv connect` to print ready-to-copy snippets:

- **Desktop Clients · `Cherry Studio`, `Open WebUI`, `Chatbox`**: Provider `OpenAI Compatible`, Base URL `http://127.0.0.1:8000/v1`, API Key `solokv`.
- **Coding Agents · `Claude Code`, `Cursor`, `OpenCode`**:
  ```bash
  # Linux / macOS
  ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=solokv claude

  # Windows PowerShell
  $env:ANTHROPIC_BASE_URL="http://127.0.0.1:8000"; $env:ANTHROPIC_API_KEY="solokv"; claude
  ```

---

## Flagship Release · `Qwen4-35B-A3B`

On `Qwen4-35B-A3B`, SoloKV merges all 10 attention KV caches into one shared KV cache. Both the lightweight `SoloKV-Caches` pack and co-calibrated full checkpoints are hosted on Hugging Face and ModelScope.

| Repository | Base Weights | Download | Recommended Use | Default Tier | Links |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **`Qwen4-35B-A3B-SoloKV-Caches`** | Any same-lineage `Qwen4-35B-A3B` | `226 MB` · `~65 MB`/tier | Zero-download mount on local `BF16`, `FP8`, `INT8`, `4-bit`, or `FP8-KV` weights | `10×` / `20×` | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches) |
| **`Qwen4-35B-A3B-SoloKV-INT4`** | `Qwen4-35B-A3B` `4-bit` | `35.3 GiB` | `24–32 GB` single consumer GPU | `int4` · `20×` | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-INT4) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4) |
| **`Qwen4-35B-A3B-SoloKV-FP8`** | Official `Qwen4-35B-A3B-FP8` | `56.3 GiB` | `36–48 GB+` with host-RAM PLE, or `80 GB+` all-GPU | `fp8` · `10×` | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-FP8) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8) |
| **`Qwen4-35B-A3B-SoloKV-BF16`** | Official `Qwen4-35B-A3B` `BF16` | `106.1 GiB` | `80 GB+` single workstation GPU | `fp8` · `10×` | [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-BF16) · [MS](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-BF16) |

- **Zero-Cost Mount (`SoloKV-Caches`)**: Checkpoints quantized from the same pretrained base without destructive fine-tuning share the attention activation subspace. SoloKV intercepts pre-cache attention activations right after `qkv_proj` and replaces per-layer KV storage directly, so `SoloKV-Caches` works out of the box on existing local `BF16`, `FP8`, `INT8`, `AWQ / GPTQ 4-bit`, and pre-quantized `FP8-KV` models without touching local files.
- **Co-Calibrated Full Repositories (`SoloKV-INT4 / FP8 / BF16`)**: Recommended for fresh downloads, pairing base weights and four `solokv_caches/` tiers calibrated on the exact same weight distribution.

---

## Benchmarks

Evaluated on `Qwen4-35B-A3B` with frozen base weights under `vLLM 0.36.0`. Complete measurement protocols and per-batch breakdowns (`B=1..64`) are documented in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### 1. Consumer GPU Capacity & Cross-Generation Footprint

Unlike hardware-locked `NVFP4` KV caching (`~8.0 GB` at `1M` tokens, restricted to Blackwell GPUs), SoloKV compresses `1M`-token KV storage down to **`1.15 GB` (`20×`) – `0.56 GB` (`40×`)** across NVIDIA Ampere (`RTX 30` / `A100`), Ada (`RTX 40` / `L4`), Hopper (`H100`), and Blackwell (`RTX 50` / `B200`):

| Hardware / Scale | Standard 10-Layer KV | SoloKV Shared KV | Practical Impact |
| :--- | :---: | :---: | :--- |
| **`1M`-Token KV Footprint** | `20.00 GB` (`~8.0 GB` Blackwell `NVFP4`) | **`1.15 GB` (`20×`) · `0.56 GB` (`40×`)** | **`7×–14×` smaller than `NVFP4`, runs on `RTX 30 / 40 / 50+`** |
| **`24 GiB` GPU** · RTX 3090 / 4090 | `40K tok` max (`OOM` at `64K+`) | **`167K – 398K tok`** | **Unlocks `166K – 256K+` context on a single 24 GB GPU** |
| **`32 GiB` GPU** · RTX 5090 | `0.42M tok` (`1 × 256K` stream) | **`3.81M – 5.71M tok`** | **`14–16 × 256K` concurrent streams · `8 × 48K` agent sessions cached** |

### 2. Retrieval, Distribution Fidelity & Serving Throughput · `Qwen/Qwen4-35B-A3B-FP8`

| Metric | Official 10-Layer KV | `SoloKV-FP8` · `10×` | `SoloKV-INT4` · `20×` |
| :--- | :---: | :---: | :---: |
| **`8K–256K` Multi-Distractor NIAH · `25` Cells** | `100% · 25/25` | **`100% · 25/25`** | **`100% · 25/25`** |
| **Autoregressive Perplexity** | `3.08` | **`3.02`** | **`3.05`** |
| **Top-5 Token Overlap / Stepwise KL Drift** | — | **`99.2%` / `0.027`** | **`99.5%` / `0.029`** |
| **Long-Context Prefill · `64K`** | `27.4K tok/s` | **`27.8K tok/s`** | **`28.2K tok/s`** |
| **Paged Batch Decode Throughput · `B=32`** | `1,427 tok/s` | **`1,475 tok/s`** | **`1,474 tok/s`** |

Interactive single-stream generation with native `MTP` reaches `213–224 tok/s`, and automatic prefix caching maintains native-level hit rates out of the box.

<details>
<summary><strong>Storage layout &amp; four-tier fidelity breakdown</strong></summary>

<br>

Nominal `5×`, `10×`, `20×`, and `40×` tiers correspond to `16-bit`, `8-bit`, `4-bit`, and half-width `4-bit` shared KV representations. Exact per-token byte counts include group-64 quantization scales and higher-precision rotary position channels:

| Tier | Tier Class | Raw Row Size | Resident KV at 128K | Resident KV at 1M | Autoregressive PPL | Top-1 Agreement | Top-5 Overlap | Stepwise KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard 10-Layer KV | `1×` | `20,480 B` | `2.50 GB` | `20.00 GB` | `3.0807` | — | — | — |
| `SoloKV-BF16` | `5×` | `4,096 B` | `512 MB` | `4.00 GB` | `3.0573` | `93.6%` | `99.3%` | `0.0247` |
| `SoloKV-FP8` | `10×` | `2,242 B` | `280 MB` | `2.19 GB` | `3.0202` | `93.2%` | `99.2%` | `0.0273` |
| `SoloKV-INT4` | `20×` | `1,180 B` | `148 MB` | `1.15 GB` | `3.0548` | `93.0%` | `99.5%` | `0.0292` |
| `SoloKV-Extreme` | `40×` | `576 B` | `72 MB` | `0.56 GB` | `3.0845` | `91.9%` | `98.9%` | `0.0369` |

</details>

---

## Supported Architectures & Contributing

Single-slot cross-layer shared KV caching (`10×–40×`) is especially suited to modern **hybrid architectures that interleave linear or recurrent layers with full or sparse attention** across both dense and MoE backbones, while `solokv fit` also supports general subspace extraction on standard transformers:

| Architecture Family | Representative Models | Offline Extraction (`solokv fit`) | Paged High-Speed Runtime |
| :--- | :--- | :---: | :---: |
| **Hybrid Interleaved · Flagship** | `Qwen4-35B-A3B` | Pre-calibrated packs released | `vLLM >= 0.36` Dual-Path + `MTP` |
| **Hybrid Interleaved · General** | `Qwen4` series, `Qwen3-Next`, `Kimi Linear`, `Nemotron-H`, `MiniMax`, `Jamba` | Supported (`solokv fit --calibrate`) | PyTorch / Triton · Community `vLLM` PRs welcome |
| **Standard Full-Attention** | `Qwen`, `Llama`, `GLM`, `Mistral` derivatives | Supported (grouped shared-KV extensible) | PyTorch / Triton Reference |

Pull requests and Issues are welcome for new pre-calibrated `.safetensors` projection packs, grouped multi-slot extensions for deep full-attention models, and runtime integrations across `vLLM`, `SGLang`, and `llama.cpp`.

### Enterprise & Multi-GPU Deployment

For multi-GPU tensor-parallel (`TP=2/4/8`) cluster deployment, production `vLLM` / `SGLang` paged-kernel adaptation onto custom fine-tuned or enterprise models, and hardware-specific inference optimization, contact [`solokv.ai@outlook.com`](mailto:solokv.ai@outlook.com).

---

## Citation

If you find SoloKV useful in your research or applications, please consider citing our paper:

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

SoloKV is licensed under the [Apache License 2.0](LICENSE). Please retain the attribution notice in [`NOTICE`](NOTICE) when redistributing source code, kernels, or calibrated shared-KV projection artifacts. Upstream model notices are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
