<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-lockup-dark.svg">
  <img alt="SoloKV" src="docs/media/solokv-lockup-light.svg" width="340">
</picture>

<p><strong>面向预训练大语言模型的通用跨层单槽共享 KV 缓存库与推理运行时</strong></p>

<p>
  <a href="#项目概览">项目概览</a> ·
  <a href="#最新动态">最新动态</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#官方成品模型仓库">成品模型</a> ·
  <a href="#实测数据">实测数据</a> ·
  <a href="#社区生态与硬件实测">社区生态</a> ·
  <a href="#架构支持与社区贡献">架构支持</a> ·
  <a href="#社区贡献者">社区贡献者</a> ·
  <a href="#引用说明">引用说明</a>
</p>

<p>
  <a href="https://doi.org/10.5281/zenodo.25897010"><img src="https://img.shields.io/badge/Paper-Preprint-1f2937?style=flat-square" alt="Paper"></a>
  <a href="https://modelscope.cn/profile/MyagentGPT"><img src="https://img.shields.io/badge/ModelScope-MyagentGPT-4f46e5?style=flat-square" alt="ModelScope"></a>
  <a href="https://huggingface.co/solokv"><img src="https://img.shields.io/badge/Hugging%20Face-solokv-f59e0b?style=flat-square" alt="Hugging Face"></a>
  <a href="https://github.com/vllm-project/vllm"><img src="https://img.shields.io/badge/vLLM-%E2%89%A5%200.36-2563eb?style=flat-square" alt="vLLM"></a>
  <a href="integrations/llama.cpp/README.md"><img src="https://img.shields.io/badge/llama.cpp%20%2F%20GGUF-CUDA%20%26%20Vulkan-16a34a?style=flat-square" alt="llama.cpp / GGUF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square" alt="License"></a>
  <a href="https://ifdian.net/a/1024M"><img src="https://img.shields.io/badge/%E7%88%B1%E5%8F%91%E7%94%B5-1024M-946ce6?style=flat-square" alt="爱发电"></a>
</p>

<p><a href="README.md">English</a> · <strong>简体中文</strong></p>

</div>

---

## 项目概览

在本地或单卡服务器上用 `Qwen4-35B-A3B`、`Qwen3.8-Flash-Next`（`125B-A5B`）跑长上下文编程 Agent 与多会话并发时，真正先把显卡撑爆的往往不是模型权重，而是 **KV 缓存**：每一层注意力都要各自独立存一份全历史 K/V（1M 上下文高达 `20–24 GB`），直接挤占 MoE 专家常驻显存，导致 8–32 GB 消费级显卡早早爆显存（OOM）或被迫频繁走 PCIe 换页掉速。

**SoloKV** 是论文 [***SoloKV: Depth-Independent KV Caching for Pretrained Language Models***](https://doi.org/10.5281/zenodo.25897010)（[DOI: 10.5281/zenodo.25897010](https://doi.org/10.5281/zenodo.25897010)）的官方开源深度无关 KV 缓存库与推理运行时。不同于逐层独立做低比特量化或重训模型主干，SoloKV 直接在**完全冻结**的原版权重上离线提取带零开销 Hadamard 方差均衡的轻量线性投影（单档仅 `~65–81 MB`，混合架构支持零梯度闭式直转，深层稠密与极限低比特支持冻结主干轻量校准），从第 1 个 Token 起就把全模型注意力 KV 合并进**唯一一份分区 Pre-RoPE 全局共享潜空间缓存**（1M 上下文仅占 **`1.15 GB`（20× INT4）或 `0.56 GB`（40× Extreme）**）——**不改原模型任何权重、零未压缩近期窗口缓冲（`W = 0`）、不做滑动窗口丢弃、100% 保留全部历史上下文**。

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-overview-dark.svg">
  <img alt="SoloKV 单卡容量与检索保真度概览" src="docs/media/solokv-overview-light.svg" width="100%">
</picture>
</div>

本仓库同时提供两大主力生产推理后端与通用提取管线：

- **支持双路径预填充、稀疏续写与原生 MTP 的 `vLLM 0.36+` 零侵入插件**：通过 `vllm.general_plugins` 标准入口自动接入原生 `vllm serve`，无需改源码或重新编译，集成在线 Softmax 冷预填充、**Sparse Union Gather** $O(1)$ 多轮续写预填充（256K 历史续写提速 `20.3×`）、矩阵吸收解码、自动前缀缓存与 `--mtp` 投机解码，通吃 NVIDIA Ampere、Ada、Hopper 与 Blackwell 显卡。
- **原生 `llama.cpp / GGUF` 运行时（提供 CUDA 12.8 与跨厂商 Vulkan 免编译包）**：原生 `ggml` 单槽共享缓存集成（[`integrations/llama.cpp/`](integrations/llama.cpp/README.md)），在 GitHub Releases 直接提供 Windows 与 Linux **CUDA 12.8（`sm_70..120`，通吃 V100 与 RTX 20/30/40/50 系）** 和 **跨厂商 Vulkan（NVIDIA / AMD / Intel Arc）** 免编译可执行包；支持零参数内嵌 `.gguf`、`--solokv-caches` 外挂、`< 8 GB` 显存跑满 `256K`（`-ncmoe 40`）以及跨后端通用的**矩阵吸收潜空间解码**（注意力解码速度达原生多层基线的 `~99%`）。
- **通用离线共享 KV 提取（`solokv fit`）与随时无损复原**：1–5 分钟内即可从冻结权重提取并轻量校准 `5× BF16`、`10–12× FP8`、`20–24× INT4`、`40× Extreme` 四档 `.safetensors` / `.gguf` 投影；删掉外挂目录或设置 `SOLOKV_DISABLE=1` 即可一秒恢复原模型原始状态。
- **PyTorch 与 Triton 参考运行时**：提供 `mount_solokv` 与 `SoloKVEngine` 接口，内置零 `s_buf` 临时显存的 Wave-Aligned Split-KV FlashDecode 与 $O(1)$ 峰值显存分窗续写预填充，便于新架构校准与二次开发。

---

## 最新动态

- **[2027-01] SoloKV v0.4 · `llama.cpp` 矩阵吸收解码、`vLLM` 多轮续写 `20×` 加速与跨厂商 Vulkan 免编译包**：`llama.cpp` 正式落地矩阵吸收潜空间解码（`S <= 16`，兼容单步解码与 MTP 验证）+ 冷启动零开销直通 + 单次融合 GEMM（注意力解码与单微批冷预填充追平至**原生多层速度的 `~99%`**，零额外运行期 Scratch），新增 **Windows 与 Linux Vulkan 跨厂商免编译包**（N 卡 / A 卡 / Intel Arc 开箱即用）及多混合架构接线（`qwen4exp`、`qwen3next` 与混合 GQA）；`vLLM` 插件落地 Sparse Union Gather 将 256K 历史多轮续写提速 **`20.3×`**（恒定 ~13.6 ms $O(1)$ 响应）；Triton 解码核升级在线 Split-KV FlashDecode（彻底清零 `536 MB` `s_buf` 分数缓冲，INT4/Extreme 提速 `1.24×–1.63×`）。
- **[2027-01] SoloKV v0.3 · 新增 `Qwen3.8-Flash-Next`（125B-A5B）与原生 `llama.cpp / GGUF` 支持**：发布原生 `ggml / llama.cpp` 单槽共享缓存补丁（[`integrations/llama.cpp/`](integrations/llama.cpp/README.md)）、零 PyTorch 依赖的 `solokv export-gguf` / `solokv embed-gguf` 命令行工具、统一内存设备（`DGX Spark GB10`）预检支持，以及 `Qwen3.8-Flash-Next`（125B-A5B，12 层全局注意力合并为唯一共享槽：`8K–256K` 大海捞针 `100%`、`GSM8K 93.3%`、`HumanEval 96.9%`、`256K` 注意力 KV 由 `6,168 MiB` 压至 `313.2 MiB`）官方四档权重与原生模型。`Qwen4-35B-A3B` 嵌入式 GGUF 配合 `-ncmoe 40` 可在 **`7.63 GiB`（`< 8 GB`）显存内跑满 `256K` 上下文**。
- **[2026-12] 首发官方原生模型 · Qwen4-35B-A3B**：同步发布独立跨层共享 KV 权重与 SoloKV 官方原生模型，接入 vLLM 0.36+ 双路径与 MTP 高速推理。在 RTX 30 / 40 / 50、A100、L4、H100 及 Blackwell 全系显卡上，将 1M 上下文 KV 显存从 20.00 GB 压至 **1.15 GB（20×）与 0.56 GB（40×）**，单张 24 GB 显卡直接解锁 256K+ 长上下文，单张 32 GB 显卡并发常驻 16 × 256K。
- **[2026-12] 预印本与通用库发布 · SoloKV v0.2**：公开 SoloKV 论文预印本，开源 `solokv fit` 冻结主干离线提取校准管线与标准 `vllm.general_plugins` 自动加载运行时。

---

## 快速开始

### 1. 安装 · Linux 与 Windows

```bash
# Linux 或 Windows WSL2（推荐在 Python >= 3.10 虚拟环境中执行）：
pip install "solokv[vllm,modelscope]"

# Windows 一键安装（PowerShell 中执行，自动配置 WSL2 环境并注册 solokv 命令）：
irm https://raw.githubusercontent.com/Alexios-M/SoloKV/main/install.ps1 | iex

# Docker 容器部署（容器内自动绑定 0.0.0.0:8000）：
git clone https://github.com/Alexios-M/SoloKV.git && cd SoloKV
docker build -t solokv .
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/modelscope:/root/.cache/modelscope solokv MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4
```

### 2. 一行命令启动服务（原生 `vllm serve` 与 `solokv serve` 双入口）

安装 `solokv` 后，**原生 `vllm serve` 会通过 `vllm.general_plugins` 自动发现并激活单槽共享缓存**；使用 `solokv serve` 还会自动检测当前机器的可用显存与内存，动态选择最优显存档位并打印对应的 `vllm serve` 命令：

```bash
# 方式 A — 直接启动 SoloKV 官方原生模型（首次下载推荐，内置四档单槽共享缓存）：
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4          # 24–32 GB 单卡（32 GB+ 可加 --mtp；24 GB 接显示器桌面可加 --offload）
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8 --mtp     # 48 GB+ 工作站显卡 · 10x + 原生 MTP

# 或直接运行标准原生 vLLM 命令（自动激活 SoloKV，零源码侵入）：
VLLM_USE_MODELSCOPE=true vllm serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4 --language-model-only --gpu-memory-utilization 0.95

# 方式 B1 — 已有本地 Qwen4-35B-A3B 权重：放进单份 ~65 MB 投影即改造，删文件即 100% 复原
# 1) 仅下载单份 ~65 MB 投影到 <模型目录>/solokv_caches/（不改原权重与 config.json）：
modelscope download --model MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches solokv_int4.safetensors \
  --local_dir /你的本地模型路径/solokv_caches
# 2) 用 solokv serve 或你原有的 vllm serve 命令直接启动（32 GB+ 可加 --mtp）：
solokv serve /你的本地模型路径                              # 或原生: vllm serve /你的本地模型路径 --language-model-only --gpu-memory-utilization 0.95
# 12 GB – 16 GB 显卡（+ >=48 GB 系统内存，流式卸载部分权重至内存，速度受 PCIe 带宽限制）：
solokv serve /你的本地4bit模型路径 --offload --max-len 65536
# 3) 随时 100% 恢复原模型 — 删除 solokv_caches 目录即可（或临时加 SOLOKV_DISABLE=1）：
rm -rf /你的本地模型路径/solokv_caches

# 方式 B2 — 零改动按需挂接（同样支持已在本地缓存中的魔搭 / HF 仓库 ID，免重下几十 G 权重）：
solokv serve /你的本地模型路径 --caches MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches

# 提示：可随时通过 --tier fp8 | int4 | extreme | bf16 手动指定档位，或加 --dry-run 仅查看显存规划
```

- **权重格式与硬件兼容**：`solokv serve` 原生兼容 `Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next`（`125B-A5B`）的 `.safetensors` 权重（`BF16`、`FP8`、`INT8`、`AWQ`、`GPTQ`、`compressed-tensors`），以及显存 + 系统内存混合卸载（`--offload`）与统一内存设备（`DGX Spark GB10`）自动规划。Windows WSL2 默认仅分配宿主机 50% 内存，运行 35B+ 模型（尤其开启 `--offload` 时）请在 `%UserProfile%\.wslconfig` 中设置 `[wsl2]` → `memory=48GB` 后执行 `wsl --shutdown`。
- **前缀缓存与 `v0.4` 稀疏续写加速**：全档位默认启用自动前缀缓存（32 GB 单卡并发轮询 8 × 48K 会话回访命中率 **99.3%**，延迟由 5.62 秒降至 0.22 秒）；`v0.4` Sparse Union Gather 更使 `256K` 长历史下的多轮追加预填充稳定在恒定 ~13.6 ms（$O(1)$ 复杂度）。
- **原生 `--mtp` 使用建议**：多 Token 投机解码在 1–8 路交互对话与编程 Agent 场景下可提速 40%–85%（约增加 2.1 GiB 草稿层显存；32 GB+ 显卡推荐开启，在 24 GB 紧张显存或 `--offload` 模式下 `solokv serve` 会自动关闭以防 OOM）。

### 3. 原生 `llama.cpp / GGUF` 启动（Windows & Linux 免编译 CUDA 12.8 / Vulkan）

直接从 [**GitHub Releases**](https://github.com/Alexios-M/SoloKV/releases) 下载预编译好的 **`CUDA 12.8`**（NVIDIA V100、RTX 20/30/40/50 全系显卡）或 **`Vulkan`**（AMD A 卡、Intel Arc 独显/核显、NVIDIA 通用）压缩包解压即用，无需安装 Python、WSL2 或自行编译 C++（手动源码编译说明见 [`integrations/llama.cpp/`](integrations/llama.cpp/README.md)）：

```bash
# Qwen4-35B-A3B 内嵌 GGUF — 配合 -ncmoe 40 在 < 8 GB 显存内跑满 256K 上下文（24 GB+ 显卡去掉 -ncmoe 全卡运行）：
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-SoloKV-INT4-00001-of-00002.gguf -c 262144 -ngl 99 -ncmoe 40 --port 8000

# Qwen3.8-Flash-Next (125B-A5B) 内嵌 GGUF — 256K 注意力 KV 从 6,168 MiB 压至 313.2 MiB (19.7x)，零额外参数：
llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS-SoloKV-INT4-00001-of-00004.gguf -c 262144 -ngl 99 -ncmoe 34 --port 8000

# 或在本地已有的原版 Unsloth / 社区 .gguf 上无损外挂一份 ~33–81 MB 的 .gguf 投影文件：
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --solokv-caches solokv_int4.gguf -c 262144 -ngl 99 --port 8000
```

### 4. 适配自定义微调权重与其他架构

```bash
pip install "solokv[fit]"

# 从任意冻结模型离线提取并轻量校准 5x / 10x / 20x / 40x 四档 .safetensors 共享 KV 权重
# （非官方预发布架构亦已开放适配，命令会自动打印一行 [SoloKV Warning] 风险提示）
solokv fit /path/to/your-model -o ./solokv_caches --calibrate --export-extreme

# 可选：无需安装 PyTorch 即可导出 .gguf 外挂文件，或直接内嵌进本地 .gguf 模型
solokv export-gguf ./solokv_caches -o ./caches_gguf
solokv embed-gguf base_model.gguf ./caches_gguf/solokv_int4.gguf -o base_model-SoloKV-INT4.gguf
```

### 5. 本地 Agent 与桌面客户端接入

服务默认在 `http://127.0.0.1:8000/v1` 暴露标准 OpenAI 兼容接口，可直接接入任意本地客户端与编程 Agent：

- **桌面客户端（Cherry Studio、Open WebUI、Chatbox）**：接口类型选择 `OpenAI 兼容`，Base URL 填 `http://127.0.0.1:8000/v1`，API Key 填 `solokv`。
- **本地编程 Agent（OpenCode、Cline、Roo Code、Cursor）**：在模型提供商中选择 `OpenAI Compatible`，填入 `http://127.0.0.1:8000/v1` 与模型 ID 即可直接使用。

---

## 官方成品模型仓库

SoloKV 将 `Qwen4-35B-A3B` 的全部 10 层注意力与 `Qwen3.8-Flash-Next`（`125B-A5B`）的全部 12 层注意力归并进唯一一份共享 KV 缓存槽。独立共享投影权重与 SoloKV 官方原生模型均已同步托管至魔搭社区与 Hugging Face。

| 仓库名称 | 主干权重 | 下载体积 | 推荐部署环境 | 默认档位 | 仓库地址 |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **`Qwen4-35B-A3B-SoloKV-Caches`** | 任意同源 Qwen4-35B-A3B | 单档 ~65 MB（.safetensors + .gguf） | 免重下挂载至本地 BF16、FP8、INT8、4-bit、带 KV 量化或 GGUF 权重 | 10× / 20× | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches) |
| **`Qwen4-35B-A3B-SoloKV-INT4`** | Qwen4-35B-A3B 4-bit AWQ | 35.3 GiB | 24–32 GB 单张消费级显卡（或 12–16 GB 显卡 + >=48 GB 内存混合卸载） | 20× INT4 | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-INT4) |
| **`Qwen4-35B-A3B-SoloKV-FP8`** | `Qwen/Qwen4-35B-A3B-FP8` | 56.3 GiB | 36–48 GB+ 内存卸载 PLE，或 80 GB+ 全显存运行 | 10× FP8 | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-FP8) |
| **`Qwen4-35B-A3B-SoloKV-BF16`** | `Qwen/Qwen4-35B-A3B` | 106.1 GiB | 80 GB+ 单卡工作站与服务器 | 10× FP8 | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-BF16) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-BF16) |
| **`Qwen4-35B-A3B-SoloKV-GGUF`** | `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` | 32.8 GiB | `llama.cpp` CUDA & Vulkan · `-ncmoe 40` 可在 **`< 8 GB` 显存内跑满 `256K`**，或 24 GB+ 全卡运行 | 20× INT4（内嵌） | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-GGUF) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-GGUF) |
| **`Qwen3.8-Flash-Next-SoloKV-Caches`** | 任意同源 `Qwen3.8-Flash-Next`（125B-A5B） | 单档 ~81 MB（.safetensors + .gguf） | 免重下挂载至本地 FP8 / BF16 / GGUF（12 层全局注意力合并为 1 槽） | 12× / 24× | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-Caches) · [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-Caches) |
| **`Qwen3.8-Flash-Next-SoloKV-GGUF`** | `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-IQ4_XS` | 87.3 GiB | `llama.cpp` CUDA & Vulkan · `256K` KV `6,168 MiB → 313.2 MiB`（`19.7×`），零参数直启 | 24× INT4（内嵌） | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-GGUF) · [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-GGUF) |
| **`Qwen3.8-Flash-Next-SoloKV-FP8`** | `Qwen/Qwen3.8-Flash-Next-FP8` | 172.8 GiB | `vLLM 0.36+` · 大显存环境（内存卸载 PLE），或显卡 + 系统内存混合卸载（`--offload`） | 12× FP8 | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen3.8-Flash-Next-SoloKV-FP8) · [HF](https://huggingface.co/solokv/Qwen3.8-Flash-Next-SoloKV-FP8) |

- **原位加载共享权重（`SoloKV-Caches`）**：未经重度微调的同源量化模型共享一致的注意力激活子空间。SoloKV 在 `qkv_proj` 输出后直接接管并替换逐层 KV 缓冲池，无论是 BF16、FP8、INT8、AWQ / GPTQ 4-bit 还是自带 KV 量化的本地模型均可直接叠加生效，不修改原目录任何文件。
- **SoloKV 官方原生模型（`SoloKV-INT4`、`FP8`、`BF16`、`GGUF`）**：推荐首次下载时直接选用，内置调校好的单槽共享投影结构，一行命令开箱即达最佳精度与吞吐（上游模型致谢详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。

---

## 实测数据

以下数据均基于冻结原模型权重的 `Qwen4-35B-A3B` 与 `Qwen3.8-Flash-Next`（`125B-A5B`）在 vLLM 0.36.0 与原生 `llama.cpp`（CUDA & Vulkan）下实测得出；`B=1..64` 全量批大小吞吐与 `v0.4` 核心算子加速明细见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

### 1. 消费级单卡容量与跨代系显存对比

不同于仅限 Blackwell 架构显卡硬件支持的 NVFP4 KV 方案（1M 上下文仍占约 8.0 GB），SoloKV 在 NVIDIA Ampere（RTX 30 / A100）、Ada（RTX 40 / L4）、Hopper（H100）、Blackwell（RTX 50 / B200）及跨厂商 Vulkan 显卡上，将 1M 上下文 KV 显存从 `20.00–24.00 GB` 压至 **1.15 GB（20–24×）与 0.56 GB（40×）**：

| 硬件环境 / 规模 | 原生多层 KV | SoloKV 单槽共享 KV | 实际部署收益 |
| :--- | :---: | :---: | :--- |
| **1M 上下文 KV 显存占用**（`Qwen4` / `Qwen3.8-FN`） | 20.00 – 24.00 GB（NVFP4 约 8.0 GB） | **1.15 GB（20–24×）· 0.56 GB（40×）** | **较 NVFP4 再省 7×–14×，通吃 CUDA 与 Vulkan 全系显卡** |
| **`< 8 GB` 显卡 + 系统内存** · `llama.cpp -ncmoe 40` | 远低于 64K 即显存溢出 | **满 256K 总显存仅 `7.63 GiB`** | **8 GB 显卡跑满 `256K` `Qwen4-35B-A3B`（`18.1 tok/s`）** |
| **24 GiB 显卡** · RTX 3090 / 4090（`vLLM`） | 上限 40K（64K+ 显存溢出） | **167K – 398K Token 池** | **单张 24 GB 显卡直接解锁 166K – 256K+ 长上下文** |
| **32 GiB 显卡** · RTX 5090（`vLLM`） | 0.42M（仅 1 × 256K） | **3.81M – 5.71M Token 池** | **并发常驻 14–16 × 256K · 支持 8 × 48K 多会话缓存** |

### 2. 长文本检索、分布保真度与吞吐表现 · `Qwen/Qwen4-35B-A3B-FP8`

| 评测项目 | 原生 10 层 KV | SoloKV-FP8（10×） | SoloKV-INT4（20×） |
| :--- | :---: | :---: | :---: |
| **8K–256K 多干扰项大海捞针（25 组）** | 100%（25/25） | **100%（25/25）** | **100%（25/25）** |
| **自回归困惑度 PPL** | 3.08 | **3.02** | **3.05** |
| **Top-5 Token 重合率 / 逐步 KL 散度** | — | **99.2% / 0.027** | **99.5% / 0.029** |
| **长文本预填充速度（64K）** | 27.4K tok/s | **27.8K tok/s** | **28.2K tok/s** |
| **分页批处理解码吞吐（`B=32`）** | 1,427 tok/s | **1,475 tok/s** | **1,474 tok/s** |

开启原生 MTP 后单流交互生成速度达 213–224 tok/s，自动前缀缓存命中率与原版保持一致；`v0.4` Sparse Union Gather 更将 `256K` 长历史下的多轮续写预填充提速 **`20.3×`**（Blackwell `sm_120` 上 10 层 QSA 总耗时从 `276.4 ms` 压至 `13.6 ms`）。

### 3. 原生 `llama.cpp / GGUF` 精度与 `v0.4` 矩阵吸收速度 · `Qwen4-35B-A3B` & `Qwen3.8-Flash-Next (125B)`

| 模型与配置 | WikiText-2 PPL | GSM8K | HumanEval | 8K–256K 大海捞针 | 256K 注意力 KV 体积 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B`（`UD-Q4_K_M`）· 原生 10 层基线 | 6.47 | 96.0% | 92.2% | 100%（15/15） | 5,140.0 MiB |
| **`Qwen4-35B-A3B` · `SoloKV-INT4`（20× 内嵌）** | **6.42** | **95.0%** | **93.8%** | **100%（15/15）** | **313.2 MiB（16.4×）** |
| `Qwen3.8-Flash-Next`（`125B`, `UD-IQ4_XS`）· 原生 12 层基线 | 2.93 | 86.7% | 95.3% | 100%（5/5） | 6,168.0 MiB |
| **`Qwen3.8-Flash-Next`（`125B`）· `SoloKV-INT4`（24× 内嵌）** | **3.09** | **93.3%** | **96.9%** | **100%（10/10）** | **313.2 MiB（19.7×）** |

配合 `v0.4` 矩阵吸收潜空间解码（`S <= 16`，只投影 16 个 Query 头而非重建 4,104 个历史 Key，投影计算量缩小 `256×`）与冷启动零开销直通，`llama.cpp` 注意力执行速度已追平至**原生多层基线的 `99.0%`（解码）与 `98.9%`（单微批冷预填充）**，且运行期额外计算缓冲为 `0.00 MiB`。

<details>
<summary><strong>展开查看底层存储布局与四档保真度明细</strong></summary>

<br>

5×、10×、20×、40× 四档分别对应 Qwen4 全部 10 层注意力 KV 的 16-bit、8-bit、4-bit 与半宽 4-bit 单槽共享表示（`20,480 B → 1,180 B / 576 B`，已含分组缩放因子与高精度旋转位置通道）。Qwen4 轻量的 `QSAIndexer` 索引键与 30 层 `GatedDeltaNet` 线性状态缓冲区保持原样，使 32 GiB 单卡端到端 vLLM 混合 Token 池从 `0.42M` 扩容至 `3.81M–5.71M`（`9.1×–13.6×`）。`Top-5 重合率` 指原模型 Top-1 预测 Token 落入 SoloKV Top-5 候选内的命中率：

| 档位 | 压缩档位 | 每 Token 原始字节数 | 128K 常驻体积 | 1M 常驻体积 | 自回归 PPL | Top-1 一致率 | Top-5 重合率 | 逐步 KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原生 10 层 KV | 1× | 20,480 B | 2.50 GB | 20.00 GB | 3.0807 | — | — | — |
| `SoloKV-BF16` | 5× | 4,096 B | 512 MB | 4.00 GB | 3.0573 | 93.6% | 99.3% | 0.0247 |
| `SoloKV-FP8` | 10× | 2,242 B | 280 MB | 2.19 GB | 3.0202 | 93.2% | 99.2% | 0.0273 |
| `SoloKV-INT4` | 20× | 1,180 B | 148 MB | 1.15 GB | 3.0548 | 93.0% | 99.5% | 0.0292 |
| `SoloKV-Extreme` | 40× | 576 B | 72 MB | 0.56 GB | 3.0845 | 91.9% | 98.9% | 0.0369 |

</details>

---

## 社区生态与硬件实测

SoloKV 将跨层共享 `.safetensors` 投影权重与具体推理引擎解耦，第三方 C++/CUDA 引擎可直接接入同一套预校准投影权重：

### 官方原生运行时
- **vLLM 0.36+（`vllm.general_plugins`）**：零源码侵入分页双路径预填充、$O(1)$ Sparse Union Gather 多轮续写加速、矩阵吸收解码、自动前缀缓存、显存/内存/统一内存（`DGX Spark GB10`）自动卸载规划及原生 MTP（支持 `RTX 30 / 40 / 50`、`A100`、`L4`、`H100` 及 Blackwell）。
- **`llama.cpp` / GGUF（[`integrations/llama.cpp/`](integrations/llama.cpp/README.md)）**：原生 C++ / **CUDA 12.8 与跨厂商 Vulkan** 单槽共享缓存，提供 Windows/Linux 免编译发布包、跨后端通用矩阵吸收潜空间解码（`S <= 16`）、零参数内嵌 `.gguf`、`--solokv-caches` 外挂（`solokv export-gguf` / `solokv embed-gguf`）、`< 8 GB` 显存 `-ncmoe` 混合卸载跑满 `256K` 及 `SOLOKV_DISABLE=1` 即时基线切换。
- **PyTorch & Triton（`SoloKVEngine` / `solokv fit`）**：跨架构参考推理运行时（零 `s_buf` Wave-Aligned Split-KV FlashDecode + $O(1)$ 峰值显存分窗续写）与冻结主干离线提取校准管线。

### 社区第三方引擎移植与硬件实测

| 推理引擎 / 后端 | 测试硬件与系统 | 模型与挂载档位 | 实测上下文与内存收益 | 社区作者与报告 |
| :--- | :--- | :--- | :--- | :--- |
| **Basalt**（`qwen4exp` Blackwell CUDA，社区实验移植） | Windows 11 · RTX 5080 16 GB + 64 GB 内存 | `Qwen4-35B-A3B` NVFP4 + `SoloKV-FP8` | **509K（512K）满上下文跑通** · 两轮密码召回全通过 · 进程工作集内存 **`28.58 GiB → 18.00 GiB`（直降 `10.59 GiB`）** | [@CarlosLiu-1](https://github.com/CarlosLiu-1) · [Issue #1](https://github.com/Alexios-M/SoloKV/issues/1) |
| **Radiance / Brilliance**（`qwen4exp` AMD ROCm/HIP） | Windows 11 · AMD RX 7900 XT 20 GB（`gfx1100`）与 R9700（`gfx1201`） | `Qwen4-35B-A3B` + `SoloKV-INT4`（原生支持全部四档） | **500K 上下文解码达 `114.8 tok/s`**（接近原生 4-bit KV 的 `122.4 tok/s`）· 5/5 `ctest` 通过 · 已由上游手工合入 RDNA 3 与 RDNA 4 分支（8K–512K 召回验证通过） | [@a935027590](https://github.com/a935027590) · [Issue #3](https://github.com/Alexios-M/SoloKV/issues/3) · [PR #76](https://github.com/adamczhang/Brilliance/pull/76) |
| **Strata**（`q4_lite` Ada CUDA，社区本地分支实测） | Windows 11 · RTX 4090 24 GB + 64 GB 内存 | `Qwen4-35B-A3B`（`q4_lite` + PLE + 视觉 + `DFlash2`）+ `SoloKV-INT4` | **512K 与 1M（`1,048,576`）满上下文跑通**（4 会话）· **405K 超长提示词解码 `71.9 tok/s`（512K）/ `60.7 tok/s`（1M）** · 密码召回 3/3、计数 200/200、视觉 3/3 全通过（剩余 `12.51 / 8.42 GiB` 显存供专家常驻） | [@kohaku505](https://github.com/kohaku505) · [Issue #6](https://github.com/Alexios-M/SoloKV/issues/6) |

欢迎社区开发者通过 GitHub Issue 分享面向 `llama.cpp`、`SGLang`、`Basalt`、AMD ROCm/HIP 及 Apple Silicon 的第三方引擎适配与各显卡实测报告。

---

## 架构支持与社区贡献

单槽跨层共享 KV 缓存天然契合线性、循环或稀疏层与全局注意力交替排布的现代混合大模型架构（涵盖稠密与 MoE 主干）；同时 `solokv fit` 亦支持在标准全注意力 Transformer 上执行子空间提取与多槽分组扩展：

| 架构类型 | 代表模型家族 | 离线单槽提取（`solokv fit`） | 推理运行时支持 |
| :--- | :--- | :---: | :---: |
| **混合交替注意力 · 官方成品发布** | Qwen4-35B-A3B、Qwen3.8-Flash-Next（125B-A5B） | 已发布官方四档预校准权重 | vLLM 0.36+ 分页双路径 + MTP · 原生 `llama.cpp / GGUF`（CUDA & Vulkan） |
| **混合线性与分组注意力家族** | Qwen4 系列、Qwen3-Next、Kimi Linear、MiniMax、Nemotron-H、Jamba | 已支持（`--calibrate`） | 原生 `llama.cpp / GGUF`（`qwen3next` 与混合 GQA）· PyTorch / Triton `SoloKVEngine` |
| **稀疏与潜空间混合注意力** | GLM-5 系列、DeepSeek 系列 | 规划中（潜空间子空间扩展） | 欢迎独立社区引擎移植 |
| **标准深层全注意力模型** | Llama、Mistral、Gemma、Qwen3 稠密系列 | 已支持（可扩展多槽分组共享） | PyTorch / Triton `SoloKVEngine` |

欢迎通过 GitHub Issue 提交硬件实测报告、新模型适配需求，或分享面向 vLLM、SGLang、llama.cpp、Strata、Basalt、ROCm/HIP、MLX 等引擎的独立社区移植与衍生仓库（将第一时间收录展示至上方「社区生态」列表）。在项目早期核心架构快速迭代阶段，SoloKV 主仓库暂由作者本人独立维护以保持底层设计与代码溯源统一，待后续阶段再逐步开放社区协同维护与直接 PR 合入。面向开发者与 AI 编程助手（Claude Code / Cursor / Codex）构建独立移植的跨架构、跨引擎通用规范与黄金对拍脚本详见 [`docs/PORTING_GUIDE.md`](docs/PORTING_GUIDE.md)、[`AGENTS.md`](AGENTS.md) 与 [`scripts/verify_reference.py`](scripts/verify_reference.py)。更多主流开源模型的 SoloKV 官方原生版本正在持续推进中。

如有学术交流、自定义模型适配或生产环境部署咨询，欢迎通过 GitHub Issue 或邮件联系 [solokv.ai@outlook.com](mailto:solokv.ai@outlook.com)。如果愿意支持项目持续推进更多模型架构校准与开源算力开销，也欢迎通过 [爱发电（1024M）](https://ifdian.net/a/1024M) 赞助支持。

---

## 社区贡献者

感谢所有为 SoloKV 社区生态贡献第三方引擎移植、跨厂商显卡实测与硬件平台诊断的开发者：

| 贡献者 | 贡献内容 |
| :---: | :--- |
| <a href="https://github.com/CarlosLiu-1"><img src="https://github.com/CarlosLiu-1.png?size=80" width="40" height="40" alt=""><br>CarlosLiu-1</a> | 完成 **Basalt**（`qwen4exp` Blackwell CUDA）SoloKV 社区实验集成，并在 Windows 11 + RTX 5080 16 GB 平台上分享了完整的 512K（`509K` Token）A/B 配对实测与内存占用报告（工作集内存 `28.58 → 18.00 GiB`）。[Issue #1](https://github.com/Alexios-M/SoloKV/issues/1) |
| <a href="https://github.com/a935027590"><img src="https://github.com/a935027590.png?size=80" width="40" height="40" alt=""><br>a935027590</a> | 在 Windows 11 + AMD RX 7900 XT 20 GB（`gfx1100` ROCm/HIP）上完成 **Radiance / Brilliance** 四档（`BF16`、`FP8`、`INT4`、`Extreme`）完整移植，通过 5/5 黄金数值对拍与 30K/500K 长上下文召回测试（现已由上游 [Brilliance](https://github.com/adamczhang/Brilliance) 手工合入 RDNA 3 `gfx1100` 与 RDNA 4 `gfx1201` 分支）。[Issue #3](https://github.com/Alexios-M/SoloKV/issues/3) · [Brilliance PR #76](https://github.com/adamczhang/Brilliance/pull/76) |
| <a href="https://github.com/chiparon"><img src="https://github.com/chiparon.png?size=80" width="40" height="40" alt=""><br>chiparon</a> | 在物理 **NVIDIA DGX Spark（`GB10`）** Linux `aarch64` 统一内存硬件上定位并反馈了 `nvidia-smi` 显存计数器返回 `[N/A]` 的预检问题，推动了 `solokv serve` 通用统一内存池预检规划支持。[PR #5](https://github.com/Alexios-M/SoloKV/pull/5) |
| <a href="https://github.com/kohaku505"><img src="https://github.com/kohaku505.png?size=80" width="40" height="40" alt=""><br>kohaku505</a> | 在 Windows 11 + 单张 RTX 4090 24 GB 上完成 **Strata**（`q4_lite` + `DFlash2` 投机解码）SoloKV `INT4` 实验移植，打通 512K 与 1M 上下文档位并分享了 405K 超长上下文召回、计数与视觉全通过的完整性能实测（`60.7–71.9 tok/s`）。[Issue #6](https://github.com/Alexios-M/SoloKV/issues/6) |

---

## 引用说明

如果 SoloKV 对您的研究或工程应用有所帮助，欢迎引用我们的论文：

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

## 开源许可

SoloKV 基于 [Apache License 2.0](LICENSE) 开源发布。在二次分发源码、算子或预校准共享 KV 投影权重时，请保留 [`NOTICE`](NOTICE) 中的署名声明；上游模型与开源组件致谢详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
