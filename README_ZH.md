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
  <a href="#首发旗舰适配--qwen4-35b-a3b">Qwen4-35B-A3B</a> ·
  <a href="#实测数据">实测数据</a> ·
  <a href="#架构支持与社区贡献">架构支持</a> ·
  <a href="#引用说明">引用说明</a>
</p>

<p>
  <a href="https://doi.org/10.5281/zenodo.PENDING"><img src="https://img.shields.io/badge/Paper-DELOS-1f2937?style=flat-square" alt="Paper"></a>
  <a href="https://modelscope.cn/profile/MyagentGPT"><img src="https://img.shields.io/badge/ModelScope-MyagentGPT-4f46e5?style=flat-square" alt="ModelScope"></a>
  <a href="https://huggingface.co/solokv"><img src="https://img.shields.io/badge/Hugging%20Face-solokv-f59e0b?style=flat-square" alt="Hugging Face"></a>
  <a href="https://github.com/vllm-project/vllm"><img src="https://img.shields.io/badge/vLLM-%E2%89%A5%200.36-2563eb?style=flat-square" alt="vLLM"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square" alt="License"></a>
</p>

<p><a href="README.md">English</a> · <strong>简体中文</strong></p>

</div>

---

## 项目概览

**SoloKV** 是论文 ***DELOS: Depth-Independent KV Caching for Pretrained Language Models***（预印本编号：[DOI: 10.5281/zenodo.PENDING](https://doi.org/10.5281/zenodo.PENDING)）的官方开源通用缓存库与推理运行时。在不修改原模型主干权重的前提下，SoloKV 从冻结的预训练模型中离线提取轻量化 `.safetensors` 跨层子空间投影，在推理阶段将整个模型的多层注意力 KV 缓存归并至唯一一份共享 KV 缓存槽运行。

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-overview-dark.svg">
  <img alt="SoloKV 单卡容量与检索保真度概览" src="docs/media/solokv-overview-light.svg" width="100%">
</picture>
</div>

本仓库提供跨架构模块化缓存库与推理运行时：

- **通用离线共享 KV 提取（`solokv fit`）**：从冻结预训练权重中约两分钟内提取并校准 5× BF16、10× FP8、20× INT4 与 40× Extreme 四档 `.safetensors` 单槽投影权重，全程不改动原模型任何参数。
- **零风险按需加载与即时复原**：可直接将轻量共享投影权重按需加载至本地现有模型运行，无需在磁盘上重复存储数十 GB 权重；停止服务即可 100% 恢复原模型原始逐层状态。
- **支持双路径预填充与原生 MTP 的 vLLM 分页后端**：通过 `vllm.general_plugins` 标准入口点接入 vLLM 0.36+，无需编译定制 C++ 分支，集成在线 Softmax 预填充、矩阵吸收解码、自动前缀缓存、思考折叠与工具调用解析，兼容 NVIDIA Ampere、Ada、Hopper 与 Blackwell 架构显卡。
- **PyTorch 与 Triton 独立运行时**：提供 `mount_solokv` 与 `solokv bench` 接口，便于新模型离线校准、分布保真度验证与通用跨架构推理。

---

## 最新动态

- **[2027-01] 首发旗舰适配 · Qwen4-35B-A3B**：同步发布独立跨层共享 KV 投影权重与 1:1 预校准即用权重，接入 vLLM 0.36+ 双路径与 MTP 高速推理。在 RTX 30 / 40 / 50、A100、L4、H100 及 Blackwell 全系显卡上，将 1M 上下文 KV 显存从 20.00 GB 压至 **1.15 GB（20×）与 0.56 GB（40×）**，单张 24 GB 显卡直接解锁 256K+ 长上下文，单张 32 GB 显卡并发常驻 16 × 256K。
- **[2027-01] 论文与通用库发布 · DELOS & SoloKV v0.2**：公开 DELOS 论文预印本，开源 `solokv fit` 与 `solokv bench` 冻结主干离线提取校准管线。

---

## 快速开始

### 1. 安装 · Linux 与 Windows

```bash
# Linux 或 Windows WSL2（推荐在 Python >= 3.10 的 venv / conda 虚拟环境中执行）：
pip install "solokv[vllm,modelscope]"

# Windows 方式 1 — WSL2 直连（在 WSL2 内完成上方安装后，无需配置 Windows Python 即可在 PowerShell 一键拉起）：
wsl -e bash -lc "solokv serve /mnt/e/models/Qwen4-35B-A3B --mtp"
# 若在 Windows Python 中额外执行一次轻量安装（`pip install solokv`），也可直接在 PowerShell 运行 `solokv serve E:\models\...` 自动透传至 WSL2。

# Windows 方式 2 — 纯原生 Windows Python 直跑（不装 WSL2）：
# 先安装 SystemPanic/vllm-windows 预编译 wheel，再补齐运行依赖：
pip install --no-deps solokv && pip install modelscope huggingface_hub safetensors fastapi uvicorn pydantic tiktoken

# Windows / Linux 方式 3 — 官方 Docker 容器（容器内自动绑定 0.0.0.0:8000，宿主机直连即可）：
git clone https://github.com/Alexios-M/SoloKV.git && cd SoloKV
docker build -t solokv .
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/modelscope:/root/.cache/modelscope solokv MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4
```

### 2. 对号入座：一行命令启动服务

`solokv serve` 在 Qwen4 上会自动启用 vLLM 分页后端、自动匹配 10× 或 20× 压缩档位、默认开启自动前缀缓存、挂载思考折叠与工具调用解析器，并配置官方非贪心推荐采样参数：

```bash
# 方式 A — 电脑里已有 Qwen4-35B-A3B 本地模型（BF16 / FP8 / INT8 / AWQ / 4-bit / 带 KV 量化版本均可）
# 免重下几十 G 权重：自动拉取约 65 MB 匹配投影在内存中替换 KV 缓存层，停止服务即 100% 恢复原模型
solokv serve /你的本地模型路径 --mtp

# 方式 B — 拉取 1:1 预校准即用权重（首次启动自动下载主干权重并缓存至本地，后续秒起）：
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4                             # 32 GB 单卡 · 20x 档纯显存 256K+
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4 --tier 40x --gpu-util 0.94  # 24 GB 单卡 · 40x 档纯显存直上 256K
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8 --mtp                        # 48 GB+ 工作站显卡 · 10x + 原生 MTP

# 12 GB – 16 GB 显卡 + >=48–64 GB 系统内存混合卸载（通过 PCIe 流式卸载部分 MoE 权重，解码速度受总线带宽限制，适合本地长文验证）：
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4 --max-len 65536

# 服务运行期间，随时在另一终端直接流式对话（零额外显存占用）：
solokv chat

# 提示：可随时通过 --tier 10x | 20x | 40x | 5x 手动切换压缩档位
```

- **前缀缓存默认开启**：全档位默认启用自动前缀缓存，命中率与原版模型一致；在 32 GB 单卡同时轮询 8 × 48K 多路编程会话时，回访命中率达 **99.3%**，响应延迟由 5.62 秒降至 0.22 秒。
- **官方推荐采样兜底，全程自由可调**：当客户端请求未传采样字段时，服务端自动兜底采用 Qwen4 官方思考模式推荐值（`temperature=1.0`、`top_p=0.95`、`top_k=20`），避免误入贪心死循环，同时支持在任何客户端界面或通过 `--temperature`、`--top-p`、`--top-k` 自由覆盖。
- **原生 `--mtp` 使用建议**：多词元投机解码在 1–8 路交互对话与编程 Agent 场景下可提速 40%–85%，推荐 24 GB 及以上显卡开启；16 路以上高并发批处理或 PCIe 内存卸载场景建议关闭。

### 3. 适配自定义微调权重与其他架构

使用独立 PyTorch 与 Triton 管线即可为自微调权重或其他开源架构提取、校准并运行单槽共享 KV 权重（对非 Qwen4 架构，`solokv serve` 会自动路由至通用 `SoloKVEngine` 运行时）：

```bash
# 从冻结模型离线提取并轻量校准 5x / 10x / 20x / 40x 四档 .safetensors 共享 KV 权重
# 推荐通过 --corpus-jsonl your_texts.jsonl 传入多样化语料以获得最佳校准对齐度
solokv fit /path/to/your-model -o ./solokv_caches --calibrate --export-extreme

# 校验自回归困惑度 PPL、逐步 KL 散度、Top-1 / Top-5 重合率与长文本检索准确率
solokv bench /path/to/your-model --cache-dir ./solokv_caches
```

### 4. 本地 Agent 与桌面客户端接入

`solokv serve` 默认在 `http://127.0.0.1:8000` 同时提供支持思考框折叠与 `tool_calls` 的 OpenAI `/v1/chat/completions` 接口以及 Anthropic `/v1/messages` 接口。运行 `solokv connect` 可打印一键接入片段：

- **桌面客户端（Cherry Studio、Open WebUI、Chatbox）**：接口类型选择 `OpenAI 兼容`，服务地址填 `http://127.0.0.1:8000/v1`，密钥填 `solokv`。
- **本地编程 Agent（Claude Code、Cursor、Cline、OpenCode）**：
  ```bash
  # Linux / macOS
  ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=solokv claude

  # Windows PowerShell
  $env:ANTHROPIC_BASE_URL="http://127.0.0.1:8000"; $env:ANTHROPIC_API_KEY="solokv"; claude
  ```

---

## 首发旗舰适配 · Qwen4-35B-A3B

在 Qwen4-35B-A3B 上，SoloKV 将全部 10 层注意力 KV 缓存归并进唯一一份共享 KV 缓存槽。独立跨层共享投影权重与 1:1 预校准即用权重均已同步托管至魔搭社区与 Hugging Face。

| 仓库名称 | 上游主干底座 | 下载体积 | 推荐部署环境 | 默认档位 | 仓库地址 |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **`Qwen4-35B-A3B-SoloKV-Caches`** | 任意同源 Qwen4-35B-A3B | 226 MB（单档 ~65 MB） | 免重下直接加载至本地 BF16、FP8、INT8、4-bit 或带 KV 量化权重 | 10× / 20× | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches) |
| **`Qwen4-35B-A3B-SoloKV-INT4`** | `Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16` | 35.3 GiB | 24–32 GB 单张消费级显卡（或 12–16 GB 显卡 + >=48 GB 内存混合卸载） | 20× INT4 | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-INT4) |
| **`Qwen4-35B-A3B-SoloKV-FP8`** | `Qwen/Qwen4-35B-A3B-FP8` | 56.3 GiB | 36–48 GB+ 内存卸载 PLE，或 80 GB+ 全显存运行 | 10× FP8 | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-FP8) |
| **`Qwen4-35B-A3B-SoloKV-BF16`** | `Qwen/Qwen4-35B-A3B` | 106.1 GiB | 80 GB+ 单卡工作站与服务器 | 10× FP8 | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-BF16) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-BF16) |

- **原位加载共享投影（`SoloKV-Caches`）**：未经重度微调的同源量化模型共享一致的注意力激活子空间。SoloKV 在 `qkv_proj` 输出后直接接管并替换逐层 KV 缓冲池，无论是 BF16、FP8、INT8、AWQ / GPTQ 4-bit 还是自带 KV 量化的本地模型均可直接叠加生效，不修改原目录任何文件。
- **1:1 预校准即用权重（`SoloKV-INT4`、`FP8`、`BF16`）**：为方便新用户一步下载到位，直接将未修改的上游底座权重与对应分布一对一校准好的四档 `solokv_caches/` 整合发布（上游模型致谢详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。

---

## 实测数据

以下数据均基于冻结原模型权重的 Qwen4-35B-A3B 在 vLLM 0.36.0 下实测得出；`B=1..64` 全量批大小吞吐与测试协议明细见 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

### 1. 消费级单卡容量与跨代系显存对比

不同于仅限 Blackwell 架构显卡硬件支持的 NVFP4 KV 方案（1M 上下文仍占约 8.0 GB），SoloKV 在 NVIDIA Ampere（RTX 30 / A100）、Ada（RTX 40 / L4）、Hopper（H100）与 Blackwell（RTX 50 / B200）全系显卡上，将 1M 上下文 KV 显存压至 **1.15 GB（20×）与 0.56 GB（40×）**：

| 硬件环境 / 规模 | 原生 10 层 KV | SoloKV 单槽共享 KV | 实际部署收益 |
| :--- | :---: | :---: | :--- |
| **1M 上下文 KV 显存占用** | 20.00 GB（NVFP4 约 8.0 GB） | **1.15 GB（20×）· 0.56 GB（40×）** | **较 NVFP4 再省 7×–14×，通吃 RTX 30 / 40 / 50+** |
| **24 GiB 显卡** · RTX 3090 / 4090 | 上限 40K（64K+ 显存溢出） | **167K – 398K 词元池** | **单张 24 GB 显卡直接解锁 166K – 256K+ 长上下文** |
| **32 GiB 显卡** · RTX 5090 | 0.42M（仅 1 × 256K） | **3.81M – 5.71M 词元池** | **并发常驻 14–16 × 256K · 支持 8 × 48K 多会话缓存** |

### 2. 长文本检索、分布保真度与吞吐表现 · `Qwen/Qwen4-35B-A3B-FP8`

| 评测项目 | 原生 10 层 KV | SoloKV-FP8（10×） | SoloKV-INT4（20×） |
| :--- | :---: | :---: | :---: |
| **8K–256K 多干扰项大海捞针（25 组）** | 100%（25/25） | **100%（25/25）** | **100%（25/25）** |
| **自回归困惑度 PPL** | 3.08 | **3.02** | **3.05** |
| **Top-5 词元重合率 / 逐步 KL 散度** | — | **99.2% / 0.027** | **99.5% / 0.029** |
| **长文本预填充速度（64K）** | 27.4K tok/s | **27.8K tok/s** | **28.2K tok/s** |
| **分页批处理解码吞吐（`B=32`）** | 1,427 tok/s | **1,475 tok/s** | **1,474 tok/s** |

开启原生 MTP 后单流交互生成速度达 213–224 tok/s，自动前缀缓存命中率与原版保持一致。

<details>
<summary><strong>展开查看底层存储布局与四档保真度明细</strong></summary>

<br>

5×、10×、20×、40× 四档分别对应 16-bit、8-bit、4-bit 与半宽 4-bit 共享 KV 表示。每词元实际字节数已包含分组量化缩放因子与高精度旋转位置通道开销：

| 档位 | 压缩档位 | 每词元原始字节数 | 128K 常驻体积 | 1M 常驻体积 | 自回归 PPL | Top-1 一致率 | Top-5 重合率 | 逐步 KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原生 10 层 KV | 1× | 20,480 B | 2.50 GB | 20.00 GB | 3.0807 | — | — | — |
| `SoloKV-BF16` | 5× | 4,096 B | 512 MB | 4.00 GB | 3.0573 | 93.6% | 99.3% | 0.0247 |
| `SoloKV-FP8` | 10× | 2,242 B | 280 MB | 2.19 GB | 3.0202 | 93.2% | 99.2% | 0.0273 |
| `SoloKV-INT4` | 20× | 1,180 B | 148 MB | 1.15 GB | 3.0548 | 93.0% | 99.5% | 0.0292 |
| `SoloKV-Extreme` | 40× | 576 B | 72 MB | 0.56 GB | 3.0845 | 91.9% | 98.9% | 0.0369 |

</details>

---

## 架构支持与社区贡献

单槽跨层共享 KV 缓存天然契合线性、循环或稀疏层与全局注意力交替排布的现代混合大模型架构（涵盖稠密与 MoE 主干）；同时 `solokv fit` 亦支持在标准全注意力 Transformer 上执行子空间提取与多槽分组扩展：

| 架构类型 | 代表模型家族 | 离线单槽提取（`solokv fit`） | 推理运行时支持 |
| :--- | :--- | :---: | :---: |
| **混合交替注意力 · 首发旗舰** | Qwen4-35B-A3B | 已发布官方四档预校准权重 | vLLM 0.36+ 分页双路径 + MTP |
| **混合线性与分组注意力家族** | Qwen4 系列、Qwen3-Next、Kimi Linear、MiniMax、Nemotron-H、Jamba | 已支持（`--calibrate`） | PyTorch / Triton `SoloKVEngine` · 欢迎共建 vLLM 适配 |
| **稀疏与潜空间混合注意力** | GLM-5 系列、DeepSeek 系列 | 开放潜空间子空间接口 PR | 欢迎社区共建算子接入 |
| **标准深层全注意力模型** | Llama、Mistral、Gemma、Qwen3 稠密系列 | 已支持（可扩展多槽分组共享） | PyTorch / Triton `SoloKVEngine` |

更多主流开源模型的预校准适配权重正在持续推进中，欢迎社区通过 Pull Request 或 Issue 贡献新模型的 `.safetensors` 预校准适配、潜空间与多槽分组扩展，以及面向 vLLM、SGLang、llama.cpp 的分页与多卡并行后端集成。

如有学术交流、自定义模型适配或生产环境部署咨询，欢迎通过 GitHub Issue 或邮件联系 [solokv.ai@outlook.com](mailto:solokv.ai@outlook.com)。

---

## 引用说明

如果 SoloKV 对您的研究或工程应用有所帮助，欢迎引用我们的论文：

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

## 开源许可

SoloKV 基于 [Apache License 2.0](LICENSE) 开源发布。在二次分发源码、算子或预校准共享 KV 投影权重时，请保留 [`NOTICE`](NOTICE) 中的署名声明；上游模型与开源组件致谢详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
