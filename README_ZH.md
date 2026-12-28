<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-lockup-dark.svg">
  <img alt="SoloKV" src="docs/media/solokv-lockup-light.svg" width="340">
</picture>

<p><strong>面向预训练大语言模型的通用跨层共享 KV 缓存框架与推理运行时</strong></p>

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

**SoloKV** 是论文 ***DELOS: Depth-Independent KV Caching for Pretrained Language Models***（`DOI: 10.5281/zenodo.PENDING`）的官方开源通用框架与推理运行时。SoloKV 在完全冻结预训练模型主干权重的前提下，离线提取轻量化 `.safetensors` 跨层子空间投影包，在推理时将多层注意力 KV 缓存归并至唯一一份共享 KV 缓存运行。

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/solokv-overview-dark.svg">
  <img alt="SoloKV 单卡容量与检索保真度概览" src="docs/media/solokv-overview-light.svg" width="100%">
</picture>
</div>

本仓库提供通用的模块化工具链：

- **通用离线共享 KV 提取与校准 · `solokv fit`**：从冻结的预训练模型中分钟级提取并校准四档 `.safetensors` 共享 KV 投影包（`SoloKV-BF16` · `5×`、`SoloKV-FP8` · `10×`、`SoloKV-INT4` · `20×` 与 `SoloKV-Extreme` · `40×`），全程不修改原模型任何参数。
- **零风险按需挂载与即时还原**：单档投影包仅约 `35–65 MB`，可直接按需挂载至本地已有模型权重运行，无需在磁盘上冗余保存数十 GB 副本；移除 `--cache` 参数即刻 100% 恢复原模型原始逐层基线。
- **支持双路径预填充与原生 `MTP` 的 `vLLM` 分页后端**：通过标准 Python 插件机制接入 `vLLM >= 0.36`，无需编译定制 C++ 分支，集成 `HD=256` 在线 Softmax 预填充、矩阵吸收解码、自动前缀缓存、思考折叠与工具调用解析，兼容 NVIDIA Ampere、Ada、Hopper 与 Blackwell 架构显卡。
- **PyTorch / Triton 独立参考实现**：提供无外部服务依赖的 `mount_solokv` 与 `solokv bench` 接口，便于新模型家族离线校准、分布保真度验证与跨框架移植。

---

## 最新动态

- **`[2027-01]` 首发旗舰模型适配 · `Qwen4-35B-A3B`**：发布 `~65 MB` 免重下预校准投影包与 `vLLM >= 0.36` 双路径 + `MTP` 高速后端；打破官方 `NVFP4` 仅限 Blackwell 显卡的硬件限制，在 `RTX 30 / 40 / 50`、`A100`、`L4`、`H100` 及 `Blackwell` 全系显卡上将 `1M` 上下文 KV 显存从 `20.0 GB`（`NVFP4` 约 `8.0 GB`）压至 **`1.15 GB`（`20×`）– `0.56 GB`（`40×`）**，单张 `24 GB` 显卡直接解锁 `256K+` 长上下文，单张 `32 GB` 显卡并发常驻 `16 × 256K`。
- **`[2027-01]` 论文与通用工具链开源 · `DELOS` & `SoloKV v0.2`**：同步公开 `DELOS` 预印本与通用的 `solokv fit` / `solokv bench` 冻结主干离线提取校准管线。

---

## 快速开始

### 1. 安装 · Linux 与 Windows

```bash
# Linux 或 Windows WSL2：一行从 PyPI 安装 SoloKV、官方 vLLM >= 0.36 高速后端与魔搭社区支持
pip install "solokv[vllm,modelscope]"
# 或直接从 GitHub 主分支安装：
# pip install "solokv[vllm,modelscope] @ git+https://github.com/Alexios-M/SoloKV.git"

# Windows PowerShell 三种零编译方式（SoloKV 本体为 100% 纯 Python + Triton，无任何 C++ 编译依赖）：
#   1) 纯原生 Windows 直跑：先安装社区预编译 wheel（SystemPanic/vllm-windows），再执行 pip install --no-deps solokv
#   2) WSL2 自动无感透传  ：在 WSL2 内执行一次上方安装命令后，直接在 Windows PowerShell 敲 solokv serve E:\models\... 即可自动桥接运行
#   3) 官方 Docker 容器   ：git clone https://github.com/Alexios-M/SoloKV.git && cd SoloKV && docker build -t solokv .
```

### 2. 对号入座：一行命令启动推理与流式对话

`solokv serve` 会自动选用 `vLLM` 分页后端、根据权重自动匹配 `10x`（`fp8`）或 `20x`（`int4`）档位、默认开启自动前缀缓存、自动挂载思考折叠与工具调用解析器，并启用官方非贪心推荐采样参数：

```bash
# 方式 A — 电脑里已经有 Qwen4-35B-A3B 本地模型？（BF16 / FP8 / INT8 / AWQ / 4-bit / 带 KV 量化权重均可）
# 免重下几十 G 权重：自动拉取约 65 MB 单槽投影包在内存中接管 KV 缓存，停止服务即 100% 恢复原模型
solokv serve /你的本地模型路径 --mtp

# 方式 B — 直接拉取 1:1 深度联调的官方原生模型（通吃 RTX 30 / 40 / 50 系及 A100、L4、H100、Blackwell）：
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4        # 24 GB / 32 GB 单张消费级显卡（自动匹配 20x）
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8 --mtp   # 48 GB+ / 工作站显卡（10x + 原生 MTP）

# 8 GB – 16 GB 显卡 + 内存混合推理（检测到 8–18 GB 显卡时会自动开启权重内存卸载，长对话 KV 留驻显存不掉速）：
solokv serve MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4 --max-len 65536

# 服务运行期间，随时在另一终端直接流式对话（零额外显存占用）：
solokv chat

# 提示：可随时用 --tier 10x | 20x | 40x | 5x 手动切换压缩档位
#      24 GB 桌面显卡接有显示器时建议加：--gpu-util 0.94 --cpu-offload-gb 2
```

- **前缀缓存默认开启**：全档位默认开启自动前缀缓存，缓存命中率与原版模型保持一致；在 `32 GB` 单卡同时轮询 `8 × 48K`（共 `384K` 词元）多路编程会话时，回访缓存命中率达 **`99.3%`**，响应延迟从 `5.62 秒` 降至 `0.22 秒`。
- **官方推荐采样默认兜底，完全自由可调**：服务端缺省兜底对齐 `Qwen4` 官方思考模式推荐值（`temperature=1.0, top_p=0.95, top_k=20`），避免客户端省略参数时误入贪心死循环；用户在任意客户端界面滑条、API 请求参数或命令行 `--temperature / --top-p / --top-k` 中均可随时自由覆盖。
- **`--mtp` 开启建议**：原生多词元投机解码在 `1–8` 路并发的对话与编程智能体场景下可将解码提速 `40%–85%`，推荐 `24 GB` 及以上显卡日常交互开启；`16` 路以上高并发批处理或 `12–16 GB` 极限显存下建议关闭。

### 3. 通用离线提取（适配自定义权重与新模型）

无需安装 `vLLM`，即可使用独立 PyTorch / Triton 工具链为新模型或重度微调权重提取并校验共享 KV 投影包：

```bash
# 从冻结模型离线提取并轻量校准 5x / 10x / 20x / 40x 四档 .safetensors 共享 KV 投影包
# 推荐通过 --corpus-jsonl your_texts.jsonl 传入多样化语料以获得最佳校准对齐度
solokv fit /path/to/your-model -o ./solokv_caches --calibrate --export-extreme

# 运行自回归困惑度 PPL、逐步 KL 散度、Top-1 / Top-5 重合率与长文本检索校验
solokv bench /path/to/your-model --cache-dir ./solokv_caches
```

### 4. 客户端与编程智能体接入

服务默认在 `http://127.0.0.1:8000` 同时暴露 OpenAI `/v1/chat/completions`（自动支持思考框折叠与 `tool_calls` 函数调用）与 Anthropic `/v1/messages`。运行 `solokv connect` 可打印配置代码：

- **桌面客户端 · `Cherry Studio`、`Open WebUI`、`Chatbox`**：接口类型 `OpenAI 兼容`，API 地址 `http://127.0.0.1:8000/v1`，密钥 `solokv`。
- **编程智能体 · `Claude Code`、`Cursor`、`OpenCode`**：
  ```bash
  # Linux / macOS
  ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=solokv claude

  # Windows PowerShell
  $env:ANTHROPIC_BASE_URL="http://127.0.0.1:8000"; $env:ANTHROPIC_API_KEY="solokv"; claude
  ```

---

## 首发旗舰适配 · `Qwen4-35B-A3B`

在 `Qwen4-35B-A3B` 上，SoloKV 将全部 10 层注意力 KV 缓存归并为唯一一份共享 KV 缓存。轻量化投影包与原装同源整合仓库均已同步托管至魔搭社区与 Hugging Face。

| 仓库名称 | 主干权重 | 下载体积 | 适用场景 | 默认档位 | 仓库地址 |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **`Qwen4-35B-A3B-SoloKV-Caches`** | 任意同源 `Qwen4-35B-A3B` | `226 MB` · 单档约 `65 MB` | 免重下直接挂载本地已有 `BF16`、`FP8`、`INT8`、`4-bit` 或带 KV 量化权重 | `10×` / `20×` | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-Caches) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches) |
| **`Qwen4-35B-A3B-SoloKV-INT4`** | `Qwen4-35B-A3B` `4-bit` | `35.3 GiB` | `24–32 GB` 单张消费级显卡 | `int4` · `20×` | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-INT4) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-INT4) |
| **`Qwen4-35B-A3B-SoloKV-FP8`** | 官方 `Qwen4-35B-A3B-FP8` | `56.3 GiB` | `36–48 GB+` 内存卸载 PLE，或 `80 GB+` 全显存 | `fp8` · `10×` | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-FP8) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-FP8) |
| **`Qwen4-35B-A3B-SoloKV-BF16`** | 官方 `Qwen4-35B-A3B` `BF16` | `106.1 GiB` | `80 GB+` 单卡工作站或服务器 | `fp8` · `10×` | [魔搭](https://modelscope.cn/models/MyagentGPT/Qwen4-35B-A3B-SoloKV-BF16) · [HF](https://huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-BF16) |

- **零成本挂载投影包（`SoloKV-Caches`）**：未经重度微调的同源量化权重保留了相同的注意力激活子空间；SoloKV 在 `qkv_proj` 输出后直接接管并替换逐层 KV 缓冲池，因此无论是 `BF16 / FP8 / INT8 / AWQ / GPTQ 4-bit` 还是自带逐层 KV 量化的同源模型均可直接挂载，无需修改原文件夹内任何文件。
- **原装同源整合仓库（`SoloKV-INT4 / FP8 / BF16`）**：推荐首次下载模型时直接选用，主干权重与四档 `solokv_caches/` 基于完全同一权重分布校准对齐，单路径开箱适配度最优。

---

## 实测数据

以下数据均基于冻结原模型主干权重的 `Qwen4-35B-A3B` 在 `vLLM 0.36.0` 下实测得出；全量批大小（`B=1..64`）与测试协议明细请参阅 [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)。

### 1. 消费级单卡容量与跨代系显存对比

不同于仅限 Blackwell 架构显卡硬件支持的 `NVFP4` KV 缓存（`1M` 上下文仍需约 `8.0 GB`），SoloKV 在 NVIDIA Ampere（`RTX 30` / `A100`）、Ada（`RTX 40` / `L4`）、Hopper（`H100`）与 Blackwell（`RTX 50` / `B200`）全系显卡上将 `1M` 上下文 KV 压缩至 **`1.15 GB`（`20×`）– `0.56 GB`（`40×`）**：

| 硬件环境 / 规模 | 原生 10 层 KV | SoloKV 共享 KV | 实际部署收益 |
| :--- | :---: | :---: | :--- |
| **`1M` 上下文 KV 显存占用** | `20.00 GB`（Blackwell `NVFP4` 约 `8.0 GB`） | **`1.15 GB`（`20×`）· `0.56 GB`（`40×`）** | **较 `NVFP4` 再省 `7×–14×`，通吃 `RTX 30 / 40 / 50+`** |
| **`24 GiB` 显卡** · RTX 3090 / 4090 | 上限 `40K`（`64K+` 显存溢出） | **`167K – 398K 词元池`** | **单张 24 GB 显卡直接解锁 `166K – 256K+` 长上下文** |
| **`32 GiB` 显卡** · RTX 5090 | `0.42M`（最多 `1 × 256K`） | **`3.81M – 5.71M 词元池`** | **并发常驻 `14–16 × 256K` · 支持 `8 × 48K` 多会话前缀缓存** |

### 2. 长文本检索、分布保真度与吞吐表现 · `Qwen/Qwen4-35B-A3B-FP8`

| 评测项目 | 原生 10 层 KV | `SoloKV-FP8` · `10×` | `SoloKV-INT4` · `20×` |
| :--- | :---: | :---: | :---: |
| **`8K–256K` 大海捞针检索准确率 · `25` 组测试** | `100% · 25/25` | **`100% · 25/25`** | **`100% · 25/25`** |
| **自回归困惑度 PPL** | `3.08` | **`3.02`** | **`3.05`** |
| **Top-5 词元重合率 / 逐步 KL 散度** | — | **`99.2%` / `0.027`** | **`99.5%` / `0.029`** |
| **长文本预填充速度 · `64K`** | `27.4K tok/s` | **`27.8K tok/s`** | **`28.2K tok/s`** |
| **分页批处理解码吞吐 · `B=32`** | `1,427 tok/s` | **`1,475 tok/s`** | **`1,474 tok/s`** |

开启原生 `MTP` 后单流交互生成速度达 `213–224 tok/s`，且自动前缀缓存命中率与原版保持一致。

<details>
<summary><strong>展开查看底层存储布局与四档保真度明细</strong></summary>

<br>

`5×`、`10×`、`20×`、`40×` 分别对应 `16-bit`、`8-bit`、`4-bit` 与半宽 `4-bit` 共享 KV 表示档位。下方每词元实际字节数已包含分组量化缩放因子与保留高精度的旋转位置通道开销：

| 档位 | 压缩档位 | 每词元原始字节数 | 128K 常驻体积 | 1M 常驻体积 | 自回归 PPL | Top-1 一致率 | Top-5 重合率 | 逐步 KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原生 10 层 KV | `1×` | `20,480 B` | `2.50 GB` | `20.00 GB` | `3.0807` | — | — | — |
| `SoloKV-BF16` | `5×` | `4,096 B` | `512 MB` | `4.00 GB` | `3.0573` | `93.6%` | `99.3%` | `0.0247` |
| `SoloKV-FP8` | `10×` | `2,242 B` | `280 MB` | `2.19 GB` | `3.0202` | `93.2%` | `99.2%` | `0.0273` |
| `SoloKV-INT4` | `20×` | `1,180 B` | `148 MB` | `1.15 GB` | `3.0548` | `93.0%` | `99.5%` | `0.0292` |
| `SoloKV-Extreme` | `40×` | `576 B` | `72 MB` | `0.56 GB` | `3.0845` | `91.9%` | `98.9%` | `0.0369` |

</details>

---

## 架构支持与社区贡献

单槽跨层共享 KV 缓存（`10×–40×`）天然契合**线性/循环层与全局或稀疏注意力交替的现代混合大模型架构**（涵盖稠密与 MoE 主干），同时 `solokv fit` 亦支持在标准 Transformer 上做通用子空间提取与分组扩展：

| 架构类型 | 代表模型家族 | 离线提取校准（`solokv fit`） | 高速分页推理后端 |
| :--- | :--- | :---: | :---: |
| **混合交替注意力 · 首发旗舰** | `Qwen4-35B-A3B` | 已发布官方四档预校准包 | `vLLM >= 0.36` 双路径 + `MTP` |
| **混合交替注意力 · 通用家族** | `Qwen4` 系列、`Qwen3-Next`、`Kimi Linear`、`Nemotron-H`、`MiniMax`、`Jamba` | 已支持（`solokv fit --calibrate`） | PyTorch / Triton · 欢迎社区共建 `vLLM` 适配 |
| **标准深层全注意力模型** | `Qwen`、`Llama`、`GLM`、`Mistral` 衍生系列 | 已支持（可扩展多槽分组共享） | PyTorch / Triton 参考实现 |

欢迎社区通过 Pull Request 或 Issue 提名和贡献更多模型的预校准 `.safetensors` 投影包、深层全注意力分组共享扩展，以及 `vLLM`、`SGLang`、`llama.cpp` 算子集成。

### 企业级多卡集群与定制适配

针对企业多卡张量并行（`TP=2/4/8`）高并发集群部署、其他混合架构或垂直微调模型的 `vLLM` / `SGLang` 高速分页算子定制移植与专有硬件集群性能调优，请联系：[`solokv.ai@outlook.com`](mailto:solokv.ai@outlook.com)。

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
