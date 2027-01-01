# Third-Party Notices

SoloKV is distributed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

## Upstream Model Weights & Libraries

- **`Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8`** — Developed by the Qwen Team, Alibaba Cloud, distributed under the **Apache License 2.0**.
- **`Qwen/Qwen3.8-Flash-Next` & `Qwen/Qwen3.8-Flash-Next-FP8`** — Developed by the Qwen Team, Alibaba Cloud, distributed under the **Qwen Community License 1.0**.
- **`Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16`** — Selective mixed-precision 4-bit AWQ-W4A16 checkpoint paired with calibrated `solokv_caches/` in `Qwen4-35B-A3B-SoloKV-INT4` and consumer 24 GB / 32 GB VRAM evaluations, distributed under the **Apache License 2.0**.
- **`unsloth/Qwen4-35B-A3B-GGUF`** — Dynamic quantized GGUF base checkpoint paired with embedded `SoloKV-INT4` in `Qwen4-35B-A3B-SoloKV-GGUF`, distributed under the **Apache License 2.0**.
- **`unsloth/Qwen3.8-Flash-Next-GGUF`** — Dynamic quantized GGUF base checkpoint paired with embedded `SoloKV-INT4` in `Qwen3.8-Flash-Next-SoloKV-GGUF`, distributed under the **Qwen Community License 1.0**.
- **[vLLM](https://github.com/vllm-project/vllm)** — Paged inference engine integrated via `vllm.general_plugins`, distributed under the **Apache License 2.0**.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** — Native C++/CUDA GGUF inference engine integrated via `integrations/llama.cpp/`, distributed under the **MIT License**.
