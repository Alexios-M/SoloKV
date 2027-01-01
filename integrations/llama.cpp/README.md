# SoloKV Native `llama.cpp` / GGUF Integration

This directory contains the native `ggml` / `llama.cpp` integration for **SoloKV (DELOS)** cross-layer shared KV caching. It merges all full-attention layers of supported hybrid models (such as `Qwen4-35B-A3B` with 10 full-attention layers and `Qwen3.8-Flash-Next` with 12 full-attention layers) into a single shared physical KV cache buffer, reducing `256K`-context attention KV memory by `16×–24×` with zero modifications to base model weights.

- **Verified upstream `llama.cpp` base commit**: `43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100`
- **Unified patch**: [`solokv-llama-cpp.patch`](solokv-llama-cpp.patch)
- **Standalone reference sources**: [`src/solokv-delos.h`](src/solokv-delos.h), [`src/solokv-delos.cpp`](src/solokv-delos.cpp)

---

## 1. Prebuilt Binaries or Build from Source (Linux / WSL2 / Windows CUDA)

For zero-compile local setup, download the prebuilt **Windows x64 CUDA (`.zip`)** or **Linux x64 CUDA (`.tar.gz`)** archives (`llama-server`, `llama-cli`, `llama-perplexity`) directly from [GitHub Releases](https://github.com/Alexios-M/SoloKV/releases), extract, and run the commands in Section 2.

To build from source manually:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100
git apply /path/to/SoloKV/integrations/llama.cpp/solokv-llama-cpp.patch

# NVIDIA CUDA build (Linux / WSL2):
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-server llama-cli llama-perplexity -j

# Windows Visual Studio + CUDA:
cmake -B build-cuda -DGGML_CUDA=ON
cmake --build build-cuda --config Release --target llama-server llama-cli llama-perplexity -j
```

---

## 2. Two Ways to Run

### Option A: Zero-Flag Embedded SoloKV GGUF (Recommended)

Official SoloKV Native GGUF checkpoints embed the calibrated `solokv.*` metadata and projection tensors directly into shard 1 (`solokv embed-gguf`). Loading the file automatically activates the single shared KV slot without any extra CLI flags:

```bash
# Qwen4-35B-A3B (256K context in <8 GB GPU VRAM via -ncmoe 40 + host RAM):
./build-cuda/bin/llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_M-SoloKV-INT4-00001-of-00002.gguf \
  -c 262144 -ngl 99 -ncmoe 40 --host 127.0.0.1 --port 8000

# Qwen3.8-Flash-Next 125B-A5B (12 attention layers -> 1 shared slot, 24x INT4):
./build-cuda/bin/llama-server \
  -m Qwen3.8-Flash-Next-UD-IQ4_XS-SoloKV-INT4-00001-of-00004.gguf \
  -c 262144 -ngl 99 -ncmoe 34 --host 127.0.0.1 --port 8000
```

### Option B: Non-Invasive Sidecar Mount on Any Existing `.gguf`

Keep your existing Unsloth / community `.gguf` untouched and mount a compact `~33–65 MB` SoloKV `.gguf` sidecar (`solokv_fp8.gguf`, `solokv_int4.gguf`, or `solokv_extreme.gguf`):

```bash
./build-cuda/bin/llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --solokv-caches solokv_int4.gguf \
  -c 262144 -ngl 99 --host 127.0.0.1 --port 8000
```

Convert any calibrated `.safetensors` cache pack to `.gguf` sidecars or build your own embedded `.gguf` using the `solokv` CLI:

```bash
solokv export-gguf ./solokv_caches -o ./caches_gguf
solokv embed-gguf base_model.gguf ./caches_gguf/solokv_int4.gguf -o base_model-SoloKV-INT4.gguf
```

---

## 3. Instant Baseline Toggle (`SOLOKV_DISABLE=1`)

To compare against the unmodified multi-layer baseline KV cache on the exact same embedded `.gguf` file, set `SOLOKV_DISABLE=1`:

```bash
SOLOKV_DISABLE=1 ./build-cuda/bin/llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-SoloKV-INT4-00001-of-00002.gguf -c 32768 -ngl 99
```
