// SoloKV / DELOS: Depth-Independent KV Caching for Pretrained Language Models
// Paper: Ma, Alexios (2026), DOI: 10.5281/zenodo.25782297
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-hparams.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct llama_model;
class llama_model_loader;

struct llama_solokv_weights {
    bool enabled = false;
    bool from_embedded = false;

    std::string path;
    std::string model_id;
    std::string tier;
    std::string quant_rope;
    std::string quant_abs;

    uint32_t l_fa            = 0;
    uint32_t n_head_kv       = 0;
    uint32_t head_dim        = 0;
    uint32_t d_rot           = 0;
    uint32_t d_nope          = 0;
    uint32_t d_slot          = 0;
    uint32_t block_rope_dims = 0;
    uint32_t d_abs           = 0;

    int32_t il_fa0     = -1;
    int32_t il_fa_last = -1;
    std::array<int32_t, LLAMA_MAX_LAYERS> fa_idx_of;

    std::vector<ggml_tensor *> e_k_rope;
    std::vector<ggml_tensor *> d_k_rope;
    std::vector<ggml_tensor *> e_k_nope;
    std::vector<ggml_tensor *> d_k_nope;
    std::vector<ggml_tensor *> e_v;
    std::vector<ggml_tensor *> d_v;

    // Owned resources when loaded from a sidecar .gguf
    ggml_context *        ctx_sidecar = nullptr;
    ggml_backend_buffer_t buf_sidecar = nullptr;

    llama_solokv_weights();
    ~llama_solokv_weights();

    llama_solokv_weights(const llama_solokv_weights &) = delete;
    llama_solokv_weights & operator=(const llama_solokv_weights &) = delete;

    void reset();
    void init_layer_map(const llama_hparams & hparams);

    ggml_type kv_type_k() const;
    ggml_type kv_type_v() const;

    bool try_load_embedded(llama_model & model, llama_model_loader & ml);
    bool try_load_sidecar(llama_model & model, const char * path_override = nullptr);
};
