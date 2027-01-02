// SoloKV / DELOS: Depth-Independent KV Caching for Pretrained Language Models
// Paper: Ma, Alexios (2026), DOI: 10.5281/zenodo.25782297
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-arch.h"
#include "llama-hparams.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct llama_model;
class llama_model_loader;
class llama_kv_cache_context;
struct llm_graph_context;
class llm_graph_input_attn_kv;
class llm_graph_input_solokv;

struct llama_solokv_weights {
    bool enabled       = false;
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

    // Pre-packed fused projections: e_kv_abs [D_kn+D_kv, d_abs], d_knope_v [d_abs, D_kn+D_kv], d_k_nope_t [d_nope, d_abs, G]
    std::vector<ggml_tensor *> e_kv_abs;
    std::vector<ggml_tensor *> d_knope_v;
    std::vector<ggml_tensor *> d_k_nope_t;

    ggml_context *        ctx_sidecar = nullptr;
    ggml_backend_buffer_t buf_sidecar = nullptr;
    ggml_context *        ctx_fused   = nullptr;
    ggml_backend_buffer_t buf_fused   = nullptr;

    llama_solokv_weights();
    ~llama_solokv_weights();

    llama_solokv_weights(const llama_solokv_weights &) = delete;
    llama_solokv_weights & operator=(const llama_solokv_weights &) = delete;

    static bool is_arch_supported(llm_arch arch);
    static const char * wired_archs_str();

    void reset();
    void reset_fused();
    void init_layer_map(const llama_hparams & hparams);

    ggml_type kv_type_k() const;
    ggml_type kv_type_v() const;

    bool try_load_embedded(llama_model & model, llama_model_loader & ml);
    bool try_load_sidecar(llama_model & model, const char * path_override = nullptr);
    void finalize_fused_weights(llama_model & model);
};

struct llm_solokv_graph_state {
    llm_graph_input_solokv * inp       = nullptr;
    ggml_tensor *            c_rot_acc = nullptr;
    ggml_tensor *            c_abs_acc = nullptr;
};

llm_graph_input_solokv * llm_solokv_build_inp(
        llm_graph_context &            g,
        llm_solokv_graph_state &       st,
        const llama_kv_cache_context * mctx_attn);

bool llm_solokv_has_hist(const llm_solokv_graph_state & st);

void llm_solokv_encode_layer(
        llm_graph_context &      g,
        llm_solokv_graph_state & st,
        ggml_tensor *            k_pre_rope,
        ggml_tensor *            v_cur,
        int                      il);

ggml_tensor * llm_solokv_build_attn(
        llm_graph_context &       g,
        llm_solokv_graph_state &  st,
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             kq_mask,
        ggml_tensor *             kv_rows,
        int64_t                   n_kv_max,
        float                     kq_scale,
        int                       il,
        bool                      is_qsa);
