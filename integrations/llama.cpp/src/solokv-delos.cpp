// SoloKV / DELOS: Depth-Independent KV Caching for Pretrained Language Models
// Paper: Ma, Alexios (2026), DOI: 10.5281/zenodo.25782297
// SPDX-License-Identifier: Apache-2.0
#include "solokv-delos.h"

#include "gguf.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

static ggml_type solokv_quant_to_ggml_type(const std::string & q) {
    if (q == "bf16" || q == "f16" || q == "fp16") {
        return GGML_TYPE_F16;
    }
    if (q == "fp8_e4m3" || q == "fp8" || q == "q8_0") {
        return GGML_TYPE_Q8_0;
    }
    if (q == "int4_g64" || q == "int4" || q == "q4_0") {
        return GGML_TYPE_Q4_0;
    }
    return GGML_TYPE_Q8_0;
}

static bool solokv_disabled_by_env() {
    const char * dis = std::getenv("SOLOKV_DISABLE");
    return dis != nullptr && (std::strcmp(dis, "1") == 0 || std::strcmp(dis, "true") == 0);
}

static void solokv_tensor_to_f32_host(const ggml_tensor * t, std::vector<float> & out) {
    const int64_t ne = ggml_nelements(t);
    out.resize((size_t) ne);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, (size_t) ne * sizeof(float));
        return;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), out.data(), ne);
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), out.data(), ne);
    } else {
        const auto * traits = ggml_get_type_traits(t->type);
        GGML_ASSERT(traits && traits->to_float);
        traits->to_float(raw.data(), out.data(), ne);
    }
}

bool llama_solokv_weights::is_arch_supported(llm_arch arch) {
    return arch == LLM_ARCH_QWEN4EXP ||
           arch == LLM_ARCH_QWEN35MOE ||
           arch == LLM_ARCH_QWEN35 ||
           arch == LLM_ARCH_QWEN3NEXT;
}

const char * llama_solokv_weights::wired_archs_str() {
    return "qwen4exp, qwen35moe, qwen35, qwen3next";
}

llama_solokv_weights::llama_solokv_weights() {
    fa_idx_of.fill(-1);
}

llama_solokv_weights::~llama_solokv_weights() {
    reset();
}

void llama_solokv_weights::reset_fused() {
    if (buf_fused != nullptr) {
        ggml_backend_buffer_free(buf_fused);
        buf_fused = nullptr;
    }
    if (ctx_fused != nullptr) {
        ggml_free(ctx_fused);
        ctx_fused = nullptr;
    }
    e_kv_abs.clear();
    d_knope_v.clear();
    d_k_nope_t.clear();
}

void llama_solokv_weights::reset() {
    reset_fused();
    if (buf_sidecar != nullptr) {
        ggml_backend_buffer_free(buf_sidecar);
        buf_sidecar = nullptr;
    }
    if (ctx_sidecar != nullptr) {
        ggml_free(ctx_sidecar);
        ctx_sidecar = nullptr;
    }
    e_k_rope.clear();
    d_k_rope.clear();
    e_k_nope.clear();
    d_k_nope.clear();
    e_v.clear();
    d_v.clear();
    fa_idx_of.fill(-1);
    il_fa0        = -1;
    il_fa_last    = -1;
    enabled       = false;
    from_embedded = false;
}

void llama_solokv_weights::init_layer_map(const llama_hparams & hparams) {
    fa_idx_of.fill(-1);
    il_fa0     = -1;
    il_fa_last = -1;
    int32_t fa = 0;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.is_recr(il)) {
            if (il_fa0 < 0) {
                il_fa0 = (int32_t) il;
            }
            il_fa_last    = (int32_t) il;
            fa_idx_of[il] = fa++;
        }
    }
}

ggml_type llama_solokv_weights::kv_type_k() const {
    return solokv_quant_to_ggml_type(quant_rope);
}

ggml_type llama_solokv_weights::kv_type_v() const {
    return solokv_quant_to_ggml_type(quant_abs);
}

bool llama_solokv_weights::try_load_embedded(llama_model & model, llama_model_loader & ml) {
    const int64_t kv_ver = gguf_find_key(ml.metadata, "solokv.version");
    if (kv_ver < 0) {
        return false;
    }
    auto get_u32 = [&](const char * k) -> uint32_t {
        const int64_t idx = gguf_find_key(ml.metadata, k);
        if (idx < 0) {
            throw std::runtime_error(format("SoloKV embedded GGUF missing key '%s'", k));
        }
        return gguf_get_val_u32(ml.metadata, idx);
    };
    auto get_str = [&](const char * k) -> std::string {
        const int64_t idx = gguf_find_key(ml.metadata, k);
        return idx < 0 ? "" : std::string(gguf_get_val_str(ml.metadata, idx));
    };

    reset();
    init_layer_map(model.hparams);

    l_fa            = get_u32("solokv.l_fa");
    n_head_kv       = get_u32("solokv.n_head_kv");
    head_dim        = get_u32("solokv.head_dim");
    d_rot           = get_u32("solokv.d_rot");
    d_nope          = get_u32("solokv.d_nope");
    d_slot          = get_u32("solokv.d_slot");
    block_rope_dims = get_u32("solokv.block_rope_dims");
    d_abs           = get_u32("solokv.d_abs");
    tier            = get_str("solokv.tier");
    quant_rope      = get_str("solokv.quant_rope");
    quant_abs       = get_str("solokv.quant_abs");
    model_id        = get_str("solokv.model_id");

    // Create embedded tensors unconditionally so loader tensor accounting matches even with SOLOKV_DISABLE=1
    ggml_backend_buffer_type_t buft = model.select_buft(il_fa0 >= 0 ? il_fa0 : 0);
    const llama_model_loader::ctx_key key { buft, false };
    auto it_ctx = ml.ctx_map.find(key);
    ggml_context * ctx = nullptr;
    if (it_ctx == ml.ctx_map.end()) {
        int max_n_tensors = ml.n_tensors + 1 + (int) model.hparams.n_layer() * 2 + 128;
        ggml_init_params gparams = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (size_t) max_n_tensors,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(gparams);
        if (!ctx) {
            throw std::runtime_error("SoloKV failed to create ggml context for embedded projections");
        }
        ml.ctx_map.emplace(key, ctx);
    } else {
        ctx = it_ctx->second.get();
    }

    auto load_emb_tensor = [&](const std::string & name, int64_t ne0, int64_t ne1) -> ggml_tensor * {
        const ggml_tensor * cur = ml.check_tensor_dims(name, { ne0, ne1 }, true, false);
        ggml_tensor * t = ggml_dup_tensor(ctx, cur);
        ggml_set_name(t, name.c_str());
        ml.n_created++;
        return t;
    };

    e_k_rope.resize(l_fa, nullptr);
    d_k_rope.resize(l_fa, nullptr);
    e_k_nope.resize(l_fa, nullptr);
    d_k_nope.resize(l_fa, nullptr);
    e_v.resize(l_fa, nullptr);
    d_v.resize(l_fa, nullptr);

    const int64_t D_kr = (int64_t) n_head_kv * d_rot;
    const int64_t D_kn = (int64_t) n_head_kv * d_nope;
    const int64_t D_kv = (int64_t) n_head_kv * head_dim;

    for (uint32_t l = 0; l < l_fa; ++l) {
        e_k_rope[l] = load_emb_tensor(format("solokv.fa.%u.e_k_rope", l), D_kr, (int64_t) block_rope_dims);
        d_k_rope[l] = load_emb_tensor(format("solokv.fa.%u.d_k_rope", l), (int64_t) block_rope_dims, D_kr);
        if (d_nope > 0) {
            e_k_nope[l] = load_emb_tensor(format("solokv.fa.%u.e_k_nope", l), D_kn, (int64_t) d_abs);
            d_k_nope[l] = load_emb_tensor(format("solokv.fa.%u.d_k_nope", l), (int64_t) d_abs, D_kn);
        }
        e_v[l] = load_emb_tensor(format("solokv.fa.%u.e_v", l), D_kv, (int64_t) d_abs);
        d_v[l] = load_emb_tensor(format("solokv.fa.%u.d_v", l), (int64_t) d_abs, D_kv);
    }

    if (!is_arch_supported(model.arch)) {
        LLAMA_LOG_WARN("[SoloKV-ggml] WARNING: embedded solokv.* projections detected, but architecture '%s' is not wired in this llama.cpp build yet (currently wired: %s); falling back to standard multi-layer KV.\n",
            llm_arch_name(model.arch), wired_archs_str());
        enabled       = false;
        from_embedded = true;
        return false;
    }

    if (solokv_disabled_by_env()) {
        LLAMA_LOG_INFO("[SoloKV-ggml] embedded projections detected but SOLOKV_DISABLE=1 is set; running standard baseline KV.\n");
        enabled       = false;
        from_embedded = true;
        return false;
    }

    uint32_t actual_fa = 0;
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        if (!model.hparams.is_recr(il)) {
            actual_fa++;
        }
    }
    if (il_fa0 < 0 || l_fa != actual_fa || n_head_kv != model.hparams.n_head_kv(il_fa0) || head_dim != model.hparams.n_embd_head_k(il_fa0)) {
        throw std::runtime_error(format(
            "[SoloKV-ggml] embedded shape mismatch: metadata has L_fa=%u G=%u hd=%u, model has L_fa=%u G=%u hd=%u",
            l_fa, n_head_kv, head_dim, actual_fa,
            il_fa0 >= 0 ? model.hparams.n_head_kv(il_fa0) : 0u,
            il_fa0 >= 0 ? model.hparams.n_embd_head_k(il_fa0) : 0u));
    }

    enabled       = true;
    from_embedded = true;
    LLAMA_LOG_INFO("[SoloKV-ggml] auto-activated embedded SoloKV (tier=%s, d_slot=%u [rot=%u/%s, abs=%u/%s], L_fa=%u -> 1 shared slot on layer %d)\n",
        tier.c_str(), d_slot, block_rope_dims, ggml_type_name(kv_type_k()), d_abs, ggml_type_name(kv_type_v()), l_fa, il_fa0);
    return true;
}

bool llama_solokv_weights::try_load_sidecar(llama_model & model, const char * path_override) {
    if (solokv_disabled_by_env()) {
        return false;
    }
    const char * env_path = (path_override && path_override[0] != '\0') ? path_override : std::getenv("SOLOKV_CACHES");
    if (env_path == nullptr || env_path[0] == '\0') {
        return enabled;
    }
    if (!is_arch_supported(model.arch)) {
        LLAMA_LOG_WARN("[SoloKV-ggml] WARNING: --solokv-caches / SOLOKV_CACHES ('%s') specified, but architecture '%s' is not wired in this llama.cpp build yet (currently wired: %s); ignoring sidecar and falling back to standard multi-layer KV.\n",
            env_path, llm_arch_name(model.arch), wired_archs_str());
        return false;
    }

    if (from_embedded) {
        reset_fused();
        e_k_rope.clear();
        d_k_rope.clear();
        e_k_nope.clear();
        d_k_nope.clear();
        e_v.clear();
        d_v.clear();
        from_embedded = false;
        enabled       = false;
    } else {
        reset();
    }

    path = env_path;
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ &meta_ctx };
    struct gguf_context * gctx = gguf_init_from_file(path.c_str(), gparams);
    if (gctx == nullptr || meta_ctx == nullptr) {
        if (gctx) {
            gguf_free(gctx);
        }
        if (meta_ctx) {
            ggml_free(meta_ctx);
        }
        throw std::runtime_error(format("[SoloKV-ggml] failed to open sidecar GGUF '%s'", path.c_str()));
    }

    auto get_u32 = [&](const char * k) -> uint32_t {
        const int64_t idx = gguf_find_key(gctx, k);
        if (idx < 0) {
            gguf_free(gctx);
            ggml_free(meta_ctx);
            throw std::runtime_error(format("[SoloKV-ggml] sidecar '%s' missing key '%s'", path.c_str(), k));
        }
        return gguf_get_val_u32(gctx, idx);
    };
    auto get_str = [&](const char * k) -> std::string {
        const int64_t idx = gguf_find_key(gctx, k);
        return idx < 0 ? "" : std::string(gguf_get_val_str(gctx, idx));
    };

    init_layer_map(model.hparams);
    l_fa            = get_u32("solokv.l_fa");
    n_head_kv       = get_u32("solokv.n_head_kv");
    head_dim        = get_u32("solokv.head_dim");
    d_rot           = get_u32("solokv.d_rot");
    d_nope          = get_u32("solokv.d_nope");
    d_slot          = get_u32("solokv.d_slot");
    block_rope_dims = get_u32("solokv.block_rope_dims");
    d_abs           = get_u32("solokv.d_abs");
    tier            = get_str("solokv.tier");
    quant_rope      = get_str("solokv.quant_rope");
    quant_abs       = get_str("solokv.quant_abs");
    model_id        = get_str("solokv.model_id");

    uint32_t actual_fa = 0;
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        if (!model.hparams.is_recr(il)) {
            actual_fa++;
        }
    }
    if (il_fa0 < 0 || l_fa != actual_fa || n_head_kv != model.hparams.n_head_kv(il_fa0) || head_dim != model.hparams.n_embd_head_k(il_fa0)) {
        gguf_free(gctx);
        ggml_free(meta_ctx);
        throw std::runtime_error(format(
            "[SoloKV-ggml] sidecar shape mismatch: file has L_fa=%u G=%u hd=%u, model has L_fa=%u G=%u hd=%u",
            l_fa, n_head_kv, head_dim, actual_fa,
            il_fa0 >= 0 ? model.hparams.n_head_kv(il_fa0) : 0u,
            il_fa0 >= 0 ? model.hparams.n_embd_head_k(il_fa0) : 0u));
    }

    ggml_backend_buffer_type_t buft = model.select_buft(il_fa0 >= 0 ? il_fa0 : 0);
    ctx_sidecar = meta_ctx;
    buf_sidecar = ggml_backend_alloc_ctx_tensors_from_buft(ctx_sidecar, buft);
    if (buf_sidecar == nullptr) {
        gguf_free(gctx);
        reset();
        throw std::runtime_error("[SoloKV-ggml] failed to allocate backend buffer for sidecar projections");
    }

    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        gguf_free(gctx);
        reset();
        throw std::runtime_error(format("[SoloKV-ggml] cannot read sidecar file '%s'", path.c_str()));
    }
    const size_t data_offset = gguf_get_data_offset(gctx);
    const int64_t n_tensors  = gguf_get_n_tensors(gctx);
    std::vector<uint8_t> tmp_buf;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tname = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t    = ggml_get_tensor(ctx_sidecar, tname);
        if (!t) {
            continue;
        }
        const size_t off = data_offset + gguf_get_tensor_offset(gctx, i);
        const size_t nb  = ggml_nbytes(t);
        tmp_buf.resize(nb);
        fin.seekg((std::streamoff) off, std::ios::beg);
        fin.read(reinterpret_cast<char *>(tmp_buf.data()), (std::streamsize) nb);
        if (!fin) {
            gguf_free(gctx);
            reset();
            throw std::runtime_error(format("[SoloKV-ggml] truncated tensor '%s' in '%s'", tname, path.c_str()));
        }
        ggml_backend_tensor_set(t, tmp_buf.data(), 0, nb);
    }

    e_k_rope.resize(l_fa, nullptr);
    d_k_rope.resize(l_fa, nullptr);
    e_k_nope.resize(l_fa, nullptr);
    d_k_nope.resize(l_fa, nullptr);
    e_v.resize(l_fa, nullptr);
    d_v.resize(l_fa, nullptr);

    for (uint32_t l = 0; l < l_fa; ++l) {
        e_k_rope[l] = ggml_get_tensor(ctx_sidecar, format("solokv.fa.%u.e_k_rope", l).c_str());
        d_k_rope[l] = ggml_get_tensor(ctx_sidecar, format("solokv.fa.%u.d_k_rope", l).c_str());
        if (d_nope > 0) {
            e_k_nope[l] = ggml_get_tensor(ctx_sidecar, format("solokv.fa.%u.e_k_nope", l).c_str());
            d_k_nope[l] = ggml_get_tensor(ctx_sidecar, format("solokv.fa.%u.d_k_nope", l).c_str());
        }
        e_v[l] = ggml_get_tensor(ctx_sidecar, format("solokv.fa.%u.e_v", l).c_str());
        d_v[l] = ggml_get_tensor(ctx_sidecar, format("solokv.fa.%u.d_v", l).c_str());
        if (!e_k_rope[l] || !d_k_rope[l] || !e_v[l] || !d_v[l] || (d_nope > 0 && (!e_k_nope[l] || !d_k_nope[l]))) {
            gguf_free(gctx);
            reset();
            throw std::runtime_error(format("[SoloKV-ggml] missing projection tensors for layer %u in '%s'", l, path.c_str()));
        }
    }

    gguf_free(gctx);
    enabled = true;
    LLAMA_LOG_INFO("[SoloKV-ggml] loaded sidecar '%s' (tier=%s, d_slot=%u [rot=%u/%s, abs=%u/%s], L_fa=%u -> 1 shared slot on layer %d)\n",
        path.c_str(), tier.c_str(), d_slot, block_rope_dims, ggml_type_name(kv_type_k()), d_abs, ggml_type_name(kv_type_v()), l_fa, il_fa0);
    return true;
}

void llama_solokv_weights::finalize_fused_weights(llama_model & model) {
    reset_fused();
    if (!enabled || l_fa == 0) {
        return;
    }
    if (d_nope == 0) {
        e_kv_abs  = e_v;
        d_knope_v = d_v;
        d_k_nope_t.assign(l_fa, nullptr);
        return;
    }

    const int64_t D_kn = (int64_t) n_head_kv * d_nope;
    const int64_t D_kv = (int64_t) n_head_kv * head_dim;
    const int64_t D_in = D_kn + D_kv;

    ggml_init_params gparams = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (size_t) (3 * l_fa + 4),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ctx_fused = ggml_init(gparams);
    if (ctx_fused == nullptr) {
        throw std::runtime_error("[SoloKV-ggml] failed to create ggml context for fused projections");
    }

    e_kv_abs.resize(l_fa, nullptr);
    d_knope_v.resize(l_fa, nullptr);
    d_k_nope_t.resize(l_fa, nullptr);

    for (uint32_t l = 0; l < l_fa; ++l) {
        const bool same_e = (e_k_nope[l]->type == e_v[l]->type) && !ggml_is_quantized(e_v[l]->type);
        const bool same_d = (d_k_nope[l]->type == d_v[l]->type) && !ggml_is_quantized(d_v[l]->type);
        const ggml_type type_e  = same_e ? e_v[l]->type : GGML_TYPE_F32;
        const ggml_type type_d  = same_d ? d_v[l]->type : GGML_TYPE_F32;
        const ggml_type type_dt = (!ggml_is_quantized(d_k_nope[l]->type)) ? d_k_nope[l]->type : GGML_TYPE_F32;

        e_kv_abs[l]   = ggml_new_tensor_2d(ctx_fused, type_e,  D_in, (int64_t) d_abs);
        d_knope_v[l]  = ggml_new_tensor_2d(ctx_fused, type_d,  (int64_t) d_abs, D_in);
        d_k_nope_t[l] = ggml_new_tensor_3d(ctx_fused, type_dt, (int64_t) d_nope, (int64_t) d_abs, (int64_t) n_head_kv);
        ggml_set_name(e_kv_abs[l],   format("solokv.fa.%u.e_kv_abs",   l).c_str());
        ggml_set_name(d_knope_v[l],  format("solokv.fa.%u.d_knope_v",  l).c_str());
        ggml_set_name(d_k_nope_t[l], format("solokv.fa.%u.d_k_nope_t", l).c_str());
    }

    ggml_backend_buffer_type_t buft = model.select_buft(il_fa0 >= 0 ? il_fa0 : 0);
    buf_fused = ggml_backend_alloc_ctx_tensors_from_buft(ctx_fused, buft);
    if (buf_fused == nullptr) {
        reset_fused();
        throw std::runtime_error("[SoloKV-ggml] failed to allocate backend buffer for fused projections");
    }

    std::vector<uint8_t> raw_a;
    std::vector<uint8_t> raw_b;
    std::vector<uint8_t> raw_dst;
    std::vector<float>   f32_a;
    std::vector<float>   f32_b;

    for (uint32_t l = 0; l < l_fa; ++l) {
        // Pack e_kv_abs [D_kn + D_kv, d_abs] row-by-row
        if (e_k_nope[l]->type == e_v[l]->type && e_kv_abs[l]->type == e_v[l]->type) {
            const size_t row_kn  = ggml_row_size(e_kv_abs[l]->type, D_kn);
            const size_t row_kv  = ggml_row_size(e_kv_abs[l]->type, D_kv);
            const size_t row_dst = row_kn + row_kv;
            raw_a.resize(ggml_nbytes(e_k_nope[l]));
            raw_b.resize(ggml_nbytes(e_v[l]));
            raw_dst.resize(ggml_nbytes(e_kv_abs[l]));
            ggml_backend_tensor_get(e_k_nope[l], raw_a.data(), 0, raw_a.size());
            ggml_backend_tensor_get(e_v[l],      raw_b.data(), 0, raw_b.size());
            for (uint32_t r = 0; r < d_abs; ++r) {
                std::memcpy(raw_dst.data() + r * row_dst,          raw_a.data() + r * row_kn, row_kn);
                std::memcpy(raw_dst.data() + r * row_dst + row_kn, raw_b.data() + r * row_kv, row_kv);
            }
            ggml_backend_tensor_set(e_kv_abs[l], raw_dst.data(), 0, raw_dst.size());
        } else {
            solokv_tensor_to_f32_host(e_k_nope[l], f32_a);
            solokv_tensor_to_f32_host(e_v[l],      f32_b);
            std::vector<float> dst((size_t) (D_in * d_abs));
            for (uint32_t r = 0; r < d_abs; ++r) {
                std::memcpy(dst.data() + (size_t) r * D_in,        f32_a.data() + (size_t) r * D_kn, (size_t) D_kn * sizeof(float));
                std::memcpy(dst.data() + (size_t) r * D_in + D_kn, f32_b.data() + (size_t) r * D_kv, (size_t) D_kv * sizeof(float));
            }
            ggml_backend_tensor_set(e_kv_abs[l], dst.data(), 0, dst.size() * sizeof(float));
        }

        // Pack d_knope_v [d_abs, D_kn + D_kv] by stacking rows [d_k_nope; d_v]
        if (d_k_nope[l]->type == d_v[l]->type && d_knope_v[l]->type == d_v[l]->type) {
            raw_a.resize(ggml_nbytes(d_k_nope[l]));
            raw_b.resize(ggml_nbytes(d_v[l]));
            ggml_backend_tensor_get(d_k_nope[l], raw_a.data(), 0, raw_a.size());
            ggml_backend_tensor_get(d_v[l],      raw_b.data(), 0, raw_b.size());
            ggml_backend_tensor_set(d_knope_v[l], raw_a.data(), 0,            raw_a.size());
            ggml_backend_tensor_set(d_knope_v[l], raw_b.data(), raw_a.size(), raw_b.size());
        } else {
            solokv_tensor_to_f32_host(d_k_nope[l], f32_a);
            solokv_tensor_to_f32_host(d_v[l],      f32_b);
            ggml_backend_tensor_set(d_knope_v[l], f32_a.data(), 0,                             f32_a.size() * sizeof(float));
            ggml_backend_tensor_set(d_knope_v[l], f32_b.data(), f32_a.size() * sizeof(float), f32_b.size() * sizeof(float));
        }

        // Pack d_k_nope_t [d_nope, d_abs, G] from d_k_nope [d_abs, G * d_nope] for matrix-absorbed decode
        const size_t elem_sz = ggml_type_size(d_k_nope_t[l]->type);
        if (d_k_nope[l]->type == d_k_nope_t[l]->type && (elem_sz == 2 || elem_sz == 4)) {
            raw_a.resize(ggml_nbytes(d_k_nope[l]));
            raw_dst.resize(ggml_nbytes(d_k_nope_t[l]));
            ggml_backend_tensor_get(d_k_nope[l], raw_a.data(), 0, raw_a.size());
            if (elem_sz == 2) {
                const auto * src = reinterpret_cast<const uint16_t *>(raw_a.data());
                auto *       dst = reinterpret_cast<uint16_t *>(raw_dst.data());
                for (uint32_t g = 0; g < n_head_kv; ++g) {
                    for (uint32_t d = 0; d < d_nope; ++d) {
                        const uint16_t * srow = src + ((size_t) g * d_nope + d) * d_abs;
                        for (uint32_t a = 0; a < d_abs; ++a) {
                            dst[((size_t) g * d_abs + a) * d_nope + d] = srow[a];
                        }
                    }
                }
            } else {
                const auto * src = reinterpret_cast<const uint32_t *>(raw_a.data());
                auto *       dst = reinterpret_cast<uint32_t *>(raw_dst.data());
                for (uint32_t g = 0; g < n_head_kv; ++g) {
                    for (uint32_t d = 0; d < d_nope; ++d) {
                        const uint32_t * srow = src + ((size_t) g * d_nope + d) * d_abs;
                        for (uint32_t a = 0; a < d_abs; ++a) {
                            dst[((size_t) g * d_abs + a) * d_nope + d] = srow[a];
                        }
                    }
                }
            }
            ggml_backend_tensor_set(d_k_nope_t[l], raw_dst.data(), 0, raw_dst.size());
        } else {
            solokv_tensor_to_f32_host(d_k_nope[l], f32_a);
            std::vector<float> dst(f32_a.size());
            for (uint32_t g = 0; g < n_head_kv; ++g) {
                for (uint32_t d = 0; d < d_nope; ++d) {
                    const float * srow = f32_a.data() + ((size_t) g * d_nope + d) * d_abs;
                    for (uint32_t a = 0; a < d_abs; ++a) {
                        dst[((size_t) g * d_abs + a) * d_nope + d] = srow[a];
                    }
                }
            }
            ggml_backend_tensor_set(d_k_nope_t[l], dst.data(), 0, dst.size() * sizeof(float));
        }
    }
}

// Per-ubatch SoloKV metadata: historical cell positions and current-ubatch mask
class llm_graph_input_solokv : public llm_graph_input_i {
public:
    llm_graph_input_solokv(const llama_kv_cache_context * mctx_attn) : mctx(mctx_attn) {}
    ~llm_graph_input_solokv() override = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx == nullptr || cell_pos_f32 == nullptr) {
            return;
        }
        mctx->set_input_solokv(cell_pos_f32, cur_tok_f32, is_cur_f32, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (params.mctx == nullptr) {
            return false;
        }
        const auto * mctx_hyb  = static_cast<const llama_memory_hybrid_context *>(params.mctx);
        const auto * mctx_attn = mctx_hyb->get_attn();
        mctx = mctx_attn;

        bool cur_cold_seq = false;
        const bool cur_has_hist = mctx_attn->has_solokv_history(&cur_cold_seq);
        const int64_t cur_n_tot = compute_n_total(mctx_attn);
        return n_total == cur_n_tot &&
               n_tokens_built == params.ubatch.n_tokens &&
               has_hist == cur_has_hist &&
               is_cold_seq == cur_cold_seq;
    }

    static int64_t compute_n_total(const llama_kv_cache_context * mctx_attn) {
        return (int64_t) mctx_attn->get_n_kv() * (int64_t) mctx_attn->get_solokv_n_stream();
    }

    ggml_tensor * cell_pos_f32 = nullptr; // F32 [1, n_total]
    ggml_tensor * cur_tok_f32  = nullptr; // F32 [1, n_total]
    ggml_tensor * is_cur_f32   = nullptr; // F32 [1, n_total]

    const llama_kv_cache_context * mctx = nullptr;
    int64_t  n_total        = 0;
    uint32_t n_tokens_built = 0;
    bool     has_hist       = true;
    bool     is_cold_seq    = false;
};

static ggml_tensor * solokv_to_type(ggml_context * ctx, ggml_tensor * t, ggml_type type) {
    return t->type == type ? t : ggml_cast(ctx, t, type);
}

static ggml_tensor * solokv_cont(ggml_context * ctx, ggml_tensor * t) {
    return ggml_is_contiguous(t) ? t : ggml_cont(ctx, t);
}

struct solokv_f32_compute_scope {
    ggml_context * ctx;
    ggml_type      prev;
    explicit solokv_f32_compute_scope(ggml_context * c) : ctx(c), prev(ggml_get_compute_type(c)) {
        ggml_set_compute_type(ctx, GGML_TYPE_F32);
    }
    ~solokv_f32_compute_scope() {
        ggml_set_compute_type(ctx, prev);
    }
};

static ggml_tensor * solokv_build_rope_pos(llm_graph_context & g, ggml_tensor * pos_1d, int64_t n_items, int il) {
    const llama_rope_params rp = g.model.get_rope_params(g.cparams, il);
    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        return ggml_reshape_1d(g.ctx0, ggml_cont(g.ctx0, ggml_repeat_4d(g.ctx0, pos_1d, n_items, 4, 1, 1)), 4 * n_items);
    }
    return pos_1d;
}

llm_graph_input_solokv * llm_solokv_build_inp(
        llm_graph_context &            g,
        llm_solokv_graph_state &       st,
        const llama_kv_cache_context * mctx_attn) {
    auto inp = std::make_unique<llm_graph_input_solokv>(mctx_attn);
    inp->n_total        = llm_graph_input_solokv::compute_n_total(mctx_attn);
    inp->n_tokens_built = (uint32_t) g.n_tokens;
    inp->has_hist       = mctx_attn->has_solokv_history(&inp->is_cold_seq);

    if (inp->has_hist || !inp->is_cold_seq) {
        inp->cell_pos_f32 = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, 1, inp->n_total);
        inp->cur_tok_f32  = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, 1, inp->n_total);
        inp->is_cur_f32   = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, 1, inp->n_total);
        for (ggml_tensor * t : { inp->cell_pos_f32, inp->cur_tok_f32, inp->is_cur_f32 }) {
            ggml_set_input(t);
            ggml_build_forward_expand(g.gf, t);
        }
    }

    st.inp = (llm_graph_input_solokv *) g.res->add_input(std::move(inp));
    return st.inp;
}

bool llm_solokv_has_hist(const llm_solokv_graph_state & st) {
    return st.inp != nullptr && st.inp->has_hist;
}

void llm_solokv_encode_layer(
        llm_graph_context &      g,
        llm_solokv_graph_state & st,
        ggml_tensor *            k_pre_rope,
        ggml_tensor *            v_cur,
        int                      il) {
    ggml_context * ctx0 = g.ctx0;
    solokv_f32_compute_scope f32_scope(ctx0);

    const auto & skv     = g.model.solokv;
    const int32_t fa_idx = skv.fa_idx_of[il];
    const int64_t hd     = g.hparams.n_embd_head_k(il);
    const int64_t G      = g.hparams.n_head_kv(il);
    const int64_t T      = g.n_tokens;

    ggml_tensor * k_pre_f32 = solokv_to_type(ctx0, k_pre_rope, GGML_TYPE_F32);
    ggml_tensor * v_pre_f32 = solokv_to_type(ctx0, v_cur,      GGML_TYPE_F32);

    ggml_tensor * kr_view = ggml_view_3d(ctx0, k_pre_f32, skv.d_rot, G, T, k_pre_f32->nb[1], k_pre_f32->nb[2], 0);
    ggml_tensor * kr_pre  = ggml_reshape_2d(ctx0, solokv_cont(ctx0, kr_view), (int64_t) skv.d_rot * G, T);
    ggml_tensor * dc_r    = ggml_mul_mat(ctx0, skv.e_k_rope[fa_idx], kr_pre);

    ggml_tensor * v_flat = ggml_reshape_2d(ctx0, solokv_cont(ctx0, v_pre_f32), hd * G, T);
    ggml_tensor * dc_a   = nullptr;
    if (skv.d_nope > 0 && skv.e_kv_abs[fa_idx]) {
        ggml_tensor * kn_view   = ggml_view_3d(ctx0, k_pre_f32, skv.d_nope, G, T,
                k_pre_f32->nb[1], k_pre_f32->nb[2], (size_t) skv.d_rot * sizeof(float));
        ggml_tensor * kn_pre    = ggml_reshape_2d(ctx0, solokv_cont(ctx0, kn_view), (int64_t) skv.d_nope * G, T);
        ggml_tensor * kv_abs_in = ggml_concat(ctx0, kn_pre, v_flat, 0);
        dc_a = ggml_mul_mat(ctx0, skv.e_kv_abs[fa_idx], kv_abs_in);
    } else {
        dc_a = ggml_mul_mat(ctx0, skv.e_v[fa_idx], v_flat);
    }

    st.c_rot_acc = st.c_rot_acc ? ggml_add(ctx0, st.c_rot_acc, dc_r) : dc_r;
    st.c_abs_acc = st.c_abs_acc ? ggml_add(ctx0, st.c_abs_acc, dc_a) : dc_a;
}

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
        bool                      is_qsa) {
    ggml_context * ctx0   = g.ctx0;
    ggml_cgraph  * gf     = g.gf;
    const auto &   skv    = g.model.solokv;
    const int32_t  fa_idx = skv.fa_idx_of[il];
    const int32_t  il0    = skv.il_fa0;
    const int64_t  hd     = g.hparams.n_embd_head_k(il);
    const int64_t  H      = g.hparams.n_head(il);
    const int64_t  G      = g.hparams.n_head_kv(il);
    const int64_t  n_rep  = H / G;
    const int64_t  d_rot  = skv.d_rot;
    const int64_t  d_nope = skv.d_nope;
    const int64_t  d_abs  = skv.d_abs;
    const int64_t  T      = g.n_tokens;

    if (q_cur->type == GGML_TYPE_BF16) {
        q_cur = ggml_cast(ctx0, q_cur, GGML_TYPE_F32);
    }

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);
    if (kv_rows) {
        ggml_build_forward_expand(gf, kv_rows);
        ggml_build_forward_expand(gf, kq_mask);
    }

    const auto *  mctx_cur = inp->mctx;
    const int64_t n_kv_cur = mctx_cur->get_n_kv();
    const int64_t n_stream = mctx_cur->get_solokv_n_stream();

    ggml_tensor * cur = nullptr;

    // Path A: Cold-prefill zero-overhead native FlashAttention when no historical tokens exist
    if (!st.inp->has_hist && st.inp->is_cold_seq) {
        ggml_tensor * k_f32 = solokv_cont(ctx0, solokv_to_type(ctx0, k_cur, GGML_TYPE_F32));
        ggml_tensor * v_f32 = solokv_cont(ctx0, solokv_to_type(ctx0, v_cur, GGML_TYPE_F32));
        const int64_t n_tps = T / n_stream;
        ggml_tensor * k_4d  = ggml_reshape_4d(ctx0, k_f32, hd, G, n_tps, n_stream);
        ggml_tensor * v_4d  = ggml_reshape_4d(ctx0, v_f32, hd, G, n_tps, n_stream);
        ggml_tensor * k_fin = (n_kv_cur > n_tps) ? ggml_pad(ctx0, k_4d, 0, 0, n_kv_cur - n_tps, 0) : k_4d;
        ggml_tensor * v_fin = (n_kv_cur > n_tps) ? ggml_pad(ctx0, v_4d, 0, 0, n_kv_cur - n_tps, 0) : v_4d;

        if (kv_rows) {
            const int64_t n_slices = kv_rows->ne[1];
            const int64_t n_group  = is_qsa ? (kq_mask->ne[1] / n_slices) : kq_mask->ne[1];
            const int64_t n_q_pad  = n_group * n_slices;
            ggml_tensor * mask_4d  = is_qsa ? ggml_reshape_4d(ctx0, kq_mask, kq_mask->ne[0], n_group, 1, n_slices) : kq_mask;
            ggml_tensor * q_in     = (n_q_pad > T || is_qsa) ? ggml_pad(ctx0, q_cur, 0, 0, n_q_pad - T, 0) : q_cur;
            cur = g.build_attn_mha(q_in, k_fin, v_fin, mask_4d, kv_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
            cur = ggml_view_2d(ctx0, cur, cur->ne[0], T, cur->nb[1], 0);
        } else {
            ggml_tensor * mask_4d = is_qsa
                ? ggml_reshape_4d(ctx0, kq_mask, kq_mask->ne[0], kq_mask->ne[1] / n_stream, 1, n_stream)
                : kq_mask;
            cur = g.build_attn_mha(q_cur, k_fin, v_fin, mask_4d, nullptr, nullptr, nullptr, nullptr, nullptr, n_kv_max, kq_scale, il);
        }
    } else {
        solokv_f32_compute_scope f32_scope(ctx0);

        ggml_tensor * C_rot_view = mctx_cur->get_k(ctx0, il0); // [block_rope_dims, 1, n_kv_cur, n_stream]
        ggml_tensor * C_abs_view = mctx_cur->get_v(ctx0, il0); // [d_abs,           1, n_kv_cur, n_stream]
        ggml_tensor * C_rot_raw  = mctx_cur->get_k_storage(il0);
        ggml_tensor * C_abs_raw  = mctx_cur->get_v_storage(il0);
        const int64_t n_total    = st.inp->n_total;

        ggml_tensor * C_rot_2d = (n_stream == 1)
            ? ggml_view_2d(ctx0, C_rot_raw, C_rot_raw->ne[0], n_kv_cur, C_rot_raw->nb[1], C_rot_view->view_offs)
            : ggml_reshape_2d(ctx0, ggml_cont(ctx0, C_rot_view), C_rot_view->ne[0], n_total);
        ggml_tensor * C_abs_2d = (n_stream == 1)
            ? ggml_view_2d(ctx0, C_abs_raw, C_abs_raw->ne[0], n_kv_cur, C_abs_raw->nb[1], C_abs_view->view_offs)
            : ggml_reshape_2d(ctx0, ggml_cont(ctx0, C_abs_view), C_abs_view->ne[0], n_total);

        ggml_tensor * k_cur_f32 = solokv_cont(ctx0, solokv_to_type(ctx0, k_cur, GGML_TYPE_F32));
        ggml_tensor * v_cur_f32 = solokv_cont(ctx0, solokv_to_type(ctx0, v_cur, GGML_TYPE_F32));
        ggml_tensor * k_cur_pad = ggml_pad(ctx0, ggml_reshape_2d(ctx0, k_cur_f32, hd * G, T), 0, 1, 0, 0);

        // Path C: DELOS matrix-absorbed latent decode for S <= 16 (decode and MTP verify)
        if (st.inp->has_hist && T <= 16) {
            int64_t       n_cells  = 0;
            int64_t       n_slices = 0;
            int64_t       n_group  = 0;
            ggml_tensor * mask_4d  = nullptr;
            ggml_tensor * idx_1d   = nullptr;

            if (kv_rows) {
                n_cells  = kv_rows->ne[0];
                n_slices = kv_rows->ne[1];
                n_group  = is_qsa ? (kq_mask->ne[1] / n_slices) : kq_mask->ne[1];
                mask_4d  = is_qsa ? ggml_reshape_4d(ctx0, kq_mask, n_cells, n_group, 1, n_slices) : kq_mask;
                ggml_tensor * sel_f = ggml_cast(ctx0, ggml_reshape_1d(ctx0, kv_rows, n_cells * n_slices), GGML_TYPE_F32);
                idx_1d = ggml_cast(ctx0, ggml_clamp(ctx0, sel_f, 0.0f, (float) (n_total - 1)), GGML_TYPE_I32);
            } else {
                n_cells  = n_kv_cur;
                n_slices = n_stream;
                n_group  = T / n_stream;
                mask_4d  = is_qsa ? ggml_reshape_4d(ctx0, kq_mask, n_cells, n_group, 1, n_slices) : kq_mask;
                idx_1d   = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) (n_cells * n_slices), 1.0f), GGML_TYPE_I32);
            }

            const int64_t n_tot   = n_cells * n_slices;
            const int64_t n_q_pad = n_group * n_slices;
            ggml_tensor * q_f32   = solokv_cont(ctx0, solokv_to_type(ctx0, q_cur, GGML_TYPE_F32));
            ggml_tensor * q_pad   = (n_q_pad > T) ? ggml_pad(ctx0, q_f32, 0, 0, n_q_pad - T, 0) : q_f32;
            ggml_tensor * q_4d    = ggml_reshape_4d(ctx0, q_pad, hd, H, n_group, n_slices);

            // 1. Gather shared quantized latents and cell metadata
            ggml_tensor * c_rot_sel  = ggml_get_rows(ctx0, C_rot_2d, idx_1d);
            ggml_tensor * c_abs_sel  = ggml_get_rows(ctx0, C_abs_2d, idx_1d);
            ggml_tensor * tok_f      = ggml_get_rows(ctx0, st.inp->cur_tok_f32, idx_1d);
            ggml_tensor * is_cur_raw = ggml_get_rows(ctx0, st.inp->is_cur_f32,  idx_1d);
            ggml_tensor * is_cur_4d  = ggml_reshape_4d(ctx0, is_cur_raw, n_cells, 1, 1, n_slices);
            ggml_tensor * m_hist_4d  = ggml_scale_bias(ctx0, is_cur_4d, -1.0f, 1.0f);

            // 2. Reconstruct and apply historical RoPE to narrow d_rot slice only
            ggml_tensor * k_rot_pre  = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, skv.d_k_rope[fa_idx], c_rot_sel), d_rot, G, n_tot);
            ggml_tensor * pos_f      = ggml_get_rows(ctx0, st.inp->cell_pos_f32, idx_1d);
            ggml_tensor * pos_1      = ggml_reshape_1d(ctx0, ggml_cast(ctx0, pos_f, GGML_TYPE_I32), n_tot);
            ggml_tensor * k_rot_hist = g.build_rope(k_rot_pre, solokv_build_rope_pos(g, pos_1, n_tot, il), il);
            ggml_tensor * k_rot_p    = ggml_permute(ctx0, ggml_reshape_4d(ctx0, k_rot_hist, d_rot, G, n_cells, n_slices), 0, 2, 1, 3);

            ggml_tensor * q_rot_view = (d_rot < hd)
                ? ggml_view_4d(ctx0, q_4d, d_rot, H, n_group, n_slices, q_4d->nb[1], q_4d->nb[2], q_4d->nb[3], 0)
                : q_4d;
            ggml_tensor * q_rot_p = ggml_cont(ctx0, ggml_permute(ctx0, q_rot_view, 0, 2, 1, 3));
            ggml_tensor * kq_hist = ggml_mul_mat(ctx0, k_rot_p, q_rot_p); // [n_cells, n_group, H, n_slices]

            // 3. Absorb d_k_nope into q_nope -> q_tilde [d_abs, H, n_q_pad] and score directly against c_abs_sel
            ggml_tensor * c_abs_4d = ggml_reshape_4d(ctx0, c_abs_sel, d_abs, n_cells, 1, n_slices);
            if (d_nope > 0 && skv.d_k_nope_t[fa_idx]) {
                ggml_tensor * q_nope_view = ggml_view_3d(ctx0, q_pad, d_nope, H, n_q_pad,
                        q_pad->nb[1], q_pad->nb[2], (size_t) d_rot * sizeof(float));
                ggml_tensor * q_nope_4d   = ggml_reshape_4d(ctx0, solokv_cont(ctx0, q_nope_view), d_nope, n_rep, G, n_q_pad);
                ggml_tensor * q_tilde_raw = ggml_mul_mat(ctx0, skv.d_k_nope_t[fa_idx], q_nope_4d); // [d_abs, n_rep, G, n_q_pad]
                ggml_tensor * q_tilde_4d  = ggml_reshape_4d(ctx0, q_tilde_raw, d_abs, H, n_group, n_slices);
                ggml_tensor * q_tilde_p   = ggml_cont(ctx0, ggml_permute(ctx0, q_tilde_4d, 0, 2, 1, 3));
                kq_hist = ggml_add(ctx0, kq_hist, ggml_mul_mat(ctx0, c_abs_4d, q_tilde_p));
            }

            // 4. Exact current-ubatch logits via compact [T+1, n_q_pad, H] dot-product table
            const int64_t n_t1       = T + 1;
            ggml_tensor * k_cp       = ggml_permute(ctx0, ggml_reshape_4d(ctx0, k_cur_pad, hd, G, n_t1, 1), 0, 2, 1, 3);
            ggml_tensor * q_all_p    = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_4d(ctx0, q_pad, hd, H, n_q_pad, 1), 0, 2, 1, 3));
            ggml_tensor * kq_cur_tbl = ggml_mul_mat(ctx0, k_cp, q_all_p); // [n_t1, n_q_pad, H, 1]
            ggml_tensor * kq_tbl_p   = ggml_cont(ctx0, ggml_permute(ctx0,
                    ggml_reshape_4d(ctx0, kq_cur_tbl, n_t1, n_group, n_slices, H), 2, 0, 3, 1)); // [n_group, H, n_t1, n_slices]
            ggml_tensor * kq_tbl_2d  = ggml_reshape_2d(ctx0, kq_tbl_p, n_group * H, n_t1 * n_slices);

            ggml_tensor * tok_slice_i = nullptr;
            if (n_slices == 1) {
                tok_slice_i = ggml_reshape_1d(ctx0, ggml_cast(ctx0, tok_f, GGML_TYPE_I32), n_tot);
            } else {
                ggml_tensor * s_off = ggml_reshape_2d(ctx0,
                        ggml_scale(ctx0, ggml_arange(ctx0, 0.0f, (float) n_slices, 1.0f), (float) n_t1), 1, n_slices);
                ggml_tensor * tok_s = ggml_add(ctx0, ggml_reshape_2d(ctx0, tok_f, n_cells, n_slices), s_off);
                tok_slice_i = ggml_reshape_1d(ctx0, ggml_cast(ctx0, tok_s, GGML_TYPE_I32), n_tot);
            }
            ggml_tensor * kq_cur_g = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, kq_tbl_2d, tok_slice_i), n_group, H, n_cells, n_slices);
            ggml_tensor * kq_cur   = ggml_cont(ctx0, ggml_permute(ctx0, kq_cur_g, 1, 2, 0, 3)); // [n_cells, n_group, H, n_slices]

            ggml_tensor * kq = ggml_add(ctx0, ggml_mul(ctx0, kq_hist, m_hist_4d), kq_cur);
            if (g.hparams.attn_soft_cap) {
                kq = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, kq, 1.0f / g.hparams.f_attn_logit_softcapping)),
                        g.hparams.f_attn_logit_softcapping);
            }
            ggml_tensor * probs = ggml_soft_max_ext(ctx0, kq, solokv_cont(ctx0, mask_4d), kq_scale, g.hparams.f_max_alibi_bias);

            // 5. Pool c_bar in latent d_abs space and project 16*n_q_pad vectors through d_v
            ggml_tensor * probs_hist = ggml_mul(ctx0, probs, m_hist_4d);
            ggml_tensor * c_abs_t    = ggml_cont(ctx0, ggml_transpose(ctx0, c_abs_4d)); // [n_cells, d_abs, 1, n_slices]
            ggml_tensor * c_bar      = ggml_mul_mat(ctx0, c_abs_t, probs_hist);         // [d_abs, n_group, H, n_slices]
            ggml_tensor * c_bar_hq   = ggml_cont(ctx0, ggml_permute(ctx0, c_bar, 0, 2, 1, 3));
            ggml_tensor * c_bar_4d   = ggml_reshape_4d(ctx0, c_bar_hq, d_abs, n_rep, G, n_q_pad);
            ggml_tensor * d_v_4d     = ggml_reshape_4d(ctx0, skv.d_v[fa_idx], d_abs, hd, G, 1);
            ggml_tensor * out_hist   = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, d_v_4d, c_bar_4d), hd * H, n_q_pad);

            // 6. Add exact current-ubatch value contribution
            ggml_tensor * out_cur = nullptr;
            if (T == 1 && n_q_pad == 1) {
                ggml_tensor * w_cur     = ggml_reshape_4d(ctx0, ggml_mul_mat(ctx0, is_cur_4d, probs), 1, n_rep, G, 1);
                ggml_tensor * v_cur_4d  = ggml_reshape_4d(ctx0, v_cur_f32, hd, 1, G, 1);
                ggml_tensor * v_cur_rep = (n_rep > 1) ? ggml_repeat_4d(ctx0, v_cur_4d, hd, n_rep, G, 1) : v_cur_4d;
                out_cur = ggml_reshape_2d(ctx0, ggml_mul(ctx0, v_cur_rep, w_cur), hd * H, 1);
            } else {
                ggml_tensor * v_cur_pad = ggml_pad(ctx0, ggml_reshape_2d(ctx0, v_cur_f32, hd * G, T), 0, 1, 0, 0);
                ggml_tensor * tok_i     = ggml_reshape_1d(ctx0, ggml_cast(ctx0, tok_f, GGML_TYPE_I32), n_tot);
                ggml_tensor * v_csel_4d = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, v_cur_pad, tok_i), hd, G, n_cells, n_slices);
                ggml_tensor * v_csel_t  = ggml_cont(ctx0, ggml_permute(ctx0, v_csel_4d, 1, 2, 0, 3)); // [n_cells, hd, G, n_slices]
                ggml_tensor * probs_cur = ggml_mul(ctx0, probs, is_cur_4d);
                ggml_tensor * out_c_4d  = ggml_mul_mat(ctx0, v_csel_t, probs_cur); // [hd, n_group, H, n_slices]
                out_cur = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, out_c_4d, 0, 2, 1, 3)), hd * H, n_q_pad);
            }

            cur = ggml_add(ctx0, out_hist, out_cur);
            if (n_q_pad > T) {
                cur = ggml_view_2d(ctx0, cur, cur->ne[0], T, cur->nb[1], 0);
            }
        } else {
            // Path B: Continuation prefill (T > 16) with single-GEMM d_knope_v reconstruction
            ggml_tensor * v_cur_pad = ggml_pad(ctx0, ggml_reshape_2d(ctx0, v_cur_f32, hd * G, T), 0, 1, 0, 0);

            auto reconstruct_for_indices = [&](ggml_tensor * idx_1d, int64_t n_items) -> std::pair<ggml_tensor *, ggml_tensor *> {
                ggml_tensor * tok_f = ggml_get_rows(ctx0, st.inp->cur_tok_f32, idx_1d);
                ggml_tensor * tok_i = ggml_reshape_1d(ctx0, ggml_cast(ctx0, tok_f, GGML_TYPE_I32), n_items);

                if (!st.inp->has_hist) {
                    ggml_tensor * k_fin = ggml_cast(ctx0, ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, k_cur_pad, tok_i), hd, G, n_items), GGML_TYPE_F16);
                    ggml_tensor * v_fin = ggml_cast(ctx0, ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_cur_pad, tok_i), hd, G, n_items), GGML_TYPE_F16);
                    ggml_build_forward_expand(gf, k_fin);
                    ggml_build_forward_expand(gf, v_fin);
                    return { k_fin, v_fin };
                }

                ggml_tensor * c_rot_sel = ggml_get_rows(ctx0, C_rot_2d, idx_1d);
                ggml_tensor * c_abs_sel = ggml_get_rows(ctx0, C_abs_2d, idx_1d);
                ggml_tensor * m_cur     = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, st.inp->is_cur_f32, idx_1d), 1, 1, n_items);
                ggml_tensor * m_hist    = ggml_scale_bias(ctx0, m_cur, -1.0f, 1.0f);

                ggml_tensor * k_rot_pre  = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, skv.d_k_rope[fa_idx], c_rot_sel), d_rot, G, n_items);
                ggml_tensor * pos_f      = ggml_get_rows(ctx0, st.inp->cell_pos_f32, idx_1d);
                ggml_tensor * pos_1      = ggml_reshape_1d(ctx0, ggml_cast(ctx0, pos_f, GGML_TYPE_I32), n_items);
                ggml_tensor * k_rot_hist = g.build_rope(k_rot_pre, solokv_build_rope_pos(g, pos_1, n_items, il), il);

                ggml_tensor * k_hist = nullptr;
                ggml_tensor * v_hist = nullptr;
                if (d_nope > 0 && skv.d_knope_v[fa_idx]) {
                    ggml_tensor * knv_hist    = ggml_mul_mat(ctx0, skv.d_knope_v[fa_idx], c_abs_sel);
                    ggml_tensor * k_nope_hist = ggml_view_3d(ctx0, knv_hist, d_nope, G, n_items,
                            (size_t) d_nope * sizeof(float), knv_hist->nb[1], 0);
                    k_hist = ggml_concat(ctx0, k_rot_hist, k_nope_hist, 0);
                    v_hist = ggml_view_3d(ctx0, knv_hist, hd, G, n_items,
                            (size_t) hd * sizeof(float), knv_hist->nb[1], (size_t) (G * d_nope) * sizeof(float));
                } else {
                    k_hist = k_rot_hist;
                    v_hist = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, skv.d_v[fa_idx], c_abs_sel), hd, G, n_items);
                }

                ggml_tensor * k_csel = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, k_cur_pad, tok_i), hd, G, n_items);
                ggml_tensor * k_fin  = ggml_cast(ctx0, ggml_add(ctx0, ggml_mul(ctx0, k_hist, m_hist), k_csel), GGML_TYPE_F16);
                ggml_build_forward_expand(gf, k_fin);

                ggml_tensor * v_csel = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, v_cur_pad, tok_i), hd, G, n_items);
                ggml_tensor * v_fin  = ggml_cast(ctx0, ggml_add(ctx0, ggml_mul(ctx0, v_hist, m_hist), v_csel), GGML_TYPE_F16);
                ggml_build_forward_expand(gf, v_fin);

                return { k_fin, v_fin };
            };

            if (kv_rows) {
                const int64_t n_res    = kv_rows->ne[0];
                const int64_t n_slices = kv_rows->ne[1];
                const int64_t n_group  = is_qsa ? (kq_mask->ne[1] / n_slices) : kq_mask->ne[1];
                const int64_t n_tot    = n_res * n_slices;
                const int64_t n_q_pad  = n_group * n_slices;

                ggml_tensor * mask_4d = is_qsa ? ggml_reshape_4d(ctx0, kq_mask, n_res, n_group, 1, n_slices) : kq_mask;
                ggml_tensor * q_in    = (n_q_pad > T || is_qsa) ? ggml_pad(ctx0, q_cur, 0, 0, n_q_pad - T, 0) : q_cur;

                if (n_kv_cur <= n_tot) {
                    ggml_tensor * idx_all = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) n_kv_cur, 1.0f), GGML_TYPE_I32);
                    auto [k_fin, v_fin] = reconstruct_for_indices(idx_all, n_kv_cur);
                    k_fin = ggml_reshape_4d(ctx0, k_fin, hd, G, n_kv_cur, 1);
                    v_fin = ggml_reshape_4d(ctx0, v_fin, hd, G, n_kv_cur, 1);
                    cur = g.build_attn_mha(q_in, k_fin, v_fin, mask_4d, kv_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
                } else {
                    ggml_tensor * sel_f    = ggml_cast(ctx0, ggml_reshape_1d(ctx0, kv_rows, n_tot), GGML_TYPE_F32);
                    ggml_tensor * sel_safe = ggml_cast(ctx0, ggml_clamp(ctx0, sel_f, 0.0f, (float) (n_total - 1)), GGML_TYPE_I32);
                    auto [k_fin, v_fin] = reconstruct_for_indices(sel_safe, n_tot);
                    k_fin = ggml_reshape_4d(ctx0, k_fin, hd, G, n_res, n_slices);
                    v_fin = ggml_reshape_4d(ctx0, v_fin, hd, G, n_res, n_slices);
                    cur = g.build_attn_mha(q_in, k_fin, v_fin, mask_4d, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
                }
                cur = ggml_view_2d(ctx0, cur, cur->ne[0], T, cur->nb[1], 0);
            } else {
                const int64_t n_items = n_kv_cur * n_stream;
                ggml_tensor * idx_all = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) n_items, 1.0f), GGML_TYPE_I32);
                auto [k_fin, v_fin] = reconstruct_for_indices(idx_all, n_items);
                k_fin = ggml_reshape_4d(ctx0, k_fin, hd, G, n_kv_cur, n_stream);
                v_fin = ggml_reshape_4d(ctx0, v_fin, hd, G, n_kv_cur, n_stream);

                ggml_tensor * mask_4d = is_qsa
                    ? ggml_reshape_4d(ctx0, kq_mask, kq_mask->ne[0], kq_mask->ne[1] / n_stream, 1, n_stream)
                    : kq_mask;
                cur = g.build_attn_mha(q_cur, k_fin, v_fin, mask_4d, nullptr, nullptr, nullptr, nullptr, nullptr, n_kv_max, kq_scale, il);
            }
        }
    }

    g.cb(cur, "kqv_out", il);
    ggml_build_forward_expand(gf, cur);

    // Seal accumulated latents into shared slot il0 after the final full-attention layer completes
    if (il == skv.il_fa_last && st.c_rot_acc && st.c_abs_acc) {
        ggml_tensor * c_r_3d = ggml_reshape_3d(ctx0, st.c_rot_acc, skv.block_rope_dims, 1, T);
        ggml_tensor * c_a_3d = ggml_reshape_3d(ctx0, st.c_abs_acc, skv.d_abs,           1, T);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, c_r_3d, inp->get_k_idxs(), il0));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, c_a_3d, inp->get_v_idxs(), il0));
    }

    return cur;
}
