// SoloKV / DELOS: Depth-Independent KV Caching for Pretrained Language Models
// Paper: Ma, Alexios (2026), DOI: 10.5281/zenodo.25782297
// SPDX-License-Identifier: Apache-2.0
#include "solokv-delos.h"

#include "gguf.h"
#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-model-loader.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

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

llama_solokv_weights::llama_solokv_weights() {
    fa_idx_of.fill(-1);
}

llama_solokv_weights::~llama_solokv_weights() {
    reset();
}

void llama_solokv_weights::reset() {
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
    il_fa0     = -1;
    il_fa_last = -1;
    enabled    = false;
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

    // Always create the embedded tensors so llama_model_loader's tensor count matches,
    // even if SOLOKV_DISABLE=1 is set for baseline A/B testing on the same file.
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

    if (model.arch != LLM_ARCH_QWEN4EXP) {
        LLAMA_LOG_WARN("[SoloKV-ggml] WARNING: embedded solokv.* projections detected, but architecture '%s' is not wired in this llama.cpp build yet (currently wired: qwen4exp, covering Qwen4 / Qwen3.8-Flash-Next and fine-tunes); falling back to standard multi-layer KV.\n",
            llm_arch_name(model.arch));
        enabled = false;
        from_embedded = true;
        return false;
    }

    if (solokv_disabled_by_env()) {
        LLAMA_LOG_INFO("[SoloKV-ggml] embedded projections detected but SOLOKV_DISABLE=1 is set; running standard baseline KV.\n");
        enabled = false;
        from_embedded = true;
        return false;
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
    if (model.arch != LLM_ARCH_QWEN4EXP) {
        LLAMA_LOG_WARN("[SoloKV-ggml] WARNING: --solokv-caches / SOLOKV_CACHES ('%s') specified, but architecture '%s' is not wired in this llama.cpp build yet (currently wired: qwen4exp, covering Qwen4 / Qwen3.8-Flash-Next and fine-tunes); ignoring sidecar and falling back to standard multi-layer KV.\n",
            env_path, llm_arch_name(model.arch));
        return false;
    }

    // Sidecar overrides any embedded projections if explicitly specified
    if (from_embedded) {
        e_k_rope.clear();
        d_k_rope.clear();
        e_k_nope.clear();
        d_k_nope.clear();
        e_v.clear();
        d_v.clear();
        from_embedded = false;
        enabled = false;
    } else {
        reset();
    }

    path = env_path;
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ &meta_ctx };
    struct gguf_context * gctx = gguf_init_from_file(path.c_str(), gparams);
    if (gctx == nullptr || meta_ctx == nullptr) {
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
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

    // Validate against trunk architecture
    uint32_t actual_fa = 0;
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        if (!model.hparams.is_recr(il)) actual_fa++;
    }
    if (l_fa != actual_fa || n_head_kv != model.hparams.n_head_kv(il_fa0) || head_dim != model.hparams.n_embd_head_k(il_fa0)) {
        gguf_free(gctx);
        ggml_free(meta_ctx);
        throw std::runtime_error(format(
            "[SoloKV-ggml] sidecar shape mismatch: file has L_fa=%u G=%u hd=%u, model has L_fa=%u G=%u hd=%u",
            l_fa, n_head_kv, head_dim, actual_fa, model.hparams.n_head_kv(il_fa0), model.hparams.n_embd_head_k(il_fa0)));
    }

    // Allocate backend buffer on il_fa0's device
    ggml_backend_buffer_type_t buft = model.select_buft(il_fa0 >= 0 ? il_fa0 : 0);
    ctx_sidecar = meta_ctx;
    buf_sidecar = ggml_backend_alloc_ctx_tensors_from_buft(ctx_sidecar, buft);
    if (buf_sidecar == nullptr) {
        gguf_free(gctx);
        reset();
        throw std::runtime_error("[SoloKV-ggml] failed to allocate backend buffer for sidecar projections");
    }

    // Read tensor payloads from file and upload to backend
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
        const size_t off   = data_offset + gguf_get_tensor_offset(gctx, i);
        const size_t nb    = ggml_nbytes(t);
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
