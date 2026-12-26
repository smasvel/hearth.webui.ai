// Native C++20 + Vulkan discrete GPU decode runner for dense_transformer models
// (Llama 3/3.3, Qwen 2.5/3, Mistral/Devstral, DeepSeek-R1-Distill, Phi-4, Gemma, Muse-Glimmer).
// Uses FP16 KV cache, GPU-side top-256 sampling, and a single recorded Vulkan command buffer per token.
#include "hearth_npu.h"

#ifdef HEARTH_NPU_HAS_VULKAN
#include "vk_decode.h"
#include "vk_igpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint32_t kQ8nxChunkBytes = 8704;

static uint32_t f2u(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static uint32_t div_ceil(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

struct Q8W {
    DecodeCommands::Buffer buf{};
    uint32_t rb = 0;
    uint32_t kc = 0;
    bool valid() const { return buf.handle != VK_NULL_HANDLE; }
};

struct DenseLayerGpu {
    DecodeCommands::Buffer attn_norm{}, ffn_norm{};
    DecodeCommands::Buffer post_attn_norm{}, post_ffw_norm{};
    Q8W attn_q{}, attn_k{}, attn_v{}, attn_gate{}, attn_out{};
    DecodeCommands::Buffer q_bias{}, k_bias{}, v_bias{};
    DecodeCommands::Buffer q_norm{}, k_norm{};
    Q8W ffn_gate{}, ffn_up{}, ffn_down{};
    uint32_t swa_win = 0;
    uint32_t rope_dim = 0;
};

struct DenseKvSlot {
    DecodeCommands::Buffer k_cache{}, v_cache{};
};

} // namespace

struct hearth_dense_ctx {
    hearth_vk_ctx *vk = nullptr;
    std::unique_ptr<DecodeCommands> cmd;

    int hidden_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int max_context = 0;
    int rope_type = 2; // 0=interleaved, 2=neox half-split
    float rms_norm_eps = 1e-6f;
    float post_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;

    DecodeCommands::Buffer final_norm{};
    const uint8_t *lm_head_ptr = nullptr;
    uint32_t lm_head_rb = 0, lm_head_kc = 0;
    std::vector<DenseLayerGpu> layers;

    DecodeCommands::Buffer dummy{}, pos_buf{};
    DecodeCommands::Buffer x_buf{}, xn_buf{}, q_buf{}, k_buf{}, v_buf{}, gate_buf{}, attn_out_buf{}, o_proj_buf{};
    DecodeCommands::Buffer ffn_gate_buf{}, ffn_up_buf{}, ffn_act_buf{}, ffn_down_buf{};
    DecodeCommands::Buffer logits_buf{}, topk_vals{}, topk_ids{};
    std::vector<DenseKvSlot> kv;
    bool finalized = false;

    DecodeCommands::Buffer alloc_f32(size_t n, const float *src = nullptr) {
        return cmd->allocate(n * sizeof(float), src);
    }

    Q8W upload_q8(const uint8_t *ptr, int rb, int kc) {
        Q8W w;
        if (!ptr || rb <= 0 || kc <= 0) return w;
        w.rb = uint32_t(rb);
        w.kc = uint32_t(kc);
        size_t bytes = size_t(rb) * size_t(kc) * kQ8nxChunkBytes;
        w.buf = cmd->allocate(bytes, ptr);
        return w;
    }

    void dispatch_q8(const Q8W &w, DecodeCommands::Buffer input, DecodeCommands::Buffer output) {
        cmd->dispatch(w.rb <= 256 ? "qwen_gemv" : "q8nx_gemv", {w.buf, input, output},
                      {0, w.rb, w.kc, 1, w.kc * 256u, w.rb * 32u, 0, 0}, w.rb);
    }

    void dispatch_q8_host_split(const uint8_t *w, uint32_t rb, uint32_t kc,
                                DecodeCommands::Buffer input, DecodeCommands::Buffer output) {
        uint32_t offset = 0;
        while (rb) {
            uint32_t rows = std::min(rb, 1024u);
            size_t bytes = size_t(rows) * kc * kQ8nxChunkBytes;
            cmd->dispatch(rows <= 256 ? "qwen_gemv" : "q8nx_gemv", {cmd->allocate(bytes, w), input, output},
                          {0, rows, kc, 1, kc * 256u, rows * 32u, 0, offset}, rows);
            w += bytes;
            rb -= rows;
            offset += rows * 32u;
        }
    }

    void dispatch_rmsnorm(DecodeCommands::Buffer in_b, DecodeCommands::Buffer w_b, DecodeCommands::Buffer out_b,
                          uint32_t dim, float eps) {
        cmd->dispatch("dense_ops", {in_b, w_b, out_b, dummy},
                      {0u, dim, 0u, 0u, 0u, f2u(eps), 0u, 0u}, 1u);
    }
};

extern "C" {

hearth_dense_ctx *hearth_dense_create(
    int hidden_size, int num_layers, int num_heads, int num_kv_heads,
    int head_dim, int intermediate_size, int vocab_size, int max_context,
    int rope_type, float rms_norm_eps, float post_norm_eps, float rope_theta
) {
    try {
        hearth_vk_ctx *vk = hearth_vk_create(HEARTH_VK_SHADER_PATH, nullptr, 0);
        if (!vk) return nullptr;
        auto dev = hearth_vk_decode_device(vk);
        if (!dev.device) return nullptr;

        auto *ctx = new hearth_dense_ctx();
        ctx->vk = vk;
        ctx->cmd = std::make_unique<DecodeCommands>(dev);
        ctx->cmd->begin(HEARTH_VK_SHADER_PATH, 16ULL << 30);
        ctx->hidden_size = hidden_size;
        ctx->num_layers = num_layers;
        ctx->num_heads = num_heads;
        ctx->num_kv_heads = num_kv_heads;
        ctx->head_dim = head_dim;
        ctx->intermediate_size = intermediate_size;
        ctx->vocab_size = vocab_size;
        ctx->max_context = max_context;
        ctx->rope_type = rope_type;
        ctx->rms_norm_eps = rms_norm_eps;
        ctx->post_norm_eps = post_norm_eps;
        ctx->rope_theta = rope_theta;
        ctx->layers.resize(num_layers);
        return ctx;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] DenseGpu create failed: %s\n", e.what());
        return nullptr;
    }
}

void hearth_dense_destroy(hearth_dense_ctx *ctx) {
    if (!ctx) return;
    ctx->cmd.reset();
    if (ctx->vk) hearth_vk_destroy(ctx->vk);
    delete ctx;
}

int hearth_dense_set_global_weights(
    hearth_dense_ctx *ctx,
    const float *final_norm,
    const uint8_t *lm_head_q8nx, int lm_head_rb, int lm_head_kc
) {
    if (!ctx) return -1;
    try {
        ctx->final_norm = ctx->alloc_f32(ctx->hidden_size, final_norm);
        ctx->lm_head_ptr = lm_head_q8nx;
        ctx->lm_head_rb = uint32_t(lm_head_rb);
        ctx->lm_head_kc = uint32_t(lm_head_kc);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] DenseGpu set_global_weights failed: %s\n", e.what());
        return -1;
    }
}

int hearth_dense_set_layer_weights(
    hearth_dense_ctx *ctx, int layer,
    const float *attn_norm, const float *ffn_norm,
    const float *post_attn_norm, const float *post_ffw_norm,
    const uint8_t *attn_q, int q_rb, int q_kc,
    const uint8_t *attn_k, int k_rb, int k_kc,
    const uint8_t *attn_v, int v_rb, int v_kc,
    const uint8_t *attn_gate, int gate_rb, int gate_kc,
    const uint8_t *attn_out, int out_rb, int out_kc,
    const float *q_bias, const float *k_bias, const float *v_bias,
    const float *q_norm, const float *k_norm,
    const uint8_t *ffn_gate, int fg_rb, int fg_kc,
    const uint8_t *ffn_up, int fu_rb, int fu_kc,
    const uint8_t *ffn_down, int fd_rb, int fd_kc,
    int swa_win, int rope_dim
) {
    if (!ctx || layer < 0 || layer >= ctx->num_layers) return -1;
    try {
        DenseLayerGpu &L = ctx->layers[layer];
        const size_t E = size_t(ctx->hidden_size);
        const size_t Q_DIM = size_t(ctx->num_heads) * size_t(ctx->head_dim);
        const size_t K_DIM = size_t(ctx->num_kv_heads) * size_t(ctx->head_dim);

        L.attn_norm = ctx->alloc_f32(E, attn_norm);
        L.ffn_norm = ctx->alloc_f32(E, ffn_norm);
        if (post_attn_norm) L.post_attn_norm = ctx->alloc_f32(E, post_attn_norm);
        if (post_ffw_norm) L.post_ffw_norm = ctx->alloc_f32(E, post_ffw_norm);

        L.attn_q = ctx->upload_q8(attn_q, q_rb, q_kc);
        L.attn_k = ctx->upload_q8(attn_k, k_rb, k_kc);
        L.attn_v = ctx->upload_q8(attn_v, v_rb, v_kc);
        L.attn_gate = ctx->upload_q8(attn_gate, gate_rb, gate_kc);
        L.attn_out = ctx->upload_q8(attn_out, out_rb, out_kc);

        if (q_bias) L.q_bias = ctx->alloc_f32(Q_DIM, q_bias);
        if (k_bias) L.k_bias = ctx->alloc_f32(K_DIM, k_bias);
        if (v_bias) L.v_bias = ctx->alloc_f32(K_DIM, v_bias);
        if (q_norm) L.q_norm = ctx->alloc_f32(size_t(ctx->head_dim), q_norm);
        if (k_norm) L.k_norm = ctx->alloc_f32(size_t(ctx->head_dim), k_norm);

        L.ffn_gate = ctx->upload_q8(ffn_gate, fg_rb, fg_kc);
        L.ffn_up = ctx->upload_q8(ffn_up, fu_rb, fu_kc);
        L.ffn_down = ctx->upload_q8(ffn_down, fd_rb, fd_kc);
        L.swa_win = uint32_t(std::max(0, swa_win));
        L.rope_dim = uint32_t(std::max(0, rope_dim));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] DenseGpu set_layer_weights(%d) failed: %s\n", layer, e.what());
        return -1;
    }
}

int hearth_dense_finalize(hearth_dense_ctx *ctx) {
    if (!ctx) return -1;
    try {
        const uint32_t E = uint32_t(ctx->hidden_size);
        const uint32_t H = uint32_t(ctx->num_heads);
        const uint32_t HKV = uint32_t(ctx->num_kv_heads);
        const uint32_t HD = uint32_t(ctx->head_dim);
        const uint32_t Q_DIM = H * HD;
        const uint32_t K_DIM = HKV * HD;
        const uint32_t FFN = uint32_t(ctx->intermediate_size);

        ctx->dummy = ctx->alloc_f32(64);
        ctx->pos_buf = ctx->alloc_f32(4);
        ctx->x_buf = ctx->alloc_f32(E + 256);
        ctx->xn_buf = ctx->alloc_f32(E + 256);
        ctx->q_buf = ctx->alloc_f32(Q_DIM + 256);
        ctx->k_buf = ctx->alloc_f32(K_DIM + 256);
        ctx->v_buf = ctx->alloc_f32(K_DIM + 256);
        ctx->gate_buf = ctx->alloc_f32(Q_DIM + 256);
        ctx->attn_out_buf = ctx->alloc_f32(Q_DIM + 256);
        ctx->o_proj_buf = ctx->alloc_f32(E + 256);
        ctx->ffn_gate_buf = ctx->alloc_f32(FFN + 256);
        ctx->ffn_up_buf = ctx->alloc_f32(FFN + 256);
        ctx->ffn_act_buf = ctx->alloc_f32(FFN + 256);
        ctx->ffn_down_buf = ctx->alloc_f32(E + 256);
        ctx->logits_buf = ctx->alloc_f32(size_t(ctx->lm_head_rb) * 32u);
        ctx->topk_vals = ctx->cmd->allocate(256u * sizeof(float), nullptr, true);
        ctx->topk_ids = ctx->cmd->allocate(256u * sizeof(uint32_t), nullptr, true);

        ctx->kv.resize(ctx->num_layers);
        for (int il = 0; il < ctx->num_layers; ++il) {
            ctx->kv[il].k_cache = ctx->alloc_f32((size_t(ctx->max_context) * K_DIM) / 2u);
            ctx->kv[il].v_cache = ctx->alloc_f32((size_t(ctx->max_context) * K_DIM) / 2u);
        }

        const float attn_scale = 1.0f / std::sqrt(float(HD));
        for (int il = 0; il < ctx->num_layers; ++il) {
            const DenseLayerGpu &L = ctx->layers[il];
            const DenseKvSlot &KV = ctx->kv[il];

            ctx->dispatch_rmsnorm(ctx->x_buf, L.attn_norm, ctx->xn_buf, E, ctx->rms_norm_eps);
            ctx->cmd->barrier();

            ctx->dispatch_q8(L.attn_q, ctx->xn_buf, ctx->q_buf);
            ctx->dispatch_q8(L.attn_k, ctx->xn_buf, ctx->k_buf);
            ctx->dispatch_q8(L.attn_v, ctx->xn_buf, ctx->v_buf);
            if (L.attn_gate.valid()) {
                ctx->dispatch_q8(L.attn_gate, ctx->xn_buf, ctx->gate_buf);
            }
            ctx->cmd->barrier();

            if (L.q_bias.handle || L.k_bias.handle || L.v_bias.handle) {
                if (L.q_bias.handle)
                    ctx->cmd->dispatch("dense_ops", {ctx->q_buf, L.q_bias, ctx->dummy, ctx->dummy},
                                       {1u, Q_DIM, 0u, 0u, 0u, 0u, 0u, 0u}, div_ceil(Q_DIM, 128u));
                if (L.k_bias.handle)
                    ctx->cmd->dispatch("dense_ops", {ctx->k_buf, L.k_bias, ctx->dummy, ctx->dummy},
                                       {1u, K_DIM, 0u, 0u, 0u, 0u, 0u, 0u}, div_ceil(K_DIM, 128u));
                if (L.v_bias.handle)
                    ctx->cmd->dispatch("dense_ops", {ctx->v_buf, L.v_bias, ctx->dummy, ctx->dummy},
                                       {1u, K_DIM, 0u, 0u, 0u, 0u, 0u, 0u}, div_ceil(K_DIM, 128u));
                ctx->cmd->barrier();
            }

            // Head-norm + RoPE + FP16 KV write
            ctx->cmd->dispatch("dense_ops", {ctx->q_buf, L.q_norm.handle ? L.q_norm : ctx->dummy, ctx->dummy, ctx->pos_buf},
                               {2u, HD, L.rope_dim, L.q_norm.handle ? 1u : 0u, 0u, f2u(ctx->rms_norm_eps), f2u(ctx->rope_theta), uint32_t(ctx->rope_type)}, H);
            ctx->cmd->dispatch("dense_ops", {ctx->k_buf, L.k_norm.handle ? L.k_norm : ctx->dummy, KV.k_cache, ctx->pos_buf},
                               {2u, HD, L.rope_dim, L.k_norm.handle ? 1u : 0u, 1u, f2u(ctx->rms_norm_eps), f2u(ctx->rope_theta), uint32_t(ctx->rope_type)}, HKV);
            ctx->cmd->dispatch("dense_ops", {ctx->v_buf, ctx->dummy, KV.v_cache, ctx->pos_buf},
                               {2u, HD, 0u, 0u, 1u, 0u, 0u, 0u}, HKV);
            ctx->cmd->barrier();

            // Single-dispatch FP16 GQA attention (+ optional fused sigmoid gate)
            ctx->cmd->dispatch("dense_attn", {ctx->q_buf, KV.k_cache, KV.v_cache,
                                              L.attn_gate.valid() ? ctx->gate_buf : ctx->dummy, ctx->pos_buf, ctx->attn_out_buf},
                               {H, HKV, HD, L.swa_win, L.attn_gate.valid() ? 1u : 0u, f2u(attn_scale), 0u, 0u}, H);
            ctx->cmd->barrier();

            ctx->dispatch_q8(L.attn_out, ctx->attn_out_buf, ctx->o_proj_buf);
            ctx->cmd->barrier();
            if (L.post_attn_norm.handle) {
                ctx->dispatch_rmsnorm(ctx->o_proj_buf, L.post_attn_norm, ctx->o_proj_buf, E, ctx->post_norm_eps);
                ctx->cmd->barrier();
            }
            ctx->cmd->dispatch("dense_ops", {ctx->x_buf, ctx->o_proj_buf, ctx->dummy, ctx->dummy},
                               {4u, E, 0u, 0u, 0u, 0u, 0u, 0u}, div_ceil(E, 128u));
            ctx->cmd->barrier();

            // SwiGLU FFN
            ctx->dispatch_rmsnorm(ctx->x_buf, L.ffn_norm, ctx->xn_buf, E, ctx->rms_norm_eps);
            ctx->cmd->barrier();
            ctx->dispatch_q8(L.ffn_gate, ctx->xn_buf, ctx->ffn_gate_buf);
            ctx->dispatch_q8(L.ffn_up, ctx->xn_buf, ctx->ffn_up_buf);
            ctx->cmd->barrier();
            ctx->cmd->dispatch("dense_ops", {ctx->ffn_gate_buf, ctx->ffn_up_buf, ctx->ffn_act_buf, ctx->dummy},
                               {3u, FFN, 0u, 0u, 0u, 0u, 0u, 0u}, div_ceil(FFN, 128u));
            ctx->cmd->barrier();
            ctx->dispatch_q8(L.ffn_down, ctx->ffn_act_buf, ctx->ffn_down_buf);
            ctx->cmd->barrier();
            if (L.post_ffw_norm.handle) {
                ctx->dispatch_rmsnorm(ctx->ffn_down_buf, L.post_ffw_norm, ctx->ffn_down_buf, E, ctx->post_norm_eps);
                ctx->cmd->barrier();
            }
            ctx->cmd->dispatch("dense_ops", {ctx->x_buf, ctx->ffn_down_buf, ctx->dummy, ctx->dummy},
                               {4u, E, 0u, 0u, 0u, 0u, 0u, 0u}, div_ceil(E, 128u));
            ctx->cmd->barrier();
        }

        // Head: final_norm -> lm_head -> GPU top-256
        ctx->cmd->begin_head();
        ctx->dispatch_rmsnorm(ctx->x_buf, ctx->final_norm, ctx->xn_buf, E, ctx->rms_norm_eps);
        ctx->cmd->barrier();
        ctx->dispatch_q8_host_split(ctx->lm_head_ptr, ctx->lm_head_rb, ctx->lm_head_kc, ctx->xn_buf, ctx->logits_buf);
        ctx->cmd->barrier();
        ctx->cmd->dispatch("dense_ops", {ctx->logits_buf, ctx->topk_vals, ctx->topk_ids, ctx->dummy},
                           {5u, uint32_t(ctx->vocab_size), 0u, 0u, 0u, 0u, 0u, 0u}, 256u);
        ctx->cmd->finish();
        ctx->finalized = true;
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] DenseGpu finalize failed: %s\n", e.what());
        return -1;
    }
}

int hearth_dense_step_topk(
    hearth_dense_ctx *ctx,
    const float *embed_f32, int pos, int compute_logits,
    float *out_vals, uint32_t *out_ids
) {
    if (!ctx || !ctx->finalized || pos < 0 || pos >= ctx->max_context) return -1;
    try {
        std::memcpy(ctx->x_buf.mapped, embed_f32, size_t(ctx->hidden_size) * sizeof(float));
        auto *pb = static_cast<float *>(ctx->pos_buf.mapped);
        uint32_t upos = uint32_t(pos);
        std::memcpy(&pb[0], &upos, sizeof(uint32_t));

        ctx->cmd->run(compute_logits != 0);
        if (compute_logits && out_vals && out_ids) {
            std::memcpy(out_vals, ctx->topk_vals.mapped, 256u * sizeof(float));
            std::memcpy(out_ids, ctx->topk_ids.mapped, 256u * sizeof(uint32_t));
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] DenseGpu step_topk failed: %s\n", e.what());
        return -1;
    }
}

int hearth_dense_prefill_topk(
    hearth_dense_ctx *ctx,
    const float *embeds_f32, int n_tokens, int start_pos,
    float *out_vals, uint32_t *out_ids
) {
    if (!ctx || !ctx->finalized || n_tokens <= 0 || start_pos < 0 || start_pos + n_tokens > ctx->max_context) return -1;
    try {
        const size_t E = size_t(ctx->hidden_size);
        for (int i = 0; i < n_tokens; ++i) {
            const int pos = start_pos + i;
            const bool last = (i == n_tokens - 1);
            std::memcpy(ctx->x_buf.mapped, embeds_f32 + size_t(i) * E, E * sizeof(float));
            auto *pb = static_cast<float *>(ctx->pos_buf.mapped);
            uint32_t upos = uint32_t(pos);
            std::memcpy(&pb[0], &upos, sizeof(uint32_t));
            ctx->cmd->run(last);
        }
        if (out_vals && out_ids) {
            std::memcpy(out_vals, ctx->topk_vals.mapped, 256u * sizeof(float));
            std::memcpy(out_ids, ctx->topk_ids.mapped, 256u * sizeof(uint32_t));
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] DenseGpu prefill_topk failed: %s\n", e.what());
        return -1;
    }
}

} // extern "C"
#endif // HEARTH_NPU_HAS_VULKAN
