// Native C++20 + Vulkan discrete GPU decode runner for Inkling-2 (inkling2_loop).
// Keeps all 24 physical layers, MoE expert tables, ShortConv state, and KV cache
// resident in VRAM and records all 48 looped layers + lm_head into a single
// Vulkan command buffer pair submitted once per token.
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

struct Q8Weight {
    DecodeCommands::Buffer buf{};
    uint32_t rb = 0;
    uint32_t kc = 0;
};

struct CtrlWeights {
    DecodeCommands::Buffer down{}, gain{}, forget{};
    bool valid = false;
};

struct LayerGpu {
    Q8Weight attn_q{}, attn_k{}, attn_v{}, attn_rel{}, attn_gate{}, attn_out{};
    DecodeCommands::Buffer attn_res_query{};
    uint32_t attn_res_q_rows = 0;
    DecodeCommands::Buffer attn_norm{}, attn_q_inp_norm{}, attn_k_inp_norm{}, attn_v_inp_norm{};
    DecodeCommands::Buffer attn_k_conv{}, attn_v_conv{};
    DecodeCommands::Buffer attn_k_conv_proj{}, attn_v_conv_proj{};
    DecodeCommands::Buffer attn_q_clip{}, attn_rel_clip{};
    DecodeCommands::Buffer attn_sink_proj{}, attn_rel_bias{};
    DecodeCommands::Buffer attn_post_conv{};
    DecodeCommands::Buffer ffn_res_query{}, ffn_norm{};
    DecodeCommands::Buffer ffn_gate_inp{}, exp_probs_b{};
    DecodeCommands::Buffer gu_exps{}, gu_scale{};
    uint32_t gu_type = 40, gu_row_bytes = 0;
    DecodeCommands::Buffer dn_exps{}, dn_scale{};
    uint32_t dn_type = 40, dn_row_bytes = 0;
    DecodeCommands::Buffer ffn_post_conv{};
    CtrlWeights ctrl[4]{}; // q, k, v, ffn
    DecodeCommands::Buffer loop_msg_query{};
    uint32_t loop_msg_q_rows = 0;
};

struct SlotState {
    DecodeCommands::Buffer k_cache{}, v_cache{};
    DecodeCommands::Buffer conv_k{}, conv_v{}, conv_attn{}, conv_ffn{};
};

} // namespace

struct hearth_inkling2_ctx {
    hearth_vk_ctx *vk = nullptr;
    std::unique_ptr<DecodeCommands> cmd;

    int hidden_size = 0;
    int num_phys_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int max_context = 0;
    int n_relative = 0;
    int n_relative_extent = 0;
    int swa_win = 0;
    int shortconv_l_cache = 4;
    int attn_res_block_size = 6;
    int expert_count = 128;
    int expert_used_count = 8;
    int expert_ff_len = 1152;
    int loop_start = 0;
    int loop_end = 0;
    int loop_count = 1;
    int loop_gate_rank = 64;
    float rms_norm_eps = 1e-6f;
    float qk_clip = 22.6274166f;
    float relative_clip = 8.0f;
    float log_scale_floor = 8192.0f;
    float log_scale_alpha = 0.1f;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    float expert_weights_scale = 8.0f;
    float final_logit_softcapping = 30.0f;
    std::vector<int> swa_pattern;

    // Global weights
    DecodeCommands::Buffer embed_norm{}, output_res_query{}, final_norm{};
    const uint8_t *lm_head_ptr = nullptr;
    uint32_t lm_head_rb = 0, lm_head_kc = 0;
    std::vector<LayerGpu> layers;

    // Runtime scratch & state
    DecodeCommands::Buffer dummy{};
    DecodeCommands::Buffer pos_buf{}; // [0]=uint pos, [1]=float tau
    DecodeCommands::Buffer cur{}, inp_sa{}, prelude{}, bank_out{}, ffn_inp{}, ffn_x{};
    DecodeCommands::Buffer blocks_buf{}, prelude_blocks_buf{}, bank_buf{};
    DecodeCommands::Buffer mixed{}, msgs{}, ctrl_in{}, ctrl_h{}, ctrl_g{}, ctrl_f{};
    DecodeCommands::Buffer inp_q{}, inp_k{}, inp_v{};
    DecodeCommands::Buffer q_buf{}, k_raw{}, v_raw{}, k_dyn{}, v_dyn{}, k_buf{}, v_buf{}, r_buf{};
    DecodeCommands::Buffer sinks{}, out_heads{}, attn_gate_buf{}, attn_flat{}, attn_out_raw{}, attn_out{};
    DecodeCommands::Buffer router_logits{}, routes{}, moe_hidden{}, moe_out{}, ffn_out{};
    DecodeCommands::Buffer cur_out{}, logits_buf{}, topk_vals{}, topk_ids{};
    std::vector<SlotState> slots;
    bool finalized = false;

    DecodeCommands::Buffer alloc_f32(size_t n, const float *src = nullptr) {
        return cmd->allocate(n * sizeof(float), src);
    }

    Q8Weight upload_q8(const uint8_t *ptr, int rb, int kc) {
        Q8Weight w;
        w.rb = uint32_t(rb);
        w.kc = uint32_t(kc);
        size_t bytes = size_t(rb) * size_t(kc) * kQ8nxChunkBytes;
        w.buf = cmd->allocate(bytes, ptr);
        return w;
    }

    void dispatch_q8(const Q8Weight &w, DecodeCommands::Buffer input, DecodeCommands::Buffer output, uint32_t offset = 0) {
        cmd->dispatch(w.rb <= 256 ? "qwen_gemv" : "q8nx_gemv", {w.buf, input, output},
                      {0, w.rb, w.kc, 1, w.kc * 256u, w.rb * 32u, 0, offset}, w.rb);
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

    void dispatch_rmsnorm(DecodeCommands::Buffer in_b, DecodeCommands::Buffer w_b, bool has_w,
                          DecodeCommands::Buffer out_b, uint32_t dim, uint32_t in_off = 0, uint32_t out_off = 0) {
        cmd->dispatch("inkling_ops", {in_b, has_w ? w_b : dummy, out_b, dummy, dummy, dummy},
                      {0u, dim, has_w ? 1u : 0u, in_off, out_off, f2u(rms_norm_eps), 0u, 0u}, 1u);
    }

    void dispatch_mix(DecodeCommands::Buffer b_buf, uint32_t nb, DecodeCommands::Buffer c_buf,
                      DecodeCommands::Buffer q_buf_w, uint32_t q_rows, DecodeCommands::Buffer out_b) {
        cmd->dispatch("inkling_ops", {b_buf, c_buf, q_buf_w, out_b, dummy, dummy},
                      {1u, uint32_t(hidden_size), nb, 0u, 0u, f2u(rms_norm_eps), 0u, 0u}, q_rows);
    }

    void dispatch_matvec(DecodeCommands::Buffer w_b, DecodeCommands::Buffer x_b, DecodeCommands::Buffer y_b,
                         uint32_t rows, uint32_t cols, uint32_t in_off = 0, uint32_t out_off = 0) {
        cmd->dispatch("inkling_ops", {w_b, x_b, y_b, dummy, dummy, dummy},
                      {2u, cols, in_off, out_off, 0u, 0u, 0u, 0u}, rows);
    }

    void dispatch_copy(DecodeCommands::Buffer src, uint32_t src_off, DecodeCommands::Buffer dst, uint32_t dst_off, uint32_t dim) {
        cmd->dispatch("inkling_ops", {src, dummy, dst, dummy, dummy, dummy},
                      {7u, dim, src_off, 0u, dst_off, 0u, 0u, 0u}, div_ceil(dim, 128u));
    }

    void dispatch_add(DecodeCommands::Buffer a, DecodeCommands::Buffer b, DecodeCommands::Buffer dst, uint32_t dim) {
        cmd->dispatch("inkling_ops", {a, b, dst, dummy, dummy, dummy},
                      {7u, dim, 0u, 0u, 0u, 0u, 0u, 1u}, div_ceil(dim, 128u));
    }

    void dispatch_control(DecodeCommands::Buffer cur_b, uint32_t cur_off,
                          DecodeCommands::Buffer msg_b, uint32_t msg_off,
                          const CtrlWeights &cw, DecodeCommands::Buffer out_b, uint32_t out_off) {
        uint32_t E = uint32_t(hidden_size);
        uint32_t R = uint32_t(loop_gate_rank);
        dispatch_rmsnorm(cur_b, dummy, false, ctrl_in, E, cur_off, 0u);
        dispatch_rmsnorm(msg_b, dummy, false, ctrl_in, E, msg_off, E);
        cmd->barrier();
        dispatch_matvec(cw.down, ctrl_in, ctrl_h, R, 2u * E);
        cmd->barrier();
        dispatch_matvec(cw.gain, ctrl_h, ctrl_g, E, R);
        dispatch_matvec(cw.forget, ctrl_h, ctrl_f, E, R);
        cmd->barrier();
        cmd->dispatch("inkling_ops", {cur_b, msg_b, ctrl_g, ctrl_f, out_b, dummy},
                      {3u, E, cur_off, msg_off, out_off, 0u, 0u, 0u}, div_ceil(E, 128u));
        cmd->barrier();
    }

    void dispatch_shortconv(DecodeCommands::Buffer in_b, DecodeCommands::Buffer w_b,
                            DecodeCommands::Buffer dyn_b, uint32_t dyn_heads,
                            DecodeCommands::Buffer conv_buf, DecodeCommands::Buffer out_b, uint32_t n_ch,
                            DecodeCommands::Buffer add_b = {}, bool do_add = false) {
        float scale = 1.0f / std::sqrt(float((dyn_heads ? 2 : 1) * shortconv_l_cache + 1));
        cmd->dispatch("inkling_ops", {in_b, w_b, dyn_heads ? dyn_b : dummy, conv_buf, out_b, do_add ? add_b : dummy},
                      {4u, n_ch, uint32_t(shortconv_l_cache), dyn_heads, do_add ? 1u : 0u, f2u(scale), 0u, 0u},
                      div_ceil(n_ch, 128u));
    }

    void record_layer(int il, int ip, uint32_t &nb, bool has_msgs) {
        const LayerGpu &L = layers[ip];
        const SlotState &S = slots[il];
        const bool is_swa = swa_pattern[ip] != 0;
        const uint32_t E = uint32_t(hidden_size);
        const uint32_t H = uint32_t(num_heads);
        const uint32_t HKV = uint32_t(num_kv_heads);
        const uint32_t HD = uint32_t(head_dim);
        const uint32_t K_DIM = HKV * HD;
        const uint32_t Q_DIM = H * HD;

        // inp_sa = cur
        dispatch_copy(cur, 0u, inp_sa, 0u, E);
        if (L.attn_res_q_rows > 0) {
            dispatch_mix(blocks_buf, nb, cur, L.attn_res_query, L.attn_res_q_rows, mixed);
            cmd->barrier();
            dispatch_copy(mixed, 0u, inp_q, 0u, E);
            dispatch_copy(mixed, is_swa ? 0u : E, inp_k, 0u, E);
            dispatch_copy(mixed, is_swa ? 0u : 2u * E, inp_v, 0u, E);
        } else {
            dispatch_copy(cur, 0u, inp_q, 0u, E);
            dispatch_copy(cur, 0u, inp_k, 0u, E);
            dispatch_copy(cur, 0u, inp_v, 0u, E);
        }
        cmd->barrier();

        if (has_msgs) {
            // Run Q, K, V loop controls in parallel to eliminate 8 full GPU barriers per looped layer.
            uint32_t R = uint32_t(loop_gate_rank);
            DecodeCommands::Buffer inps[3] = {inp_q, inp_k, inp_v};
            for (uint32_t j = 0; j < 3; ++j) {
                dispatch_rmsnorm(inps[j], dummy, false, ctrl_in, E, 0u, j * 2u * E);
                dispatch_rmsnorm(msgs, dummy, false, ctrl_in, E, j * E, j * 2u * E + E);
            }
            cmd->barrier();
            for (uint32_t j = 0; j < 3; ++j) {
                dispatch_matvec(L.ctrl[j].down, ctrl_in, ctrl_h, R, 2u * E, j * 2u * E, j * R);
            }
            cmd->barrier();
            for (uint32_t j = 0; j < 3; ++j) {
                dispatch_matvec(L.ctrl[j].gain, ctrl_h, ctrl_g, E, R, j * R, j * E);
                dispatch_matvec(L.ctrl[j].forget, ctrl_h, ctrl_f, E, R, j * R, j * E);
            }
            cmd->barrier();
            for (uint32_t j = 0; j < 3; ++j) {
                cmd->dispatch("inkling_ops", {inps[j], msgs, ctrl_g, ctrl_f, inps[j], dummy},
                              {3u, E, 0u, j * E, 0u, 0u, 0u, j * E}, div_ceil(E, 128u));
            }
            cmd->barrier();
        }

        if (is_swa && has_msgs) {
            dispatch_rmsnorm(inp_q, L.attn_norm, true, inp_q, E);
            dispatch_rmsnorm(inp_k, L.attn_norm, true, inp_k, E);
            dispatch_rmsnorm(inp_v, L.attn_norm, true, inp_v, E);
        } else if (is_swa) {
            dispatch_rmsnorm(inp_q, L.attn_norm, true, inp_q, E);
            cmd->barrier();
            dispatch_copy(inp_q, 0u, inp_k, 0u, E);
            dispatch_copy(inp_q, 0u, inp_v, 0u, E);
        } else {
            dispatch_rmsnorm(inp_q, L.attn_q_inp_norm, true, inp_q, E);
            dispatch_rmsnorm(inp_k, L.attn_k_inp_norm, true, inp_k, E);
            dispatch_rmsnorm(inp_v, L.attn_v_inp_norm, true, inp_v, E);
        }
        cmd->barrier();

        // Projections
        dispatch_q8(L.attn_q, inp_q, q_buf);
        dispatch_q8(L.attn_k, inp_k, k_raw);
        dispatch_q8(L.attn_v, inp_v, v_raw);
        dispatch_q8(L.attn_rel, inp_q, r_buf);
        dispatch_q8(L.attn_gate, inp_q, attn_gate_buf);
        dispatch_matvec(L.attn_sink_proj, inp_q, sinks, H, E);
        if (!is_swa) {
            dispatch_matvec(L.attn_k_conv_proj, inp_k, k_dyn, HKV * uint32_t(shortconv_l_cache), E);
            dispatch_matvec(L.attn_v_conv_proj, inp_v, v_dyn, HKV * uint32_t(shortconv_l_cache), E);
        }
        cmd->barrier();

        // ShortConv on K/V
        dispatch_shortconv(k_raw, L.attn_k_conv, k_dyn, is_swa ? 0u : HKV, S.conv_k, k_buf, K_DIM);
        dispatch_shortconv(v_raw, L.attn_v_conv, v_dyn, is_swa ? 0u : HKV, S.conv_v, v_buf, K_DIM);
        cmd->barrier();

        // L2 clip Q, K, R; RMSNorm V; write K/V into KV cache at pos
        float tau_flag = is_swa ? 0.0f : 1.0f;
        cmd->dispatch("inkling_ops", {q_buf, L.attn_q_clip, q_buf, pos_buf, dummy, dummy},
                      {5u, HD, H, 1u, 0u, f2u(qk_clip), f2u(tau_flag), 0u}, H);
        cmd->dispatch("inkling_ops", {r_buf, L.attn_rel_clip, r_buf, pos_buf, dummy, dummy},
                      {5u, uint32_t(n_relative), H, 1u, 0u, f2u(relative_clip), f2u(tau_flag), 0u}, H);
        cmd->dispatch("inkling_ops", {k_buf, dummy, S.k_cache, pos_buf, dummy, dummy},
                      {5u, HD, HKV, 0u, 1u, f2u(qk_clip), 0u, 0u}, HKV);
        cmd->dispatch("inkling_ops", {v_buf, dummy, S.v_cache, pos_buf, dummy, dummy},
                      {5u, HD, HKV, 0u, 1u, 0u, 0u, 0u}, HKV);
        cmd->barrier();

        // Single-dispatch GQA attention
        uint32_t extent = uint32_t(is_swa ? swa_win : n_relative_extent);
        uint32_t swa_w = is_swa ? uint32_t(swa_win) : 0u;
        float attn_scale = 1.0f / std::sqrt(float(HD));
        cmd->dispatch("inkling_attn", {q_buf, r_buf, sinks, L.attn_rel_bias, S.k_cache, S.v_cache, pos_buf, out_heads},
                      {H, HKV, HD, uint32_t(n_relative), extent, swa_w, f2u(attn_scale)}, H);
        cmd->barrier();

        // Gate mul -> attn_output -> ShortConv (fused with inp_sa residual add when ip % block_size != 0)
        cmd->dispatch("inkling_ops", {out_heads, attn_gate_buf, attn_flat, dummy, dummy, dummy},
                      {6u, Q_DIM, 0u, 0u, 0u, 0u, 0u, 0u}, div_ceil(Q_DIM, 128u));
        cmd->barrier();
        dispatch_q8(L.attn_out, attn_flat, attn_out_raw);
        cmd->barrier();
        if (ip % attn_res_block_size == 0) {
            dispatch_shortconv(attn_out_raw, L.attn_post_conv, dummy, 0u, S.conv_attn, ffn_inp, E);
            dispatch_copy(inp_sa, 0u, blocks_buf, nb * E, E);
            nb += 1;
        } else {
            dispatch_shortconv(attn_out_raw, L.attn_post_conv, dummy, 0u, S.conv_attn, ffn_inp, E, inp_sa, true);
        }
        cmd->barrier();

        // MoE FFN
        dispatch_mix(blocks_buf, nb, ffn_inp, L.ffn_res_query, 1u, ffn_x);
        cmd->barrier();
        if (has_msgs) {
            dispatch_control(ffn_x, 0u, msgs, 3u * E, L.ctrl[3], ffn_x, 0u);
        }
        dispatch_rmsnorm(ffn_x, L.ffn_norm, true, ffn_x, E);
        cmd->barrier();

        // Router
        dispatch_matvec(L.ffn_gate_inp, ffn_x, router_logits, uint32_t(expert_count), E);
        cmd->barrier();
        cmd->dispatch("inkling_moe", {dummy, router_logits, L.exp_probs_b.handle ? L.exp_probs_b : dummy, dummy, routes},
                      {0u, uint32_t(expert_count), uint32_t(expert_used_count), 0u,
                       L.exp_probs_b.handle ? 1u : 0u, f2u(expert_weights_scale), 0u, 0u}, 1u);
        cmd->barrier();

        // MoE gate_up + SiTU
        cmd->dispatch("inkling_moe", {L.gu_exps, ffn_x, routes, L.gu_scale.handle ? L.gu_scale : dummy, moe_hidden},
                      {1u, uint32_t(expert_ff_len), E, L.gu_type, L.gu_scale.handle ? 1u : 0u,
                       f2u(situ_beta), f2u(situ_linear_beta), L.gu_row_bytes},
                      uint32_t(expert_ff_len), uint32_t(expert_used_count));
        cmd->barrier();

        // MoE down + weighted sum
        cmd->dispatch("inkling_moe", {L.dn_exps, moe_hidden, routes, L.dn_scale.handle ? L.dn_scale : dummy, moe_out},
                      {2u, E, uint32_t(expert_ff_len), L.dn_type, L.dn_scale.handle ? 1u : 0u,
                       0u, 0u, L.dn_row_bytes}, E);
        cmd->barrier();

        // Post-conv fused with residual add -> cur
        dispatch_shortconv(moe_out, L.ffn_post_conv, dummy, 0u, S.conv_ffn, cur, E, ffn_inp, true);
        cmd->barrier();
    }
};

extern "C" {

hearth_inkling2_ctx *hearth_inkling2_create(
    int hidden_size, int num_phys_layers, int num_heads, int num_kv_heads,
    int head_dim, int vocab_size, int max_context, int n_relative, int n_relative_extent,
    int swa_win, int shortconv_l_cache, int attn_res_block_size,
    int expert_count, int expert_used_count, int expert_ff_len,
    int loop_start, int loop_end, int loop_count, int loop_gate_rank,
    float rms_norm_eps, float qk_clip, float relative_clip,
    float log_scale_floor, float log_scale_alpha,
    float situ_beta, float situ_linear_beta, float expert_weights_scale,
    float final_logit_softcapping,
    const int *sliding_window_pattern
) {
    try {
        hearth_vk_ctx *vk = hearth_vk_create(HEARTH_VK_SHADER_PATH, nullptr, 0);
        if (!vk) return nullptr;
        auto dev = hearth_vk_decode_device(vk);
        if (!dev.device) return nullptr;

        auto *ctx = new hearth_inkling2_ctx();
        ctx->vk = vk;
        ctx->cmd = std::make_unique<DecodeCommands>(dev);
        ctx->cmd->begin(HEARTH_VK_SHADER_PATH, 16ULL << 30);
        ctx->hidden_size = hidden_size;
        ctx->num_phys_layers = num_phys_layers;
        ctx->num_heads = num_heads;
        ctx->num_kv_heads = num_kv_heads;
        ctx->head_dim = head_dim;
        ctx->vocab_size = vocab_size;
        ctx->max_context = max_context;
        ctx->n_relative = n_relative;
        ctx->n_relative_extent = n_relative_extent;
        ctx->swa_win = swa_win;
        ctx->shortconv_l_cache = shortconv_l_cache;
        ctx->attn_res_block_size = attn_res_block_size;
        ctx->expert_count = expert_count;
        ctx->expert_used_count = expert_used_count;
        ctx->expert_ff_len = expert_ff_len;
        ctx->loop_start = loop_start;
        ctx->loop_end = loop_end;
        ctx->loop_count = loop_count;
        ctx->loop_gate_rank = loop_gate_rank;
        ctx->rms_norm_eps = rms_norm_eps;
        ctx->qk_clip = qk_clip;
        ctx->relative_clip = relative_clip;
        ctx->log_scale_floor = log_scale_floor;
        ctx->log_scale_alpha = log_scale_alpha;
        ctx->situ_beta = situ_beta;
        ctx->situ_linear_beta = situ_linear_beta;
        ctx->expert_weights_scale = expert_weights_scale;
        ctx->final_logit_softcapping = final_logit_softcapping;
        ctx->swa_pattern.assign(sliding_window_pattern, sliding_window_pattern + num_phys_layers);
        ctx->layers.resize(num_phys_layers);
        return ctx;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] Inkling2Gpu create failed: %s\n", e.what());
        return nullptr;
    }
}

void hearth_inkling2_destroy(hearth_inkling2_ctx *ctx) {
    if (!ctx) return;
    ctx->cmd.reset();
    if (ctx->vk) hearth_vk_destroy(ctx->vk);
    delete ctx;
}

int hearth_inkling2_set_global_weights(
    hearth_inkling2_ctx *ctx,
    const float *embed_norm, const float *output_res_query, const float *final_norm,
    const uint8_t *lm_head_q8nx, int lm_head_rb, int lm_head_kc
) {
    if (!ctx) return -1;
    try {
        ctx->embed_norm = ctx->alloc_f32(ctx->hidden_size, embed_norm);
        ctx->output_res_query = ctx->alloc_f32(ctx->hidden_size, output_res_query);
        ctx->final_norm = ctx->alloc_f32(ctx->hidden_size, final_norm);
        ctx->lm_head_ptr = lm_head_q8nx;
        ctx->lm_head_rb = uint32_t(lm_head_rb);
        ctx->lm_head_kc = uint32_t(lm_head_kc);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] Inkling2Gpu set_global_weights failed: %s\n", e.what());
        return -1;
    }
}

int hearth_inkling2_set_layer_weights(
    hearth_inkling2_ctx *ctx, int ip,
    const uint8_t *attn_q, int q_rb, int q_kc,
    const uint8_t *attn_k, int k_rb, int k_kc,
    const uint8_t *attn_v, int v_rb, int v_kc,
    const uint8_t *attn_rel, int rel_rb, int rel_kc,
    const uint8_t *attn_gate, int gate_rb, int gate_kc,
    const uint8_t *attn_out, int out_rb, int out_kc,
    const float *attn_res_query, int attn_res_q_rows,
    const float *attn_norm, const float *attn_q_inp_norm, const float *attn_k_inp_norm, const float *attn_v_inp_norm,
    const float *attn_k_conv, const float *attn_v_conv,
    const float *attn_k_conv_proj, const float *attn_v_conv_proj,
    const float *attn_q_clip, const float *attn_rel_clip,
    const float *attn_sink_proj, const float *attn_rel_bias,
    const float *attn_post_conv,
    const float *ffn_res_query, const float *ffn_norm,
    const float *ffn_gate_inp, const float *exp_probs_b,
    const uint8_t *gu_exps, int gu_type, int gu_row_bytes, const float *gu_scale,
    const uint8_t *dn_exps, int dn_type, int dn_row_bytes, const float *dn_scale,
    const float *ffn_post_conv,
    const float *loop_q_down, const float *loop_q_gain, const float *loop_q_forget,
    const float *loop_k_down, const float *loop_k_gain, const float *loop_k_forget,
    const float *loop_v_down, const float *loop_v_gain, const float *loop_v_forget,
    const float *loop_f_down, const float *loop_f_gain, const float *loop_f_forget,
    const float *loop_msg_query, int loop_msg_q_rows
) {
    if (!ctx || ip < 0 || ip >= ctx->num_phys_layers) return -1;
    try {
        LayerGpu &L = ctx->layers[ip];
        const size_t E = size_t(ctx->hidden_size);
        const size_t H = size_t(ctx->num_heads);
        const size_t HKV = size_t(ctx->num_kv_heads);
        const size_t HD = size_t(ctx->head_dim);
        const size_t K_DIM = HKV * HD;
        const size_t NC = size_t(ctx->shortconv_l_cache);
        const bool is_swa = ctx->swa_pattern[ip] != 0;
        const size_t extent = size_t(is_swa ? ctx->swa_win : ctx->n_relative_extent);

        L.attn_q = ctx->upload_q8(attn_q, q_rb, q_kc);
        L.attn_k = ctx->upload_q8(attn_k, k_rb, k_kc);
        L.attn_v = ctx->upload_q8(attn_v, v_rb, v_kc);
        L.attn_rel = ctx->upload_q8(attn_rel, rel_rb, rel_kc);
        L.attn_gate = ctx->upload_q8(attn_gate, gate_rb, gate_kc);
        L.attn_out = ctx->upload_q8(attn_out, out_rb, out_kc);

        if (attn_res_query && attn_res_q_rows > 0) {
            L.attn_res_query = ctx->alloc_f32(size_t(attn_res_q_rows) * E, attn_res_query);
            L.attn_res_q_rows = uint32_t(attn_res_q_rows);
        }
        if (attn_norm) L.attn_norm = ctx->alloc_f32(E, attn_norm);
        if (attn_q_inp_norm) L.attn_q_inp_norm = ctx->alloc_f32(E, attn_q_inp_norm);
        if (attn_k_inp_norm) L.attn_k_inp_norm = ctx->alloc_f32(E, attn_k_inp_norm);
        if (attn_v_inp_norm) L.attn_v_inp_norm = ctx->alloc_f32(E, attn_v_inp_norm);
        L.attn_k_conv = ctx->alloc_f32(K_DIM * NC, attn_k_conv);
        L.attn_v_conv = ctx->alloc_f32(K_DIM * NC, attn_v_conv);
        if (attn_k_conv_proj) L.attn_k_conv_proj = ctx->alloc_f32(HKV * NC * E, attn_k_conv_proj);
        if (attn_v_conv_proj) L.attn_v_conv_proj = ctx->alloc_f32(HKV * NC * E, attn_v_conv_proj);
        L.attn_q_clip = ctx->alloc_f32(H * HD, attn_q_clip);
        L.attn_rel_clip = ctx->alloc_f32(H * size_t(ctx->n_relative), attn_rel_clip);
        L.attn_sink_proj = ctx->alloc_f32(H * E, attn_sink_proj);
        L.attn_rel_bias = ctx->alloc_f32(extent * size_t(ctx->n_relative), attn_rel_bias);
        L.attn_post_conv = ctx->alloc_f32(E * NC, attn_post_conv);
        L.ffn_res_query = ctx->alloc_f32(E, ffn_res_query);
        L.ffn_norm = ctx->alloc_f32(E, ffn_norm);
        L.ffn_gate_inp = ctx->alloc_f32(size_t(ctx->expert_count) * E, ffn_gate_inp);
        if (exp_probs_b) L.exp_probs_b = ctx->alloc_f32(size_t(ctx->expert_count), exp_probs_b);

        L.gu_type = uint32_t(gu_type);
        L.gu_row_bytes = uint32_t(gu_row_bytes);
        L.gu_exps = ctx->cmd->allocate(size_t(ctx->expert_count) * 2u * size_t(ctx->expert_ff_len) * size_t(gu_row_bytes), gu_exps);
        if (gu_scale) L.gu_scale = ctx->alloc_f32(size_t(ctx->expert_count), gu_scale);

        L.dn_type = uint32_t(dn_type);
        L.dn_row_bytes = uint32_t(dn_row_bytes);
        L.dn_exps = ctx->cmd->allocate(size_t(ctx->expert_count) * E * size_t(dn_row_bytes), dn_exps);
        if (dn_scale) L.dn_scale = ctx->alloc_f32(size_t(ctx->expert_count), dn_scale);

        L.ffn_post_conv = ctx->alloc_f32(E * NC, ffn_post_conv);

        const size_t R = size_t(ctx->loop_gate_rank);
        const float *downs[4] = {loop_q_down, loop_k_down, loop_v_down, loop_f_down};
        const float *gains[4] = {loop_q_gain, loop_k_gain, loop_v_gain, loop_f_gain};
        const float *forgets[4] = {loop_q_forget, loop_k_forget, loop_v_forget, loop_f_forget};
        for (int c = 0; c < 4; ++c) {
            if (downs[c] && gains[c] && forgets[c]) {
                L.ctrl[c].down = ctx->alloc_f32(R * 2u * E, downs[c]);
                L.ctrl[c].gain = ctx->alloc_f32(E * R, gains[c]);
                L.ctrl[c].forget = ctx->alloc_f32(E * R, forgets[c]);
                L.ctrl[c].valid = true;
            }
        }
        if (loop_msg_query && loop_msg_q_rows > 0) {
            L.loop_msg_query = ctx->alloc_f32(size_t(loop_msg_q_rows) * E, loop_msg_query);
            L.loop_msg_q_rows = uint32_t(loop_msg_q_rows);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] Inkling2Gpu set_layer_weights(%d) failed: %s\n", ip, e.what());
        return -1;
    }
}

int hearth_inkling2_finalize(hearth_inkling2_ctx *ctx) {
    if (!ctx) return -1;
    try {
        const size_t E = size_t(ctx->hidden_size);
        const size_t H = size_t(ctx->num_heads);
        const size_t HKV = size_t(ctx->num_kv_heads);
        const size_t HD = size_t(ctx->head_dim);
        const size_t K_DIM = HKV * HD;
        const size_t Q_DIM = H * HD;
        const size_t NC = size_t(ctx->shortconv_l_cache);
        const int n_slots = ctx->num_phys_layers +
                            std::max(0, ctx->loop_count - 1) * std::max(0, ctx->loop_end - ctx->loop_start);

        ctx->dummy = ctx->alloc_f32(64);
        ctx->pos_buf = ctx->alloc_f32(4);
        ctx->cur = ctx->alloc_f32(E);
        ctx->inp_sa = ctx->alloc_f32(E);
        ctx->prelude = ctx->alloc_f32(E);
        ctx->bank_out = ctx->alloc_f32(E);
        ctx->ffn_inp = ctx->alloc_f32(E);
        ctx->ffn_x = ctx->alloc_f32(E);
        ctx->blocks_buf = ctx->alloc_f32(16 * E);
        ctx->prelude_blocks_buf = ctx->alloc_f32(16 * E);
        ctx->bank_buf = ctx->alloc_f32(16 * E);
        ctx->mixed = ctx->alloc_f32(4 * E);
        ctx->msgs = ctx->alloc_f32(4 * E);
        ctx->ctrl_in = ctx->alloc_f32(6 * E);
        ctx->ctrl_h = ctx->alloc_f32(3 * size_t(ctx->loop_gate_rank));
        ctx->ctrl_g = ctx->alloc_f32(3 * E);
        ctx->ctrl_f = ctx->alloc_f32(3 * E);
        ctx->inp_q = ctx->alloc_f32(E);
        ctx->inp_k = ctx->alloc_f32(E);
        ctx->inp_v = ctx->alloc_f32(E);
        ctx->q_buf = ctx->alloc_f32(Q_DIM + 256);
        ctx->k_raw = ctx->alloc_f32(K_DIM + 256);
        ctx->v_raw = ctx->alloc_f32(K_DIM + 256);
        ctx->k_dyn = ctx->alloc_f32(HKV * NC);
        ctx->v_dyn = ctx->alloc_f32(HKV * NC);
        ctx->k_buf = ctx->alloc_f32(K_DIM);
        ctx->v_buf = ctx->alloc_f32(K_DIM);
        ctx->r_buf = ctx->alloc_f32(H * size_t(ctx->n_relative) + 256);
        ctx->sinks = ctx->alloc_f32(H);
        ctx->out_heads = ctx->alloc_f32(Q_DIM);
        ctx->attn_gate_buf = ctx->alloc_f32(Q_DIM + 256);
        ctx->attn_flat = ctx->alloc_f32(Q_DIM + 256);
        ctx->attn_out_raw = ctx->alloc_f32(E + 256);
        ctx->attn_out = ctx->alloc_f32(E);
        ctx->router_logits = ctx->alloc_f32(size_t(ctx->expert_count));
        ctx->routes = ctx->alloc_f32(size_t(ctx->expert_used_count) * 2u);
        ctx->moe_hidden = ctx->alloc_f32(size_t(ctx->expert_used_count) * size_t(ctx->expert_ff_len));
        ctx->moe_out = ctx->alloc_f32(E);
        ctx->ffn_out = ctx->alloc_f32(E);
        ctx->cur_out = ctx->alloc_f32(E);
        ctx->logits_buf = ctx->alloc_f32(size_t(ctx->lm_head_rb) * 32u);
        ctx->topk_vals = ctx->cmd->allocate(256u * sizeof(float), nullptr, true);
        ctx->topk_ids = ctx->cmd->allocate(256u * sizeof(uint32_t), nullptr, true);

        ctx->slots.resize(n_slots);
        for (int il = 0; il < n_slots; ++il) {
            // FP16 KV cache (2 bytes/elem = K_DIM/2 uint32s per token) -> 2x smaller VRAM & 2x bandwidth
            ctx->slots[il].k_cache = ctx->alloc_f32((size_t(ctx->max_context) * K_DIM) / 2u);
            ctx->slots[il].v_cache = ctx->alloc_f32((size_t(ctx->max_context) * K_DIM) / 2u);
            ctx->slots[il].conv_k = ctx->alloc_f32((NC - 1) * K_DIM);
            ctx->slots[il].conv_v = ctx->alloc_f32((NC - 1) * K_DIM);
            ctx->slots[il].conv_attn = ctx->alloc_f32((NC - 1) * E);
            ctx->slots[il].conv_ffn = ctx->alloc_f32((NC - 1) * E);
        }

        // Record body command buffer (all 48 looped layers; cmd->begin() already started recording)
        ctx->dispatch_rmsnorm(ctx->cur, ctx->embed_norm, true, ctx->cur, uint32_t(E));
        ctx->cmd->barrier();

        uint32_t nb = 0;
        if (ctx->loop_end > ctx->loop_start && ctx->loop_count >= 2) {
            for (int il = 0; il < ctx->loop_start; ++il) {
                ctx->record_layer(il, il, nb, false);
            }
            ctx->dispatch_copy(ctx->cur, 0u, ctx->prelude, 0u, uint32_t(E));
            if (nb > 0) {
                ctx->dispatch_copy(ctx->blocks_buf, 0u, ctx->prelude_blocks_buf, 0u, nb * uint32_t(E));
            }
            ctx->cmd->barrier();
            uint32_t prelude_nb = nb;

            for (int p_idx = 0; p_idx < ctx->loop_count; ++p_idx) {
                uint32_t bank_nb = 0;
                if (p_idx > 0) {
                    uint32_t start_blk = prelude_nb + 1u;
                    bank_nb = (nb > start_blk) ? (nb - start_blk) : 0u;
                    if (bank_nb > 0) {
                        ctx->dispatch_copy(ctx->blocks_buf, start_blk * uint32_t(E), ctx->bank_buf, 0u, bank_nb * uint32_t(E));
                    }
                    ctx->dispatch_copy(ctx->cur, 0u, ctx->bank_out, 0u, uint32_t(E));
                    ctx->dispatch_copy(ctx->prelude, 0u, ctx->cur, 0u, uint32_t(E));
                    if (prelude_nb > 0) {
                        ctx->dispatch_copy(ctx->prelude_blocks_buf, 0u, ctx->blocks_buf, 0u, prelude_nb * uint32_t(E));
                    }
                    ctx->cmd->barrier();
                    nb = prelude_nb;
                }
                for (int ip = ctx->loop_start; ip < ctx->loop_end; ++ip) {
                    int il = (p_idx == 0)
                        ? ip
                        : (ctx->num_phys_layers + (p_idx - 1) * (ctx->loop_end - ctx->loop_start) + (ip - ctx->loop_start));
                    if (p_idx == 0) {
                        ctx->record_layer(il, ip, nb, false);
                    } else {
                        ctx->dispatch_mix(ctx->bank_buf, bank_nb, ctx->bank_out,
                                          ctx->layers[ip].loop_msg_query, ctx->layers[ip].loop_msg_q_rows, ctx->msgs);
                        ctx->cmd->barrier();
                        ctx->record_layer(il, ip, nb, true);
                    }
                }
            }
            for (int il = ctx->loop_end; il < ctx->num_phys_layers; ++il) {
                ctx->record_layer(il, il, nb, false);
            }
        } else {
            for (int il = 0; il < ctx->num_phys_layers; ++il) {
                ctx->record_layer(il, il, nb, false);
            }
        }
        // Record logits command buffer (output_res_query -> final_norm -> lm_head -> softcap)
        // begin_head() finishes the body command buffer and starts recording commands[1].
        ctx->cmd->begin_head();
        ctx->dispatch_mix(ctx->blocks_buf, nb, ctx->cur, ctx->output_res_query, 1u, ctx->cur_out);
        ctx->cmd->barrier();
        ctx->dispatch_rmsnorm(ctx->cur_out, ctx->final_norm, true, ctx->cur_out, uint32_t(E));
        ctx->cmd->barrier();
        ctx->dispatch_q8_host_split(ctx->lm_head_ptr, ctx->lm_head_rb, ctx->lm_head_kc, ctx->cur_out, ctx->logits_buf);
        ctx->cmd->barrier();
        if (ctx->final_logit_softcapping > 0.0f) {
            ctx->cmd->dispatch("inkling_ops", {ctx->logits_buf, ctx->dummy, ctx->dummy, ctx->dummy, ctx->dummy, ctx->dummy},
                               {8u, uint32_t(ctx->vocab_size), 0u, 0u, 0u, f2u(ctx->final_logit_softcapping), 0u, 0u},
                               div_ceil(uint32_t(ctx->vocab_size), 128u));
            ctx->cmd->barrier();
        }
        ctx->cmd->dispatch("inkling_ops", {ctx->logits_buf, ctx->topk_vals, ctx->topk_ids, ctx->dummy, ctx->dummy, ctx->dummy},
                           {9u, uint32_t(ctx->vocab_size), 0u, 0u, 0u, 0u, 0u, 0u}, 256u);
        ctx->cmd->finish();
        ctx->finalized = true;
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] Inkling2Gpu finalize failed: %s\n", e.what());
        return -1;
    }
}

void hearth_inkling2_reset_state(hearth_inkling2_ctx *ctx) {
    if (!ctx || !ctx->finalized) return;
    const size_t E = size_t(ctx->hidden_size);
    const size_t K_DIM = size_t(ctx->num_kv_heads) * size_t(ctx->head_dim);
    const size_t NC = size_t(ctx->shortconv_l_cache);
    for (auto &s : ctx->slots) {
        std::memset(s.conv_k.mapped, 0, (NC - 1) * K_DIM * sizeof(float));
        std::memset(s.conv_v.mapped, 0, (NC - 1) * K_DIM * sizeof(float));
        std::memset(s.conv_attn.mapped, 0, (NC - 1) * E * sizeof(float));
        std::memset(s.conv_ffn.mapped, 0, (NC - 1) * E * sizeof(float));
    }
}

int hearth_inkling2_step(
    hearth_inkling2_ctx *ctx,
    const float *embed_f32, int pos, int compute_logits,
    float *logits_out
) {
    if (!ctx || !ctx->finalized || pos < 0 || pos >= ctx->max_context) return -1;
    try {
        std::memcpy(ctx->cur.mapped, embed_f32, size_t(ctx->hidden_size) * sizeof(float));
        auto *pb = static_cast<float *>(ctx->pos_buf.mapped);
        uint32_t upos = uint32_t(pos);
        std::memcpy(&pb[0], &upos, sizeof(uint32_t));
        float ratio = std::max(1.0f, (float(pos) + 1.0f) / ctx->log_scale_floor);
        pb[1] = 1.0f + ctx->log_scale_alpha * std::log(ratio);

        ctx->cmd->run(compute_logits != 0);
        if (compute_logits && logits_out) {
            std::memcpy(logits_out, ctx->logits_buf.mapped, size_t(ctx->vocab_size) * sizeof(float));
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] Inkling2Gpu step failed: %s\n", e.what());
        return -1;
    }
}

int hearth_inkling2_step_topk(
    hearth_inkling2_ctx *ctx,
    const float *embed_f32, int pos, int compute_logits,
    float *out_vals, uint32_t *out_ids
) {
    if (!ctx || !ctx->finalized || pos < 0 || pos >= ctx->max_context) return -1;
    try {
        std::memcpy(ctx->cur.mapped, embed_f32, size_t(ctx->hidden_size) * sizeof(float));
        auto *pb = static_cast<float *>(ctx->pos_buf.mapped);
        uint32_t upos = uint32_t(pos);
        std::memcpy(&pb[0], &upos, sizeof(uint32_t));
        float ratio = std::max(1.0f, (float(pos) + 1.0f) / ctx->log_scale_floor);
        pb[1] = 1.0f + ctx->log_scale_alpha * std::log(ratio);

        ctx->cmd->run(compute_logits != 0);
        if (compute_logits && out_vals && out_ids) {
            std::memcpy(out_vals, ctx->topk_vals.mapped, 256u * sizeof(float));
            std::memcpy(out_ids, ctx->topk_ids.mapped, 256u * sizeof(uint32_t));
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] Inkling2Gpu step_topk failed: %s\n", e.what());
        return -1;
    }
}

int hearth_inkling2_prefill_topk(
    hearth_inkling2_ctx *ctx,
    const float *embeds_f32, int n_tokens, int start_pos,
    float *out_vals, uint32_t *out_ids
) {
    if (!ctx || !ctx->finalized || n_tokens <= 0 || start_pos < 0 || start_pos + n_tokens > ctx->max_context) return -1;
    try {
        const size_t E = size_t(ctx->hidden_size);
        for (int i = 0; i < n_tokens; ++i) {
            const int pos = start_pos + i;
            const bool last = (i == n_tokens - 1);
            std::memcpy(ctx->cur.mapped, embeds_f32 + size_t(i) * E, E * sizeof(float));
            auto *pb = static_cast<float *>(ctx->pos_buf.mapped);
            uint32_t upos = uint32_t(pos);
            std::memcpy(&pb[0], &upos, sizeof(uint32_t));
            float ratio = std::max(1.0f, (float(pos) + 1.0f) / ctx->log_scale_floor);
            pb[1] = 1.0f + ctx->log_scale_alpha * std::log(ratio);
            ctx->cmd->run(last);
        }
        if (out_vals && out_ids) {
            std::memcpy(out_vals, ctx->topk_vals.mapped, 256u * sizeof(float));
            std::memcpy(out_ids, ctx->topk_ids.mapped, 256u * sizeof(uint32_t));
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[hearth-npu] Inkling2Gpu prefill_topk failed: %s\n", e.what());
        return -1;
    }
}

} // extern "C"
#endif // HEARTH_NPU_HAS_VULKAN
