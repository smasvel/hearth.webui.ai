#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hearth_vk_ctx hearth_vk_ctx;
typedef struct hearth_vk_weight_view hearth_vk_weight_view;

// Prefer a discrete GPU, then an integrated GPU. Ignore software Vulkan devices.
// Returns NULL if Vulkan is unavailable or HEARTH_NPU_IGPU=0.
hearth_vk_ctx *hearth_vk_create(const char *shader_spv_path,
                                char *err_buf,
                                size_t err_buf_len);

void hearth_vk_destroy(hearth_vk_ctx *ctx);

const char *hearth_vk_device_name(const hearth_vk_ctx *ctx);
int hearth_vk_is_discrete(const hearth_vk_ctx *ctx);

// Zero-copy import of a host memory region (e.g. mmap-ed Q8NX weight tensor)
// via VK_EXT_external_memory_host. Automatically page-aligns the base pointer
// and records the byte offset.
hearth_vk_weight_view *hearth_vk_import_weights(hearth_vk_ctx *ctx,
                                                const void *host_ptr,
                                                size_t size_bytes,
                                                char *err_buf,
                                                size_t err_buf_len);

void hearth_vk_destroy_weights(hearth_vk_ctx *ctx, hearth_vk_weight_view *view);

// Synchronous Q8NX GEMM/GEMV on iGPU:
// Computes Y[0..M-1, rb_start*32 .. (rb_start+rb_count)*32 - 1] = W_q8nx[rb_start..rb_start+rb_count-1] @ X[0..M-1]^T.
// `y_row_offset` is typically `rb_start * 32` when writing into the full output matrix.
int hearth_vk_q8nx_gemm(hearth_vk_ctx *ctx,
                        const hearth_vk_weight_view *w_view,
                        uint32_t rb_start,
                        uint32_t rb_count,
                        uint32_t kc,
                        uint32_t M,
                        const float *x_flat,
                        uint32_t in_dim,
                        float *y_flat,
                        uint32_t out_dim,
                        uint32_t y_row_offset,
                        double *out_gpu_ms,
                        char *err_buf,
                        size_t err_buf_len);

// Fused 8-expert Q4_K MoE (Gate+Up+SiLU -> Down+WeightedSum) in ONE Vulkan submission.
// Computes y_out[0..2047] = sum_{e=0..7} top_w[e] * Down[expert_ids[e]](SiLU(Gate[expert_ids[e]](x)) * Up[expert_ids[e]](x)).
int hearth_vk_q4k_moe_8exp(hearth_vk_ctx *ctx,
                           const hearth_vk_weight_view *gate_view,
                           const hearth_vk_weight_view *up_view,
                           const hearth_vk_weight_view *down_view,
                           const uint32_t expert_ids[8],
                           const float top_w[8],
                           const float *x_f32,
                           float *y_out_f32,
                           uint32_t moe_inter_rb,
                           uint32_t hidden_kc,
                           uint32_t hidden_rb,
                           uint32_t moe_inter_kc,
                           uint32_t exp_stride_bytes,
                           double *out_gpu_ms,
                           char *err_buf,
                           size_t err_buf_len);

// Fused 8-expert Q4_K MoE (Gate+Up+SiLU -> Down+WeightedSum) from 8 active expert pointers.
// Copies only the 8 active experts (4.85 MB each) into reusable GPU staging buffers and
// executes both stages in ONE Vulkan submission.
int hearth_vk_q4k_moe_8exp_ptrs(hearth_vk_ctx *ctx,
                                const uint8_t *const gate_ptrs[8],
                                const uint8_t *const up_ptrs[8],
                                const uint8_t *const down_ptrs[8],
                                const float top_w[8],
                                const float *x_f32,
                                float *y_out_f32,
                                uint32_t moe_inter_rb,
                                uint32_t hidden_kc,
                                uint32_t hidden_rb,
                                uint32_t moe_inter_kc,
                                uint32_t exp_stride_bytes,
                                double *out_gpu_ms,
                                char *err_buf,
                                size_t err_buf_len);

// GPU-resident DeltaNet layer state (conv_state[4*8192] + conv_w[4*8192] + ssm_state[32*128*128])
typedef struct hearth_vk_deltanet_state hearth_vk_deltanet_state;

hearth_vk_deltanet_state *hearth_vk_deltanet_create(hearth_vk_ctx *ctx,
                                                    const float *conv_w_32768,
                                                    char *err_buf,
                                                    size_t err_buf_len);
void hearth_vk_deltanet_destroy(hearth_vk_ctx *ctx, hearth_vk_deltanet_state *st);
void hearth_vk_deltanet_sync_from_host(hearth_vk_ctx *ctx,
                                       hearth_vk_deltanet_state *st,
                                       const float *conv_state_32768,
                                       const float *ssm_state_host_32x128x128);
void hearth_vk_deltanet_sync_to_host(hearth_vk_ctx *ctx,
                                     hearth_vk_deltanet_state *st,
                                     float *conv_state_32768,
                                     float *ssm_state_host_32x128x128);

// Single-command-buffer GPU DeltaNet layer step:
// Runs qkv_proj + gate_proj -> conv1d+silu -> Q/K L2 norm -> 32-head recurrence+RMSNorm+gate -> ssm_out (k0+k1)
// in ONE Vulkan submission with zero CPU round-trips for intermediate tensors.
int hearth_vk_deltanet_step(hearth_vk_ctx *ctx,
                            hearth_vk_deltanet_state *st,
                            const hearth_vk_weight_view *qkv_view,
                            const hearth_vk_weight_view *gate_view,
                            const hearth_vk_weight_view *out_k0_view,
                            const hearth_vk_weight_view *out_k1_view,
                            const float *cur_2048,
                            const float *params_256, // [0..31]=alpha, [32..63]=beta, [64..95]=dt_bias, [96..127]=ssm_a, [128..255]=ssm_norm
                            float *y_attn_2048,
                            double *out_gpu_ms,
                            char *err_buf,
                            size_t err_buf_len);

#ifdef __cplusplus
}
#endif
