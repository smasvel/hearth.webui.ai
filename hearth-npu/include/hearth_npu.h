#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hearth_npu_ctx hearth_npu_ctx;
typedef struct hearth_npu_pool hearth_npu_pool;
typedef struct hearth_npu_weight_bo hearth_npu_weight_bo;
typedef struct hearth_qwen4_ctx hearth_qwen4_ctx;

typedef struct hearth_npu_run_stats {
    double kernel_us;       // NPU execution wall time (microseconds)
    double total_us;        // DMA sync H2D + kernel + D2H wall time (microseconds)
    uint32_t tiles;         // Caller-associated tile / work unit count
    uint32_t kernel_state;  // ERT command state (4 == ERT_CMD_STATE_COMPLETED)
} hearth_npu_run_stats;

typedef struct hearth_qwen4_step_stats {
    double wall_ms;
    double npu_kernel_ms;
    double npu_total_ms;
    double cpu_ops_ms;
    double lm_head_ms;
    double igpu_ms;
    uint32_t npu_dispatches;
    uint32_t npu_evicts;
    uint32_t igpu_dispatches;
} hearth_qwen4_step_stats;

// Generic 3-buffer XRT kernel context (args 3, 4, 5 = in0, in1, out0).
hearth_npu_ctx *hearth_npu_open_3buf(const char *xclbin_path,
                                     const char *insts_path,
                                     size_t bytes_in0,
                                     size_t bytes_in1,
                                     size_t bytes_out0,
                                     uint32_t work_units,
                                     char *err_buf,
                                     size_t err_buf_len);

int hearth_npu_exec_3buf(hearth_npu_ctx *ctx,
                         const void *in0,
                         const void *in1,
                         void *out0,
                         hearth_npu_run_stats *out_stats,
                         char *err_buf,
                         size_t err_buf_len);

hearth_npu_ctx *hearth_npu_open(const char *xclbin_path,
                                const char *insts_path,
                                uint32_t n_tiles,
                                char *err_buf,
                                size_t err_buf_len);

int hearth_npu_bf16_gemm_tiles(hearth_npu_ctx *ctx,
                               const uint16_t *a_bf16,
                               const uint16_t *b_bf16,
                               uint16_t *c_bf16,
                               hearth_npu_run_stats *out_stats,
                               char *err_buf,
                               size_t err_buf_len);

int hearth_npu_info(hearth_npu_ctx *ctx,
                    char *device_name,
                    size_t device_name_len,
                    char *kernel_name,
                    size_t kernel_name_len);

void hearth_npu_close(hearth_npu_ctx *ctx);

// Multi-slot persistent XRT pool with double-buffered ping-pong async dispatch.
hearth_npu_pool *hearth_npu_pool_create(char *err_buf, size_t err_buf_len);

int hearth_npu_pool_register_slot(hearth_npu_pool *pool,
                                  const char *slot_name,
                                  const char *xclbin_path,
                                  const char *insts_path,
                                  size_t bytes_in0,
                                  size_t bytes_in1,
                                  size_t bytes_out0,
                                  uint32_t work_units,
                                  char *err_buf,
                                  size_t err_buf_len);

int hearth_npu_pool_exec(hearth_npu_pool *pool,
                         const char *slot_name,
                         const void *in0,
                         const void *in1,
                         void *out0,
                         hearth_npu_run_stats *out_stats,
                         char *err_buf,
                         size_t err_buf_len);

int hearth_npu_pool_exec_tiled_rows(hearth_npu_pool *pool,
                                    const char *slot_name,
                                    const void *in0,
                                    const void *weights_base,
                                    size_t weight_stride_bytes,
                                    void *out0_base,
                                    size_t out_stride_bytes,
                                    uint32_t num_row_tiles,
                                    hearth_npu_run_stats *out_stats,
                                    char *err_buf,
                                    size_t err_buf_len);

// Ping-pong pipelined execution over arbitrary weight/output pointer arrays sharing `in0`
// (used to batch all 8 MoE experts' gate + up = 16 dispatches with overlapped H2D/NPU).
int hearth_npu_pool_exec_batched_ptrs(hearth_npu_pool *pool,
                                      const char *slot_name,
                                      const void *in0,
                                      const void *const *w_ptrs,
                                      void *const *out_ptrs,
                                      uint32_t count,
                                      hearth_npu_run_stats *out_stats,
                                      char *err_buf,
                                      size_t err_buf_len);

// Ping-pong pipelined execution where each NPU tile gathers `subs_per_tile` non-contiguous
// sub-weight slices directly into `bo_in1` (e.g., 4 MoE experts packed into one 32-core 2048x2048 tile!).
int hearth_npu_pool_exec_grouped_ptrs(hearth_npu_pool *pool,
                                      const char *slot_name,
                                      const void *in0,
                                      const void *const *w_sub_ptrs,
                                      size_t sub_w_bytes,
                                      uint32_t subs_per_tile,
                                      void *const *out_sub_ptrs,
                                      size_t sub_out_bytes,
                                      uint32_t num_tiles,
                                      hearth_npu_run_stats *out_stats,
                                      char *err_buf,
                                      size_t err_buf_len);

// Milestone 7: Lock-free double-ended work-stealing ping-pong NPU execution.
// Atomically claims `tile_rb` row-blocks from the low 32-bit `lo` of `*packed_range_u64`
// while host CPU threads concurrently claim from the high 32-bit `hi`.
// Writes completed contiguous tiles `0 .. (*out_tiles_claimed - 1)` to `out_base`.
int hearth_npu_pool_exec_steal_front(hearth_npu_pool *pool,
                                     const char *slot_name,
                                     const void *in0,
                                     const void *weights_base,
                                     size_t weight_tile_stride_bytes,
                                     void *out_base,
                                     size_t out_tile_stride_bytes,
                                     uint32_t tile_rb,
                                     uint64_t *packed_range_u64,
                                     uint32_t *out_tiles_claimed,
                                     hearth_npu_run_stats *out_stats,
                                     char *err_buf,
                                     size_t err_buf_len);

// Milestone 8: Lock-free double-ended work-stealing ping-pong NPU execution over arbitrary
// grouped sub-weight / sub-output pointer tables (e.g. fused qkv_proj+gate_proj or MoE gate+up).
int hearth_npu_pool_exec_steal_front_grouped(hearth_npu_pool *pool,
                                             const char *slot_name,
                                             const void *in0,
                                             const void *const *w_sub_ptrs,
                                             size_t sub_w_bytes,
                                             uint32_t subs_per_tile,
                                             void *const *out_sub_ptrs,
                                             size_t sub_out_bytes,
                                             uint32_t tile_units,
                                             uint64_t *packed_range_u64,
                                             uint32_t *out_tiles_claimed,
                                             hearth_npu_run_stats *out_stats,
                                             char *err_buf,
                                             size_t err_buf_len);

// Milestone 8+: Zero-copy persistent NPU weight tile BOs (staged ONCE at model load!).
// Eliminates per-token `memcpy` + `bo_in1.sync()` (3x -> 1x DDR5 traffic) and enables
// back-to-back pipelined hardware execution on all 32 AIE2P cores!
hearth_npu_weight_bo *hearth_npu_pool_create_weight_bo(hearth_npu_pool *pool,
                                                       const char *slot_name,
                                                       const void *const *w_sub_ptrs,
                                                       size_t sub_w_bytes,
                                                       uint32_t subs_per_tile,
                                                       uint32_t num_tiles,
                                                       char *err_buf,
                                                       size_t err_buf_len);

void hearth_npu_weight_bo_destroy(hearth_npu_weight_bo *wbo);

int hearth_npu_pool_exec_steal_front_wbo(hearth_npu_pool *pool,
                                         const char *slot_name,
                                         const void *in0,
                                         const hearth_npu_weight_bo *wbo,
                                         void *out_base,
                                         size_t out_tile_stride_bytes,
                                         uint32_t tile_rb,
                                         uint64_t *packed_range_u64,
                                         uint32_t *out_tiles_claimed,
                                         hearth_npu_run_stats *out_stats,
                                         char *err_buf,
                                         size_t err_buf_len);

// Lock-free work-stealing weight-stationary multi-batch NPU executor (`M = num_subs * 16` tokens!):
// Each claimed weight tile is copied & synced ONCE into `bo_in1`, then all `num_subs` packed `in0`
// sub-batches run back-to-back with double-buffered `bo_in0`/`bo_out0` (2 in-flight `xrt::run`s!).
int hearth_npu_pool_exec_steal_front_multi_in0(hearth_npu_pool *pool,
                                               const char *slot_name,
                                               const void *in0_subs_base,
                                               uint32_t num_subs,
                                               const void *weights_base,
                                               size_t weight_tile_stride_bytes,
                                               void *out_base,
                                               size_t out_sub_stride_bytes,
                                               size_t out_tile_stride_bytes,
                                               uint32_t tile_rb,
                                               uint64_t *packed_range_u64,
                                               uint32_t *out_tiles_claimed,
                                               hearth_npu_run_stats *out_stats,
                                               char *err_buf,
                                               size_t err_buf_len);

uint32_t hearth_npu_pool_evict_count(hearth_npu_pool *pool);

int hearth_npu_pool_info(hearth_npu_pool *pool,
                         char *device_name,
                         size_t device_name_len);

void hearth_npu_pool_destroy(hearth_npu_pool *pool);

// Pure C++20 40-layer Qwen4-35B-A3B (`qwen4exp`) autoregressive runner backed by `hearth_npu_pool`.
hearth_qwen4_ctx *hearth_qwen4_open(hearth_npu_pool *pool,
                                    const char *model_dir,
                                    const char *kernels_root,
                                    char *err_buf,
                                    size_t err_buf_len);

hearth_qwen4_ctx *hearth_qwen4_open_with_context(hearth_npu_pool *pool,
                                                 const char *model_dir,
                                                 const char *kernels_root,
                                                 uint32_t context_length,
                                                 char *err_buf,
                                                 size_t err_buf_len);
void hearth_qwen4_reset(hearth_qwen4_ctx *ctx);
int hearth_qwen4_gpu_decode(const hearth_qwen4_ctx *ctx);

// Multi-turn KV + DeltaNet + PLE prefix cache (8 RAM slots + persistent binary disk checkpoints).
int hearth_qwen4_save_prefix(hearth_qwen4_ctx *ctx, int slot);
int hearth_qwen4_restore_prefix(hearth_qwen4_ctx *ctx, int slot);
// Dedicated speculative-decoding snapshot (isolated from the prefix-cache slots).
int hearth_qwen4_save_spec(hearth_qwen4_ctx *ctx);
int hearth_qwen4_restore_spec(hearth_qwen4_ctx *ctx);
int hearth_qwen4_save_prefix_file(hearth_qwen4_ctx *ctx, const char *path);
int hearth_qwen4_load_prefix_file(hearth_qwen4_ctx *ctx, const char *path);
void hearth_qwen4_set_cancel(hearth_qwen4_ctx *ctx, int cancelled);

int hearth_qwen4_forward_token(hearth_qwen4_ctx *ctx,
                               int32_t token_id,
                               int32_t pos,
                               int compute_logits,
                               float *out_logits_248320,
                               hearth_qwen4_step_stats *out_stats,
                               char *err_buf,
                               size_t err_buf_len);

// Milestone 6: Batched M=8 GEMM prompt prefill across all 40 layers, producing final-token logits.
int hearth_qwen4_prefill_tokens(hearth_qwen4_ctx *ctx,
                                const int32_t *token_ids,
                                int32_t num_tokens,
                                int32_t start_pos,
                                float *out_logits_248320,
                                hearth_qwen4_step_stats *out_stats,
                                char *err_buf,
                                size_t err_buf_len);

// Speculative-decoding verification: batched forward of `num_tokens` tokens advancing state,
// returning logits for EVERY position (`out_per_pos_logits` = num_tokens * 248320 floats).
int hearth_qwen4_verify_tokens(hearth_qwen4_ctx *ctx,
                               const int32_t *token_ids,
                               int32_t num_tokens,
                               int32_t start_pos,
                               float *out_per_pos_logits,
                               hearth_qwen4_step_stats *out_stats,
                               char *err_buf,
                               size_t err_buf_len);

void hearth_qwen4_close(hearth_qwen4_ctx *ctx);

// Generic Q8NX AVX-512 VNNI GEMM, heterogeneous NPU+CPU Q8NX GEMM, & batched DeltaNet recurrence
// for `GenericNpuEngine` (`qwen35` / `dense_transformer`).
int hearth_q8nx_gemm_f32(const uint8_t *w_q8nx,
                         int rb,
                         int kc,
                         const float *x_flat,
                         int in_dim,
                         int M,
                         float *y_flat,
                         int out_dim);

// OpenMP-parallel fused NVFP4 (GGML type 40) GEMM: y[M, out_dim] = scale * x[M, in_dim] @ W_nvfp4^T
int hearth_nvfp4_gemm_f32(const uint8_t *w_nvfp4,
                          int out_dim,
                          int in_dim,
                          const float *x_flat,
                          int M,
                          float tensor_scale,
                          float *y_flat);

int hearth_q8nx_gemm_hetero_f32(hearth_npu_pool *pool,
                                const uint8_t *w_q8nx,
                                int rb,
                                int kc,
                                const float *x_flat,
                                int in_dim,
                                int M,
                                float *y_flat,
                                int out_dim,
                                hearth_npu_run_stats *out_npu_stats);

int hearth_deltanet_batch_f32(float *S_flat,
                              const float *q_flat,
                              const float *k_flat,
                              const float *v_flat,
                              const float *decay_flat,
                              const float *beta_flat,
                              float *y_out_flat,
                              int M,
                              int n_vh,
                              int k_dim,
                              int v_dim);

#ifdef __cplusplus
}
#endif
