#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hearth_npu_ctx hearth_npu_ctx;
typedef struct hearth_npu_pool hearth_npu_pool;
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
    uint32_t npu_dispatches;
    uint32_t npu_evicts;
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

void hearth_qwen4_reset(hearth_qwen4_ctx *ctx);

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

void hearth_qwen4_close(hearth_qwen4_ctx *ctx);

#ifdef __cplusplus
}
#endif
