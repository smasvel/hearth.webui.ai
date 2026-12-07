#include "hearth_npu.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace {

// Request maximum-performance XDNA2 NPU clocks/priority via XRT QoS, falling back
// cleanly to default hw_context creation if the local amdxdna driver rejects QoS keys.
xrt::hw_context create_max_perf_hw_context(xrt::device &dev, const xrt::uuid &uuid) {
    const char *env_perf = std::getenv("HEARTH_NPU_MAX_PERF_QOS");
    const bool want_max_qos = (!env_perf || env_perf[0] != '0');
    if (want_max_qos) {
        try {
            xrt::hw_context::cfg_param_type qos{
                {"gops", 50000u},
                {"dma_bandwidth", 100u},
                {"latency", 1u},
                {"priority", 1u},
            };
            return xrt::hw_context(dev, uuid, qos);
        } catch (...) {
            // Driver/firmware rejected one or more QoS keys; try minimal gops hint.
        }
        try {
            xrt::hw_context::cfg_param_type qos{{"gops", 50000u}};
            return xrt::hw_context(dev, uuid, qos);
        } catch (...) {
            // Fall through to standard context creation.
        }
    }
    return xrt::hw_context(dev, uuid);
}

std::vector<uint32_t> load_insts_bin(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error(std::string("Failed to open NPU instruction file: ") + path);
    }
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        throw std::runtime_error("Invalid NPU instruction binary size (must be >0 and 4-byte aligned)");
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(sz) / 4);
    if (!f.read(reinterpret_cast<char *>(words.data()), sz)) {
        throw std::runtime_error("Short read on NPU instruction binary");
    }
    return words;
}

void write_err(char *buf, size_t len, const std::string &msg) {
    if (!buf || len == 0) return;
    std::strncpy(buf, msg.c_str(), len - 1);
    buf[len - 1] = '\0';
}

inline void flush_cache_range(const void *ptr, size_t bytes) {
#if defined(__x86_64__) || defined(_M_X64)
    if (!ptr || bytes == 0) return;
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~static_cast<uintptr_t>(63u);
    const uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + bytes;
    _mm_mfence();
    for (uintptr_t addr = start; addr < end; addr += 64u) {
#if defined(__CLFLUSHOPT__)
        _mm_clflushopt(reinterpret_cast<void *>(addr));
#else
        _mm_clflush(reinterpret_cast<const void *>(addr));
#endif
    }
    _mm_mfence();
#else
    (void)ptr;
    (void)bytes;
#endif
}

}  // namespace

struct hearth_npu_ctx {
    xrt::device device;
    xrt::xclbin xclbin;
    xrt::hw_context hw_ctx;
    xrt::kernel kernel;
    xrt::bo bo_instr;
    xrt::bo bo_in0;
    xrt::bo bo_in1;
    xrt::bo bo_out0;
    size_t instr_words = 0;
    size_t bytes_in0 = 0;
    size_t bytes_in1 = 0;
    size_t bytes_out0 = 0;
    uint32_t work_units = 0;
    std::string device_name;
    std::string kernel_name;
};

extern "C" {

hearth_npu_ctx *hearth_npu_open_3buf(const char *xclbin_path,
                                     const char *insts_path,
                                     size_t bytes_in0,
                                     size_t bytes_in1,
                                     size_t bytes_out0,
                                     uint32_t work_units,
                                     char *err_buf,
                                     size_t err_buf_len) {
    try {
        if (!xclbin_path || !insts_path || bytes_in0 == 0 || bytes_in1 == 0 || bytes_out0 == 0) {
            throw std::invalid_argument("Valid xclbin_path, insts_path, and non-zero buffer sizes are required");
        }
        auto ctx = std::make_unique<hearth_npu_ctx>();
        ctx->bytes_in0 = bytes_in0;
        ctx->bytes_in1 = bytes_in1;
        ctx->bytes_out0 = bytes_out0;
        ctx->work_units = work_units;

        ctx->device = xrt::device(0);
        try {
            ctx->device_name = ctx->device.get_info<xrt::info::device::name>();
        } catch (...) {
            ctx->device_name = "amd-xdna-npu0";
        }

        ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
        const auto kernels = ctx->xclbin.get_kernels();
        if (kernels.empty()) {
            throw std::runtime_error("No kernels found in xclbin");
        }
        ctx->kernel_name = kernels.front().get_name();

        ctx->device.register_xclbin(ctx->xclbin);
        ctx->hw_ctx = create_max_perf_hw_context(ctx->device, ctx->xclbin.get_uuid());
        ctx->kernel = xrt::kernel(ctx->hw_ctx, ctx->kernel_name);

        const auto instr = load_insts_bin(insts_path);
        ctx->instr_words = instr.size();
        const size_t instr_bytes = instr.size() * sizeof(uint32_t);

        ctx->bo_instr = xrt::bo(ctx->device, instr_bytes, XCL_BO_FLAGS_CACHEABLE, ctx->kernel.group_id(1));
        std::memcpy(ctx->bo_instr.map<void *>(), instr.data(), instr_bytes);
        ctx->bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        ctx->bo_in0 = xrt::bo(ctx->device, ctx->bytes_in0, XRT_BO_FLAGS_HOST_ONLY, ctx->kernel.group_id(3));
        ctx->bo_in1 = xrt::bo(ctx->device, ctx->bytes_in1, XRT_BO_FLAGS_HOST_ONLY, ctx->kernel.group_id(4));
        ctx->bo_out0 = xrt::bo(ctx->device, ctx->bytes_out0, XRT_BO_FLAGS_HOST_ONLY, ctx->kernel.group_id(5));

        return ctx.release();
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    }
}

int hearth_npu_exec_3buf(hearth_npu_ctx *ctx,
                         const void *in0,
                         const void *in1,
                         void *out0,
                         hearth_npu_run_stats *out_stats,
                         char *err_buf,
                         size_t err_buf_len) {
    try {
        if (!ctx || !in0 || !in1 || !out0) {
            throw std::invalid_argument("Null pointer passed to hearth_npu_exec_3buf");
        }
        using clock = std::chrono::steady_clock;
        const auto t_total0 = clock::now();

        std::memcpy(ctx->bo_in0.map<void *>(), in0, ctx->bytes_in0);
        std::memcpy(ctx->bo_in1.map<void *>(), in1, ctx->bytes_in1);
        std::memset(ctx->bo_out0.map<void *>(), 0, ctx->bytes_out0);
        flush_cache_range(ctx->bo_in0.map<void *>(), ctx->bytes_in0);
        flush_cache_range(ctx->bo_in1.map<void *>(), ctx->bytes_in1);
        flush_cache_range(ctx->bo_out0.map<void *>(), ctx->bytes_out0);

        ctx->bo_in0.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        ctx->bo_in1.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        ctx->bo_out0.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        const uint32_t opcode = 3;
        const auto t_k0 = clock::now();
        auto run = ctx->kernel(opcode,
                               ctx->bo_instr,
                               static_cast<uint32_t>(ctx->instr_words),
                               ctx->bo_in0,
                               ctx->bo_in1,
                               ctx->bo_out0);
        const auto state = run.wait();
        const auto t_k1 = clock::now();

        ctx->bo_out0.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        flush_cache_range(ctx->bo_out0.map<const void *>(), ctx->bytes_out0);
        std::memcpy(out0, ctx->bo_out0.map<const void *>(), ctx->bytes_out0);
        const auto t_total1 = clock::now();

        if (out_stats) {
            out_stats->kernel_us = std::chrono::duration<double, std::micro>(t_k1 - t_k0).count();
            out_stats->total_us = std::chrono::duration<double, std::micro>(t_total1 - t_total0).count();
            out_stats->tiles = ctx->work_units;
            out_stats->kernel_state = static_cast<uint32_t>(state);
        }
        if (state != ERT_CMD_STATE_COMPLETED) {
            write_err(err_buf, err_buf_len, "NPU kernel did not finish in COMPLETED state");
            return 2;
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

hearth_npu_ctx *hearth_npu_open(const char *xclbin_path,
                                const char *insts_path,
                                uint32_t n_tiles,
                                char *err_buf,
                                size_t err_buf_len) {
    const size_t buf_bytes = static_cast<size_t>(n_tiles) * 32u * 32u * sizeof(uint16_t);
    return hearth_npu_open_3buf(xclbin_path, insts_path, buf_bytes, buf_bytes, buf_bytes, n_tiles, err_buf, err_buf_len);
}

int hearth_npu_bf16_gemm_tiles(hearth_npu_ctx *ctx,
                               const uint16_t *a_bf16,
                               const uint16_t *b_bf16,
                               uint16_t *c_bf16,
                               hearth_npu_run_stats *out_stats,
                               char *err_buf,
                               size_t err_buf_len) {
    return hearth_npu_exec_3buf(ctx, a_bf16, b_bf16, c_bf16, out_stats, err_buf, err_buf_len);
}

int hearth_npu_info(hearth_npu_ctx *ctx,
                    char *device_name,
                    size_t device_name_len,
                    char *kernel_name,
                    size_t kernel_name_len) {
    if (!ctx) return -1;
    write_err(device_name, device_name_len, ctx->device_name);
    write_err(kernel_name, kernel_name_len, ctx->kernel_name);
    return 0;
}

void hearth_npu_close(hearth_npu_ctx *ctx) {
    delete ctx;
}

}  // extern "C"

namespace {

struct pool_slot {
    std::string name;
    std::string xclbin_path;
    std::string insts_path;
    std::string kernel_name;
    size_t bytes_in0 = 0;
    size_t bytes_in1 = 0;
    size_t bytes_out0 = 0;
    uint32_t work_units = 0;

    xrt::xclbin xclbin;
    std::vector<uint32_t> instr_host;

    bool resident = false;
    xrt::hw_context hw_ctx;
    xrt::kernel kernel;
    xrt::bo bo_instr;
    xrt::bo bo_in0;
    xrt::bo bo_in0_alt;
    xrt::bo bo_in1[2];
    xrt::bo bo_out0[2];
    void *ptr_in0 = nullptr;
    void *ptr_in0_alt = nullptr;
    void *ptr_in1[2] = {nullptr, nullptr};
    void *ptr_out0[2] = {nullptr, nullptr};

    void evict() {
        ptr_in0 = nullptr;
        ptr_in0_alt = nullptr;
        for (int b = 0; b < 2; ++b) {
            ptr_in1[b] = nullptr;
            ptr_out0[b] = nullptr;
            bo_out0[b] = xrt::bo();
            bo_in1[b] = xrt::bo();
        }
        bo_in0_alt = xrt::bo();
        bo_in0 = xrt::bo();
        bo_instr = xrt::bo();
        kernel = xrt::kernel();
        hw_ctx = xrt::hw_context();
        resident = false;
    }

    void materialize(xrt::device &dev) {
        if (resident) return;
        dev.register_xclbin(xclbin);
        hw_ctx = create_max_perf_hw_context(dev, xclbin.get_uuid());
        kernel = xrt::kernel(hw_ctx, kernel_name);

        const size_t instr_bytes = instr_host.size() * sizeof(uint32_t);
        bo_instr = xrt::bo(dev, instr_bytes, XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
        std::memcpy(bo_instr.map<void *>(), instr_host.data(), instr_bytes);
        bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        bo_in0 = xrt::bo(dev, bytes_in0, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
        ptr_in0 = bo_in0.map<void *>();
        bo_in0_alt = xrt::bo(dev, bytes_in0, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
        ptr_in0_alt = bo_in0_alt.map<void *>();
        for (int b = 0; b < 2; ++b) {
            bo_in1[b] = xrt::bo(dev, bytes_in1, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
            bo_out0[b] = xrt::bo(dev, bytes_out0, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
            ptr_in1[b] = bo_in1[b].map<void *>();
            ptr_out0[b] = bo_out0[b].map<void *>();
            std::memset(ptr_out0[b], 0, bytes_out0);
            flush_cache_range(ptr_out0[b], bytes_out0);
            bo_out0[b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        resident = true;
    }
};

}  // namespace

struct hearth_npu_pool {
    xrt::device device;
    std::string device_name;
    std::unordered_map<std::string, std::unique_ptr<pool_slot>> slots;
    uint32_t evict_count = 0;

    pool_slot &ensure_resident(const std::string &name) {
        auto it = slots.find(name);
        if (it == slots.end()) {
            throw std::runtime_error("NPU pool slot not registered: " + name);
        }
        pool_slot &slot = *it->second;
        if (slot.resident) return slot;
        try {
            slot.materialize(device);
        } catch (...) {
            // Driver hit simultaneous hw_context limit; evict other slots and retry.
            ++evict_count;
            for (auto &kv : slots) {
                if (kv.first != name && kv.second->resident) {
                    kv.second->evict();
                }
            }
            slot.materialize(device);
        }
        return slot;
    }
};

extern "C" {

hearth_npu_pool *hearth_npu_pool_create(char *err_buf, size_t err_buf_len) {
    try {
        auto pool = std::make_unique<hearth_npu_pool>();
        pool->device = xrt::device(0);
        try {
            pool->device_name = pool->device.get_info<xrt::info::device::name>();
        } catch (...) {
            pool->device_name = "amd-xdna-npu0";
        }
        return pool.release();
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    }
}

int hearth_npu_pool_register_slot(hearth_npu_pool *pool,
                                  const char *slot_name,
                                  const char *xclbin_path,
                                  const char *insts_path,
                                  size_t bytes_in0,
                                  size_t bytes_in1,
                                  size_t bytes_out0,
                                  uint32_t work_units,
                                  char *err_buf,
                                  size_t err_buf_len) {
    try {
        if (!pool || !slot_name || !xclbin_path || !insts_path || bytes_in0 == 0 || bytes_in1 == 0 || bytes_out0 == 0) {
            throw std::invalid_argument("Invalid arguments to hearth_npu_pool_register_slot");
        }
        auto slot = std::make_unique<pool_slot>();
        slot->name = slot_name;
        slot->xclbin_path = xclbin_path;
        slot->insts_path = insts_path;
        slot->bytes_in0 = bytes_in0;
        slot->bytes_in1 = bytes_in1;
        slot->bytes_out0 = bytes_out0;
        slot->work_units = work_units;

        slot->xclbin = xrt::xclbin(slot->xclbin_path);
        const auto kernels = slot->xclbin.get_kernels();
        if (kernels.empty()) {
            throw std::runtime_error("No kernels found in xclbin: " + slot->xclbin_path);
        }
        slot->kernel_name = kernels.front().get_name();
        slot->instr_host = load_insts_bin(insts_path);

        pool->slots[slot->name] = std::move(slot);
        pool->ensure_resident(slot_name);
        return 0;
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

int hearth_npu_pool_exec(hearth_npu_pool *pool,
                         const char *slot_name,
                         const void *in0,
                         const void *in1,
                         void *out0,
                         hearth_npu_run_stats *out_stats,
                         char *err_buf,
                         size_t err_buf_len) {
    return hearth_npu_pool_exec_tiled_rows(
        pool, slot_name, in0, in1, 0, out0, 0, 1, out_stats, err_buf, err_buf_len);
}

int hearth_npu_pool_exec_batched_ptrs(hearth_npu_pool *pool,
                                      const char *slot_name,
                                      const void *in0,
                                      const void *const *w_ptrs,
                                      void *const *out_ptrs,
                                      uint32_t count,
                                      hearth_npu_run_stats *out_stats,
                                      char *err_buf,
                                      size_t err_buf_len) {
    try {
        if (!pool || !slot_name || !in0 || !w_ptrs || !out_ptrs || count == 0) {
            throw std::invalid_argument("Invalid arguments to hearth_npu_pool_exec_batched_ptrs");
        }
        pool_slot &slot = pool->ensure_resident(slot_name);
        using clock = std::chrono::steady_clock;
        const auto t_total0 = clock::now();

        std::memcpy(slot.ptr_in0, in0, slot.bytes_in0);
        flush_cache_range(slot.ptr_in0, slot.bytes_in0);
        slot.bo_in0.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        double kernel_us_sum = 0.0;
        ert_cmd_state last_state = ERT_CMD_STATE_COMPLETED;
        const uint32_t opcode = 3;
        const auto instr_words = static_cast<uint32_t>(slot.instr_host.size());

        // Stage tile 0 into ping-pong bank 0 before launching (output BO is write-only on NPU).
        std::memcpy(slot.ptr_in1[0], w_ptrs[0], slot.bytes_in1);
        flush_cache_range(slot.ptr_in1[0], slot.bytes_in1);
        slot.bo_in1[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto t_k0 = clock::now();
        xrt::run run_curr = slot.kernel(opcode,
                                        slot.bo_instr,
                                        instr_words,
                                        slot.bo_in0,
                                        slot.bo_in1[0],
                                        slot.bo_out0[0]);

        for (uint32_t t = 0; t < count; ++t) {
            const int cur = static_cast<int>(t & 1u);
            const int nxt = cur ^ 1;
            const bool has_next = (t + 1u) < count;

            // Overlap CPU memcpy + H2D sync of tile t+1 with NPU execution of tile t!
            if (has_next) {
                std::memcpy(slot.ptr_in1[nxt], w_ptrs[t + 1u], slot.bytes_in1);
                flush_cache_range(slot.ptr_in1[nxt], slot.bytes_in1);
                slot.bo_in1[nxt].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            }

            last_state = run_curr.wait();
            const auto t_k1 = clock::now();
            kernel_us_sum += std::chrono::duration<double, std::micro>(t_k1 - t_k0).count();
            if (last_state != ERT_CMD_STATE_COMPLETED) {
                write_err(err_buf, err_buf_len, "NPU pool kernel did not finish in COMPLETED state");
                return 2;
            }

            // Launch tile t+1 immediately before copying tile t's output back to host!
            if (has_next) {
                t_k0 = clock::now();
                run_curr = slot.kernel(opcode,
                                       slot.bo_instr,
                                       instr_words,
                                       slot.bo_in0,
                                       slot.bo_in1[nxt],
                                       slot.bo_out0[nxt]);
            }

            slot.bo_out0[cur].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            flush_cache_range(slot.ptr_out0[cur], slot.bytes_out0);
            std::memcpy(out_ptrs[t], slot.ptr_out0[cur], slot.bytes_out0);
        }

        const auto t_total1 = clock::now();
        if (out_stats) {
            out_stats->kernel_us = kernel_us_sum;
            out_stats->total_us = std::chrono::duration<double, std::micro>(t_total1 - t_total0).count();
            out_stats->tiles = slot.work_units * count;
            out_stats->kernel_state = static_cast<uint32_t>(last_state);
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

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
                                    size_t err_buf_len) {
    if (!weights_base || !out0_base || num_row_tiles == 0) {
        write_err(err_buf, err_buf_len, "Invalid arguments to hearth_npu_pool_exec_tiled_rows");
        return 1;
    }
    const auto *w_bytes = static_cast<const uint8_t *>(weights_base);
    auto *y_bytes = static_cast<uint8_t *>(out0_base);
    std::vector<const void *> w_ptrs(num_row_tiles);
    std::vector<void *> out_ptrs(num_row_tiles);
    for (uint32_t t = 0; t < num_row_tiles; ++t) {
        w_ptrs[t] = w_bytes + static_cast<size_t>(t) * weight_stride_bytes;
        out_ptrs[t] = y_bytes + static_cast<size_t>(t) * out_stride_bytes;
    }
    return hearth_npu_pool_exec_batched_ptrs(
        pool, slot_name, in0, w_ptrs.data(), out_ptrs.data(), num_row_tiles, out_stats, err_buf, err_buf_len);
}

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
                                      size_t err_buf_len) {
    try {
        if (!pool || !slot_name || !in0 || !w_sub_ptrs || !out_sub_ptrs || subs_per_tile == 0 || num_tiles == 0) {
            throw std::invalid_argument("Invalid arguments to hearth_npu_pool_exec_grouped_ptrs");
        }
        pool_slot &slot = pool->ensure_resident(slot_name);
        if (sub_w_bytes * subs_per_tile != slot.bytes_in1 || sub_out_bytes * subs_per_tile != slot.bytes_out0) {
            throw std::invalid_argument("Grouped sub-slice sizes do not match slot buffer sizes");
        }
        using clock = std::chrono::steady_clock;
        const auto t_total0 = clock::now();

        std::memcpy(slot.ptr_in0, in0, slot.bytes_in0);
        flush_cache_range(slot.ptr_in0, slot.bytes_in0);
        slot.bo_in0.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto stage_tile = [&](uint32_t tile_idx, int bank) {
            auto *dst = static_cast<uint8_t *>(slot.ptr_in1[bank]);
            const uint32_t base = tile_idx * subs_per_tile;
            for (uint32_t s = 0; s < subs_per_tile; ++s) {
                std::memcpy(dst + static_cast<size_t>(s) * sub_w_bytes, w_sub_ptrs[base + s], sub_w_bytes);
            }
            flush_cache_range(dst, slot.bytes_in1);
            slot.bo_in1[bank].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        };

        auto drain_tile = [&](uint32_t tile_idx, int bank) {
            slot.bo_out0[bank].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            flush_cache_range(slot.ptr_out0[bank], slot.bytes_out0);
            const auto *src = static_cast<const uint8_t *>(slot.ptr_out0[bank]);
            const uint32_t base = tile_idx * subs_per_tile;
            for (uint32_t s = 0; s < subs_per_tile; ++s) {
                std::memcpy(out_sub_ptrs[base + s], src + static_cast<size_t>(s) * sub_out_bytes, sub_out_bytes);
            }
        };

        double kernel_us_sum = 0.0;
        ert_cmd_state last_state = ERT_CMD_STATE_COMPLETED;
        const uint32_t opcode = 3;
        const auto instr_words = static_cast<uint32_t>(slot.instr_host.size());

        stage_tile(0, 0);
        auto t_k0 = clock::now();
        xrt::run run_curr = slot.kernel(opcode, slot.bo_instr, instr_words, slot.bo_in0, slot.bo_in1[0], slot.bo_out0[0]);

        for (uint32_t t = 0; t < num_tiles; ++t) {
            const int cur = static_cast<int>(t & 1u);
            const int nxt = cur ^ 1;
            const bool has_next = (t + 1u) < num_tiles;

            if (has_next) stage_tile(t + 1u, nxt);

            last_state = run_curr.wait();
            const auto t_k1 = clock::now();
            kernel_us_sum += std::chrono::duration<double, std::micro>(t_k1 - t_k0).count();
            if (last_state != ERT_CMD_STATE_COMPLETED) {
                write_err(err_buf, err_buf_len, "NPU grouped kernel did not finish in COMPLETED state");
                return 2;
            }

            if (has_next) {
                t_k0 = clock::now();
                run_curr = slot.kernel(opcode, slot.bo_instr, instr_words, slot.bo_in0, slot.bo_in1[nxt], slot.bo_out0[nxt]);
            }
            drain_tile(t, cur);
        }

        const auto t_total1 = clock::now();
        if (out_stats) {
            out_stats->kernel_us = kernel_us_sum;
            out_stats->total_us = std::chrono::duration<double, std::micro>(t_total1 - t_total0).count();
            out_stats->tiles = slot.work_units * num_tiles;
            out_stats->kernel_state = static_cast<uint32_t>(last_state);
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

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
                                     size_t err_buf_len) {
    try {
        if (!pool || !slot_name || !in0 || !weights_base || !out_base || !packed_range_u64 || tile_rb == 0) {
            throw std::invalid_argument("Invalid arguments to hearth_npu_pool_exec_steal_front");
        }
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(packed_range_u64);
        auto claim_front = [&](uint32_t &out_tile_idx) -> bool {
            uint64_t cur = range_atom->load(std::memory_order_relaxed);
            while (true) {
                const uint32_t lo = static_cast<uint32_t>(cur & 0xFFFFFFFFull);
                const uint32_t hi = static_cast<uint32_t>(cur >> 32);
                if (hi < lo + tile_rb) return false;
                const uint64_t next = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo + tile_rb);
                if (range_atom->compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    out_tile_idx = lo / tile_rb;
                    return true;
                }
            }
        };

        using clock = std::chrono::steady_clock;
        const auto t_total0 = clock::now();

        uint32_t cur_tile = 0;
        if (!claim_front(cur_tile)) {
            if (out_tiles_claimed) *out_tiles_claimed = 0;
            if (out_stats) {
                out_stats->kernel_us = 0.0;
                out_stats->total_us = 0.0;
                out_stats->tiles = 0;
                out_stats->kernel_state = static_cast<uint32_t>(ERT_CMD_STATE_COMPLETED);
            }
            return 0;
        }

        pool_slot &slot = pool->ensure_resident(slot_name);
        std::memcpy(slot.ptr_in0, in0, slot.bytes_in0);
        flush_cache_range(slot.ptr_in0, slot.bytes_in0);
        slot.bo_in0.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        const auto *w_bytes = static_cast<const uint8_t *>(weights_base);
        auto *y_bytes = static_cast<uint8_t *>(out_base);
        const uint32_t opcode = 3;
        const auto instr_words = static_cast<uint32_t>(slot.instr_host.size());

        // Stage first claimed tile into ping-pong bank 0 (output BO is write-only on NPU).
        std::memcpy(slot.ptr_in1[0], w_bytes + static_cast<size_t>(cur_tile) * weight_tile_stride_bytes, slot.bytes_in1);
        flush_cache_range(slot.ptr_in1[0], slot.bytes_in1);
        slot.bo_in1[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto t_k0 = clock::now();
        xrt::run run_curr = slot.kernel(opcode, slot.bo_instr, instr_words, slot.bo_in0, slot.bo_in1[0], slot.bo_out0[0]);

        double kernel_us_sum = 0.0;
        uint32_t tiles_done = 0;
        int cur_bank = 0;
        ert_cmd_state last_state = ERT_CMD_STATE_COMPLETED;

        while (true) {
            const int nxt_bank = cur_bank ^ 1;
            uint32_t nxt_tile = 0;
            const bool has_next = claim_front(nxt_tile);

            // Overlap staging of next stolen tile with active NPU execution!
            if (has_next) {
                std::memcpy(slot.ptr_in1[nxt_bank],
                            w_bytes + static_cast<size_t>(nxt_tile) * weight_tile_stride_bytes,
                            slot.bytes_in1);
                flush_cache_range(slot.ptr_in1[nxt_bank], slot.bytes_in1);
                slot.bo_in1[nxt_bank].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            }

            last_state = run_curr.wait();
            const auto t_k1 = clock::now();
            kernel_us_sum += std::chrono::duration<double, std::micro>(t_k1 - t_k0).count();
            if (last_state != ERT_CMD_STATE_COMPLETED) {
                write_err(err_buf, err_buf_len, "NPU steal-front kernel did not finish in COMPLETED state");
                return 2;
            }
            ++tiles_done;

            // Immediately launch next stolen tile before draining current output!
            if (has_next) {
                t_k0 = clock::now();
                run_curr = slot.kernel(opcode, slot.bo_instr, instr_words,
                                       slot.bo_in0, slot.bo_in1[nxt_bank], slot.bo_out0[nxt_bank]);
            }

            slot.bo_out0[cur_bank].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            flush_cache_range(slot.ptr_out0[cur_bank], slot.bytes_out0);
            std::memcpy(y_bytes + static_cast<size_t>(cur_tile) * out_tile_stride_bytes,
                        slot.ptr_out0[cur_bank],
                        slot.bytes_out0);

            if (!has_next) break;
            cur_tile = nxt_tile;
            cur_bank = nxt_bank;
        }

        const auto t_total1 = clock::now();
        if (out_tiles_claimed) *out_tiles_claimed = tiles_done;
        if (out_stats) {
            out_stats->kernel_us = kernel_us_sum;
            out_stats->total_us = std::chrono::duration<double, std::micro>(t_total1 - t_total0).count();
            out_stats->tiles = slot.work_units * tiles_done;
            out_stats->kernel_state = static_cast<uint32_t>(last_state);
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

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
                                             size_t err_buf_len) {
    try {
        if (!pool || !slot_name || !in0 || !w_sub_ptrs || !out_sub_ptrs || !packed_range_u64
            || subs_per_tile == 0 || tile_units == 0) {
            throw std::invalid_argument("Invalid arguments to hearth_npu_pool_exec_steal_front_grouped");
        }
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(packed_range_u64);
        auto claim_front = [&](uint32_t &out_tile_idx) -> bool {
            uint64_t cur = range_atom->load(std::memory_order_relaxed);
            while (true) {
                const uint32_t lo = static_cast<uint32_t>(cur & 0xFFFFFFFFull);
                const uint32_t hi = static_cast<uint32_t>(cur >> 32);
                if (hi < lo + tile_units) return false;
                const uint64_t next = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo + tile_units);
                if (range_atom->compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    out_tile_idx = lo / tile_units;
                    return true;
                }
            }
        };

        using clock = std::chrono::steady_clock;
        const auto t_total0 = clock::now();

        uint32_t cur_tile = 0;
        if (!claim_front(cur_tile)) {
            if (out_tiles_claimed) *out_tiles_claimed = 0;
            if (out_stats) {
                out_stats->kernel_us = 0.0;
                out_stats->total_us = 0.0;
                out_stats->tiles = 0;
                out_stats->kernel_state = static_cast<uint32_t>(ERT_CMD_STATE_COMPLETED);
            }
            return 0;
        }

        pool_slot &slot = pool->ensure_resident(slot_name);
        if (sub_w_bytes * subs_per_tile != slot.bytes_in1 || sub_out_bytes * subs_per_tile != slot.bytes_out0) {
            throw std::invalid_argument("Grouped steal-front buffer sizes do not match slot buffers");
        }
        std::memcpy(slot.ptr_in0, in0, slot.bytes_in0);
        flush_cache_range(slot.ptr_in0, slot.bytes_in0);
        slot.bo_in0.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto stage_tile = [&](uint32_t tile_idx, int bank) {
            auto *dst = static_cast<uint8_t *>(slot.ptr_in1[bank]);
            const size_t base = static_cast<size_t>(tile_idx) * subs_per_tile;
            for (uint32_t s = 0; s < subs_per_tile; ++s) {
                std::memcpy(dst + static_cast<size_t>(s) * sub_w_bytes, w_sub_ptrs[base + s], sub_w_bytes);
            }
            flush_cache_range(dst, slot.bytes_in1);
            slot.bo_in1[bank].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        };
        auto drain_tile = [&](uint32_t tile_idx, int bank) {
            slot.bo_out0[bank].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            flush_cache_range(slot.ptr_out0[bank], slot.bytes_out0);
            const auto *src = static_cast<const uint8_t *>(slot.ptr_out0[bank]);
            const size_t base = static_cast<size_t>(tile_idx) * subs_per_tile;
            for (uint32_t s = 0; s < subs_per_tile; ++s) {
                std::memcpy(out_sub_ptrs[base + s], src + static_cast<size_t>(s) * sub_out_bytes, sub_out_bytes);
            }
        };

        const uint32_t opcode = 3;
        const auto instr_words = static_cast<uint32_t>(slot.instr_host.size());

        stage_tile(cur_tile, 0);
        auto t_k0 = clock::now();
        xrt::run run_curr = slot.kernel(opcode, slot.bo_instr, instr_words, slot.bo_in0, slot.bo_in1[0], slot.bo_out0[0]);

        double kernel_us_sum = 0.0;
        uint32_t tiles_done = 0;
        int cur_bank = 0;
        ert_cmd_state last_state = ERT_CMD_STATE_COMPLETED;

        while (true) {
            const int nxt_bank = cur_bank ^ 1;
            uint32_t nxt_tile = 0;
            const bool has_next = claim_front(nxt_tile);

            if (has_next) {
                stage_tile(nxt_tile, nxt_bank);
            }

            last_state = run_curr.wait();
            const auto t_k1 = clock::now();
            kernel_us_sum += std::chrono::duration<double, std::micro>(t_k1 - t_k0).count();
            if (last_state != ERT_CMD_STATE_COMPLETED) {
                write_err(err_buf, err_buf_len, "NPU grouped steal-front kernel did not finish in COMPLETED state");
                return 2;
            }
            ++tiles_done;

            if (has_next) {
                t_k0 = clock::now();
                run_curr = slot.kernel(opcode, slot.bo_instr, instr_words,
                                       slot.bo_in0, slot.bo_in1[nxt_bank], slot.bo_out0[nxt_bank]);
            }

            drain_tile(cur_tile, cur_bank);

            if (!has_next) break;
            cur_tile = nxt_tile;
            cur_bank = nxt_bank;
        }

        const auto t_total1 = clock::now();
        if (out_tiles_claimed) *out_tiles_claimed = tiles_done;
        if (out_stats) {
            out_stats->kernel_us = kernel_us_sum;
            out_stats->total_us = std::chrono::duration<double, std::micro>(t_total1 - t_total0).count();
            out_stats->tiles = slot.work_units * tiles_done;
            out_stats->kernel_state = static_cast<uint32_t>(last_state);
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

struct hearth_npu_weight_bo {
    std::vector<xrt::bo> tile_bos;
};

hearth_npu_weight_bo *hearth_npu_pool_create_weight_bo(hearth_npu_pool *pool,
                                                       const char *slot_name,
                                                       const void *const *w_sub_ptrs,
                                                       size_t sub_w_bytes,
                                                       uint32_t subs_per_tile,
                                                       uint32_t num_tiles,
                                                       char *err_buf,
                                                       size_t err_buf_len) {
    try {
        if (!pool || !slot_name || !w_sub_ptrs || sub_w_bytes == 0 || subs_per_tile == 0 || num_tiles == 0) {
            throw std::invalid_argument("Invalid arguments to hearth_npu_pool_create_weight_bo");
        }
        pool_slot &slot = pool->ensure_resident(slot_name);
        const size_t tile_bytes = sub_w_bytes * subs_per_tile;
        if (tile_bytes != slot.bytes_in1) {
            throw std::invalid_argument("Weight BO tile size does not match slot bytes_in1");
        }
        auto wbo = std::make_unique<hearth_npu_weight_bo>();
        wbo->tile_bos.reserve(num_tiles);
        const auto grp = slot.kernel.group_id(4);
        for (uint32_t t = 0; t < num_tiles; ++t) {
            xrt::bo bo(pool->device, tile_bytes, XRT_BO_FLAGS_HOST_ONLY, grp);
            auto *dst = static_cast<uint8_t *>(bo.map<void *>());
            const size_t base = static_cast<size_t>(t) * subs_per_tile;
            for (uint32_t s = 0; s < subs_per_tile; ++s) {
                std::memcpy(dst + static_cast<size_t>(s) * sub_w_bytes, w_sub_ptrs[base + s], sub_w_bytes);
            }
            flush_cache_range(dst, tile_bytes);
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            wbo->tile_bos.push_back(std::move(bo));
        }
        return wbo.release();
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    }
}

void hearth_npu_weight_bo_destroy(hearth_npu_weight_bo *wbo) {
    delete wbo;
}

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
                                         size_t err_buf_len) {
    try {
        if (!pool || !slot_name || !in0 || !wbo || !out_base || !packed_range_u64 || tile_rb == 0) {
            throw std::invalid_argument("Invalid arguments to hearth_npu_pool_exec_steal_front_wbo");
        }
        const uint32_t max_pre_tiles = static_cast<uint32_t>(wbo->tile_bos.size());
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(packed_range_u64);
        auto claim_front = [&](uint32_t &out_tile_idx) -> bool {
            uint64_t cur = range_atom->load(std::memory_order_relaxed);
            while (true) {
                const uint32_t lo = static_cast<uint32_t>(cur & 0xFFFFFFFFull);
                const uint32_t hi = static_cast<uint32_t>(cur >> 32);
                const uint32_t tile_idx = lo / tile_rb;
                if (tile_idx >= max_pre_tiles || hi < lo + tile_rb) return false;
                const uint64_t next = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo + tile_rb);
                if (range_atom->compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    out_tile_idx = tile_idx;
                    return true;
                }
            }
        };

        using clock = std::chrono::steady_clock;
        const auto t_total0 = clock::now();

        uint32_t cur_tile = 0;
        if (!claim_front(cur_tile)) {
            if (out_tiles_claimed) *out_tiles_claimed = 0;
            if (out_stats) {
                out_stats->kernel_us = 0.0;
                out_stats->total_us = 0.0;
                out_stats->tiles = 0;
                out_stats->kernel_state = static_cast<uint32_t>(ERT_CMD_STATE_COMPLETED);
            }
            return 0;
        }

        pool_slot &slot = pool->ensure_resident(slot_name);
        std::memcpy(slot.ptr_in0, in0, slot.bytes_in0);
        flush_cache_range(slot.ptr_in0, slot.bytes_in0);
        slot.bo_in0.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto *y_bytes = static_cast<uint8_t *>(out_base);
        const uint32_t opcode = 3;
        const auto instr_words = static_cast<uint32_t>(slot.instr_host.size());

        // Zero memcpy! Launch cur_tile immediately and double-queue nxt_tile back-to-back in hardware!
        auto t_k0 = clock::now();
        xrt::run run_curr = slot.kernel(opcode, slot.bo_instr, instr_words,
                                        slot.bo_in0, wbo->tile_bos[cur_tile], slot.bo_out0[0]);

        uint32_t nxt_tile = 0;
        bool has_next = claim_front(nxt_tile);
        xrt::run run_next;
        if (has_next) {
            run_next = slot.kernel(opcode, slot.bo_instr, instr_words,
                                   slot.bo_in0, wbo->tile_bos[nxt_tile], slot.bo_out0[1]);
        }

        double kernel_us_sum = 0.0;
        uint32_t tiles_done = 0;
        int cur_bank = 0;
        ert_cmd_state last_state = ERT_CMD_STATE_COMPLETED;

        while (true) {
            last_state = run_curr.wait();
            const auto t_k1 = clock::now();
            kernel_us_sum += std::chrono::duration<double, std::micro>(t_k1 - t_k0).count();
            if (last_state != ERT_CMD_STATE_COMPLETED) {
                write_err(err_buf, err_buf_len, "NPU pre-staged WBO kernel did not finish in COMPLETED state");
                return 2;
            }
            ++tiles_done;

            slot.bo_out0[cur_bank].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            flush_cache_range(slot.ptr_out0[cur_bank], slot.bytes_out0);
            std::memcpy(y_bytes + static_cast<size_t>(cur_tile) * out_tile_stride_bytes,
                        slot.ptr_out0[cur_bank],
                        slot.bytes_out0);

            if (!has_next) break;

            // `run_next` is ALREADY in flight in hardware! Shift it to `run_curr` and queue one more ahead!
            t_k0 = t_k1;
            cur_tile = nxt_tile;
            cur_bank ^= 1;
            run_curr = std::move(run_next);

            const int queue_bank = cur_bank ^ 1;
            has_next = claim_front(nxt_tile);
            if (has_next) {
                run_next = slot.kernel(opcode, slot.bo_instr, instr_words,
                                       slot.bo_in0, wbo->tile_bos[nxt_tile], slot.bo_out0[queue_bank]);
            }
        }

        const auto t_total1 = clock::now();
        if (out_tiles_claimed) *out_tiles_claimed = tiles_done;
        if (out_stats) {
            out_stats->kernel_us = kernel_us_sum;
            out_stats->total_us = std::chrono::duration<double, std::micro>(t_total1 - t_total0).count();
            out_stats->tiles = slot.work_units * tiles_done;
            out_stats->kernel_state = static_cast<uint32_t>(last_state);
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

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
                                               size_t err_buf_len) {
    try {
        if (!pool || !slot_name || !in0_subs_base || num_subs == 0 || !weights_base || !out_base
            || !packed_range_u64 || tile_rb == 0) {
            throw std::invalid_argument("Invalid arguments to hearth_npu_pool_exec_steal_front_multi_in0");
        }
        auto *range_atom = reinterpret_cast<std::atomic<uint64_t> *>(packed_range_u64);
        auto claim_front = [&](uint32_t &out_tile_idx) -> bool {
            uint64_t cur = range_atom->load(std::memory_order_relaxed);
            while (true) {
                const uint32_t lo = static_cast<uint32_t>(cur & 0xFFFFFFFFull);
                const uint32_t hi = static_cast<uint32_t>(cur >> 32);
                if (hi < lo + tile_rb) return false;
                const uint64_t next = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo + tile_rb);
                if (range_atom->compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    out_tile_idx = lo / tile_rb;
                    return true;
                }
            }
        };

        using clock = std::chrono::steady_clock;
        const auto t_total0 = clock::now();

        uint32_t cur_tile = 0;
        if (!claim_front(cur_tile)) {
            if (out_tiles_claimed) *out_tiles_claimed = 0;
            if (out_stats) {
                out_stats->kernel_us = 0.0;
                out_stats->total_us = 0.0;
                out_stats->tiles = 0;
                out_stats->kernel_state = static_cast<uint32_t>(ERT_CMD_STATE_COMPLETED);
            }
            return 0;
        }

        pool_slot &slot = pool->ensure_resident(slot_name);
        const auto *in0_bytes = static_cast<const uint8_t *>(in0_subs_base);
        const auto *w_bytes = static_cast<const uint8_t *>(weights_base);
        auto *y_bytes = static_cast<uint8_t *>(out_base);
        const uint32_t opcode = 3;
        const auto instr_words = static_cast<uint32_t>(slot.instr_host.size());

        xrt::bo *in0_bos[2] = {&slot.bo_in0, &slot.bo_in0_alt};
        void *in0_ptrs[2] = {slot.ptr_in0, slot.ptr_in0_alt};

        auto stage_in0 = [&](uint32_t s, int bank) {
            std::memcpy(in0_ptrs[bank], in0_bytes + static_cast<size_t>(s) * slot.bytes_in0, slot.bytes_in0);
            flush_cache_range(in0_ptrs[bank], slot.bytes_in0);
            in0_bos[bank]->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        };
        auto stage_w = [&](uint32_t tile_idx, int w_bank) {
            std::memcpy(slot.ptr_in1[w_bank],
                        w_bytes + static_cast<size_t>(tile_idx) * weight_tile_stride_bytes,
                        slot.bytes_in1);
            flush_cache_range(slot.ptr_in1[w_bank], slot.bytes_in1);
            slot.bo_in1[w_bank].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        };

        double kernel_us_sum = 0.0;
        uint32_t tiles_done = 0;
        ert_cmd_state last_state = ERT_CMD_STATE_COMPLETED;
        int w_bank = 0;
        stage_w(cur_tile, w_bank);

        while (true) {
            // Weight-stationary pipeline for `cur_tile`: keep `slot.bo_in1[w_bank]` pinned and
            // double-queue all `num_subs` packed `in0` sub-batches back-to-back on 32 AIE2P cores!
            stage_in0(0, 0);
            auto t_k0 = clock::now();
            xrt::run run_curr = slot.kernel(opcode, slot.bo_instr, instr_words,
                                            *in0_bos[0], slot.bo_in1[w_bank], slot.bo_out0[0]);

            xrt::run run_next;
            bool has_next_sub = (num_subs > 1);
            if (has_next_sub) {
                stage_in0(1, 1);
                run_next = slot.kernel(opcode, slot.bo_instr, instr_words,
                                       *in0_bos[1], slot.bo_in1[w_bank], slot.bo_out0[1]);
            }

            // Pre-claim & stage next weight tile into `w_bank ^ 1` while NPU crunches sub-batches!
            uint32_t nxt_tile = 0;
            bool claimed_next_tile = false;
            bool staged_next_tile = false;

            for (uint32_t s = 0; s < num_subs; ++s) {
                const int cur_b = static_cast<int>(s & 1u);
                // Stage next tile on the final sub-batch so we never steal ahead of CPU unnecessarily
                if (!claimed_next_tile && (s + 2 >= num_subs)) {
                    claimed_next_tile = claim_front(nxt_tile);
                    if (claimed_next_tile) {
                        stage_w(nxt_tile, w_bank ^ 1);
                        staged_next_tile = true;
                    }
                }

                last_state = run_curr.wait();
                const auto t_k1 = clock::now();
                kernel_us_sum += std::chrono::duration<double, std::micro>(t_k1 - t_k0).count();
                if (last_state != ERT_CMD_STATE_COMPLETED) {
                    write_err(err_buf, err_buf_len, "NPU weight-stationary multi-in0 kernel did not finish in COMPLETED state");
                    return 2;
                }

                slot.bo_out0[cur_b].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                flush_cache_range(slot.ptr_out0[cur_b], slot.bytes_out0);
                std::memcpy(y_bytes + static_cast<size_t>(cur_tile) * out_tile_stride_bytes
                                + static_cast<size_t>(s) * out_sub_stride_bytes,
                            slot.ptr_out0[cur_b],
                            slot.bytes_out0);

                if (s + 1 < num_subs) {
                    t_k0 = t_k1;
                    run_curr = std::move(run_next);
                    if (s + 2 < num_subs) {
                        const int qb = static_cast<int>((s + 2) & 1u);
                        stage_in0(s + 2, qb);
                        run_next = slot.kernel(opcode, slot.bo_instr, instr_words,
                                               *in0_bos[qb], slot.bo_in1[w_bank], slot.bo_out0[qb]);
                    }
                }
            }
            ++tiles_done;

            if (!claimed_next_tile) {
                claimed_next_tile = claim_front(nxt_tile);
                if (claimed_next_tile && !staged_next_tile) {
                    stage_w(nxt_tile, w_bank ^ 1);
                }
            }
            if (!claimed_next_tile) break;
            cur_tile = nxt_tile;
            w_bank ^= 1;
        }

        const auto t_total1 = clock::now();
        if (out_tiles_claimed) *out_tiles_claimed = tiles_done;
        if (out_stats) {
            out_stats->kernel_us = kernel_us_sum;
            out_stats->total_us = std::chrono::duration<double, std::micro>(t_total1 - t_total0).count();
            out_stats->tiles = slot.work_units * tiles_done * num_subs;
            out_stats->kernel_state = static_cast<uint32_t>(last_state);
        }
        return 0;
    } catch (const std::exception &ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return 1;
    }
}

uint32_t hearth_npu_pool_evict_count(hearth_npu_pool *pool) {
    return pool ? pool->evict_count : 0u;
}

int hearth_npu_pool_info(hearth_npu_pool *pool,
                         char *device_name,
                         size_t device_name_len) {
    if (!pool) return -1;
    write_err(device_name, device_name_len, pool->device_name);
    return 0;
}

void hearth_npu_pool_destroy(hearth_npu_pool *pool) {
    if (!pool) return;
    for (auto &kv : pool->slots) {
        kv.second->evict();
    }
    delete pool;
}

}  // extern "C"
