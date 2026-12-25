#include "vk_igpu.h"
#include "vk_decode.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace {

void write_err(char *buf, size_t len, const char *msg) {
    if (!buf || len == 0) return;
    std::snprintf(buf, len, "%s", msg ? msg : "unknown error");
}

struct PushConstants {
    uint32_t rb_start;
    uint32_t rb_count;
    uint32_t kc;
    uint32_t M;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t w_byte_offset;
    uint32_t y_row_offset;
};

struct MoeGateUpPC {
    uint32_t expert_ids[8];
    uint32_t gate_byte_offset;
    uint32_t up_byte_offset;
    uint32_t rb_count;
    uint32_t kc;
    uint32_t exp_stride_bytes;
};

struct MoeDownPC {
    uint32_t expert_ids[8];
    float top_w[8];
    uint32_t down_byte_offset;
    uint32_t rb_count;
    uint32_t kc;
    uint32_t exp_stride_bytes;
};

bool load_spv_file(const std::string &path, std::vector<uint32_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    const size_t sz = static_cast<size_t>(f.tellg());
    if (sz == 0 || (sz % 4) != 0) return false;
    out.resize(sz / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(sz));
    return true;
}

static inline float vk_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t vk_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

// Fast parallel Q8NX (8704 B/chunk) -> Q4K (4736 B/chunk) converter (45.6% smaller!)
static void convert_q8nx_to_q4k(const uint8_t *src, uint8_t *dst, size_t num_chunks) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(12)
#endif
    for (size_t ch = 0; ch < num_chunks; ++ch) {
        const uint8_t *sblk = src + ch * 8704u;
        uint8_t *dblk = dst + ch * 4736u;
        const auto *s_scales = reinterpret_cast<const uint16_t *>(sblk);
        const auto *s_quants = reinterpret_cast<const int8_t *>(sblk + 512u);

        uint8_t *d_scales = dblk;
        uint8_t *d_mins   = dblk + 256u;
        uint8_t *d_qs     = dblk + 512u;
        auto *d_S         = reinterpret_cast<uint16_t *>(dblk + 4608u);
        auto *d_M         = reinterpret_cast<uint16_t *>(dblk + 4672u);

        std::memset(d_qs, 0, 4096u);

        float g_sc[8][32], g_mn[8][32];
        float max_sc[32] = {0.0f};
        float max_abs_mn[32] = {0.0f};
        float mn_sign[32] = {1.0f};

        // Pass 1: find per-(g, r) min/max and super-scales S[r], M[r]
        for (int r = 0; r < 32; ++r) {
            float m_sc = 0.0f;
            float m_neg = 0.0f;
            for (int g = 0; g < 8; ++g) {
                const float sc8 = vk_bf16_to_f32(s_scales[g * 32 + r]);
                float wmin = 1e30f, wmax = -1e30f;
                for (int c = 0; c < 32; ++c) {
                    const float w = sc8 * static_cast<float>(s_quants[g * 1024 + c * 32 + r]);
                    if (w < wmin) wmin = w;
                    if (w > wmax) wmax = w;
                }
                const float sc4 = (wmax - wmin) / 15.0f;
                g_sc[g][r] = sc4;
                g_mn[g][r] = wmin;
                if (sc4 > m_sc) m_sc = sc4;
                if (-wmin > m_neg) m_neg = -wmin;
            }
            max_sc[r] = m_sc;
            // Q4K uses + (M[r] * mins[g][r]) * sx, with mins in [0..63].
            // Store negative super-min M[r] = -m_neg / 63.0f so M[r]*mins <= 0 covers wmin <= 0.
            max_abs_mn[r] = m_neg;
            mn_sign[r] = -1.0f;
            const float S_r = (m_sc > 0.0f) ? (m_sc / 63.0f) : 0.0f;
            const float M_r = (m_neg > 0.0f) ? (-m_neg / 63.0f) : 0.0f;
            d_S[r] = vk_f32_to_bf16(S_r);
            d_M[r] = vk_f32_to_bf16(M_r);
            const float S_eff = vk_bf16_to_f32(d_S[r]);
            const float M_eff = vk_bf16_to_f32(d_M[r]);
            const float inv_S = (S_eff > 1e-12f) ? (1.0f / S_eff) : 0.0f;
            const float inv_M = (std::fabs(M_eff) > 1e-12f) ? (1.0f / M_eff) : 0.0f;

            for (int g = 0; g < 8; ++g) {
                int qsc = static_cast<int>(std::lround(g_sc[g][r] * inv_S));
                qsc = std::max(0, std::min(63, qsc));
                int qmn = static_cast<int>(std::lround(g_mn[g][r] * inv_M));
                qmn = std::max(0, std::min(63, qmn));
                d_scales[g * 32 + r] = static_cast<uint8_t>(qsc);
                d_mins[g * 32 + r]   = static_cast<uint8_t>(qmn);

                const float eff_sc = S_eff * static_cast<float>(qsc);
                const float eff_mn = M_eff * static_cast<float>(qmn);
                const float inv_eff_sc = (eff_sc > 1e-12f) ? (1.0f / eff_sc) : 0.0f;
                const float sc8 = vk_bf16_to_f32(s_scales[g * 32 + r]);

                for (int c = 0; c < 32; ++c) {
                    const float w = sc8 * static_cast<float>(s_quants[g * 1024 + c * 32 + r]);
                    int q4 = static_cast<int>(std::lround((w - eff_mn) * inv_eff_sc));
                    q4 = std::max(0, std::min(15, q4));
                    uint8_t &dst_byte = d_qs[(g * 32 + c) * 16 + (r >> 1)];
                    if (r & 1) dst_byte |= static_cast<uint8_t>(q4 << 4);
                    else       dst_byte |= static_cast<uint8_t>(q4);
                }
            }
        }
        (void)max_sc; (void)max_abs_mn; (void)mn_sign;
    }
}

} // namespace

struct hearth_vk_weight_view {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t byte_offset = 0;
    size_t aligned_size = 0;
    bool is_q4k = false;
};

struct hearth_vk_ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue compute_queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    std::string device_name;
    bool is_discrete = false;
    uint32_t max_storage_range = 0;

    PFN_vkGetMemoryHostPointerPropertiesEXT fn_get_host_ptr_props = nullptr;
    size_t min_host_align = 4096;

    VkShaderModule shader_mod = VK_NULL_HANDLE;
    VkShaderModule gemv_shader_mod = VK_NULL_HANDLE;
    VkShaderModule q4k_gemv_shader_mod = VK_NULL_HANDLE;
    VkShaderModule moe_gu_shader_mod = VK_NULL_HANDLE;
    VkShaderModule moe_down_shader_mod = VK_NULL_HANDLE;
    VkShaderModule dn_conv_shader_mod = VK_NULL_HANDLE;
    VkShaderModule dn_rec_shader_mod = VK_NULL_HANDLE;

    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;      // 3 bindings (Q8NX & MoE down)
    VkDescriptorSetLayout moe_gu_desc_layout = VK_NULL_HANDLE; // 4 bindings (MoE gate+up & dn_conv)
    VkDescriptorSetLayout dn_rec_desc_layout = VK_NULL_HANDLE; // 5 bindings (dn_recurrence)

    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkPipelineLayout moe_gu_pipe_layout = VK_NULL_HANDLE;
    VkPipelineLayout moe_down_pipe_layout = VK_NULL_HANDLE;
    VkPipelineLayout dn_conv_pipe_layout = VK_NULL_HANDLE;
    VkPipelineLayout dn_rec_pipe_layout = VK_NULL_HANDLE;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline gemv_pipeline = VK_NULL_HANDLE;
    VkPipeline q4k_gemv_pipeline = VK_NULL_HANDLE;
    VkPipeline moe_gu_pipeline = VK_NULL_HANDLE;
    VkPipeline moe_down_pipeline = VK_NULL_HANDLE;
    VkPipeline dn_conv_pipeline = VK_NULL_HANDLE;
    VkPipeline dn_rec_pipeline = VK_NULL_HANDLE;

    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkDescriptorSet moe_gu_desc_set = VK_NULL_HANDLE;
    VkDescriptorSet moe_down_desc_set = VK_NULL_HANDLE;
    VkDescriptorSet dn_qkv_desc_set = VK_NULL_HANDLE;
    VkDescriptorSet dn_gate_desc_set = VK_NULL_HANDLE;
    VkDescriptorSet dn_conv_desc_set = VK_NULL_HANDLE;
    VkDescriptorSet dn_rec_desc_set = VK_NULL_HANDLE;
    VkDescriptorSet dn_out0_desc_set = VK_NULL_HANDLE;
    VkDescriptorSet dn_out1_desc_set = VK_NULL_HANDLE;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    // Reusable host-visible scratch buffers for X, Y, and MoE hidden H
    VkBuffer x_buf = VK_NULL_HANDLE;
    VkDeviceMemory x_mem = VK_NULL_HANDLE;
    void *x_mapped = nullptr;
    size_t x_cap = 0;

    VkBuffer y_buf = VK_NULL_HANDLE;
    VkDeviceMemory y_mem = VK_NULL_HANDLE;
    void *y_mapped = nullptr;
    size_t y_cap = 0;

    VkBuffer h_buf = VK_NULL_HANDLE;
    VkDeviceMemory h_mem = VK_NULL_HANDLE;
    void *h_mapped = nullptr;
    size_t h_cap = 0;

    // Reusable host-visible staging buffers for 8 active MoE experts (~4.85 MB each)
    VkBuffer moe_gate_buf = VK_NULL_HANDLE;
    VkDeviceMemory moe_gate_mem = VK_NULL_HANDLE;
    void *moe_gate_mapped = nullptr;
    size_t moe_gate_cap = 0;

    VkBuffer moe_up_buf = VK_NULL_HANDLE;
    VkDeviceMemory moe_up_mem = VK_NULL_HANDLE;
    void *moe_up_mapped = nullptr;
    size_t moe_up_cap = 0;

    VkBuffer moe_down_buf = VK_NULL_HANDLE;
    VkDeviceMemory moe_down_mem = VK_NULL_HANDLE;
    void *moe_down_mapped = nullptr;
    size_t moe_down_cap = 0;

    // Reusable GPU-resident scratch buffers for single-command-buffer DeltaNet step
    VkBuffer dn_qkv_buf = VK_NULL_HANDLE;     VkDeviceMemory dn_qkv_mem = VK_NULL_HANDLE;     void *dn_qkv_mapped = nullptr;     size_t dn_qkv_cap = 0;
    VkBuffer dn_z_buf = VK_NULL_HANDLE;       VkDeviceMemory dn_z_mem = VK_NULL_HANDLE;       void *dn_z_mapped = nullptr;       size_t dn_z_cap = 0;
    VkBuffer dn_convout_buf = VK_NULL_HANDLE; VkDeviceMemory dn_convout_mem = VK_NULL_HANDLE; void *dn_convout_mapped = nullptr; size_t dn_convout_cap = 0;
    VkBuffer dn_ogated_buf = VK_NULL_HANDLE;  VkDeviceMemory dn_ogated_mem = VK_NULL_HANDLE;  void *dn_ogated_mapped = nullptr;  size_t dn_ogated_cap = 0;
    VkBuffer dn_params_buf = VK_NULL_HANDLE;  VkDeviceMemory dn_params_mem = VK_NULL_HANDLE;  void *dn_params_mapped = nullptr;  size_t dn_params_cap = 0;
    VkBuffer dn_yk1_buf = VK_NULL_HANDLE;     VkDeviceMemory dn_yk1_mem = VK_NULL_HANDLE;     void *dn_yk1_mapped = nullptr;     size_t dn_yk1_cap = 0;

    std::mutex exec_mu;
};

namespace {

uint32_t find_memory_type(VkPhysicalDevice phys, uint32_t type_bits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool ensure_scratch_buf(hearth_vk_ctx *ctx, VkBuffer &buf, VkDeviceMemory &mem,
                        void *&mapped, size_t &cap, size_t needed) {
    if (needed <= cap && buf != VK_NULL_HANDLE) return true;
    if (mapped) {
        vkUnmapMemory(ctx->device, mem);
        mapped = nullptr;
    }
    if (buf != VK_NULL_HANDLE) {
        vkDestroyBuffer(ctx->device, buf, nullptr);
        buf = VK_NULL_HANDLE;
    }
    if (mem != VK_NULL_HANDLE) {
        vkFreeMemory(ctx->device, mem, nullptr);
        mem = VK_NULL_HANDLE;
    }
    cap = 0;

    size_t alloc_size = std::max(needed, static_cast<size_t>(65536));
    alloc_size = (alloc_size + 4095) & ~static_cast<size_t>(4095);

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = alloc_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bci, nullptr, &buf) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx->device, buf, &req);
    uint32_t mem_idx = find_memory_type(
        ctx->phys_dev, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_idx == UINT32_MAX) {
        mem_idx = find_memory_type(
            ctx->phys_dev, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mem_idx == UINT32_MAX) {
        vkDestroyBuffer(ctx->device, buf, nullptr);
        buf = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;
    if (vkAllocateMemory(ctx->device, &mai, nullptr, &mem) != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, buf, nullptr);
        buf = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(ctx->device, buf, mem, 0) != VK_SUCCESS ||
        vkMapMemory(ctx->device, mem, 0, alloc_size, 0, &mapped) != VK_SUCCESS) {
        vkFreeMemory(ctx->device, mem, nullptr);
        vkDestroyBuffer(ctx->device, buf, nullptr);
        mem = VK_NULL_HANDLE;
        buf = VK_NULL_HANDLE;
        return false;
    }
    cap = alloc_size;
    return true;
}

} // namespace

hearth_vk_ctx *hearth_vk_create(const char *shader_spv_path,
                                char *err_buf,
                                size_t err_buf_len) {
    const char *env = std::getenv("HEARTH_NPU_IGPU");
    if (env && std::strcmp(env, "0") == 0) {
        write_err(err_buf, err_buf_len, "HEARTH_NPU_IGPU=0");
        return nullptr;
    }

    const std::string spv_path_str = shader_spv_path ? shader_spv_path : "";
    std::vector<uint32_t> spv_code;
    if (!load_spv_file(spv_path_str, spv_code)) {
        write_err(err_buf, err_buf_len, "Failed to open SPIR-V shader file");
        return nullptr;
    }

    // Derive sibling shader paths in the same directory
    std::string spv_dir;
    const size_t slash = spv_path_str.find_last_of('/');
    if (slash != std::string::npos) {
        spv_dir = spv_path_str.substr(0, slash + 1);
    }
    std::vector<uint32_t> gemv_spv_code, q4k_gemv_spv_code, moe_gu_spv_code, moe_down_spv_code, dn_conv_spv_code, dn_rec_spv_code;
    const bool has_gemv_spv = load_spv_file(spv_dir + "q8nx_gemv.spv", gemv_spv_code);
    const bool has_q4k_gemv_spv = load_spv_file(spv_dir + "q4k_gemv.spv", q4k_gemv_spv_code);
    const bool has_moe_gu_spv = load_spv_file(spv_dir + "q4k_moe_gate_up.spv", moe_gu_spv_code);
    const bool has_moe_down_spv = load_spv_file(spv_dir + "q4k_moe_down.spv", moe_down_spv_code);
    const bool has_dn_conv_spv = load_spv_file(spv_dir + "deltanet_conv_norm.spv", dn_conv_spv_code);
    const bool has_dn_rec_spv = load_spv_file(spv_dir + "deltanet_recurrence.spv", dn_rec_spv_code);

    auto *ctx = new hearth_vk_ctx();

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "hearth-npu";
    app_info.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app_info;
    if (vkCreateInstance(&ici, nullptr, &ctx->instance) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateInstance failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &dev_count, nullptr);
    if (dev_count == 0) {
        write_err(err_buf, err_buf_len, "No Vulkan physical devices found");
        hearth_vk_destroy(ctx);
        return nullptr;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices(ctx->instance, &dev_count, devs.data());

    // Prefer discrete GPU (e.g. OCuLink R9700) over integrated GPU, skipping llvmpipe / CPU
    VkPhysicalDevice fallback_igpu = VK_NULL_HANDLE;
    std::string fallback_name;
    for (VkPhysicalDevice d : devs) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(d, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            ctx->phys_dev = d;
            ctx->device_name = props.deviceName;
            ctx->is_discrete = true;
            break;
        }
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
            fallback_igpu == VK_NULL_HANDLE) {
            fallback_igpu = d;
            fallback_name = props.deviceName;
        }
    }
    if (ctx->phys_dev == VK_NULL_HANDLE && fallback_igpu != VK_NULL_HANDLE) {
        ctx->phys_dev = fallback_igpu;
        ctx->device_name = fallback_name;
    }
    if (ctx->phys_dev == VK_NULL_HANDLE) {
        write_err(err_buf, err_buf_len, "No hardware GPU Vulkan device found");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    // Query host pointer alignment
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{};
    host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &host_props;
    vkGetPhysicalDeviceProperties2(ctx->phys_dev, &props2);
    ctx->max_storage_range = props2.properties.limits.maxStorageBufferRange;
    if (host_props.minImportedHostPointerAlignment > 0) {
        ctx->min_host_align = host_props.minImportedHostPointerAlignment;
    }

    // Find compute queue family
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys_dev, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys_dev, &qf_count, qfs.data());
    ctx->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            ctx->queue_family = i;
            if (!(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break; // prefer dedicated compute
        }
    }
    if (ctx->queue_family == UINT32_MAX) {
        write_err(err_buf, err_buf_len, "No Vulkan compute queue family found");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = ctx->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;

    const char *dev_exts[] = {
        VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
    };

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.storageBuffer8BitAccess = VK_TRUE;
    feat12.shaderInt8 = VK_TRUE;

    VkPhysicalDeviceVulkan11Features feat11{};
    feat11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    feat11.pNext = &feat12;
    feat11.storageBuffer16BitAccess = VK_TRUE;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feat11;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;

    if (vkCreateDevice(ctx->phys_dev, &dci, nullptr, &ctx->device) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateDevice failed (check VK_EXT_external_memory_host)");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->compute_queue);
    ctx->fn_get_host_ptr_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(ctx->device, "vkGetMemoryHostPointerPropertiesEXT"));
    if (!ctx->fn_get_host_ptr_props) {
        write_err(err_buf, err_buf_len, "vkGetMemoryHostPointerPropertiesEXT unavailable");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_code.size() * sizeof(uint32_t);
    smci.pCode = spv_code.data();
    if (vkCreateShaderModule(ctx->device, &smci, nullptr, &ctx->shader_mod) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateShaderModule failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 3;
    dslci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &dslci, nullptr, &ctx->desc_layout) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateDescriptorSetLayout failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &ctx->desc_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(ctx->device, &plci, nullptr, &ctx->pipe_layout) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreatePipelineLayout failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = ctx->shader_mod;
    cpci.stage.pName = "main";
    cpci.layout = ctx->pipe_layout;
    if (vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &ctx->pipeline) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateComputePipelines failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    // Optional dedicated M=1 Q8NX GEMV pipeline
    if (has_gemv_spv) {
        VkShaderModuleCreateInfo gsmci{};
        gsmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        gsmci.codeSize = gemv_spv_code.size() * sizeof(uint32_t);
        gsmci.pCode = gemv_spv_code.data();
        if (vkCreateShaderModule(ctx->device, &gsmci, nullptr, &ctx->gemv_shader_mod) == VK_SUCCESS) {
            VkComputePipelineCreateInfo gcpci = cpci;
            gcpci.stage.module = ctx->gemv_shader_mod;
            vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &gcpci, nullptr, &ctx->gemv_pipeline);
        }
    }
    if (has_q4k_gemv_spv) {
        VkShaderModuleCreateInfo qsmci{};
        qsmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        qsmci.codeSize = q4k_gemv_spv_code.size() * sizeof(uint32_t);
        qsmci.pCode = q4k_gemv_spv_code.data();
        if (vkCreateShaderModule(ctx->device, &qsmci, nullptr, &ctx->q4k_gemv_shader_mod) == VK_SUCCESS) {
            VkComputePipelineCreateInfo qcpci = cpci;
            qcpci.stage.module = ctx->q4k_gemv_shader_mod;
            vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &qcpci, nullptr, &ctx->q4k_gemv_pipeline);
        }
    }

    // Optional fused Q4K MoE pipelines (Gate+Up+SiLU + Down+WeightedSum)
    if (has_moe_gu_spv && has_moe_down_spv) {
        VkDescriptorSetLayoutBinding gu_bindings[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            gu_bindings[i].binding = i;
            gu_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            gu_bindings[i].descriptorCount = 1;
            gu_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo gu_dslci{};
        gu_dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        gu_dslci.bindingCount = 4;
        gu_dslci.pBindings = gu_bindings;
        if (vkCreateDescriptorSetLayout(ctx->device, &gu_dslci, nullptr, &ctx->moe_gu_desc_layout) == VK_SUCCESS) {
            VkPushConstantRange gu_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MoeGateUpPC)};
            VkPipelineLayoutCreateInfo gu_plci{};
            gu_plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            gu_plci.setLayoutCount = 1;
            gu_plci.pSetLayouts = &ctx->moe_gu_desc_layout;
            gu_plci.pushConstantRangeCount = 1;
            gu_plci.pPushConstantRanges = &gu_pcr;

            VkPushConstantRange dn_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MoeDownPC)};
            VkPipelineLayoutCreateInfo dn_plci{};
            dn_plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            dn_plci.setLayoutCount = 1;
            dn_plci.pSetLayouts = &ctx->desc_layout;
            dn_plci.pushConstantRangeCount = 1;
            dn_plci.pPushConstantRanges = &dn_pcr;

            VkShaderModuleCreateInfo gu_smci{};
            gu_smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            gu_smci.codeSize = moe_gu_spv_code.size() * sizeof(uint32_t);
            gu_smci.pCode = moe_gu_spv_code.data();

            VkShaderModuleCreateInfo dn_smci{};
            dn_smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            dn_smci.codeSize = moe_down_spv_code.size() * sizeof(uint32_t);
            dn_smci.pCode = moe_down_spv_code.data();

            if (vkCreatePipelineLayout(ctx->device, &gu_plci, nullptr, &ctx->moe_gu_pipe_layout) == VK_SUCCESS &&
                vkCreatePipelineLayout(ctx->device, &dn_plci, nullptr, &ctx->moe_down_pipe_layout) == VK_SUCCESS &&
                vkCreateShaderModule(ctx->device, &gu_smci, nullptr, &ctx->moe_gu_shader_mod) == VK_SUCCESS &&
                vkCreateShaderModule(ctx->device, &dn_smci, nullptr, &ctx->moe_down_shader_mod) == VK_SUCCESS) {
                VkComputePipelineCreateInfo gu_cpci = cpci;
                gu_cpci.stage.module = ctx->moe_gu_shader_mod;
                gu_cpci.layout = ctx->moe_gu_pipe_layout;
                vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &gu_cpci, nullptr, &ctx->moe_gu_pipeline);

                VkComputePipelineCreateInfo dn_cpci = cpci;
                dn_cpci.stage.module = ctx->moe_down_shader_mod;
                dn_cpci.layout = ctx->moe_down_pipe_layout;
                vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &dn_cpci, nullptr, &ctx->moe_down_pipeline);
            }
        }
    }

    // Optional GPU-resident DeltaNet pipelines (deltanet_conv_norm + deltanet_recurrence)
    if (has_dn_conv_spv && has_dn_rec_spv && ctx->moe_gu_desc_layout) {
        VkDescriptorSetLayoutBinding rec_bindings[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            rec_bindings[i].binding = i;
            rec_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            rec_bindings[i].descriptorCount = 1;
            rec_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo rec_dslci{};
        rec_dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        rec_dslci.bindingCount = 5;
        rec_dslci.pBindings = rec_bindings;
        if (vkCreateDescriptorSetLayout(ctx->device, &rec_dslci, nullptr, &ctx->dn_rec_desc_layout) == VK_SUCCESS) {
            VkPushConstantRange conv_pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
            VkPipelineLayoutCreateInfo conv_plci{};
            conv_plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            conv_plci.setLayoutCount = 1;
            conv_plci.pSetLayouts = &ctx->moe_gu_desc_layout; // 4 bindings
            conv_plci.pushConstantRangeCount = 1;
            conv_plci.pPushConstantRanges = &conv_pcr;

            VkPipelineLayoutCreateInfo rec_plci{};
            rec_plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            rec_plci.setLayoutCount = 1;
            rec_plci.pSetLayouts = &ctx->dn_rec_desc_layout; // 5 bindings

            VkShaderModuleCreateInfo conv_smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                               dn_conv_spv_code.size() * sizeof(uint32_t), dn_conv_spv_code.data()};
            VkShaderModuleCreateInfo rec_smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                              dn_rec_spv_code.size() * sizeof(uint32_t), dn_rec_spv_code.data()};
            if (vkCreatePipelineLayout(ctx->device, &conv_plci, nullptr, &ctx->dn_conv_pipe_layout) == VK_SUCCESS &&
                vkCreatePipelineLayout(ctx->device, &rec_plci, nullptr, &ctx->dn_rec_pipe_layout) == VK_SUCCESS &&
                vkCreateShaderModule(ctx->device, &conv_smci, nullptr, &ctx->dn_conv_shader_mod) == VK_SUCCESS &&
                vkCreateShaderModule(ctx->device, &rec_smci, nullptr, &ctx->dn_rec_shader_mod) == VK_SUCCESS) {
                VkComputePipelineCreateInfo c_cpci = cpci;
                c_cpci.stage.module = ctx->dn_conv_shader_mod;
                c_cpci.layout = ctx->dn_conv_pipe_layout;
                vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &c_cpci, nullptr, &ctx->dn_conv_pipeline);

                VkComputePipelineCreateInfo r_cpci = cpci;
                r_cpci.stage.module = ctx->dn_rec_shader_mod;
                r_cpci.layout = ctx->dn_rec_pipe_layout;
                vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &r_cpci, nullptr, &ctx->dn_rec_pipeline);
            }
        }
    }

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 48;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 12;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(ctx->device, &dpci, nullptr, &ctx->desc_pool) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateDescriptorPool failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ctx->desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &ctx->desc_layout;
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->desc_set) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkAllocateDescriptorSets failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }
    if (ctx->moe_gu_pipeline && ctx->moe_down_pipeline) {
        dsai.pSetLayouts = &ctx->moe_gu_desc_layout;
        vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->moe_gu_desc_set);
        dsai.pSetLayouts = &ctx->desc_layout;
        vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->moe_down_desc_set);
    }
    if (ctx->dn_conv_pipeline && ctx->dn_rec_pipeline) {
        dsai.pSetLayouts = &ctx->desc_layout;
        vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->dn_qkv_desc_set);
        vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->dn_gate_desc_set);
        vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->dn_out0_desc_set);
        vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->dn_out1_desc_set);
        dsai.pSetLayouts = &ctx->moe_gu_desc_layout;
        vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->dn_conv_desc_set);
        dsai.pSetLayouts = &ctx->dn_rec_desc_layout;
        vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->dn_rec_desc_set);
    }

    VkCommandPoolCreateInfo cmdpci{};
    cmdpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cmdpci.queueFamilyIndex = ctx->queue_family;
    if (vkCreateCommandPool(ctx->device, &cmdpci, nullptr, &ctx->cmd_pool) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateCommandPool failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd_buf) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkAllocateCommandBuffers failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fci, nullptr, &ctx->fence) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateFence failed");
        hearth_vk_destroy(ctx);
        return nullptr;
    }

    return ctx;
}

void hearth_vk_destroy(hearth_vk_ctx *ctx) {
    if (!ctx) return;
    if (ctx->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx->device);
        if (ctx->x_mapped) vkUnmapMemory(ctx->device, ctx->x_mem);
        if (ctx->x_buf) vkDestroyBuffer(ctx->device, ctx->x_buf, nullptr);
        if (ctx->x_mem) vkFreeMemory(ctx->device, ctx->x_mem, nullptr);
        if (ctx->y_mapped) vkUnmapMemory(ctx->device, ctx->y_mem);
        if (ctx->y_buf) vkDestroyBuffer(ctx->device, ctx->y_buf, nullptr);
        if (ctx->y_mem) vkFreeMemory(ctx->device, ctx->y_mem, nullptr);
        if (ctx->h_mapped) vkUnmapMemory(ctx->device, ctx->h_mem);
        if (ctx->h_buf) vkDestroyBuffer(ctx->device, ctx->h_buf, nullptr);
        if (ctx->h_mem) vkFreeMemory(ctx->device, ctx->h_mem, nullptr);
        if (ctx->moe_gate_mapped) vkUnmapMemory(ctx->device, ctx->moe_gate_mem);
        if (ctx->moe_gate_buf) vkDestroyBuffer(ctx->device, ctx->moe_gate_buf, nullptr);
        if (ctx->moe_gate_mem) vkFreeMemory(ctx->device, ctx->moe_gate_mem, nullptr);
        if (ctx->moe_up_mapped) vkUnmapMemory(ctx->device, ctx->moe_up_mem);
        if (ctx->moe_up_buf) vkDestroyBuffer(ctx->device, ctx->moe_up_buf, nullptr);
        if (ctx->moe_up_mem) vkFreeMemory(ctx->device, ctx->moe_up_mem, nullptr);
        if (ctx->moe_down_mapped) vkUnmapMemory(ctx->device, ctx->moe_down_mem);
        if (ctx->moe_down_buf) vkDestroyBuffer(ctx->device, ctx->moe_down_buf, nullptr);
        if (ctx->moe_down_mem) vkFreeMemory(ctx->device, ctx->moe_down_mem, nullptr);
        auto free_scratch = [&](VkBuffer &b, VkDeviceMemory &m, void *&p) {
            if (p) { vkUnmapMemory(ctx->device, m); p = nullptr; }
            if (b) { vkDestroyBuffer(ctx->device, b, nullptr); b = VK_NULL_HANDLE; }
            if (m) { vkFreeMemory(ctx->device, m, nullptr); m = VK_NULL_HANDLE; }
        };
        free_scratch(ctx->dn_qkv_buf, ctx->dn_qkv_mem, ctx->dn_qkv_mapped);
        free_scratch(ctx->dn_z_buf, ctx->dn_z_mem, ctx->dn_z_mapped);
        free_scratch(ctx->dn_convout_buf, ctx->dn_convout_mem, ctx->dn_convout_mapped);
        free_scratch(ctx->dn_ogated_buf, ctx->dn_ogated_mem, ctx->dn_ogated_mapped);
        free_scratch(ctx->dn_params_buf, ctx->dn_params_mem, ctx->dn_params_mapped);
        free_scratch(ctx->dn_yk1_buf, ctx->dn_yk1_mem, ctx->dn_yk1_mapped);
        if (ctx->dn_rec_pipeline) vkDestroyPipeline(ctx->device, ctx->dn_rec_pipeline, nullptr);
        if (ctx->dn_conv_pipeline) vkDestroyPipeline(ctx->device, ctx->dn_conv_pipeline, nullptr);
        if (ctx->dn_rec_pipe_layout) vkDestroyPipelineLayout(ctx->device, ctx->dn_rec_pipe_layout, nullptr);
        if (ctx->dn_conv_pipe_layout) vkDestroyPipelineLayout(ctx->device, ctx->dn_conv_pipe_layout, nullptr);
        if (ctx->dn_rec_desc_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->dn_rec_desc_layout, nullptr);
        if (ctx->dn_rec_shader_mod) vkDestroyShaderModule(ctx->device, ctx->dn_rec_shader_mod, nullptr);
        if (ctx->dn_conv_shader_mod) vkDestroyShaderModule(ctx->device, ctx->dn_conv_shader_mod, nullptr);
        if (ctx->fence) vkDestroyFence(ctx->device, ctx->fence, nullptr);
        if (ctx->cmd_pool) vkDestroyCommandPool(ctx->device, ctx->cmd_pool, nullptr);
        if (ctx->desc_pool) vkDestroyDescriptorPool(ctx->device, ctx->desc_pool, nullptr);
        if (ctx->moe_down_pipeline) vkDestroyPipeline(ctx->device, ctx->moe_down_pipeline, nullptr);
        if (ctx->moe_gu_pipeline) vkDestroyPipeline(ctx->device, ctx->moe_gu_pipeline, nullptr);
        if (ctx->q4k_gemv_pipeline) vkDestroyPipeline(ctx->device, ctx->q4k_gemv_pipeline, nullptr);
        if (ctx->gemv_pipeline) vkDestroyPipeline(ctx->device, ctx->gemv_pipeline, nullptr);
        if (ctx->pipeline) vkDestroyPipeline(ctx->device, ctx->pipeline, nullptr);
        if (ctx->moe_down_pipe_layout) vkDestroyPipelineLayout(ctx->device, ctx->moe_down_pipe_layout, nullptr);
        if (ctx->moe_gu_pipe_layout) vkDestroyPipelineLayout(ctx->device, ctx->moe_gu_pipe_layout, nullptr);
        if (ctx->pipe_layout) vkDestroyPipelineLayout(ctx->device, ctx->pipe_layout, nullptr);
        if (ctx->moe_gu_desc_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->moe_gu_desc_layout, nullptr);
        if (ctx->desc_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->desc_layout, nullptr);
        if (ctx->moe_down_shader_mod) vkDestroyShaderModule(ctx->device, ctx->moe_down_shader_mod, nullptr);
        if (ctx->moe_gu_shader_mod) vkDestroyShaderModule(ctx->device, ctx->moe_gu_shader_mod, nullptr);
        if (ctx->q4k_gemv_shader_mod) vkDestroyShaderModule(ctx->device, ctx->q4k_gemv_shader_mod, nullptr);
        if (ctx->gemv_shader_mod) vkDestroyShaderModule(ctx->device, ctx->gemv_shader_mod, nullptr);
        if (ctx->shader_mod) vkDestroyShaderModule(ctx->device, ctx->shader_mod, nullptr);
        vkDestroyDevice(ctx->device, nullptr);
    }
    if (ctx->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(ctx->instance, nullptr);
    }
    delete ctx;
}

const char *hearth_vk_device_name(const hearth_vk_ctx *ctx) {
    return ctx ? ctx->device_name.c_str() : "";
}

int hearth_vk_is_discrete(const hearth_vk_ctx *ctx) {
    return (ctx && ctx->is_discrete) ? 1 : 0;
}

DecodeDevice hearth_vk_decode_device(const hearth_vk_ctx *ctx) {
    return {ctx->phys_dev, ctx->device, ctx->compute_queue, ctx->queue_family};
}

hearth_vk_weight_view *hearth_vk_import_weights(hearth_vk_ctx *ctx,
                                                const void *host_ptr,
                                                size_t size_bytes,
                                                char *err_buf,
                                                size_t err_buf_len) {
    if (!ctx || !host_ptr || size_bytes == 0) {
        write_err(err_buf, err_buf_len, "Invalid arguments to hearth_vk_import_weights");
        return nullptr;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    const size_t align = ctx->min_host_align;
    const uintptr_t aligned_addr = addr & ~(align - 1);
    const size_t offset = static_cast<size_t>(addr - aligned_addr);
    const size_t aligned_size = ((offset + size_bytes) + align - 1) & ~(align - 1);
    // Hybrid descriptors bind the entire view. Fall back to tiled execution
    // for oversized expert tables or vocabulary heads.
    if (aligned_size > ctx->max_storage_range) {
        write_err(err_buf, err_buf_len, "Weight exceeds Vulkan storage buffer range");
        return nullptr;
    }
    void *aligned_ptr = reinterpret_cast<void *>(aligned_addr);

    VkMemoryHostPointerPropertiesEXT hp{};
    hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (ctx->fn_get_host_ptr_props(ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                   aligned_ptr, &hp) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkGetMemoryHostPointerPropertiesEXT failed");
        return nullptr;
    }

    auto *view = new hearth_vk_weight_view();
    view->byte_offset = static_cast<uint32_t>(offset);
    view->aligned_size = aligned_size;

    VkExternalMemoryBufferCreateInfo embci{};
    embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &embci;
    bci.size = aligned_size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bci, nullptr, &view->buffer) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "vkCreateBuffer (host import) failed");
        delete view;
        return nullptr;
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx->device, view->buffer, &req);
    uint32_t type_bits = req.memoryTypeBits & hp.memoryTypeBits;
    uint32_t mem_idx = find_memory_type(ctx->phys_dev, type_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (mem_idx == UINT32_MAX) {
        write_err(err_buf, err_buf_len, "No compatible memory type for host pointer import");
        vkDestroyBuffer(ctx->device, view->buffer, nullptr);
        delete view;
        return nullptr;
    }

    VkImportMemoryHostPointerInfoEXT imhpi{};
    imhpi.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imhpi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imhpi.pHostPointer = aligned_ptr;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imhpi;
    mai.allocationSize = aligned_size;
    mai.memoryTypeIndex = mem_idx;

    // On a discrete GPU (e.g. OCuLink R9700), zero-copy host-pointer import streams every
    // weight byte over PCIe (~5 GB/s) on every token. Force the one-time copy into
    // DEVICE_LOCAL VRAM (~640 GB/s) instead.
    VkResult r_alloc = (ctx->is_discrete && size_bytes <= (600ull * 1024ull * 1024ull))
                           ? VK_ERROR_INVALID_EXTERNAL_HANDLE
                           : vkAllocateMemory(ctx->device, &mai, nullptr, &view->memory);
    VkResult r_bind = (r_alloc == VK_SUCCESS) ? vkBindBufferMemory(ctx->device, view->buffer, view->memory, 0) : VK_SUCCESS;
    if (r_alloc != VK_SUCCESS || r_bind != VK_SUCCESS) {
        if (view->memory) { vkFreeMemory(ctx->device, view->memory, nullptr); view->memory = VK_NULL_HANDLE; }
        vkDestroyBuffer(ctx->device, view->buffer, nullptr);
        view->buffer = VK_NULL_HANDLE;

        // File-backed mmap pointers are rejected by AMDGPU userptr with VK_ERROR_INVALID_EXTERNAL_HANDLE.
        // Fall back to a one-time copy into a GPU-accessible (prefer DEVICE_LOCAL | HOST_VISIBLE) buffer.
        // If it's a Q8NX tensor (multiple of 8704 bytes) and q4k_gemv_pipeline is available, quantize
        // Q8NX -> Q4K on the fly (45.6% smaller VRAM + nearly 2x higher effective weight bandwidth!).
        if (r_alloc == VK_ERROR_INVALID_EXTERNAL_HANDLE && size_bytes <= (600ull * 1024ull * 1024ull)) {
            static const bool kOptInQ4k = []() {
                const char *e = std::getenv("HEARTH_NPU_IGPU_Q4K");
                return e && e[0] == '1';
            }();
            const bool do_q4k = (kOptInQ4k && ctx->q4k_gemv_pipeline != VK_NULL_HANDLE && (size_bytes % 8704u) == 0u);
            const size_t num_chunks = size_bytes / 8704u;
            const size_t store_bytes = do_q4k ? (num_chunks * 4736u) : size_bytes;
            const size_t copy_size = (store_bytes + 4095) & ~static_cast<size_t>(4095);
            VkBufferCreateInfo fb_bci{};
            fb_bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            fb_bci.size = copy_size;
            fb_bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            fb_bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vkCreateBuffer(ctx->device, &fb_bci, nullptr, &view->buffer) == VK_SUCCESS) {
                VkMemoryRequirements fb_req{};
                vkGetBufferMemoryRequirements(ctx->device, view->buffer, &fb_req);
                uint32_t fb_idx = find_memory_type(
                    ctx->phys_dev, fb_req.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                if (fb_idx == UINT32_MAX) {
                    fb_idx = find_memory_type(
                        ctx->phys_dev, fb_req.memoryTypeBits,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                }
                if (fb_idx != UINT32_MAX) {
                    VkMemoryAllocateInfo fb_mai{};
                    fb_mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    fb_mai.allocationSize = fb_req.size;
                    fb_mai.memoryTypeIndex = fb_idx;
                    void *mapped = nullptr;
                    if (vkAllocateMemory(ctx->device, &fb_mai, nullptr, &view->memory) == VK_SUCCESS &&
                        vkBindBufferMemory(ctx->device, view->buffer, view->memory, 0) == VK_SUCCESS &&
                        vkMapMemory(ctx->device, view->memory, 0, copy_size, 0, &mapped) == VK_SUCCESS) {
                        if (do_q4k) {
                            convert_q8nx_to_q4k(static_cast<const uint8_t *>(host_ptr),
                                                static_cast<uint8_t *>(mapped), num_chunks);
                            view->is_q4k = true;
                        } else {
                            std::memcpy(mapped, host_ptr, size_bytes);
                            view->is_q4k = false;
                        }
                        vkUnmapMemory(ctx->device, view->memory);
                        view->byte_offset = 0;
                        view->aligned_size = copy_size;
                        return view;
                    }
                }
            }
            if (view->memory) vkFreeMemory(ctx->device, view->memory, nullptr);
            if (view->buffer) vkDestroyBuffer(ctx->device, view->buffer, nullptr);
        }

        char detail[192];
        std::snprintf(detail, sizeof(detail),
                      "host import failed: alloc=%d bind=%d aligned=%zu req=%zu off=%zu",
                      static_cast<int>(r_alloc), static_cast<int>(r_bind),
                      aligned_size, static_cast<size_t>(req.size), offset);
        write_err(err_buf, err_buf_len, detail);
        delete view;
        return nullptr;
    }

    return view;
}

void hearth_vk_destroy_weights(hearth_vk_ctx *ctx, hearth_vk_weight_view *view) {
    if (!ctx || !view) return;
    if (view->buffer) vkDestroyBuffer(ctx->device, view->buffer, nullptr);
    if (view->memory) vkFreeMemory(ctx->device, view->memory, nullptr);
    delete view;
}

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
                        size_t err_buf_len) {
    if (!ctx || !w_view || rb_count == 0 || M == 0) return 0;

    std::lock_guard<std::mutex> lock(ctx->exec_mu);
    const auto t0 = std::chrono::steady_clock::now();

    const size_t x_bytes = static_cast<size_t>(M) * in_dim * sizeof(float);
    const size_t y_slice_rows = static_cast<size_t>(rb_count) * 32;
    const size_t y_bytes = static_cast<size_t>(M) * y_slice_rows * sizeof(float);

    if (!ensure_scratch_buf(ctx, ctx->x_buf, ctx->x_mem, ctx->x_mapped, ctx->x_cap, x_bytes) ||
        !ensure_scratch_buf(ctx, ctx->y_buf, ctx->y_mem, ctx->y_mapped, ctx->y_cap, y_bytes)) {
        write_err(err_buf, err_buf_len, "Failed to allocate Vulkan scratch buffers");
        return -1;
    }

    std::memcpy(ctx->x_mapped, x_flat, x_bytes);

    VkDescriptorBufferInfo bi[3]{};
    bi[0] = {w_view->buffer, 0, VK_WHOLE_SIZE};
    bi[1] = {ctx->x_buf, 0, x_bytes};
    bi[2] = {ctx->y_buf, 0, y_bytes};

    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ctx->desc_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(ctx->device, 3, writes, 0, nullptr);

    vkResetCommandBuffer(ctx->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd_buf, &cbbi);

    if (w_view->is_q4k && M > 1u) {
        // Fallback for prefill (M > 1) when weight view is Q4K: let CPU/NPU handle it
        write_err(err_buf, err_buf_len, "Q4K view is M=1 GEMV only");
        return -1;
    }
    const bool use_q4k_gemv = (w_view->is_q4k && ctx->q4k_gemv_pipeline != VK_NULL_HANDLE);
    const bool use_gemv = (M == 1u && (use_q4k_gemv || ctx->gemv_pipeline != VK_NULL_HANDLE));
    VkPipeline active_pipe = use_q4k_gemv ? ctx->q4k_gemv_pipeline
                                          : (use_gemv ? ctx->gemv_pipeline : ctx->pipeline);
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, active_pipe);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout,
                            0, 1, &ctx->desc_set, 0, nullptr);

    PushConstants pc{};
    pc.rb_start = rb_start;
    pc.rb_count = rb_count;
    pc.kc = kc;
    pc.M = M;
    pc.in_dim = in_dim;
    pc.out_dim = static_cast<uint32_t>(y_slice_rows);
    pc.w_byte_offset = w_view->byte_offset;
    pc.y_row_offset = 0;
    vkCmdPushConstants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    const uint32_t groups_x = rb_count;
    const uint32_t groups_y = use_gemv ? 1u : ((M + 15u) / 16u);
    vkCmdDispatch(ctx->cmd_buf, groups_x, groups_y, 1);
    vkEndCommandBuffer(ctx->cmd_buf);

    vkResetFences(ctx->device, 1, &ctx->fence);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx->cmd_buf;
    if (vkQueueSubmit(ctx->compute_queue, 1, &si, ctx->fence) != VK_SUCCESS ||
        vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "Vulkan compute dispatch failed");
        return -1;
    }

    const auto *y_src = static_cast<const float *>(ctx->y_mapped);
    for (uint32_t m = 0; m < M; ++m) {
        std::memcpy(y_flat + static_cast<size_t>(m) * out_dim + y_row_offset,
                    y_src + static_cast<size_t>(m) * y_slice_rows,
                    y_slice_rows * sizeof(float));
    }

    if (out_gpu_ms) {
        const auto t1 = std::chrono::steady_clock::now();
        *out_gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}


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
                           size_t err_buf_len) {
    if (!ctx || !gate_view || !up_view || !down_view ||
        !ctx->moe_gu_pipeline || !ctx->moe_down_pipeline) {
        write_err(err_buf, err_buf_len, "MoE Vulkan pipelines unavailable");
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->exec_mu);
    const auto t0 = std::chrono::steady_clock::now();

    const size_t x_bytes = static_cast<size_t>(hidden_kc) * 256u * sizeof(float);
    const size_t h_bytes = 8u * static_cast<size_t>(moe_inter_rb) * 32u * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(hidden_rb) * 32u * sizeof(float);

    if (!ensure_scratch_buf(ctx, ctx->x_buf, ctx->x_mem, ctx->x_mapped, ctx->x_cap, x_bytes) ||
        !ensure_scratch_buf(ctx, ctx->h_buf, ctx->h_mem, ctx->h_mapped, ctx->h_cap, h_bytes) ||
        !ensure_scratch_buf(ctx, ctx->y_buf, ctx->y_mem, ctx->y_mapped, ctx->y_cap, y_bytes)) {
        write_err(err_buf, err_buf_len, "Failed to allocate Vulkan MoE scratch buffers");
        return -1;
    }

    std::memcpy(ctx->x_mapped, x_f32, x_bytes);

    VkDescriptorBufferInfo gu_bi[4]{};
    gu_bi[0] = {gate_view->buffer, 0, VK_WHOLE_SIZE};
    gu_bi[1] = {up_view->buffer, 0, VK_WHOLE_SIZE};
    gu_bi[2] = {ctx->x_buf, 0, x_bytes};
    gu_bi[3] = {ctx->h_buf, 0, h_bytes};

    VkDescriptorBufferInfo dn_bi[3]{};
    dn_bi[0] = {down_view->buffer, 0, VK_WHOLE_SIZE};
    dn_bi[1] = {ctx->h_buf, 0, h_bytes};
    dn_bi[2] = {ctx->y_buf, 0, y_bytes};

    VkWriteDescriptorSet writes[7]{};
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ctx->moe_gu_desc_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &gu_bi[i];
    }
    for (uint32_t i = 0; i < 3; ++i) {
        writes[4 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[4 + i].dstSet = ctx->moe_down_desc_set;
        writes[4 + i].dstBinding = i;
        writes[4 + i].descriptorCount = 1;
        writes[4 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[4 + i].pBufferInfo = &dn_bi[i];
    }
    vkUpdateDescriptorSets(ctx->device, 7, writes, 0, nullptr);

    vkResetCommandBuffer(ctx->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd_buf, &cbbi);

    // Stage 1: Fused Gate + Up + SiLU for all 8 experts in parallel
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_gu_pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_gu_pipe_layout,
                            0, 1, &ctx->moe_gu_desc_set, 0, nullptr);
    MoeGateUpPC gu_pc{};
    for (int e = 0; e < 8; ++e) gu_pc.expert_ids[e] = expert_ids[e];
    gu_pc.gate_byte_offset = gate_view->byte_offset;
    gu_pc.up_byte_offset = up_view->byte_offset;
    gu_pc.rb_count = moe_inter_rb;
    gu_pc.kc = hidden_kc;
    gu_pc.exp_stride_bytes = exp_stride_bytes;
    vkCmdPushConstants(ctx->cmd_buf, ctx->moe_gu_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(gu_pc), &gu_pc);
    vkCmdDispatch(ctx->cmd_buf, moe_inter_rb, 8u, 1u);

    // GPU-only barrier on intermediate h_buf (zero CPU stall!)
    VkBufferMemoryBarrier bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = ctx->h_buf;
    bmb.offset = 0;
    bmb.size = h_bytes;
    vkCmdPipelineBarrier(ctx->cmd_buf,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &bmb, 0, nullptr);

    // Stage 2: Fused Down + Weighted Sum across all 8 experts
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_down_pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_down_pipe_layout,
                            0, 1, &ctx->moe_down_desc_set, 0, nullptr);
    MoeDownPC dn_pc{};
    for (int e = 0; e < 8; ++e) {
        dn_pc.expert_ids[e] = expert_ids[e];
        dn_pc.top_w[e] = top_w[e];
    }
    dn_pc.down_byte_offset = down_view->byte_offset;
    dn_pc.rb_count = hidden_rb;
    dn_pc.kc = moe_inter_kc;
    dn_pc.exp_stride_bytes = exp_stride_bytes;
    vkCmdPushConstants(ctx->cmd_buf, ctx->moe_down_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(dn_pc), &dn_pc);
    vkCmdDispatch(ctx->cmd_buf, hidden_rb, 1u, 1u);

    vkEndCommandBuffer(ctx->cmd_buf);

    vkResetFences(ctx->device, 1, &ctx->fence);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx->cmd_buf;
    if (vkQueueSubmit(ctx->compute_queue, 1, &si, ctx->fence) != VK_SUCCESS ||
        vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "Vulkan MoE compute dispatch failed");
        return -1;
    }

    std::memcpy(y_out_f32, ctx->y_mapped, y_bytes);

    if (out_gpu_ms) {
        const auto t1 = std::chrono::steady_clock::now();
        *out_gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}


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
                                size_t err_buf_len) {
    if (!ctx || !gate_ptrs || !up_ptrs || !down_ptrs ||
        !ctx->moe_gu_pipeline || !ctx->moe_down_pipeline) {
        write_err(err_buf, err_buf_len, "MoE Vulkan pipelines unavailable");
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->exec_mu);
    const auto t0 = std::chrono::steady_clock::now();

    const size_t x_bytes = static_cast<size_t>(hidden_kc) * 256u * sizeof(float);
    const size_t h_bytes = 8u * static_cast<size_t>(moe_inter_rb) * 32u * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(hidden_rb) * 32u * sizeof(float);
    const size_t w_bytes = 8u * static_cast<size_t>(exp_stride_bytes);

    if (!ensure_scratch_buf(ctx, ctx->x_buf, ctx->x_mem, ctx->x_mapped, ctx->x_cap, x_bytes) ||
        !ensure_scratch_buf(ctx, ctx->h_buf, ctx->h_mem, ctx->h_mapped, ctx->h_cap, h_bytes) ||
        !ensure_scratch_buf(ctx, ctx->y_buf, ctx->y_mem, ctx->y_mapped, ctx->y_cap, y_bytes) ||
        !ensure_scratch_buf(ctx, ctx->moe_gate_buf, ctx->moe_gate_mem, ctx->moe_gate_mapped, ctx->moe_gate_cap, w_bytes) ||
        !ensure_scratch_buf(ctx, ctx->moe_up_buf, ctx->moe_up_mem, ctx->moe_up_mapped, ctx->moe_up_cap, w_bytes) ||
        !ensure_scratch_buf(ctx, ctx->moe_down_buf, ctx->moe_down_mem, ctx->moe_down_mapped, ctx->moe_down_cap, w_bytes)) {
        write_err(err_buf, err_buf_len, "Failed to allocate Vulkan MoE staging buffers");
        return -1;
    }

    std::memcpy(ctx->x_mapped, x_f32, x_bytes);

    auto *g_dst = static_cast<uint8_t *>(ctx->moe_gate_mapped);
    auto *u_dst = static_cast<uint8_t *>(ctx->moe_up_mapped);
    auto *d_dst = static_cast<uint8_t *>(ctx->moe_down_mapped);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(8)
#endif
    for (int e = 0; e < 8; ++e) {
        const size_t off = static_cast<size_t>(e) * exp_stride_bytes;
        std::memcpy(g_dst + off, gate_ptrs[e], exp_stride_bytes);
        std::memcpy(u_dst + off, up_ptrs[e], exp_stride_bytes);
        std::memcpy(d_dst + off, down_ptrs[e], exp_stride_bytes);
    }

    VkDescriptorBufferInfo gu_bi[4]{};
    gu_bi[0] = {ctx->moe_gate_buf, 0, w_bytes};
    gu_bi[1] = {ctx->moe_up_buf, 0, w_bytes};
    gu_bi[2] = {ctx->x_buf, 0, x_bytes};
    gu_bi[3] = {ctx->h_buf, 0, h_bytes};

    VkDescriptorBufferInfo dn_bi[3]{};
    dn_bi[0] = {ctx->moe_down_buf, 0, w_bytes};
    dn_bi[1] = {ctx->h_buf, 0, h_bytes};
    dn_bi[2] = {ctx->y_buf, 0, y_bytes};

    VkWriteDescriptorSet writes[7]{};
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ctx->moe_gu_desc_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &gu_bi[i];
    }
    for (uint32_t i = 0; i < 3; ++i) {
        writes[4 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[4 + i].dstSet = ctx->moe_down_desc_set;
        writes[4 + i].dstBinding = i;
        writes[4 + i].descriptorCount = 1;
        writes[4 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[4 + i].pBufferInfo = &dn_bi[i];
    }
    vkUpdateDescriptorSets(ctx->device, 7, writes, 0, nullptr);

    vkResetCommandBuffer(ctx->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd_buf, &cbbi);

    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_gu_pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_gu_pipe_layout,
                            0, 1, &ctx->moe_gu_desc_set, 0, nullptr);
    MoeGateUpPC gu_pc{};
    for (uint32_t e = 0; e < 8u; ++e) gu_pc.expert_ids[e] = e;
    gu_pc.gate_byte_offset = 0;
    gu_pc.up_byte_offset = 0;
    gu_pc.rb_count = moe_inter_rb;
    gu_pc.kc = hidden_kc;
    gu_pc.exp_stride_bytes = exp_stride_bytes;
    vkCmdPushConstants(ctx->cmd_buf, ctx->moe_gu_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(gu_pc), &gu_pc);
    vkCmdDispatch(ctx->cmd_buf, moe_inter_rb, 8u, 1u);

    VkBufferMemoryBarrier bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bmb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = ctx->h_buf;
    bmb.offset = 0;
    bmb.size = h_bytes;
    vkCmdPipelineBarrier(ctx->cmd_buf,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &bmb, 0, nullptr);

    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_down_pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_down_pipe_layout,
                            0, 1, &ctx->moe_down_desc_set, 0, nullptr);
    MoeDownPC dn_pc{};
    for (uint32_t e = 0; e < 8u; ++e) {
        dn_pc.expert_ids[e] = e;
        dn_pc.top_w[e] = top_w[e];
    }
    dn_pc.down_byte_offset = 0;
    dn_pc.rb_count = hidden_rb;
    dn_pc.kc = moe_inter_kc;
    dn_pc.exp_stride_bytes = exp_stride_bytes;
    vkCmdPushConstants(ctx->cmd_buf, ctx->moe_down_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(dn_pc), &dn_pc);
    vkCmdDispatch(ctx->cmd_buf, hidden_rb, 1u, 1u);

    vkEndCommandBuffer(ctx->cmd_buf);

    vkResetFences(ctx->device, 1, &ctx->fence);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx->cmd_buf;
    if (vkQueueSubmit(ctx->compute_queue, 1, &si, ctx->fence) != VK_SUCCESS ||
        vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "Vulkan MoE staged compute dispatch failed");
        return -1;
    }

    std::memcpy(y_out_f32, ctx->y_mapped, y_bytes);

    if (out_gpu_ms) {
        const auto t1 = std::chrono::steady_clock::now();
        *out_gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}


struct hearth_vk_deltanet_state {
    VkBuffer conv_state_buf = VK_NULL_HANDLE; VkDeviceMemory conv_state_mem = VK_NULL_HANDLE; void *conv_state_mapped = nullptr;
    VkBuffer conv_w_buf = VK_NULL_HANDLE;     VkDeviceMemory conv_w_mem = VK_NULL_HANDLE;     void *conv_w_mapped = nullptr;
    VkBuffer ssm_state_buf = VK_NULL_HANDLE;  VkDeviceMemory ssm_state_mem = VK_NULL_HANDLE;  void *ssm_state_mapped = nullptr;
};

hearth_vk_deltanet_state *hearth_vk_deltanet_create(hearth_vk_ctx *ctx,
                                                    const float *conv_w_32768,
                                                    char *err_buf,
                                                    size_t err_buf_len) {
    if (!ctx || !ctx->dn_conv_pipeline || !ctx->dn_rec_pipeline || !conv_w_32768) {
        write_err(err_buf, err_buf_len, "DeltaNet Vulkan pipelines unavailable");
        return nullptr;
    }
    auto *st = new hearth_vk_deltanet_state();
    size_t cap0 = 0, cap1 = 0, cap2 = 0;
    const size_t conv_bytes = 4u * 8192u * sizeof(float);
    const size_t ssm_bytes = 32u * 128u * 128u * sizeof(float);
    if (!ensure_scratch_buf(ctx, st->conv_state_buf, st->conv_state_mem, st->conv_state_mapped, cap0, conv_bytes) ||
        !ensure_scratch_buf(ctx, st->conv_w_buf, st->conv_w_mem, st->conv_w_mapped, cap1, conv_bytes) ||
        !ensure_scratch_buf(ctx, st->ssm_state_buf, st->ssm_state_mem, st->ssm_state_mapped, cap2, ssm_bytes)) {
        write_err(err_buf, err_buf_len, "Failed to allocate GPU DeltaNet state buffers");
        hearth_vk_deltanet_destroy(ctx, st);
        return nullptr;
    }
    std::memset(st->conv_state_mapped, 0, conv_bytes);
    std::memcpy(st->conv_w_mapped, conv_w_32768, conv_bytes);
    std::memset(st->ssm_state_mapped, 0, ssm_bytes);
    return st;
}

void hearth_vk_deltanet_destroy(hearth_vk_ctx *ctx, hearth_vk_deltanet_state *st) {
    if (!ctx || !st) return;
    auto free_one = [&](VkBuffer &b, VkDeviceMemory &m, void *&p) {
        if (p) { vkUnmapMemory(ctx->device, m); p = nullptr; }
        if (b) { vkDestroyBuffer(ctx->device, b, nullptr); b = VK_NULL_HANDLE; }
        if (m) { vkFreeMemory(ctx->device, m, nullptr); m = VK_NULL_HANDLE; }
    };
    free_one(st->conv_state_buf, st->conv_state_mem, st->conv_state_mapped);
    free_one(st->conv_w_buf, st->conv_w_mem, st->conv_w_mapped);
    free_one(st->ssm_state_buf, st->ssm_state_mem, st->ssm_state_mapped);
    delete st;
}

void hearth_vk_deltanet_sync_from_host(hearth_vk_ctx *ctx,
                                       hearth_vk_deltanet_state *st,
                                       const float *conv_state_32768,
                                       const float *ssm_state_host_32x128x128) {
    if (!ctx || !st) return;
    std::lock_guard<std::mutex> lock(ctx->exec_mu);
    if (conv_state_32768) {
        std::memcpy(st->conv_state_mapped, conv_state_32768, 4u * 8192u * sizeof(float));
    }
    if (ssm_state_host_32x128x128) {
        // Host stores S[vi][d]; GPU stores transposed S[d][vi] for 100% coalesced thread access.
        auto *dst = static_cast<float *>(st->ssm_state_mapped);
        for (int h = 0; h < 32; ++h) {
            const float *src_h = ssm_state_host_32x128x128 + static_cast<size_t>(h) * 16384;
            float *dst_h = dst + static_cast<size_t>(h) * 16384;
            for (int vi = 0; vi < 128; ++vi) {
                for (int d = 0; d < 128; ++d) {
                    dst_h[d * 128 + vi] = src_h[vi * 128 + d];
                }
            }
        }
    }
}

void hearth_vk_deltanet_sync_to_host(hearth_vk_ctx *ctx, hearth_vk_deltanet_state *st,
                                     float *conv, float *ssm) {
    std::lock_guard<std::mutex> lock(ctx->exec_mu);
    std::memcpy(conv, st->conv_state_mapped, 4u * 8192u * sizeof(float));
    const auto *src = static_cast<const float *>(st->ssm_state_mapped);
    for (int h = 0; h < 32; ++h)
        for (int d = 0; d < 128; ++d)
            for (int v = 0; v < 128; ++v)
                ssm[h*16384+v*128+d] = src[h*16384+d*128+v];
}

int hearth_vk_deltanet_step(hearth_vk_ctx *ctx,
                            hearth_vk_deltanet_state *st,
                            const hearth_vk_weight_view *qkv_view,
                            const hearth_vk_weight_view *gate_view,
                            const hearth_vk_weight_view *out_k0_view,
                            const hearth_vk_weight_view *out_k1_view,
                            const float *cur_2048,
                            const float *params_256,
                            float *y_attn_2048,
                            double *out_gpu_ms,
                            char *err_buf,
                            size_t err_buf_len) {
    if (!ctx || !st || !qkv_view || !gate_view || !out_k0_view || !out_k1_view ||
        !ctx->gemv_pipeline || !ctx->dn_conv_pipeline || !ctx->dn_rec_pipeline) {
        write_err(err_buf, err_buf_len, "DeltaNet Vulkan step prerequisites missing");
        return -1;
    }

    std::lock_guard<std::mutex> lock(ctx->exec_mu);
    const auto t0 = std::chrono::steady_clock::now();

    const size_t f2048 = 2048u * sizeof(float);
    const size_t f4096 = 4096u * sizeof(float);
    const size_t f8192 = 8192u * sizeof(float);
    const size_t f256  = 256u * sizeof(float);

    if (!ensure_scratch_buf(ctx, ctx->x_buf, ctx->x_mem, ctx->x_mapped, ctx->x_cap, f2048) ||
        !ensure_scratch_buf(ctx, ctx->y_buf, ctx->y_mem, ctx->y_mapped, ctx->y_cap, f2048) ||
        !ensure_scratch_buf(ctx, ctx->dn_qkv_buf, ctx->dn_qkv_mem, ctx->dn_qkv_mapped, ctx->dn_qkv_cap, f8192) ||
        !ensure_scratch_buf(ctx, ctx->dn_z_buf, ctx->dn_z_mem, ctx->dn_z_mapped, ctx->dn_z_cap, f4096) ||
        !ensure_scratch_buf(ctx, ctx->dn_convout_buf, ctx->dn_convout_mem, ctx->dn_convout_mapped, ctx->dn_convout_cap, f8192) ||
        !ensure_scratch_buf(ctx, ctx->dn_ogated_buf, ctx->dn_ogated_mem, ctx->dn_ogated_mapped, ctx->dn_ogated_cap, f4096) ||
        !ensure_scratch_buf(ctx, ctx->dn_params_buf, ctx->dn_params_mem, ctx->dn_params_mapped, ctx->dn_params_cap, f256) ||
        !ensure_scratch_buf(ctx, ctx->dn_yk1_buf, ctx->dn_yk1_mem, ctx->dn_yk1_mapped, ctx->dn_yk1_cap, f2048)) {
        write_err(err_buf, err_buf_len, "Failed to allocate DeltaNet scratch buffers");
        return -1;
    }

    std::memcpy(ctx->x_mapped, cur_2048, f2048);
    std::memcpy(ctx->dn_params_mapped, params_256, f256);

    // Update all 6 descriptor sets in one batch
    VkDescriptorBufferInfo bi[21]{};
    // qkv_proj (3)
    bi[0] = {qkv_view->buffer, 0, VK_WHOLE_SIZE};
    bi[1] = {ctx->x_buf, 0, f2048};
    bi[2] = {ctx->dn_qkv_buf, 0, f8192};
    // gate_proj (3)
    bi[3] = {gate_view->buffer, 0, VK_WHOLE_SIZE};
    bi[4] = {ctx->x_buf, 0, f2048};
    bi[5] = {ctx->dn_z_buf, 0, f4096};
    // conv_norm (4)
    bi[6] = {ctx->dn_qkv_buf, 0, f8192};
    bi[7] = {st->conv_state_buf, 0, 4u * f8192};
    bi[8] = {st->conv_w_buf, 0, 4u * f8192};
    bi[9] = {ctx->dn_convout_buf, 0, f8192};
    // recurrence (5)
    bi[10] = {ctx->dn_convout_buf, 0, f8192};
    bi[11] = {ctx->dn_z_buf, 0, f4096};
    bi[12] = {st->ssm_state_buf, 0, 32u * 128u * 128u * sizeof(float)};
    bi[13] = {ctx->dn_params_buf, 0, f256};
    bi[14] = {ctx->dn_ogated_buf, 0, f4096};
    // out_k0 (3): reads dn_ogated_buf[0..2047]
    bi[15] = {out_k0_view->buffer, 0, VK_WHOLE_SIZE};
    bi[16] = {ctx->dn_ogated_buf, 0, f2048};
    bi[17] = {ctx->y_buf, 0, f2048};
    // out_k1 (3): reads dn_ogated_buf[2048..4095]
    bi[18] = {out_k1_view->buffer, 0, VK_WHOLE_SIZE};
    bi[19] = {ctx->dn_ogated_buf, f2048, f2048};
    bi[20] = {ctx->dn_yk1_buf, 0, f2048};

    VkWriteDescriptorSet w[21]{};
    auto set_w = [&](int idx, VkDescriptorSet ds, uint32_t binding) {
        w[idx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[idx].dstSet = ds;
        w[idx].dstBinding = binding;
        w[idx].descriptorCount = 1;
        w[idx].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[idx].pBufferInfo = &bi[idx];
    };
    for (uint32_t i = 0; i < 3; ++i) set_w(i, ctx->dn_qkv_desc_set, i);
    for (uint32_t i = 0; i < 3; ++i) set_w(3 + i, ctx->dn_gate_desc_set, i);
    for (uint32_t i = 0; i < 4; ++i) set_w(6 + i, ctx->dn_conv_desc_set, i);
    for (uint32_t i = 0; i < 5; ++i) set_w(10 + i, ctx->dn_rec_desc_set, i);
    for (uint32_t i = 0; i < 3; ++i) set_w(15 + i, ctx->dn_out0_desc_set, i);
    for (uint32_t i = 0; i < 3; ++i) set_w(18 + i, ctx->dn_out1_desc_set, i);
    vkUpdateDescriptorSets(ctx->device, 21, w, 0, nullptr);

    auto mem_barrier = [&]() {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(ctx->cmd_buf,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    vkResetCommandBuffer(ctx->cmd_buf, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(ctx->cmd_buf, &cbbi);

    // 1. qkv_proj (256 rb) + gate_proj (128 rb) in parallel on GPU!
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      qkv_view->is_q4k ? ctx->q4k_gemv_pipeline : ctx->gemv_pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout,
                            0, 1, &ctx->dn_qkv_desc_set, 0, nullptr);
    PushConstants pc_qkv{0u, 256u, 8u, 1u, 2048u, 8192u, qkv_view->byte_offset, 0u};
    vkCmdPushConstants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_qkv), &pc_qkv);
    vkCmdDispatch(ctx->cmd_buf, 256u, 1u, 1u);

    if (gate_view->is_q4k != qkv_view->is_q4k) {
        vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                          gate_view->is_q4k ? ctx->q4k_gemv_pipeline : ctx->gemv_pipeline);
    }
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout,
                            0, 1, &ctx->dn_gate_desc_set, 0, nullptr);
    PushConstants pc_gate{0u, 128u, 8u, 1u, 2048u, 4096u, gate_view->byte_offset, 0u};
    vkCmdPushConstants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_gate), &pc_gate);
    vkCmdDispatch(ctx->cmd_buf, 128u, 1u, 1u);

    mem_barrier();

    // 2. Conv1D + SiLU (mode=0)
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->dn_conv_pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->dn_conv_pipe_layout,
                            0, 1, &ctx->dn_conv_desc_set, 0, nullptr);
    uint32_t mode0 = 0u;
    vkCmdPushConstants(ctx->cmd_buf, ctx->dn_conv_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mode0), &mode0);
    vkCmdDispatch(ctx->cmd_buf, 64u, 1u, 1u);

    mem_barrier();

    // 3. Q/K L2 Norm (mode=1)
    uint32_t mode1 = 1u;
    vkCmdPushConstants(ctx->cmd_buf, ctx->dn_conv_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mode1), &mode1);
    vkCmdDispatch(ctx->cmd_buf, 32u, 1u, 1u);

    mem_barrier();

    // 4. 32-head DeltaNet recurrence + RMSNorm + sigmoid gate
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->dn_rec_pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->dn_rec_pipe_layout,
                            0, 1, &ctx->dn_rec_desc_set, 0, nullptr);
    vkCmdDispatch(ctx->cmd_buf, 32u, 1u, 1u);

    mem_barrier();

    // 5. ssm_out_k0 (64 rb) + ssm_out_k1 (64 rb) in parallel on GPU!
    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      out_k0_view->is_q4k ? ctx->q4k_gemv_pipeline : ctx->gemv_pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout,
                            0, 1, &ctx->dn_out0_desc_set, 0, nullptr);
    PushConstants pc_o0{0u, 64u, 8u, 1u, 2048u, 2048u, out_k0_view->byte_offset, 0u};
    vkCmdPushConstants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_o0), &pc_o0);
    vkCmdDispatch(ctx->cmd_buf, 64u, 1u, 1u);

    if (out_k1_view->is_q4k != out_k0_view->is_q4k) {
        vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                          out_k1_view->is_q4k ? ctx->q4k_gemv_pipeline : ctx->gemv_pipeline);
    }
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_layout,
                            0, 1, &ctx->dn_out1_desc_set, 0, nullptr);
    PushConstants pc_o1{0u, 64u, 8u, 1u, 2048u, 2048u, out_k1_view->byte_offset, 0u};
    vkCmdPushConstants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_o1), &pc_o1);
    vkCmdDispatch(ctx->cmd_buf, 64u, 1u, 1u);

    VkMemoryBarrier host_read{};
    host_read.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host_read.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host_read.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(ctx->cmd_buf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &host_read, 0, nullptr, 0, nullptr);
    vkEndCommandBuffer(ctx->cmd_buf);

    vkResetFences(ctx->device, 1, &ctx->fence);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx->cmd_buf;
    if (vkQueueSubmit(ctx->compute_queue, 1, &si, ctx->fence) != VK_SUCCESS ||
        vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        write_err(err_buf, err_buf_len, "Vulkan DeltaNet step dispatch failed");
        return -1;
    }

    const auto *y0 = static_cast<const float *>(ctx->y_mapped);
    const auto *y1 = static_cast<const float *>(ctx->dn_yk1_mapped);
    for (uint32_t i = 0; i < 2048u; ++i) {
        y_attn_2048[i] = y0[i] + y1[i];
    }

    if (out_gpu_ms) {
        const auto t1 = std::chrono::steady_clock::now();
        *out_gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}
