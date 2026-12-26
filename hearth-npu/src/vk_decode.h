#pragma once

#include "vk_igpu.h"
#include <vulkan/vulkan.h>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

// Borrow the existing compute queue. The runner serializes graph execution and
// hybrid prefill under the same request lock.
struct DecodeDevice {
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
};
DecodeDevice hearth_vk_decode_device(const hearth_vk_ctx *ctx);

// A command buffer is recorded once at model load. Its descriptors and storage
// survive until the model is unloaded. Only the input, position and logits cross
// the bus on each decode step.
class DecodeCommands {
public:
    struct Buffer {
        VkBuffer handle;
        VkDeviceMemory memory;
        void *mapped;
        VkDeviceSize bytes;
        VkDeviceSize offset = 0;
    };

    explicit DecodeCommands(DecodeDevice device) : dev(device) {}
    DecodeCommands(const DecodeCommands &) = delete;
    DecodeCommands &operator=(const DecodeCommands &) = delete;
    ~DecodeCommands();
    uint64_t available_vram();
    uint64_t begin(const std::string &shader_path, uint64_t required_bytes);
    Buffer allocate(size_t bytes, const void *initial = nullptr, bool readback = false,
                    VkBufferUsageFlags extra_usage = 0);
    void dispatch(const std::string &shader, std::initializer_list<Buffer> buffers,
                  std::array<uint32_t, 8> constants, uint32_t x, uint32_t y = 1,
                  VkBuffer indirect = VK_NULL_HANDLE);
    void barrier();
    void begin_head();
    void begin_batch();
    void finish();
    void run(bool logits);
    void run_batch(unsigned layer);
    uint64_t allocated_bytes = 0;
    uint32_t max_buffer_range = 0;
    unsigned dispatches = 0;
    unsigned body_dispatches = 0;

private:
    static constexpr uint32_t bindings = 8;
    static constexpr uint32_t max_sets = 4096;
    DecodeDevice dev;
    VkPhysicalDeviceMemoryProperties memory{};
    uint32_t local_heap = UINT32_MAX;
    VkCommandPool pool{};
    VkCommandBuffer commands[2]{};
    std::vector<VkCommandBuffer> batches;
    VkCommandBuffer current{};
    VkDescriptorPool descriptors{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pipeline_layout{};
    VkFence fence{};
    std::vector<Buffer> storage;
    std::string shader_dir;
    std::unordered_map<std::string, VkPipeline> pipelines;
    VkPipeline pipeline(const std::string &name);
    void submit(const VkCommandBuffer *list, uint32_t count);
};
