#include "vk_decode.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {
void check(VkResult rc, const char *op) {
    if (rc != VK_SUCCESS) {
        throw std::runtime_error(std::string(op) + " failed (VkResult " + std::to_string(rc) + ")");
    }
}

void start_recording(VkCommandBuffer cmd) {
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    check(vkBeginCommandBuffer(cmd, &info), "vkBeginCommandBuffer");
}
} // namespace

DecodeCommands::~DecodeCommands() {
    if (pool) vkDestroyCommandPool(dev.device, pool, nullptr);
    if (fence) vkDestroyFence(dev.device, fence, nullptr);
    if (descriptors) vkDestroyDescriptorPool(dev.device, descriptors, nullptr);
    for (auto &[name, p] : pipelines) if (p) vkDestroyPipeline(dev.device, p, nullptr);
    if (pipeline_layout) vkDestroyPipelineLayout(dev.device, pipeline_layout, nullptr);
    if (layout) vkDestroyDescriptorSetLayout(dev.device, layout, nullptr);
    for (auto &b : storage) {
        if (b.mapped) vkUnmapMemory(dev.device, b.memory);
        if (b.handle) vkDestroyBuffer(dev.device, b.handle, nullptr);
        if (b.memory) vkFreeMemory(dev.device, b.memory, nullptr);
    }
}

// Use the same heap for the budget check and all device-local allocations.
uint64_t DecodeCommands::available_vram() {
    uint32_t count = 0;
    check(vkEnumerateDeviceExtensionProperties(dev.physical, nullptr, &count, nullptr), "device extensions");
    std::vector<VkExtensionProperties> extensions(count);
    check(vkEnumerateDeviceExtensionProperties(dev.physical, nullptr, &count, extensions.data()), "device extensions");
    const bool has_budget = std::any_of(extensions.begin(), extensions.end(), [](const auto &e) {
        return std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
    });
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mem{};
    mem.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    mem.pNext = has_budget ? &budget : nullptr;
    vkGetPhysicalDeviceMemoryProperties2(dev.physical, &mem);
    memory = mem.memoryProperties;
    uint64_t available = 0;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        const auto &type = memory.memoryTypes[i];
        constexpr auto flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if ((type.propertyFlags & flags) != flags) continue;
        const auto h = type.heapIndex;
        const uint64_t size = has_budget ? budget.heapBudget[h] : memory.memoryHeaps[h].size;
        const uint64_t free_bytes = size - std::min<uint64_t>(size, budget.heapUsage[h]);
        if (free_bytes > available) {
            available = free_bytes;
            local_heap = h;
        }
    }
    return available;
}

uint64_t DecodeCommands::begin(const std::string &shader_path, uint64_t required_bytes) {
    shader_dir = shader_path.substr(0, shader_path.find_last_of('/') + 1);
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(dev.physical, &props);
    max_buffer_range = props.limits.maxStorageBufferRange;
    if (props.limits.maxComputeWorkGroupInvocations < 256 ||
        props.limits.maxComputeWorkGroupSize[0] < 256 ||
        props.limits.maxComputeWorkGroupSize[1] < 32 ||
        props.limits.maxPerStageDescriptorStorageBuffers < bindings ||
        props.limits.maxDescriptorSetStorageBuffers < bindings ||
        props.limits.maxMemoryAllocationCount < 2048)
        throw std::runtime_error("Insufficient Vulkan limits for Qwen4 decode");

    const uint64_t available = available_vram();
    if (available < required_bytes) throw std::runtime_error("Insufficient available host-visible VRAM");

    VkCommandPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    ci.queueFamilyIndex = dev.family;
    check(vkCreateCommandPool(dev.device, &ci, nullptr, &pool), "command pool");
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 2;
    check(vkAllocateCommandBuffers(dev.device, &ai, commands), "command buffers");
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check(vkCreateFence(dev.device, &fi, nullptr, &fence), "fence");
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings * max_sets};
    VkDescriptorPoolCreateInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    di.maxSets = max_sets;
    di.poolSizeCount = 1;
    di.pPoolSizes = &size;
    check(vkCreateDescriptorPool(dev.device, &di, nullptr, &descriptors), "descriptor pool");
    VkDescriptorSetLayoutBinding slots[bindings]{};
    for (uint32_t i = 0; i < bindings; ++i)
        slots[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{};
    li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    li.bindingCount = bindings;
    li.pBindings = slots;
    check(vkCreateDescriptorSetLayout(dev.device, &li, nullptr, &layout), "descriptor layout");
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 * sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pi.setLayoutCount = 1;
    pi.pSetLayouts = &layout;
    pi.pushConstantRangeCount = 1;
    pi.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(dev.device, &pi, nullptr, &pipeline_layout), "pipeline layout");
    start_recording(current = commands[0]);
    barrier(); // previous token's KV, convolution and recurrent state
    return available;
}

DecodeCommands::Buffer DecodeCommands::allocate(size_t bytes, const void *initial, bool readback,
                                                VkBufferUsageFlags extra_usage) {
    if (bytes > max_buffer_range) throw std::runtime_error("Vulkan storage buffer range exceeded");
    storage.push_back({});
    auto &b = storage.back();
    b.bytes = bytes;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra_usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(dev.device, &bi, nullptr, &b.handle), "buffer");
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev.device, b.handle, &req);
    VkMemoryAllocateInfo mi{};
    mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mi.allocationSize = req.size;
    mi.memoryTypeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const auto flags = memory.memoryTypes[i].propertyFlags;
        if (!(req.memoryTypeBits & (1u << i)) || (flags & host) != host) continue;
        if (!readback && (!(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ||
                          memory.memoryTypes[i].heapIndex != local_heap)) continue;
        mi.memoryTypeIndex = i;
        if (!readback || (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) break;
    }
    if (mi.memoryTypeIndex == UINT32_MAX) throw std::runtime_error("No suitable Vulkan memory type");
    check(vkAllocateMemory(dev.device, &mi, nullptr, &b.memory), "VRAM allocation");
    check(vkBindBufferMemory(dev.device, b.handle, b.memory, 0), "VRAM binding");
    check(vkMapMemory(dev.device, b.memory, 0, bytes, 0, &b.mapped), "VRAM mapping");
    if (initial) {
        std::memcpy(b.mapped, initial, bytes);
        vkUnmapMemory(dev.device, b.memory);
        b.mapped = nullptr;
    }
    if (!readback) allocated_bytes += req.size;
    return b;
}

VkPipeline DecodeCommands::pipeline(const std::string &name) {
    auto &p = pipelines[name];
    if (p) return p;
    std::ifstream file(shader_dir + name + ".spv", std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length <= 0 || length % 4) throw std::runtime_error("Missing or invalid shader: " + name);
    std::vector<uint32_t> code(length / 4);
    if (!file.seekg(0).read(reinterpret_cast<char *>(code.data()), length))
        throw std::runtime_error("Failed to read shader: " + name);
    VkShaderModuleCreateInfo sm{};
    sm.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm.codeSize = length;
    sm.pCode = code.data();
    VkShaderModule module{};
    check(vkCreateShaderModule(dev.device, &sm, nullptr, &module), "shader module");
    VkComputePipelineCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = pipeline_layout;
    auto rc = vkCreateComputePipelines(dev.device, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
    vkDestroyShaderModule(dev.device, module, nullptr);
    check(rc, name.c_str());
    return p;
}

void DecodeCommands::dispatch(const std::string &shader, std::initializer_list<Buffer> buffers,
                              std::array<uint32_t, 8> constants, uint32_t x, uint32_t y, VkBuffer indirect) {
    if (buffers.size() > bindings) throw std::runtime_error("Too many decode buffers");
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = descriptors;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet set{};
    check(vkAllocateDescriptorSets(dev.device, &ai, &set), "descriptor set");
    VkDescriptorBufferInfo info[bindings]{};
    unsigned n = 0;
    for (auto &b : buffers) info[n++] = {b.handle, b.offset, b.bytes};
    // Identical consecutive storage bindings permit a single descriptor write.
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.descriptorCount = n;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = info;
    vkUpdateDescriptorSets(dev.device, 1, &write, 0, nullptr);
    vkCmdBindPipeline(current, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline(shader));
    vkCmdBindDescriptorSets(current, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(current, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), constants.data());
    if (indirect) vkCmdDispatchIndirect(current, indirect, 0);
    else vkCmdDispatch(current, x, y, 1);
    if (batches.empty()) ++dispatches;
}

void DecodeCommands::barrier() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(current, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void DecodeCommands::begin_head() {
    body_dispatches = dispatches;
    finish();
    start_recording(current = commands[1]);
    barrier();
}

void DecodeCommands::begin_batch() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(dev.device, &ai, &current), "prompt command buffer");
    batches.push_back(current);
    start_recording(current);
    barrier();
}

void DecodeCommands::finish() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(current, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(current), "vkEndCommandBuffer");
}

void DecodeCommands::run(bool logits) {
    submit(commands, logits ? 2 : 1);
}

void DecodeCommands::run_batch(unsigned layer) {
    submit(&batches.at(layer), 1);
}

void DecodeCommands::submit(const VkCommandBuffer *list, uint32_t count) {
    check(vkResetFences(dev.device, 1, &fence), "vkResetFences");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = count;
    si.pCommandBuffers = list;
    check(vkQueueSubmit(dev.queue, 1, &si, fence), "vkQueueSubmit");
    check(vkWaitForFences(dev.device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}
