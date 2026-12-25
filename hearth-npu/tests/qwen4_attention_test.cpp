// Optional Vulkan regression test. Works with a hardware ICD or Mesa lavapipe.
// The newest positions have the largest index scores. Zero Q vectors give a
// uniform softmax and a zero gate scales the expected average by exactly 1/2.
#include "vk_decode.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

static void verify(DecodeDevice device) {
    constexpr int capacity = 4096;
    DecodeCommands cmd(device);
    cmd.begin(HEARTH_VK_SHADER_PATH, 32u << 20);
    auto floats = [&](int n) { return cmd.allocate(n*sizeof(float)); };
    auto q = floats(9856), position = floats(1), index = floats(capacity*128);
    auto keys = floats(capacity*512), values = floats(capacity*512);
    auto ranking = floats(capacity), selected = floats(2048), scores = floats(16*2048);
    auto context = floats(4096);
    auto grid = cmd.allocate(sizeof(VkDispatchIndirectCommand), nullptr, false, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    auto data = [](auto b) {return static_cast<float *>(b.mapped);};
    std::fill_n(data(q), 9856, 0.0f);
    data(q)[9344] = 1.0f;
    std::fill_n(data(index), capacity*128, 0.0f);
    std::fill_n(data(keys), capacity*512, 0.0f);
    for (int i=0; i<capacity; ++i) {
        data(index)[128*i] = float(i);
        for (int j=0; j<512; ++j) data(values)[512*i+j] = float(i+j);
    }
    cmd.dispatch("qwen_index", {q, index, position, ranking}, {}, 0, 1, grid.handle);
    cmd.barrier();
    cmd.dispatch("qwen_select", {ranking, position, selected}, {}, 1);
    cmd.barrier();
    cmd.dispatch("qwen_scores", {q, keys, position, selected, scores}, {}, 128, 16);
    cmd.barrier();
    cmd.dispatch("qwen_context", {scores, position, values, selected, q, context}, {0}, 1, 16);
    cmd.barrier();
    cmd.dispatch("qwen_context", {scores, position, values, selected, q, context}, {1}, 16, 16);
    cmd.finish();
    for (int n : {1, 2048, 2049, 3587, capacity}) {
        data(position)[0] = float(n-1);
        *static_cast<VkDispatchIndirectCommand *>(grid.mapped) = {n>2048 ? unsigned(n+7)/8 : 1, 1, 1};
        cmd.run(false);
        float mean = (std::max(0, n-2048)+n-1)*0.5f;
        for (int i=0; i<4096; ++i) {
            int col = i%256+(i/2048)*256;
            float expected = (mean+col)*0.5f;
            if (!(std::abs(data(context)[i]-expected)<0.001f))
                throw std::runtime_error("incorrect attention at " + std::to_string(n) + " tokens");
        }
    }
    // Ties at the selection boundary must produce exactly 2048 distinct indices.
    std::fill_n(data(index), capacity*128, 0.0f);
    cmd.run(false);
    bool seen[capacity]{};
    auto *ids = static_cast<uint32_t *>(selected.mapped);
    for (int i=0; i<2048; ++i) {
        if (ids[i]>=capacity || seen[ids[i]]) throw std::runtime_error("invalid tied index");
        seen[ids[i]] = true;
    }
}

int main() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance{};
    if (vkCreateInstance(&ici, nullptr, &instance)!=VK_SUCCESS) return 1;
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());
    for (auto physical : devices) {
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        for (uint32_t i=0; i<count; ++i) {
            if (!(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            float priority = 1.0f;
            VkDeviceQueueCreateInfo qi{};
            qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qi.queueFamilyIndex = i;
            qi.queueCount = 1;
            qi.pQueuePriorities = &priority;
            VkDeviceCreateInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            di.queueCreateInfoCount = 1;
            di.pQueueCreateInfos = &qi;
            VkDevice device{};
            if (vkCreateDevice(physical, &di, nullptr, &device)!=VK_SUCCESS) continue;
            VkQueue queue{};
            vkGetDeviceQueue(device, i, 0, &queue);
            int rc = 0;
            try {
                verify({physical, device, queue, i});
                std::puts("Qwen4 dense and sparse attention passed");
            } catch (const std::exception &ex) {
                std::fprintf(stderr, "%s\n", ex.what());
                rc = 1;
            }
            vkDestroyDevice(device, nullptr);
            vkDestroyInstance(instance, nullptr);
            return rc;
        }
    }
    vkDestroyInstance(instance, nullptr);
    std::fputs("No Vulkan compute device\n", stderr);
    return 1;
}
