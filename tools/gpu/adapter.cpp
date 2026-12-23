#include "adapter.hpp"
#ifndef ONE_TEST_CPU_ONLY
#include <ggml-vulkan/ggml-vulkan-types.h>
#include <array>
#include <bit>
#endif

namespace gpu {

/// Read the opened physical device from the pinned ggml backend. Visible indices can be remapped.
Adapter selected_adapter(ggml_backend_t backend) {
#ifdef ONE_TEST_CPU_ONLY
    return {0, 0, 0, "cpu"};
#else
    if (!ggml_backend_is_vk(backend)) return {0, 0, 0, "unknown"};
    const auto *context = static_cast<const ggml_backend_vk_context *>(backend->context);
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vkGetPhysicalDeviceProperties2(context->device->physical_device, &properties);
    const auto type = properties.properties.deviceType;
    if (type == VK_PHYSICAL_DEVICE_TYPE_CPU) return {0, 0, 0, "cpu"};
    if (type != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        return {0, 0, 0, "other"};
    }
    const auto kind = type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated_gpu" : "discrete_gpu";
    if (!id.deviceLUIDValid) return {0, 0, 0, kind};
    const auto [low, high] = std::bit_cast<std::array<std::uint32_t, 2>>(id.deviceLUID);
    return {high, low, id.deviceNodeMask, kind};
#endif
}

} // namespace gpu
