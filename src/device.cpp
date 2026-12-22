#include <one/flash.hpp>
#include "device.hpp"
#include <array>
#include <cstdlib>
#ifdef _WIN32
#include <windows.h>
#endif

namespace one::flash {
namespace {

/// Compute every sum in FP32. ggml-vulkan clamps FP16 sums without an error, and cooperative matrices
/// returned wrong values on one driver. ggml checks these variables for presence on first use.
void require_fp32() {
    if (std::getenv("ONE_FLASH_FAST_VULKAN")) return;
    for (const auto *name : {"GGML_VK_DISABLE_F16", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2"}) {
#ifdef _WIN32
        _putenv_s(name, "1");
#else
        setenv(name, "1", 1);
#endif
    }
}

/// Resolve Vulkan only after loading the system loader. Discovery must also work on machines without a driver.
ggml_backend_dev_t adapter(const std::string &name) {
    if (!name.starts_with("Vulkan")) {
        throw DeviceUnavailable("Choose a Vulkan device, e.g. Vulkan0.");
    }
#ifdef ONE_TEST_CPU_ONLY
    throw DeviceUnavailable("The test-only build has no Vulkan backend.");
#else
#ifdef _WIN32
    static HMODULE loader = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!loader) {
        throw DeviceUnavailable("Install a graphics driver with a Vulkan loader.");
    }
#endif
    require_fp32();
    const auto device = ggml_backend_dev_by_name(name.c_str());
    if (!device || name != ggml_backend_dev_name(device)) {
        throw DeviceUnavailable("Requested Vulkan adapter not found. Check the index and graphics driver.");
    }
    return device;
#endif
}

void verify_compute(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({64 * 1024, nullptr, true}));
    auto *graph = ggml_new_graph_custom(ctx.get(), 16, false);
    auto *lhs = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto *rhs = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 1);
    auto *product = ggml_mul_mat(ctx.get(), lhs, rhs);
    ggml_build_forward_expand(graph, product);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer || !ggml_backend_supports_op(backend, product)) {
        throw DeviceUnavailable("Vulkan matrix multiplication is unavailable.");
    }
    constexpr std::array<float, 8> matrix{1, 2, 3, 4, -1, 2, -3, 4};
    constexpr std::array<float, 4> vector{2, -1, 3, 1};
    ggml_backend_tensor_set(lhs, matrix.data(), 0, sizeof(matrix));
    ggml_backend_tensor_set(rhs, vector.data(), 0, sizeof(vector));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw DeviceUnavailable("Vulkan dispatch failed.");
    }
    std::array<float, 2> result{};
    ggml_backend_tensor_get(product, result.data(), 0, sizeof(result));
    if (result != std::array<float, 2>{13, -9}) {
        throw DeviceUnavailable("The Vulkan compute check returned incorrect values.");
    }
}

} // namespace

ggml_backend_ptr open_device(const std::string &name) try {
    auto device = adapter(name);
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    if (!backend) {
        throw DeviceUnavailable("Could not initialize the requested Vulkan adapter.");
    }
    verify_compute(backend.get());
    return backend;
} catch (const std::exception &error) {
    throw DeviceUnavailable(error.what());
}

std::string check_device(const std::string &name) {
    const auto backend = open_device(name);
    return ggml_backend_dev_description(ggml_backend_get_device(backend.get()));
}

} // namespace one::flash
