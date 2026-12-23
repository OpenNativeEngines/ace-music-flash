#include <one/flash.hpp>
#include "device.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#ifdef _WIN32
#include <windows.h>
#endif

namespace one::flash {
namespace {

/// Compute every sum in FP32. ggml-vulkan clamps FP16 sums without an error, and cooperative matrices
/// returned wrong values on one driver. Integer products would round the inputs of quantized matrices to
/// 8 bits as well. ggml checks these variables for presence on first use.
/// Vectors decoded by cooperative matrices are listed because ggml enables that extension on its own.
void require_fp32() {
    if (std::getenv("ONE_FLASH_FAST_VULKAN")) return;
    for (const auto *name : {"GGML_VK_DISABLE_F16", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2",
                             "GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR",
                             "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT"}) {
#ifdef _WIN32
        const int status = _putenv_s(name, "1");
#else
        const int status = setenv(name, "1", 1);
#endif
        if (status != 0) throw DeviceUnavailable("Could not select FP32 sums for Vulkan.");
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

/// Compute a matrix product and an attention, whose shader needs more device features. The query matches
/// the first of two keys, so the attention returns that row.
void verify_compute(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({64 * 1024, nullptr, true}));
    auto *graph = ggml_new_graph_custom(ctx.get(), 16, false);
    auto *lhs = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto *rhs = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 1);
    auto *product = ggml_mul_mat(ctx.get(), lhs, rhs);
    auto *rows = ggml_cast(ctx.get(), lhs, GGML_TYPE_F16);
    auto *attention = ggml_flash_attn_ext(ctx.get(), rhs, rows, rows, nullptr, 1, 0, 0);
    ggml_build_forward_expand(graph, product);
    ggml_build_forward_expand(graph, attention);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer || !ggml_backend_supports_op(backend, product)) {
        throw DeviceUnavailable("Vulkan matrix multiplication is unavailable.");
    }
    if (!ggml_backend_supports_op(backend, attention)) {
        throw DeviceUnavailable("Vulkan attention is unavailable.");
    }
    constexpr std::array<float, 16> matrix{1, 2, 3, 4, 5, 6, 7, 8, -1, 2, -3, 4, -5, 6, -7, 8};
    constexpr std::array<float, 8> vector{2, -1, 3, 1, 1, 0, 0, 0};
    ggml_backend_tensor_set(lhs, matrix.data(), 0, sizeof(matrix));
    ggml_backend_tensor_set(rhs, vector.data(), 0, sizeof(vector));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw DeviceUnavailable("Vulkan dispatch failed.");
    }
    std::array<float, 2> result{};
    ggml_backend_tensor_get(product, result.data(), 0, sizeof(result));
    std::array<float, 8> row{};
    ggml_backend_tensor_get(attention, row.data(), 0, sizeof(row));
    const auto close = [](float x, float y) { return std::abs(x - y) < 0.001f; };
    if (result != std::array<float, 2>{18, -14} || !std::equal(row.begin(), row.end(), matrix.begin(), close)) {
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
