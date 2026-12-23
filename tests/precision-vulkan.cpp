#include "device.hpp"
#include "test.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

using namespace one::flash;
using namespace test;

namespace {

constexpr int width = 64;
constexpr int rows = 16;
constexpr int keys = 512;

using Fill = float (*)(int column);

ggml_tensor *input(ggml_context *ctx, std::vector<ggml_tensor *> &inputs, ggml_type type, int columns) {
    return inputs.emplace_back(ggml_new_tensor_2d(ctx, type, width, columns));
}

/// Fill the columns of each input, run the operation and compare every result with the expected one.
template<class Build>
void verify(ggml_backend_t backend, const std::vector<Fill> &fills, float expected, Build &&build) {
    ggml_context_ptr ctx(ggml_init({64 * 1024, nullptr, true}));
    std::vector<ggml_tensor *> inputs;
    auto *result = build(ctx.get(), inputs);
    auto *graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    require(bool(buffer), "Cannot allocate the test graph");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        std::vector<float> data(ggml_nelements(inputs[i]));
        for (std::size_t j = 0; j < data.size(); ++j) data[j] = fills.at(i)(static_cast<int>(j % width));
        std::vector<std::uint8_t> stored(ggml_nbytes(inputs[i]));
        ggml_quantize_chunk(inputs[i]->type, data.data(), stored.data(), 0, inputs[i]->ne[1], width, nullptr);
        ggml_backend_tensor_set(inputs[i], stored.data(), 0, stored.size());
    }
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "Test graph failed");
    std::vector<float> output(ggml_nelements(result));
    ggml_backend_tensor_get(result, output.data(), 0, ggml_nbytes(result));
    const auto close = [expected](float x) { return std::abs(x / expected - 1) < 0.001f; };
    require(std::ranges::all_of(output, close),
            std::string(ggml_op_name(result->op)) + " returned " + std::to_string(output.front()));
}

/// Vectors, small batches and larger ones use different shaders.
void verify_product(ggml_backend_t backend, ggml_type type, Fill weight, Fill value, float expected) {
    for (const int count : {1, 2, rows}) {
        verify(backend, {weight, value}, expected, [=](ggml_context *ctx, auto &inputs) {
            auto *weights = input(ctx, inputs, type, width);
            return ggml_mul_mat(ctx, weights, input(ctx, inputs, GGML_TYPE_F32, count));
        });
    }
}

/// The first sum exceeds 65504, where FP16 accumulation returns wrong finite values. The second one loses
/// its small inputs if they are rounded to 8 bits. The third one needs a subnormal FP16 scale in Q8_0.
void verify_products(ggml_backend_t backend) {
    const Fill large = [](int) { return 40.0f; };
    const Fill mask = [](int column) { return column % 32 ? 1.0f : 0.0f; };
    const Fill outlier = [](int column) { return column % 32 ? 1.0f : 1000.0f; };
    const Fill tiny = [](int) { return 127 * 0x1p-15f; };
    const Fill huge = [](int) { return 0x1p15f; };
    for (const auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_1}) {
        verify_product(backend, type, large, large, width * 40 * 40);
        verify_product(backend, type, mask, outlier, width - 2);
        verify_product(backend, type, tiny, huge, width * 127);
    }
}

} // namespace

/// FP16 accumulation also returns wrong finite values for the attention.
int main() try {
    const auto backend = open_device("Vulkan0");
    verify_products(backend.get());
    const Fill zero = [](int) { return 0.0f; };
    verify(backend.get(), {zero, zero, [](int) { return 10000.0f; }}, 10000, [](ggml_context *ctx, auto &inputs) {
        auto *query = input(ctx, inputs, GGML_TYPE_F32, rows);
        auto *key = input(ctx, inputs, GGML_TYPE_F16, keys);
        auto *value = input(ctx, inputs, GGML_TYPE_F16, keys);
        auto *attention = ggml_flash_attn_ext(ctx, query, key, value, nullptr, 1, 0, 0);
        ggml_prec_set_acc(attention, GGML_PREC_F32);
        return attention;
    });
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
