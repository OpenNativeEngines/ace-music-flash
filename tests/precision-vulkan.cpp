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

ggml_tensor *input(ggml_context *ctx, std::vector<ggml_tensor *> &inputs, ggml_type type, int columns) {
    return inputs.emplace_back(ggml_new_tensor_2d(ctx, type, width, columns));
}

/// Fill each input with one value, run the operation and compare every result with the expected one.
template<class Build>
void verify(ggml_backend_t backend, const std::vector<float> &values, float expected, Build &&build) {
    ggml_context_ptr ctx(ggml_init({64 * 1024, nullptr, true}));
    std::vector<ggml_tensor *> inputs;
    auto *result = build(ctx.get(), inputs);
    auto *graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    require(bool(buffer), "Cannot allocate the test graph");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto count = ggml_nelements(inputs[i]);
        std::vector<float> data(count, values.at(i));
        std::vector<ggml_fp16_t> half(count, ggml_fp32_to_fp16(values.at(i)));
        const void *source = inputs[i]->type == GGML_TYPE_F16 ? static_cast<void *>(half.data()) : data.data();
        ggml_backend_tensor_set(inputs[i], source, 0, ggml_nbytes(inputs[i]));
    }
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "Test graph failed");
    std::vector<float> output(ggml_nelements(result));
    ggml_backend_tensor_get(result, output.data(), 0, ggml_nbytes(result));
    const auto close = [expected](float x) { return std::abs(x / expected - 1) < 0.001f; };
    require(std::ranges::all_of(output, close),
            std::string(ggml_op_name(result->op)) + " returned " + std::to_string(output.front()));
}

} // namespace

/// Both sums exceed 65504. FP16 accumulation returns wrong finite values.
int main() try {
    const auto backend = open_device("Vulkan0");
    verify(backend.get(), {40, 40}, width * 40 * 40, [](ggml_context *ctx, auto &inputs) {
        auto *weights = input(ctx, inputs, GGML_TYPE_F16, width);
        return ggml_mul_mat(ctx, weights, input(ctx, inputs, GGML_TYPE_F32, rows));
    });
    verify(backend.get(), {0, 0, 10000}, 10000, [](ggml_context *ctx, auto &inputs) {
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
