#include "weights.hpp"
#include <algorithm>
#include <cmath>

namespace one::flash {

Values transpose(Values data, std::size_t columns) {
    const auto rows = data.size() / columns;
    Values result(data.size());
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < columns; ++col) {
            result[col * rows + row] = data[row * columns + col];
        }
    }
    return result;
}

std::vector<ggml_fp16_t> half_precision(const Values &data) {
    std::vector<ggml_fp16_t> result(data.size());
    ggml_fp32_to_fp16_row(data.data(), result.data(), data.size());
    return result;
}

Weights::Weights(const std::filesystem::path &dir)
    : tensors(dir / "weights.safetensors"),
      config(nlohmann::json::parse(std::ifstream(dir / "config.json"))),
      context(ggml_init({1400 * ggml_tensor_overhead() + 1024, nullptr, true})) {}

ggml_tensor *Weights::add(const std::string &name, ggml_type type, Shape shape, Transform transform) {
    if (shape.empty()) shape = tensors.shape(name);
    if (shape.empty()) shape = {1};
    std::ranges::reverse(shape);
    auto *tensor = ggml_new_tensor(context.get(), type, static_cast<int>(shape.size()), shape.data());
    ggml_set_name(tensor, name.c_str());
    pending.push_back({tensor, name, std::move(transform)});
    return tensor;
}

ggml_tensor *Weights::norm(const std::string &name) {
    return add(name, GGML_TYPE_F32, {}, [](Values values) {
        for (auto &value : values) value += 1;
        return values;
    });
}

ggml_tensor *Weights::zeros(const Shape &shape) {
    return add("", GGML_TYPE_F32, shape);
}

void Weights::upload(ggml_backend_t backend) {
    buffer.reset(ggml_backend_alloc_ctx_tensors(context.get(), backend));
    if (!buffer) throw std::runtime_error("Insufficient device memory for weights");
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto &[target, name, transform] : pending) {
        auto data = name.empty() ? Values(ggml_nelements(target)) : tensors.read(name);
        if (transform) data = transform(std::move(data));
        if (data.size() != std::size_t(ggml_nelements(target))) {
            throw std::runtime_error("Wrong converted shape for " + name);
        }
        if (target->type == GGML_TYPE_F16) {
            const auto half = half_precision(data);
            ggml_backend_tensor_set(target, half.data(), 0, ggml_nbytes(target));
        } else {
            ggml_backend_tensor_set(target, data.data(), 0, ggml_nbytes(target));
        }
    }
    pending.clear();
}

} // namespace one::flash
