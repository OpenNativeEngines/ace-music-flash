#pragma once

#include "tensors.hpp"
#include <functional>
#include <ggml-cpp.h>
#include <nlohmann/json.hpp>

namespace one::flash {

using Transform = std::function<Values(Values)>;

/// Allocate the graph's weight buffers once, then convert and upload one entry at a time.
class Weights {
public:
    explicit Weights(const std::filesystem::path &directory);
    ggml_tensor *add(const std::string &name, ggml_type type, Shape shape = {}, Transform transform = {});
    ggml_tensor *matrix(const std::string &name) { return add(name, GGML_TYPE_F16); }
    ggml_tensor *plain(const std::string &name) { return add(name, GGML_TYPE_F32); }
    ggml_tensor *norm(const std::string &name);
    ggml_tensor *zeros(const Shape &shape);
    void upload(ggml_backend_t backend);
    std::size_t bytes() const { return ggml_backend_buffer_get_size(buffer.get()); }

    Tensors tensors;
    const nlohmann::json config;

private:
    struct Upload {
        ggml_tensor *target;
        std::string name;
        Transform transform;
    };

    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    std::vector<Upload> pending;
};

Values transpose(Values data, std::size_t columns);
std::vector<ggml_fp16_t> half_precision(const Values &data);

} // namespace one::flash
