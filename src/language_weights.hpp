#pragma once

#include "tensors.hpp"
#include <ggml-cpp.h>
#include <map>

namespace one::flash {

/// Map the 24 stored Qwen layers into the patched runtime's shared-core layout.
class LanguageWeights {
public:
    explicit LanguageWeights(const std::filesystem::path &directory);
    void describe_types(gguf_context *metadata) const;
    void upload(ggml_tensor *tensor);

private:
    Tensors network;
    Tensors loop;
    std::map<std::string, std::string> matrices;
    std::map<std::string, std::string> vectors;
    Values loop_vector(const std::string &name, int width, int positions);
    void layer(int physical, int logical);
};

} // namespace one::flash
