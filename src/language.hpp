#pragma once

#include <filesystem>
#include <llama-cpp.h>

namespace one::flash {

llama_model_ptr load_language_model(const std::filesystem::path &directory, ggml_backend_dev_t device);

} // namespace one::flash
