#pragma once

#include <one/flash.hpp>
#include "request.hpp"

namespace one::flash {

/// Validate both formatted tokenizer inputs without loading weights or running inference.
void check_inputs(Request &request, const std::filesystem::path &root);
void condition(Request &request, const std::filesystem::path &root, ggml_backend_dev_t device);
nlohmann::json render(const Generation &generation, Request &request, ggml_backend_t backend);

} // namespace one::flash
