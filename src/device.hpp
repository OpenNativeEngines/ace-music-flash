#pragma once

#include <ggml-cpp.h>
#include <string>

namespace one::flash {

ggml_backend_ptr open_device(const std::string &name);

} // namespace one::flash
