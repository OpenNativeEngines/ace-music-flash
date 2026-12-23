#pragma once

#include <ggml-cpp.h>
#include <string>

namespace one::flash {

/// Open a Vulkan device with FP32 sums. Must precede any other use of the ggml device registry.
ggml_backend_ptr open_device(const std::string &name);

} // namespace one::flash
