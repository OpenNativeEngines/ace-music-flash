#pragma once

#include <ggml-backend.h>
#include <cstdint>
#include <string_view>

namespace gpu {

struct Adapter {
    std::uint32_t high, low, node_mask;
    std::string_view type;
};

Adapter selected_adapter(ggml_backend_t backend);

} // namespace gpu
