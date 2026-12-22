#pragma once

#include "tensors.hpp"
#include <ggml-cpp.h>

namespace one::flash {

/// Read one matrix in the compressed-tensors format pack-quantized and store it as ggml blocks.
/// Symmetric int8 becomes Q8_0 and asymmetric int4 becomes Q4_1. The stored integers stay unchanged.
class PackedMatrix {
public:
    /// Reject every layout other than row-wise groups of 32 values. The name excludes the suffix `_packed`.
    PackedMatrix(Tensors &file, std::string name);
    ggml_type type() const { return asymmetric ? GGML_TYPE_Q4_1 : GGML_TYPE_Q8_0; }
    std::int64_t rows() const { return height; }
    std::int64_t columns() const { return groups * group_size; }
    void upload(ggml_tensor *tensor) const;

private:
    static constexpr std::int64_t group_size = 32;
    void upload_int8(ggml_tensor *tensor) const;
    void upload_int4(ggml_tensor *tensor) const;

    Tensors &file;
    std::string name;
    bool asymmetric;
    std::int64_t height, groups;
};

} // namespace one::flash
