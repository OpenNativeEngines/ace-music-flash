#pragma once

#include "weights.hpp"

namespace one::flash {

ggml_tensor *convolution(Weights &weights, const std::string &name);
ggml_tensor *upsampling(Weights &weights, const std::string &name, int time_stride, int freq_stride);

} // namespace one::flash
