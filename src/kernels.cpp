#include "kernels.hpp"

namespace one::flash {

/// Convert [out, time, frequency, in] into ggml convolution order.
ggml_tensor *convolution(Weights &w, const std::string &name) {
    const auto &s = w.tensors.shape(name);
    return w.add(name, GGML_TYPE_F16, {s.at(0), s.at(3), s.at(1), s.at(2)}, [s](Values x) {
        const auto area = s[1] * s[2];
        Values result(x.size());
        for (int out = 0; out < s[0]; ++out) {
            for (int in = 0; in < s[3]; ++in) {
                for (int p = 0; p < area; ++p) {
                    result[(out * s[3] + in) * area + p] = x[(out * area + p) * s[3] + in];
                }
            }
        }
        return result;
    });
}

namespace {

struct Axis {
    int stride;
    int taps() const { return stride == 1 ? 3 : 2; }
    int source(int slot, int tap) const { return slot + (taps() - 1 - tap) * stride; }
};

/// Pack a transposed convolution into phase channels. The graph interleaves them and crops half a stride.
Values phases(Values x, const Shape &s, Axis time, Axis freq) {
    Values result;
    result.reserve(x.size());
    for (int out = 0; out < s[0]; ++out) {
        for (int t = 0; t < time.stride; ++t) {
            for (int f = 0; f < freq.stride; ++f) {
                for (int in = 0; in < s[3]; ++in) {
                    for (int i = 0; i < time.taps(); ++i) {
                        const auto row = (out * s[1] + time.source(t, i)) * s[2];
                        for (int j = 0; j < freq.taps(); ++j) {
                            result.push_back(x[(row + freq.source(f, j)) * s[3] + in]);
                        }
                    }
                }
            }
        }
    }
    return result;
}

} // namespace

ggml_tensor *upsampling(Weights &w, const std::string &name, int time_stride, int freq_stride) {
    const auto &s = w.tensors.shape(name);
    const Axis time{time_stride}, freq{freq_stride};
    if (s.at(1) != time.taps() * time_stride || s.at(2) != freq.taps() * freq_stride) {
        throw std::runtime_error("Unexpected kernel size for " + name);
    }
    const Shape shape{s.at(0) * time_stride * freq_stride, s.at(3), time.taps(), freq.taps()};
    return w.add(name, GGML_TYPE_F16, shape, [=](Values x) { return phases(std::move(x), s, time, freq); });
}

} // namespace one::flash
