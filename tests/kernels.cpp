#include "fixture.hpp"
#include "kernels.hpp"
#include <ggml-cpu.h>

using namespace one::flash;
using namespace test;

/// Trace every original tap into the packed tensor, using distinct values for each channel and phase.
void check_layout(ggml_backend_t backend, int time, int frequency, bool transpose) {
    const int rows = time == 1 ? 3 : time * 2;
    const int columns = frequency == 1 ? 3 : frequency * 2;
    Values input(2 * rows * columns * 3);
    std::iota(input.begin(), input.end(), 1.0f);
    Directory dir("kernel");
    Fixture fixture;
    fixture.add("weight", {2, rows, columns, 3}, input);
    fixture.save(dir.root, {});
    Weights weights(dir.root);
    const auto *tensor = transpose ? upsampling(weights, "weight", time, frequency)
                                   : convolution(weights, "weight");
    weights.upload(backend);
    const int height = rows / time;
    const int width = columns / frequency;
    require(tensor->ne[0] == width && tensor->ne[1] == height && tensor->ne[2] == 3 &&
            tensor->ne[3] == 2 * time * frequency, "Incorrect packed kernel dimensions");
    std::vector<ggml_fp16_t> packed(input.size());
    ggml_backend_tensor_get(tensor, packed.data(), 0, ggml_nbytes(tensor));

    for (int index = 0; index < static_cast<int>(input.size()); ++index) {
        const int in = index % 3;
        const int f = index / 3 % columns;
        const int t = index / 3 / columns % rows;
        const int out = index / 3 / columns / rows;
        const int phase = (out * time + t % time) * frequency + f % frequency;
        const int row = transpose ? height - 1 - t / time : t;
        const int col = transpose ? width - 1 - f / frequency : f;
        const int slot = ((phase * 3 + in) * height + row) * width + col;
        require(ggml_fp16_to_fp32(packed[slot]) == input[index], "Unexpected decoder kernel order");
    }
}

int main() try {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    check_layout(backend.get(), 1, 1, false);
    check_layout(backend.get(), 1, 1, true);
    check_layout(backend.get(), 2, 2, true);
    check_layout(backend.get(), 1, 2, true);
    check_layout(backend.get(), 1, 4, true);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
