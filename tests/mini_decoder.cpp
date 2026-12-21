#include "fixture.hpp"
#include <array>

namespace test {

/// Route the first latent to opposite stereo channels using the decoder's projection path.
void make_decoder(const fs::path &directory) {
    Fixture f;
    const std::string base = "bottleneck_block.";
    f.add(base + "act.alpha", {128});
    f.add(base + "act.inverse_beta", {128});
    f.add(base + "conv1.weight", {8, 128});
    f.add(base + "conv1.bias", {8});
    f.add(base + "act2.alpha", {8});
    f.add(base + "act2.inverse_beta", {8});
    f.add(base + "conv2.weight", {8, 8});
    f.add(base + "conv2.bias", {8});
    Fixture::Values shortcut(8 * 128);
    shortcut[0] = 1;
    f.add(base + "shortcut.weight", {8, 128}, shortcut);
    f.add(base + "shortcut.bias", {8});

    constexpr std::array frequencies{8, 8, 16, 32, 64, 128, 512, 1024};
    constexpr std::array kernels{3, 4, 4, 4, 4, 8, 4, 4};
    for (int i = 0; i < 8; ++i) {
        const auto key = i == 0 ? "pre_split_block." : "decoder_stream." + std::to_string(i - 1) + ".";
        const int channels = i == 0 ? 2 : 1;
        const int time = i == 1 || i == 2 ? 4 : 3;
        f.add(key + "act.alpha", {frequencies[i]});
        f.add(key + "act.inverse_beta", {frequencies[i]});
        f.add(key + "conv1.weight", {channels, 3, 3, 1});
        f.add(key + "conv1.bias", {channels});
        f.add(key + "transposed_conv.weight", {channels, time, kernels[i], channels});
        f.add(key + "transposed_conv.bias", {channels});
        f.add(key + "projection.weight", {channels, 1}, i ? Fixture::Values{1} : Fixture::Values{1, -1});
        f.add(key + "projection.bias", {channels});
    }
    Fixture::Values output(2 * 7 * 7);
    output[24] = 1;
    f.add("output_conv.weight", {2, 7, 7, 1}, output);
    f.add("output_conv.bias", {2});
    f.save(directory, {{"latent_channels", 128}, {"width", 1}, {"chunk_frames", 96}, {"chunk_overlap", 8},
                       {"samples_per_latent", 1920}, {"fft_size", 4096}, {"hop_size", 480}});
}

} // namespace test
