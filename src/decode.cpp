#include "inference.hpp"
#include "graph.hpp"
#include "kernels.hpp"
#include <audio-decoder.h>

namespace one::flash {
namespace {

void bottleneck(Weights &w, AudioDecoder &m) {
    const std::string base = "bottleneck_block.";
    m.act_alpha = w.plain(base + "act.alpha");
    m.act_inverse_beta = w.plain(base + "act.inverse_beta");
    m.act2_alpha = w.plain(base + "act2.alpha");
    m.act2_inverse_beta = w.plain(base + "act2.inverse_beta");
    m.conv1_w = w.matrix(base + "conv1.weight");
    m.conv1_b = w.plain(base + "conv1.bias");
    m.conv2_w = w.matrix(base + "conv2.weight");
    m.conv2_b = w.plain(base + "conv2.bias");
    m.shortcut_w = w.matrix(base + "shortcut.weight");
    m.shortcut_b = w.plain(base + "shortcut.bias");
}

AudioDecoderBlock block(Weights &w, int i) {
    const auto key = i == 0 ? "pre_split_block." : "decoder_stream." + std::to_string(i - 1) + ".";
    AudioDecoderBlock b{};
    b.stride_time = AUDIO_DECODER_STRIDES[i][0];
    b.stride_freq = AUDIO_DECODER_STRIDES[i][1];
    b.alpha = w.plain(key + "act.alpha");
    b.inverse_beta = w.plain(key + "act.inverse_beta");
    b.conv1_w = convolution(w, key + "conv1.weight");
    b.conv1_b = w.plain(key + "conv1.bias");
    b.upsample_w = upsampling(w, key + "transposed_conv.weight", b.stride_time, b.stride_freq);
    const auto &shape = w.tensors.shape(key + "projection.weight");
    b.shortcut_w = w.add(key + "projection.weight", GGML_TYPE_F16, {shape.at(0), shape.at(1), 1, 1});
    b.bias = w.add(key + "projection.bias", GGML_TYPE_F32, {}, [&w, key](Values bias) {
        const auto other = w.tensors.read(key + "transposed_conv.bias");
        if (bias.size() != other.size()) throw std::runtime_error("Inconsistent decoder bias");
        std::transform(bias.begin(), bias.end(), other.begin(), bias.begin(), std::plus<>());
        return bias;
    });
    return b;
}

} // namespace

Values decode(const std::filesystem::path &directory, const Values &latent, ggml_backend_t backend, GraphStats *stats) {
    Weights w(directory);
    Graph<AudioDecoder> graph(backend, 4096);
    auto &m = graph.model;
    m.latent_channels = w.config.at("latent_channels");
    m.width = w.config.at("width");
    m.chunk = w.config.at("chunk_frames");
    m.overlap = w.config.at("chunk_overlap");
    m.samples_per_latent = w.config.at("samples_per_latent");
    m.istft = istft_new(w.config.at("fft_size"), w.config.at("hop_size"));
    bottleneck(w, m);
    for (int i = 0; i < 8; ++i) m.block[i] = block(w, i);
    m.output_w = convolution(w, "output_conv.weight");
    m.output_b = w.plain("output_conv.bias");
    w.upload(backend);

    const auto frames = static_cast<int>(latent.size() / m.latent_channels);
    auto pcm = audio_decoder_decode(&m, latent.data(), frames, 0, false);
    if (stats) *stats = graph.stats(w);
    return pcm;
}

} // namespace one::flash
