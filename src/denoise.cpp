#include "inference.hpp"
#include "graph.hpp"
#include "tower.hpp"
#include <dit-generate.h>

namespace one::flash {
namespace {

ggml_tensor *split_input(Weights &w, int start, int count) {
    const std::string name = "model.proj_in.weight";
    const auto &shape = w.tensors.shape(name);
    return w.add(name, GGML_TYPE_F16, {shape[0], count}, [=](Values data) {
        Values split(shape[0] * count);
        for (int i = 0; i < shape[0]; ++i) {
            std::copy_n(data.data() + i * shape[1] + start, count, split.data() + i * count);
        }
        return split;
    });
}

void projections(Weights &w, Dit &m) {
    const auto linear = [&](const std::string &key, ggml_tensor *&matrix, ggml_tensor *&bias) {
        matrix = w.matrix("model." + key + ".weight");
        bias = w.plain("model." + key + ".bias");
    };
    linear("target_proj", m.target_w, m.target_b);
    linear("src_proj", m.src_w, m.src_b);
    linear("prompt_proj", m.prompt_w, m.prompt_b);
    linear("lyric_proj", m.lyric_w, m.lyric_b);
    linear("flow_head", m.flow_w, m.flow_b);
    linear("t_embed.mlp.0", m.t0_w, m.t0_b);
    linear("t_embed.mlp.2", m.t2_w, m.t2_b);

    const int hidden = m.backbone.hidden;
    m.in_target = split_input(w, 0, hidden);
    m.in_static = split_input(w, hidden, 3 * hidden);
    m.in_b = w.plain("model.proj_in.bias");
    m.out_w = w.add("model.proj_out.weight", GGML_TYPE_F16, {hidden, hidden},
                    [hidden](Values x) { return transpose(std::move(x), hidden); });
    m.out_b = w.plain("model.proj_out.bias");
    m.mask_embed = w.plain("model.embeddings.mask_embed.weight");
    m.time_embed = w.plain("model.embeddings.time_embed.weight");
    m.music_embed = w.plain("model.embeddings.ace_music_token_embed.weight");
    m.music_proj = w.matrix("model.embeddings.ace_music_token_proj.weight");
    m.null_vocal = w.add("model.vocal_ref_encoder.null_token", GGML_TYPE_F32, {hidden});
}

} // namespace

Values denoise(const std::filesystem::path &directory, const Window &window, ggml_backend_t backend, GraphStats *stats) {
    Weights weights(directory);
    const auto codes = weights.tensors.shape("model.embeddings.ace_music_token_embed.weight").at(0);
    if (window.music_tokens.empty() || std::ranges::any_of(window.music_tokens, [codes](auto id) {
            return id < 0 || id >= codes;
        })) {
        throw std::invalid_argument("Music token outside the audio codebook");
    }
    Graph<Dit> graph(backend, 8192);
    auto &m = graph.model;
    m.backbone = load_tower(weights, "model");
    m.prompt = load_tower(weights, "prompt_encoder");
    m.lyric = load_tower(weights, "lyrics_encoder");
    projections(weights, m);
    const auto &t = m.backbone;
    m.zero_state = weights.zeros({1, t.delta_heads, t.delta_dim, t.delta_dim});
    weights.upload(backend);

    const auto silence = weights.tensors.read("silence_latents");
    m.silence = silence.data();
    m.silence_rows = static_cast<int>(silence.size() / 128);
    m.time_marks = static_cast<int>(m.time_embed->ne[1]);
    m.shift = weights.config.at("sampler").at("shift");
    m.graph_audio = -1;

    DitRequest request{};
    request.music_tokens = window.music_tokens;
    request.prompt = encode(weights, m, m.prompt, "prompt_encoder", window.prompt_ids);
    request.lyric = encode(weights, m, m.lyric, "lyrics_encoder", window.lyric_ids);
    request.noise = window.noise;
    request.seed = window.seed;
    request.steps = window.steps;
    request.sampler = window.sampler;
    request.full_context = true;
    auto latent = dit_generate(&m, request);
    if (stats) *stats = graph.stats(weights);
    return latent;
}

} // namespace one::flash
