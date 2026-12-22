#include "fixture.hpp"
#include <limits>

namespace test {
namespace {

using nlohmann::json;
constexpr int width = 64;

json tower(Fixture &f, const std::string &base, bool audio) {
    const int count = audio ? 24 : 1;
    for (int i = 0; i < count; ++i) {
        const auto key = base + ".transformer.layers." + std::to_string(i) + ".";
        f.add(key + "input_layernorm.weight", {width});
        f.add(key + "post_attention_layernorm.weight", {width});
        for (const std::string name : {"gate", "up", "down"}) {
            Fixture::Values matrix(width * width);
            if (base == "lyrics_encoder") matrix[0] = name == "down" ? 400 : 2;
            if (base == "lyrics_encoder" && name == "down") matrix[width] = 200;
            f.add(key + "mlp." + name + "_proj.weight", {width, width}, matrix);
        }
        if (i >= 18) {
            Fixture::Values values(16 * width);
            for (int row = 0; row < 16; ++row) values[row * width + 1] = 1;
            f.add(key + "refiner_key", {16, width});
            f.add(key + "refiner_value", {16, width}, values);
            f.add(key + "refiner_scale", {}, {0.125f});
        }
        if (!audio || i % 4 == 3) {
            for (const std::string name : {"q", "k", "v", "o"}) {
                f.add(key + "self_attn." + name + "_proj.weight", {name == "q" ? 2 * width : width, width});
            }
            f.add(key + "self_attn.q_norm.weight", {width});
            f.add(key + "self_attn.k_norm.weight", {width});
        } else {
            const auto gdn = key + "linear_attn.";
            f.add(gdn + "in_proj_qkv.weight", {3 * width, width});
            f.add(gdn + "in_proj_z.weight", {width, width});
            f.add(gdn + "in_proj_a.weight", {1, width});
            f.add(gdn + "in_proj_b.weight", {1, width});
            f.add(gdn + "out_proj.weight", {width, width});
            f.add(gdn + "conv1d.weight", {3 * width, 1, 4});
            f.add(gdn + "dt_bias", {1});
            f.add(gdn + "A_log", {1});
            f.add(gdn + "norm.weight", {width});
        }
    }
    f.add(base + (audio ? ".final_norm.weight" : ".norm.weight"), {width});
    if (!audio) {
        Fixture::Values embeddings(260 * width);
        if (base == "lyrics_encoder") {
            embeddings[loud_lyric * width] = 1;
            embeddings[259 * width] = std::numeric_limits<float>::quiet_NaN();
        }
        f.add(base + ".embed_tokens.weight", {260, width}, embeddings);
    }
    return {{"num_hidden_layers", count}, {"hidden_size", width}, {"num_attention_heads", 1},
            {"num_key_value_heads", 1}, {"head_dim", width}, {"linear_num_value_heads", 1},
            {"linear_key_head_dim", width}, {"linear_conv_kernel_dim", 4}, {"rms_norm_eps", 1e-6},
            {"rope_parameters", {{"rope_theta", 10000}, {"partial_rotary_factor", 0.5}}}};
}

} // namespace

void make_dit(const fs::path &dir) {
    Fixture f;
    const auto backbone = tower(f, "model", true);
    const auto text = tower(f, "prompt_encoder", false);
    tower(f, "lyrics_encoder", false);
    for (const std::string name : {"target_proj", "src_proj", "prompt_proj", "lyric_proj", "t_embed.mlp.0", "t_embed.mlp.2"}) {
        const auto input = name == "target_proj" || name == "src_proj" ? 128 : width;
        f.add("model." + name + ".weight", {width, input});
        f.add("model." + name + ".bias", {width});
    }
    f.add("model.embeddings.mask_embed.weight", {2, width});
    f.add("model.embeddings.time_embed.weight", {160, width});
    f.add("model.vocal_ref_encoder.null_token", {1, 1, width});
    f.add("silence_latents", {1, 2, 128});
    f.add("model.proj_in.weight", {width, 4 * width, 1});
    f.add("model.proj_in.bias", {width});

    Fixture::Values table(32768 * width);
    for (int id = 0; id < 32768; ++id) table[id * width] = id % 2 ? -1 : 1;
    f.add("model.embeddings.ace_music_token_embed.weight", {32768, width}, table);
    Fixture::Values projection(width * width);
    projection[0] = 1;
    f.add("model.embeddings.ace_music_token_proj.weight", {width, width}, projection);
    projection[0] = 0;
    projection[1] = 1;
    f.add("model.proj_out.weight", {width, width, 1}, projection);
    f.add("model.proj_out.bias", {width});
    Fixture::Values head(128 * width);
    head[1] = 0.125f;
    f.add("model.flow_head.weight", {128, width}, head);
    f.add("model.flow_head.bias", {128});
    f.save(dir, {{"tower", backbone}, {"text_tower", text}, {"sampler", {{"shift", 1.0}}}});
}

} // namespace test
