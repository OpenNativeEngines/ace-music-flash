#include "fixture.hpp"
#include <iomanip>
#include <sstream>

namespace test {
namespace {

using nlohmann::json;
constexpr int width = 64;
constexpr int first_music = 260;
constexpr int vocab_size = first_music + 32768;

void tokenizer(const fs::path &directory, bool music) {
    fs::create_directories(directory);
    json tokens = json::object();
    for (int c = 33; c <= 126; ++c) tokens[std::string(1, char(c))] = c;
    tokens["Ċ"] = 10;
    tokens["Ġ"] = 32;
    tokens["Hi"] = 127;
    json special = json::array();
    auto add = [&](int id, const std::string &text) {
        special.push_back({{"id", id}, {"special", id < first_music}, {"content", text}});
    };
    add(256, "<|endoftext|>");
    add(257, "<|im_start|>");
    add(258, "<|im_end|>");
    add(259, "<think>");
    for (int i = 0; music && i < 32768; ++i) {
        std::ostringstream name;
        name << "<|" << std::setfill('0') << std::setw(5) << i << "|>";
        add(first_music + i, name.str());
    }
    const json bpe{{"type", "BPE"}, {"vocab", tokens}, {"merges", json::array({"H i"})}};
    std::ofstream(directory / "tokenizer.json", std::ios::binary) << json{{"model", bpe}, {"added_tokens", special}};
}

/// Fill a matrix with zeros, apart from an optional one in the first column. Zero takes the stored value
/// of the zero point, 128 in eight bits.
void linear(Fixture &f, const std::string &name, int rows, int bits, int one = -1) {
    const auto weight = [one](int row, int column) { return row == one && column == 0; };
    if (bits == 32) {
        Fixture::Values values(rows * width);
        if (one >= 0) values[one * width] = 1;
        return f.add(name, {rows, width}, values);
    }
    const int zero = bits == 8 ? 128 : 5;
    f.pack(name, {rows, width}, bits, Fixture::Values(rows * width / 32, 1.0f),
           [=](int row, int column) { return zero + weight(row, column); }, [zero](int, int) { return zero; });
}

void layer(Fixture &f, int index, int bits) {
    const auto key = "model.language_model.layers." + std::to_string(index) + ".";
    f.add(key + "input_layernorm.weight", {width});
    f.add(key + "post_attention_layernorm.weight", {width});
    const bool last = index == 23;
    linear(f, key + "mlp.gate_proj.weight", width, bits, last ? 0 : -1);
    linear(f, key + "mlp.up_proj.weight", width, bits, last ? 0 : -1);
    linear(f, key + "mlp.down_proj.weight", width, bits, last ? 1 : -1);
    if (index % 4 == 3) {
        for (const std::string name : {"q", "k", "v", "o"}) {
            linear(f, key + "self_attn." + name + "_proj.weight", name == "q" ? width * 2 : width, bits);
        }
        f.add(key + "self_attn.q_norm.weight", {width});
        f.add(key + "self_attn.k_norm.weight", {width});
        return;
    }
    const auto prefix = key + "linear_attn.";
    linear(f, prefix + "in_proj_qkv.weight", 3 * width, bits);
    linear(f, prefix + "in_proj_z.weight", width, bits);
    linear(f, prefix + "in_proj_a.weight", 1, bits);
    linear(f, prefix + "in_proj_b.weight", 1, bits);
    linear(f, prefix + "out_proj.weight", width, bits);
    f.add(prefix + "conv1d.weight", {3 * width, 1, 4});
    for (const std::string name : {"dt_bias", "A_log"}) f.add(prefix + name, {1});
    f.add(prefix + "norm.weight", {width});
}

} // namespace

/// The loop writes the first component. The last feed-forward layer turns it into a larger second one,
/// so music token 2 wins. Without that layer, token 1 would win.
void make_lm(const fs::path &directory, int bits) {
    Fixture f;
    for (int i = 0; i < 24; ++i) layer(f, i, bits);
    Fixture::Values table(vocab_size * width);
    table[10 * width] = 1;
    table[(first_music + 1) * width] = 8;
    table[(first_music + 2) * width] = 1;
    table[(first_music + 2) * width + 1] = 8;
    f.add("model.language_model.embed_tokens.weight", {vocab_size, width}, table);
    f.add("model.language_model.norm.weight", {width});
    const json config{
        {"num_hidden_layers", 24}, {"hidden_size", width}, {"intermediate_size", width}, {"vocab_size", vocab_size},
        {"num_attention_heads", 1}, {"num_key_value_heads", 1}, {"head_dim", width}, {"rms_norm_eps", 1e-6},
        {"linear_num_value_heads", 1}, {"linear_num_key_heads", 1}, {"linear_key_head_dim", width},
        {"linear_value_head_dim", width}, {"linear_conv_kernel_dim", 4},
        {"rope_parameters", {{"rope_theta", 10000}, {"partial_rotary_factor", 0.5}, {"mrope_section", {6, 5, 5}}}}
    };
    f.save(directory, {{"text_config", config}}, "model.safetensors");
    tokenizer(directory, true);
    tokenizer(directory.parent_path() / "dit" / "tokenizer", false);
    Fixture loop;
    loop.add("dt_bias", {width});
    loop.add("log_a", {width});
    Fixture::Values projection(width * width);
    projection.front() = 32;
    loop.add("projection.weight", {width, width}, projection);
    loop.save(directory / "loop", {{"injection", "orthoinj"}, {"ortho_eps", 1e-6}});
}

} // namespace test
