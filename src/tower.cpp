#include "tower.hpp"
#include <cmath>
#include <numeric>

namespace one::flash {
namespace {

void attention(Weights &w, DitLayer &layer, const std::string &name) {
    layer.q = w.matrix(name + "q_proj.weight");
    layer.k = w.matrix(name + "k_proj.weight");
    layer.v = w.matrix(name + "v_proj.weight");
    layer.o = w.matrix(name + "o_proj.weight");
    layer.q_norm = w.norm(name + "q_norm.weight");
    layer.k_norm = w.norm(name + "k_norm.weight");
}

void recurrent(Weights &w, DitLayer &layer, const std::string &name) {
    layer.qkv = w.matrix(name + "in_proj_qkv.weight");
    layer.z = w.matrix(name + "in_proj_z.weight");
    layer.a = w.matrix(name + "in_proj_a.weight");
    layer.b = w.matrix(name + "in_proj_b.weight");
    layer.out = w.matrix(name + "out_proj.weight");
    const auto &shape = w.tensors.shape(name + "conv1d.weight");
    layer.conv = w.add(name + "conv1d.weight", GGML_TYPE_F32, {shape.at(2), shape.at(0)},
                       [taps = shape.at(2)](Values x) { return transpose(std::move(x), taps); });
    layer.dt_bias = w.plain(name + "dt_bias");
    layer.decay = w.add(name + "A_log", GGML_TYPE_F32, {}, [](Values values) {
        for (auto &value : values) value = -std::exp(value);
        return values;
    });
    layer.gdn_norm = w.plain(name + "norm.weight");
}

/// Lay out each of the 16 refiner rows contiguously within its attention head.
ggml_tensor *refiner(Weights &w, const std::string &name, int width, int dim) {
    const int heads = width / dim;
    if (w.tensors.shape(name) != Shape{16, width}) throw std::runtime_error("Invalid refiner " + name);
    return w.add(name, GGML_TYPE_F16, {heads, 16, dim}, [=](Values data) {
        Values packed(data.size());
        for (int h = 0; h < heads; ++h) {
            for (int i = 0; i < 16; ++i) {
                std::copy_n(data.data() + i * width + h * dim, dim, packed.data() + (h * 16 + i) * dim);
            }
        }
        return packed;
    });
}

} // namespace

DitTower load_tower(Weights &w, const std::string &base) {
    const bool audio = base == "model";
    const auto &config = w.config.at(audio ? "tower" : "text_tower");
    const auto &rope = config.at("rope_parameters");
    DitTower tower{};
    tower.hidden = config.at("hidden_size");
    tower.heads = config.at("num_attention_heads");
    tower.kv_heads = config.at("num_key_value_heads");
    tower.head_dim = config.at("head_dim");
    tower.rope_dims = static_cast<int>(tower.head_dim * rope.at("partial_rotary_factor").get<double>());
    tower.rope_theta = rope.at("rope_theta");
    tower.eps = config.at("rms_norm_eps");
    tower.delta_heads = config.at("linear_num_value_heads");
    tower.delta_dim = config.at("linear_key_head_dim");
    tower.taps = config.at("linear_conv_kernel_dim");
    tower.layers.resize(config.at("num_hidden_layers").get<std::size_t>());
    for (std::size_t i = 0; i < tower.layers.size(); ++i) {
        auto &layer = tower.layers[i];
        const auto key = base + ".transformer.layers." + std::to_string(i) + ".";
        layer.norm1 = w.norm(key + "input_layernorm.weight");
        layer.norm2 = w.norm(key + "post_attention_layernorm.weight");
        layer.gate = w.matrix(key + "mlp.gate_proj.weight");
        layer.up = w.matrix(key + "mlp.up_proj.weight");
        layer.down = w.matrix(key + "mlp.down_proj.weight");
        if (w.tensors.contains(key + "self_attn.q_proj.weight")) {
            attention(w, layer, key + "self_attn.");
        } else {
            recurrent(w, layer, key + "linear_attn.");
        }
        if (audio && i >= 18 && i < 24) {
            const int dim = layer.q ? tower.head_dim : tower.delta_dim;
            layer.refiner_key = refiner(w, key + "refiner_key", tower.hidden, dim);
            layer.refiner_value = refiner(w, key + "refiner_value", tower.hidden, dim);
            layer.refiner_scale = w.plain(key + "refiner_scale");
        }
    }
    tower.norm = w.norm(base + (audio ? ".final_norm.weight" : ".norm.weight"));
    return tower;
}

Values encode(Weights &w, Dit &model, const DitTower &tower, const std::string &base,
              const std::vector<std::int32_t> &ids) {
    std::vector<ggml_fp16_t> rows;
    rows.reserve(ids.size() * tower.hidden);
    for (const auto id : ids) {
        const auto row = half_precision(w.tensors.row(base + ".embed_tokens.weight", id));
        if (row.size() != std::size_t(tower.hidden)) throw std::runtime_error("Invalid embedding size");
        rows.insert(rows.end(), row.begin(), row.end());
    }
    std::vector<std::int32_t> indices(ids.size());
    std::iota(indices.begin(), indices.end(), 0);
    return dit_encode_text(&model, tower, rows.data(), indices.data(), static_cast<int>(indices.size()));
}

} // namespace one::flash
