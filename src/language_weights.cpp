#include "language_weights.hpp"
#include "packed_matrix.hpp"
#include "weights.hpp"
#include <dit-generate.h>
#include <numeric>

namespace one::flash {

LanguageWeights::LanguageWeights(const std::filesystem::path &dir)
    : network(dir / "model.safetensors"), loop(dir / "loop" / "weights.safetensors") {
    matrices["token_embd.weight"] = "model.language_model.embed_tokens.weight";
    matrices["output.weight"] = matrices.at("token_embd.weight");
    matrices["loop.projection"] = "projection.weight";
    vectors["output_norm.weight"] = "model.language_model.norm.weight";
    for (int i = 0; i < 24; ++i) layer(i, i < 16 ? i : i + 16);
}

void LanguageWeights::layer(int physical, int logical) {
    const auto src = "model.language_model.layers." + std::to_string(physical) + ".";
    const auto dst = "blk." + std::to_string(logical) + ".";
    vectors[dst + "attn_norm.weight"] = src + "input_layernorm.weight";
    vectors[dst + "post_attention_norm.weight"] = src + "post_attention_layernorm.weight";
    for (const std::string name : {"up", "down", "gate"}) {
        matrices[dst + "ffn_" + name + ".weight"] = src + "mlp." + name + "_proj.weight";
    }
    if (physical % 4 == 3) {
        for (const std::string name : {"q", "k", "v"}) {
            matrices[dst + "attn_" + name + ".weight"] = src + "self_attn." + name + "_proj.weight";
        }
        matrices[dst + "attn_output.weight"] = src + "self_attn.o_proj.weight";
        vectors[dst + "attn_q_norm.weight"] = src + "self_attn.q_norm.weight";
        vectors[dst + "attn_k_norm.weight"] = src + "self_attn.k_norm.weight";
        return;
    }
    const auto prefix = src + "linear_attn.";
    matrices[dst + "attn_qkv.weight"] = prefix + "in_proj_qkv.weight";
    matrices[dst + "attn_gate.weight"] = prefix + "in_proj_z.weight";
    matrices[dst + "ssm_beta.weight"] = prefix + "in_proj_b.weight";
    matrices[dst + "ssm_alpha.weight"] = prefix + "in_proj_a.weight";
    matrices[dst + "ssm_out.weight"] = prefix + "out_proj.weight";
    vectors[dst + "ssm_conv1d.weight"] = prefix + "conv1d.weight";
    vectors[dst + "ssm_a"] = prefix + "A_log";
    vectors[dst + "ssm_dt.bias"] = prefix + "dt_bias";
    vectors[dst + "ssm_norm.weight"] = prefix + "norm.weight";
}

void LanguageWeights::describe_types(gguf_context *metadata) {
    ggml_context_ptr ctx(ggml_init({(matrices.size() + 1) * ggml_tensor_overhead(), nullptr, true}));
    for (const auto &[name, source] : matrices) {
        ggml_tensor *tensor;
        if (network.contains(source + "_packed")) {
            const PackedMatrix matrix(network, source);
            tensor = ggml_new_tensor_2d(ctx.get(), matrix.type(), matrix.columns(), matrix.rows());
        } else {
            const auto &s = (name == "loop.projection" ? loop : network).shape(source);
            tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, s.at(1), s.at(0));
        }
        ggml_set_name(tensor, name.c_str());
        gguf_add_tensor(metadata, tensor);
    }
}

Values LanguageWeights::loop_vector(const std::string &name, int width, int positions) {
    if (name == "loop.initial_state") {
        auto initial = dit_seeded_noise(positions * width / 128, 42);
        const float scale = 1.0f / std::sqrt(static_cast<float>(width));
        for (auto &value : initial) value *= scale;
        return initial;
    }
    const auto biases = loop.read("dt_bias");
    const auto rates = loop.read("log_a");
    Values result(width);
    for (int i = 0; i < width; ++i) {
        const double step = std::log1p(std::exp(double(biases.at(i))));
        result[i] = static_cast<float>(name == "loop.scale" ? step : std::exp(-step * std::exp(double(rates.at(i)))));
    }
    return result;
}

void LanguageWeights::upload(ggml_tensor *tensor) {
    const std::string name = ggml_get_name(tensor);
    const auto count = static_cast<std::size_t>(ggml_nelements(tensor));
    if (ggml_is_quantized(tensor->type)) {
        PackedMatrix(network, matrices.at(name)).upload(tensor);
        return;
    }
    if (tensor->type == GGML_TYPE_F16) {
        auto &file = name == "loop.projection" ? loop : network;
        const auto &source = matrices.at(name);
        const auto &shape = file.shape(source);
        if (shape[0] != tensor->ne[1] || shape[1] != tensor->ne[0]) {
            throw std::runtime_error("Mismatched language weight " + name);
        }
        constexpr std::size_t block = 1024 * 1024;
        for (std::size_t offset = 0; offset < count; offset += block) {
            const auto part = half_precision(file.block(source, offset, std::min(block, count - offset)));
            ggml_backend_tensor_set(tensor, part.data(), offset * sizeof(ggml_fp16_t), part.size() * sizeof(ggml_fp16_t));
        }
        return;
    }
    Values values;
    if (name.starts_with("loop.")) {
        values = loop_vector(name, static_cast<int>(tensor->ne[0]), static_cast<int>(tensor->ne[1]));
    } else if (vectors.contains(name)) {
        const auto &source = vectors.at(name);
        values = network.read(source);
        if (source.ends_with("A_log")) {
            for (auto &value : values) value = -std::exp(value);
        } else if (source.ends_with("norm.weight") && !source.ends_with("linear_attn.norm.weight")) {
            for (auto &value : values) value += 1;
        }
    } else if (name.ends_with(".scale") || name.ends_with("_scale")) {
        values.resize(count, 1.0f);
    } else if (name.starts_with("cls.output.") || name.ends_with("_q.bias") ||
               name.ends_with("_k.bias") || name.ends_with("_v.bias")) {
        values.resize(count);
    } else {
        throw std::runtime_error("Unexpected language weight " + name);
    }
    if (values.size() != count) throw std::runtime_error("Mismatched language vector " + name);
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

} // namespace one::flash
