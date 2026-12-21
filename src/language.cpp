#include "language.hpp"
#include "language_weights.hpp"
#include "vocabulary.hpp"
#include <nlohmann/json.hpp>

namespace one::flash {
namespace {

using nlohmann::json;

void set_architecture(gguf_context *m, const json &config, const json &loop) {
    if (config.at("num_hidden_layers") != 24 || loop.at("injection") != "orthoinj") {
        throw std::runtime_error("Expected a 24-layer Flash checkpoint with orthogonal loop injection");
    }
    const auto &rope = config.contains("rope_parameters") ? config.at("rope_parameters") : config.at("rope_scaling");
    const auto head = config.at("head_dim").get<std::uint32_t>();
    const auto inner = config.at("linear_value_head_dim").get<unsigned>() * config.at("linear_num_value_heads").get<unsigned>();
    const auto rotary = static_cast<std::uint32_t>(head * rope.value("partial_rotary_factor", 0.25));
    auto sections = rope.value("mrope_section", std::vector<std::int32_t>{11, 11, 10});
    sections.resize(4);
    gguf_set_val_u32(m, "qwen35.context_length", 24576);
    gguf_set_val_u32(m, "qwen35.block_count", 40);
    gguf_set_val_u32(m, "qwen35.embedding_length", config.at("hidden_size"));
    gguf_set_val_u32(m, "qwen35.feed_forward_length", config.at("intermediate_size"));
    gguf_set_val_u32(m, "qwen35.attention.head_count", config.at("num_attention_heads"));
    gguf_set_val_u32(m, "qwen35.attention.head_count_kv", config.at("num_key_value_heads"));
    gguf_set_val_u32(m, "qwen35.attention.key_length", head);
    gguf_set_val_u32(m, "qwen35.attention.value_length", head);
    gguf_set_val_f32(m, "qwen35.attention.layer_norm_rms_epsilon", config.at("rms_norm_eps"));
    gguf_set_val_u32(m, "qwen35.full_attention_interval", 4);
    gguf_set_val_u32(m, "qwen35.ssm.conv_kernel", config.at("linear_conv_kernel_dim"));
    gguf_set_val_u32(m, "qwen35.ssm.state_size", config.at("linear_key_head_dim"));
    gguf_set_val_u32(m, "qwen35.ssm.group_count", config.at("linear_num_key_heads"));
    gguf_set_val_u32(m, "qwen35.ssm.time_step_rank", config.at("linear_num_value_heads"));
    gguf_set_val_u32(m, "qwen35.ssm.inner_size", inner);
    gguf_set_val_f32(m, "qwen35.rope.freq_base", rope.value("rope_theta", config.value("rope_theta", 10000000.f)));
    gguf_set_val_u32(m, "qwen35.rope.dimension_count", rotary);
    gguf_set_arr_data(m, "qwen35.rope.dimension_sections", GGUF_TYPE_INT32, sections.data(), sections.size());
    gguf_set_val_u32(m, "qwen35.loop.start", 8);
    gguf_set_val_u32(m, "qwen35.loop.length", 8);
    gguf_set_val_u32(m, "qwen35.loop.depth", 3);
    gguf_set_val_f32(m, "qwen35.loop.ortho_epsilon", loop.at("ortho_eps"));
}

} // namespace

llama_model_ptr load_language_model(const std::filesystem::path &dir, ggml_backend_dev_t device) {
    const auto config = json::parse(std::ifstream(dir / "config.json"));
    const auto loop = json::parse(std::ifstream(dir / "loop" / "config.json"));
    const auto &text = config.contains("text_config") ? config.at("text_config") : config;
    auto metadata = vocabulary(dir / "tokenizer.json", text.at("vocab_size"));
    set_architecture(metadata.get(), text, loop);
    LanguageWeights weights(dir);
    weights.describe_types(metadata.get());

    const bool cpu = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
    ggml_backend_dev_t devices[] = {cpu ? nullptr : device, nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = cpu ? 0 : 41;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    const auto upload = [](ggml_tensor *target, void *source) {
        static_cast<LanguageWeights *>(source)->upload(target);
    };
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), upload, &weights, params));
    if (!model) throw std::runtime_error("Cannot initialize the looped Flash language model");
    return model;
}

} // namespace one::flash
