#include "vocabulary.hpp"
#include <fstream>
#include <nlohmann/json.hpp>

namespace one::flash {
namespace {

using nlohmann::json;

void strings(gguf_context *metadata, const char *key, const std::vector<std::string> &items) {
    std::vector<const char *> pointers;
    pointers.reserve(items.size());
    for (const auto &item : items) pointers.push_back(item.c_str());
    gguf_set_arr_str(metadata, key, pointers.data(), pointers.size());
}

void merge_rules(gguf_context *metadata, const json &entries) {
    std::vector<std::string> rules;
    rules.reserve(entries.size());
    for (const auto &entry : entries) {
        if (entry.is_string()) rules.push_back(entry.get<std::string>());
        else rules.push_back(entry.at(0).get<std::string>() + " " + entry.at(1).get<std::string>());
    }
    strings(metadata, "tokenizer.ggml.merges", rules);
}

} // namespace

gguf_context_ptr vocabulary(const std::filesystem::path &path, std::size_t padded_size) {
    const auto tokenizer = json::parse(std::ifstream(path, std::ios::binary));
    const auto &bpe = tokenizer.at("model");
    if (bpe.at("type") != "BPE") throw std::runtime_error("Flash requires a BPE tokenizer");
    gguf_context_ptr metadata(gguf_init_empty());
    auto *m = metadata.get();
    gguf_set_val_str(m, "general.architecture", "qwen35");
    gguf_set_val_str(m, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(m, "tokenizer.ggml.pre", "qwen35");
    gguf_set_val_bool(m, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(m, "tokenizer.ggml.add_eos_token", false);

    std::vector<std::string> tokens(padded_size);
    std::vector<std::int32_t> types(padded_size, LLAMA_TOKEN_TYPE_UNUSED);
    auto put = [&](std::size_t id, const std::string &token, llama_token_type type) {
        if (id >= 500000 || (padded_size && id >= padded_size)) throw std::runtime_error("Invalid vocabulary index");
        if (tokens.size() <= id) {
            tokens.resize(id + 1);
            types.resize(id + 1, LLAMA_TOKEN_TYPE_UNUSED);
        }
        tokens[id] = token;
        types[id] = type;
        if (token == "<|endoftext|>") {
            gguf_set_val_u32(m, "tokenizer.ggml.bos_token_id", static_cast<std::uint32_t>(id));
            gguf_set_val_u32(m, "tokenizer.ggml.padding_token_id", static_cast<std::uint32_t>(id));
        } else if (token == "<|im_end|>") {
            gguf_set_val_u32(m, "tokenizer.ggml.eos_token_id", static_cast<std::uint32_t>(id));
        }
    };
    for (const auto &[token, id] : bpe.at("vocab").items()) put(id, token, LLAMA_TOKEN_TYPE_NORMAL);
    for (const auto &entry : tokenizer.at("added_tokens")) {
        const auto type = entry.at("special").get<bool>() ? LLAMA_TOKEN_TYPE_CONTROL : LLAMA_TOKEN_TYPE_USER_DEFINED;
        put(entry.at("id"), entry.at("content"), type);
    }
    for (std::size_t id = 0; id < tokens.size(); ++id) {
        if (tokens[id].empty()) tokens[id] = "[PAD" + std::to_string(id) + "]";
    }
    strings(m, "tokenizer.ggml.tokens", tokens);
    gguf_set_arr_data(m, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    merge_rules(m, bpe.at("merges"));
    return metadata;
}

/// Pass an empty device list because llama otherwise enumerates GPUs even for vocabulary-only loads.
llama_model_ptr load_tokenizer(const std::filesystem::path &path) {
    auto metadata = vocabulary(path);
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    params.devices = devices;
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(metadata.get(), nullptr, nullptr, params));
    if (!model) throw std::runtime_error("Cannot initialize the text tokenizer");
    return model;
}

std::vector<llama_token> tokenize(const llama_model *model, const std::string &text) {
    const auto *vocab = llama_model_get_vocab(model);
    std::vector<llama_token> ids(text.size() + 1);
    const auto count = llama_tokenize(vocab, text.data(), static_cast<int>(text.size()), ids.data(),
                                      static_cast<int>(ids.size()), false, true);
    if (count < 1) throw std::runtime_error("Cannot tokenize Flash input");
    ids.resize(count);
    return ids;
}

} // namespace one::flash
