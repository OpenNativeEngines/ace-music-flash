#pragma once

#include <filesystem>
#include <ggml-cpp.h>
#include <llama-cpp.h>
#include <vector>

namespace one::flash {

gguf_context_ptr vocabulary(const std::filesystem::path &path, std::size_t padded_size = 0);
llama_model_ptr load_tokenizer(const std::filesystem::path &path);
std::vector<llama_token> tokenize(const llama_model *model, const std::string &text);

} // namespace one::flash
