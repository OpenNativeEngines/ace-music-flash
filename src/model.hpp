#pragma once

#include <one/flash.hpp>
#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace one::flash {

inline constexpr auto revision = "24af681c6be59f85cca8213a898de2e0b854ea04";

class ModelError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class ModelMissing : public ModelError {
public:
    using ModelError::ModelError;
};

/// Official folders in the order of LanguageModel.
inline constexpr std::array<std::string_view, 3> language_models{"lm", "lm-int8", "lm-int4"};

inline std::string folder(LanguageModel model) {
    return std::string(language_models.at(static_cast<std::size_t>(model)));
}

struct ModelFile {
    std::string path;
    std::uint64_t size;
    std::string_view digest;
};

void verify_file(const std::filesystem::path &root, const ModelFile &file);
/// Check the audio files. Text mode also needs both tokenizers and the chosen language model.
void verify_model(const std::filesystem::path &root, bool replay, LanguageModel language_model);

} // namespace one::flash
