#pragma once

#include <optional>
#include <string>
#include <stdexcept>
#include <filesystem>

namespace one::flash {

/// Describe the draft contract without accessing drivers or model files.
std::string describe();

class DeviceUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Run a known matrix product on the requested adapter and return its driver description.
std::string check_device(const std::string &name);

/// Official variants of the same language model.
enum class LanguageModel { bf16, int8, int4 };

struct Generation {
    std::filesystem::path model;
    std::filesystem::path request;
    std::filesystem::path output;
    std::filesystem::path latents;
    std::string device = "Vulkan0";
    /// Replay mode does not use the language model.
    std::optional<LanguageModel> language_model;
};

/// Run a single draft request and return a JSON report. Model files must be local.
std::string generate_audio(const Generation &generation);

} // namespace one::flash
