#pragma once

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

struct Generation {
    std::filesystem::path model;
    std::filesystem::path request;
    std::filesystem::path output;
    std::filesystem::path latents;
    std::string device = "Vulkan0";
    /// Folder of the language model: lm, lm-int8 or lm-int4. Replay mode does not use it.
    std::string language_model = "lm";
};

/// Run a single draft request and return a JSON report. Model files must be local.
std::string generate_audio(const Generation &generation);

} // namespace one::flash
