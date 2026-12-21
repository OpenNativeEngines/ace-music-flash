#pragma once

#include <filesystem>
#include <span>
#include <stdexcept>

namespace one::flash {

class OutputError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Reject common path mistakes before reading the model. Creation remains exclusive at export.
void check_outputs(const std::filesystem::path &wav, const std::filesystem::path &rows);

/// Create new files only. A failed export removes partial files created by this call.
void write_output(const std::filesystem::path &wav, const std::filesystem::path &rows,
                  std::span<const float> pcm, std::span<const float> latent);

} // namespace one::flash
