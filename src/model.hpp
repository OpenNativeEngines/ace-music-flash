#pragma once

#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace one::flash {

inline constexpr auto revision = "24af681c6be59f85cca8213a898de2e0b854ea04";

class ModelError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct ModelFile {
    const char *path;
    std::uint64_t size;
    std::string_view digest;
};

void verify_file(const std::filesystem::path &root, const ModelFile &file);
void verify_model(const std::filesystem::path &root, bool replay);

} // namespace one::flash
