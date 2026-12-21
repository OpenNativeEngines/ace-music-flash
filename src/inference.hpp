#pragma once

#include <filesystem>
#include <ggml-backend.h>
#include <string>
#include <vector>

namespace one::flash {

struct Window {
    std::vector<std::int32_t> music_tokens;
    std::vector<std::int32_t> prompt_ids;
    std::vector<std::int32_t> lyric_ids;
    std::vector<float> noise;
    std::uint64_t seed = 0;
    int steps = 16;
    std::string sampler = "midpoint";
};

std::vector<float> denoise(const std::filesystem::path &directory, const Window &window, ggml_backend_t backend);
std::vector<float> decode(const std::filesystem::path &directory, const std::vector<float> &latent,
                          ggml_backend_t backend);

} // namespace one::flash
