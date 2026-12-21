#pragma once

#include <filesystem>
#include <ggml-backend.h>
#include <map>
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

struct GraphStats {
    std::size_t weight_bytes = 0;
    std::size_t compute_bytes = 0;
    std::size_t cpu_compute_bytes = 0;
    int vulkan_nodes = 0;
    int cpu_nodes = 0;
    std::map<std::string, int> cpu_operations;
};

std::vector<float> denoise(const std::filesystem::path &directory, const Window &window, ggml_backend_t backend,
                           GraphStats *stats = nullptr);
std::vector<float> decode(const std::filesystem::path &directory, const std::vector<float> &latent,
                          ggml_backend_t backend, GraphStats *stats = nullptr);

} // namespace one::flash
