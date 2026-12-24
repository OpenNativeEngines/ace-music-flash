#include <one/flash.hpp>
#include "device.hpp"
#include "model.hpp"
#include "output.hpp"
#include "render.hpp"
#include <chrono>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace one::flash {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

nlohmann::json graph_info(const GraphStats &stats) {
    return {{"weight_bytes", stats.weight_bytes}, {"compute_bytes", stats.compute_bytes},
            {"cpu_compute_bytes", stats.cpu_compute_bytes}, {"vulkan_nodes", stats.vulkan_nodes},
            {"cpu_nodes", stats.cpu_nodes}, {"cpu_operations", stats.cpu_operations}};
}

} // namespace

std::string generate_audio(const Generation &generation) {
    const auto start = Clock::now();
    auto request = read_request(generation.request, generation.language_model);
    check_outputs(generation.output, generation.latents);
    verify_model(generation.model, request.replay, request.language_model);
    check_inputs(request, generation.model);
    const auto backend = open_device(generation.device);
    const auto ready = Clock::now();
    auto result = render(generation, request, backend.get());
    result["seconds"]["prepare"] = elapsed(start, ready);
    result["seconds"]["total"] = elapsed(start, Clock::now());
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS memory{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))) {
        result["peak_working_set_bytes"] = memory.PeakWorkingSetSize;
    }
#endif
    return result.dump();
}

nlohmann::json render(const Generation &generation, Request &request, ggml_backend_t backend) {
    const auto start = Clock::now();
    const auto device = ggml_backend_get_device(backend);
    if (!request.replay) condition(request, generation.model, device);
    const auto ready = Clock::now();
    GraphStats dit, decoder;
    const auto latent = denoise(generation.model / "dit", request.window, backend, &dit);
    const auto predicted = Clock::now();
    const auto pcm = decode(generation.model / "decoder", latent, backend, &decoder);
    const auto decoded = Clock::now();
    write_output(generation.output, generation.latents, pcm, latent);

    const nlohmann::json duration{
        {"language", elapsed(start, ready)}, {"dit", elapsed(ready, predicted)},
        {"decoder", elapsed(predicted, decoded)}
    };
    nlohmann::json report{
        {"operation", "generate_audio"}, {"status", "draft"}, {"revision", revision},
        {"device", generation.device}, {"driver", ggml_backend_dev_description(device)},
        {"mode", request.replay ? "replay" : "text"},
        {"audio_graphs", {{"dit", graph_info(dit)}, {"decoder", graph_info(decoder)}}},
        {"music_tokens", request.window.music_tokens.size()}, {"sample_frames", pcm.size() / 2},
        {"encoding", "f32le"}, {"sample_rate_hz", contract::sample_rate}, {"channels", 2}, {"seconds", duration},
        {"attribution", "ACE Music https://acemusic.ai"}
    };
    if (!request.replay) report["language_model"] = folder(request.language_model);
    return report;
}

} // namespace one::flash
