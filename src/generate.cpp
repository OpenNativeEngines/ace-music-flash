#include <one/flash.hpp>
#include "device.hpp"
#include "model.hpp"
#include "output.hpp"
#include "render.hpp"
#include <chrono>

namespace one::flash {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

} // namespace

std::string generate_audio(const Generation &generation) {
    const auto start = Clock::now();
    auto request = read_request(generation.request);
    verify_model(generation.model, request.replay);
    const auto backend = open_device(generation.device);
    const auto ready = Clock::now();
    auto result = render(generation, request, backend.get());
    result["seconds"]["prepare"] = elapsed(start, ready);
    result["seconds"]["total"] = elapsed(start, Clock::now());
    return result.dump();
}

nlohmann::json render(const Generation &generation, Request &request, ggml_backend_t backend) {
    const auto start = Clock::now();
    const auto device = ggml_backend_get_device(backend);
    if (!request.replay) condition(request.window, request.song, generation.model, device);
    const auto ready = Clock::now();
    const auto latent = denoise(generation.model / "dit", request.window, backend);
    const auto predicted = Clock::now();
    const auto pcm = decode(generation.model / "decoder", latent, backend);
    const auto decoded = Clock::now();
    write_output(generation.output, generation.latents, pcm, latent);

    const nlohmann::json duration{
        {"language", elapsed(start, ready)}, {"dit", elapsed(ready, predicted)},
        {"decoder", elapsed(predicted, decoded)}
    };
    return nlohmann::json{
        {"operation", "generate_audio"}, {"status", "draft"}, {"revision", revision},
        {"device", generation.device}, {"driver", ggml_backend_dev_description(device)},
        {"mode", request.replay ? "replay" : "text"},
        {"music_tokens", request.window.music_tokens.size()}, {"sample_frames", pcm.size() / 2},
        {"sample_rate_hz", 48000}, {"channels", 2}, {"seconds", duration},
        {"attribution", "ACE Music https://acemusic.ai"}
    };
}

} // namespace one::flash
