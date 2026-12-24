#include "cli.hpp"
#include "device.hpp"
#include "fixture.hpp"
#include "render.hpp"
#include "monitor.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <ggml-cpu.h>
#include <span>
#include <string_view>
#ifdef _WIN32
#include "pdh_query.hpp"
#else
#include <unistd.h>
#endif

namespace {

using namespace one::flash;
using namespace one::flash::cli;
using Clock = std::chrono::steady_clock;

void check_replay_ids(std::string_view field, std::span<const std::int32_t> ids, int count) {
    if (std::ranges::any_of(ids, [count](auto id) { return id >= count; })) {
        throw RequestError(std::format("Synthetic replay supports {} from 0 to {}.",
                                       field, count - 1), std::string(field), "Use --model for larger IDs.");
    }
}

ggml_backend_ptr open_backend(const std::string &device, bool synthetic) {
#ifdef ONE_TEST_CPU_ONLY
    if (device == "CPU" && synthetic) {
        ggml_backend_ptr cpu(ggml_backend_cpu_init());
        if (!cpu) throw DeviceUnavailable("Cannot initialize the test CPU backend");
        return cpu;
    }
#endif
    return open_device(device);
}

/// Write small models in the released layout. Replay does not need the language model.
void make_models(const Generation &job, const Request &request) {
    constexpr std::array bits{32, 8, 4};
    const auto variant = request.language_model;
    if (!request.replay) test::make_lm(job.model / folder(variant), bits.at(static_cast<std::size_t>(variant)));
    test::make_dit(job.model / "dit");
    test::make_decoder(job.model / "decoder");
}

/// Repeat complete synthetic renders long enough for several one-second samples.
json workload(const Generation &job, Request &request, ggml_backend_t backend, bool repeat) {
    const auto start = Clock::now();
    int renders = 0;
    json result;
    do {
        if (renders) std::filesystem::remove(job.output);
        result = render(job, request, backend);
        ++renders;
    } while (repeat && Clock::now() - start < std::chrono::seconds(6));
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    json report{
        {"status", "draft"}, {"device", job.device}, {"adapter", result.at("driver")}, {"mode", result.at("mode")},
        {"seed", request.window.seed}, {"steps", request.window.steps}, {"sampler", request.window.sampler},
        {"music_tokens", result.at("music_tokens")}, {"sample_frames", result.at("sample_frames")},
        {"renders", renders}, {"render_seconds", seconds}
    };
    if (!request.replay) report["language_model"] = result.at("language_model");
    return report;
}

void print_report(const json &report) {
    const auto &usage = report.at("gpu_usage");
    std::cerr << "Draft " << report.at("workload").get<std::string>() << " / " << report.at("device").get<std::string>()
              << " (" << report.at("adapter").get<std::string>() << "), PID " << usage.at("pid") << ", "
              << report.at("renders") << " render(s) in " << report.at("render_seconds") << " s\n";
    if (usage.at("available")) {
        std::cerr << "Process busiest engine: " << usage.at("mean_percent") << "% mean, " << usage.at("max_percent")
                  << "% max over " << usage.at("samples") << " sample(s) in " << usage.at("seconds") << " s\n";
        if (usage.contains("last_error")) std::cerr << "Partial measurement: " << usage.at("last_error") << '\n';
    } else {
        std::cerr << "GPU usage unavailable: " << usage.at("reason").get<std::string>() << '\n';
    }
    std::cout << report.dump() << '\n';
}

int run(int argc, Path::value_type **argv) {
    Options options(argc, argv, 1);
    const auto draft = options.take("--draft");
    const auto model = options.take("--model");
    const auto path = options.take("--request");
    const auto device = options.take("--device", "Vulkan0").string();
    const auto legacy = language_model(options);
    options.validate();
    if (draft.empty())
        return failure(2, "draft_required", "Measurement is experimental", "--draft", "Pass --draft to opt in.");
    auto request = read_request(Options::required("--request", path), legacy);
    const auto language = request.language_model;
    const bool synthetic = model.empty();
    if (!synthetic) {
        verify_model(model, request.replay, language);
        check_inputs(request, model);
    } else if (request.replay) {
        check_replay_ids("prompt_ids", request.window.prompt_ids, test::dit_text_rows);
        check_replay_ids("lyric_ids", request.window.lyric_ids, test::non_finite_lyric_id);
    }
    const auto backend = open_backend(device, synthetic);
    test::Directory dir("gpu");
    const Generation job{synthetic ? dir.root : model, path, dir.root / "sample.wav", {}, device, legacy};
    if (synthetic) make_models(job, request);
#ifdef _WIN32
    const auto pid = GetCurrentProcessId();
#else
    const auto pid = getpid();
#endif
    gpu::Usage usage(pid, gpu::selected_adapter(backend.get()));
#ifdef _WIN32
    gpu::PdhQuery counters;
    auto report = gpu::monitor(usage, counters, [&](bool measuring) {
        return workload(job, request, backend.get(), measuring && synthetic);
    });
#else
    auto report = workload(job, request, backend.get(), false);
#endif
    report["workload"] = synthetic ? "synthetic" : "checkpoint";
    report["gpu_usage"] = usage.report();
    print_report(report);
    return 0;
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    return one::flash::cli::invoke(argc, argv, run);
}
