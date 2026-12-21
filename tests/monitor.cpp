#include "test.hpp"
#include "monitor.hpp"

using test::require;

constexpr gpu::Adapter discrete{0x12, 0xab, 1, "discrete_gpu"};

struct Unavailable {
    std::uint32_t start() { return 0xc0000bb8; }
    std::uint32_t read(std::vector<gpu::Counter> &) { throw std::logic_error("No query"); }
};

void measurement_failure_still_renders() {
    Unavailable source;
    gpu::Usage usage(42, discrete);
    const auto rendered = gpu::monitor(usage, source, [](bool measuring) { return measuring ? 0 : 3840; });
    require(rendered == 3840 && usage.report().at("reason") == "counter_unavailable",
            "A failed counter must leave the render result available");
}

void only_complete_samples_during_render() {
    using namespace std::chrono_literals;
    struct Query {
        std::promise<void> finish;
        bool first = true;

        std::uint32_t start() { return 0; }

        std::uint32_t read(std::vector<gpu::Counter> &values) {
            if (first) {
                first = false;
                values.push_back({L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D", 65});
                return 0;
            }
            finish.set_value();
            return 0xc0000bb8;
        }
    } source;
    gpu::Usage usage(42, discrete);
    auto done = source.finish.get_future();
    gpu::monitor(usage, source, [&](bool measuring) {
        require(measuring && done.wait_for(10s) == std::future_status::ready, "No samples during the render");
    });
    const auto report = usage.report();
    require(report.at("samples") == 1 && report.at("seconds") >= 1 && report.at("mean_percent") == 65 &&
            report.at("last_error") == "counter_unavailable", "Keep valid data and mark an interrupted measurement");
}

void skip_software_counters() {
    Unavailable source;
    gpu::Usage usage(42, {0, 0, 0, "cpu"});
    gpu::monitor(usage, source, [](bool measuring) { require(!measuring, "Cannot measure software"); });
    require(usage.report().at("reason") == "software_adapter", "Preserve the adapter diagnosis");
}

void render_failures_propagate() {
    struct Query {
        std::uint32_t start() { return 0; }
        std::uint32_t read(std::vector<gpu::Counter> &) { return 0; }
    } source;
    gpu::Usage usage(42, discrete);
    test::rejects<std::runtime_error>([&] {
        gpu::monitor(usage, source, [](bool) { throw std::runtime_error("Render failed"); });
    }, "Monitoring must preserve errors from Flash");
}

int main() try {
    measurement_failure_still_renders();
    only_complete_samples_during_render();
    skip_software_counters();
    render_failures_propagate();
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
