#include "test.hpp"
#include "usage.hpp"
#include <limits>

using test::require;

constexpr gpu::Adapter discrete{0x12, 0xab, 1, "discrete_gpu"};

void only_selected_process_and_adapter() {
    gpu::Usage usage(42, {0x12, 0xab, 2, "integrated_gpu"});
    usage.sample(1.0, {{L"pid_420_luid_0x00000012_0x000000ab_phys_1_eng_0_engtype_3D", 99},
                       {L"pid_42_luid_0x00000013_0x000000ab_phys_1_eng_0_engtype_3D", 98},
                       {L"pid_42_luid_0x00000012_0x000000ac_phys_1_eng_0_engtype_3D", 97},
                       {L"pid_42_luid_0x00000012_0x000000ab_phys_10_eng_0_engtype_3D", 96},
                       {L"pid_42_luid_0x00000012_0x000000AB_phys_1_eng_3_engtype_Compute", 0}});
    const auto report = usage.report();
    require(report.at("available") && report.at("mean_percent") == 0 && report.at("max_percent") == 0,
            "An idle engine is measurable even when other processes or adapters are busy");
    require(report.at("pid") == 42 && report.at("luid") == "0x00000012_0x000000ab" && report.at("physical_index") == 1,
            "The measurement must identify its process and physical adapter");
}

void no_process_counters() {
    for (const auto &values : {std::vector<gpu::Counter>{},
                               std::vector<gpu::Counter>{{L"pid_420_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D", 88}}}) {
        gpu::Usage usage(42, discrete);
        usage.sample(1.0, values);
        const auto report = usage.report();
        require(!report.at("available") && report.at("reason") == "no_matching_instance" &&
                report.at("samples") == 0 && !report.contains("mean_percent") && !report.contains("max_percent"),
                "Missing process counters must not be reported as zero utilization");
    }
}

void require_complete_interval() {
    gpu::Usage usage(42, discrete);
    require(usage.report().at("reason") == "window_too_short", "A baseline alone is not a measurement");
    usage.sample(0.25, {{L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D", 10}});
    const auto report = usage.report();
    require(!report.at("available") && report.at("samples") == 0 && report.at("reason") == "window_too_short",
            "A sub-second measurement must not count");
}

void reject_invalid_counters() {
    constexpr auto name = L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D";
    const std::vector<gpu::Counter> counters{
        {name, -1}, {name, 100.1}, {name, 0, false}, {name, std::numeric_limits<double>::quiet_NaN()}
    };
    for (const auto &bad : counters) {
        gpu::Usage usage(42, discrete);
        usage.sample(1.0, {bad, {L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_1_engtype_Copy", 0}});
        const auto report = usage.report();
        require(!report.at("available") && report.at("reason") == "invalid_counter",
                "An invalid engine can hide the busiest one");
    }
}

void include_engines_without_a_type_name() {
    gpu::Usage usage(42, discrete);
    usage.sample(1.0, {{L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D", 0},
                       {L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_6_engtype_", 95}});
    const auto report = usage.report();
    require(report.at("available") && report.at("mean_percent") == 95 && report.at("max_percent") == 95,
            "The busiest engine can have an empty type name");
}

void reject_malformed_instance_names() {
    gpu::Usage usage(42, discrete);
    usage.sample(1.0, {{L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0", 10},
                       {L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_wrong_engtype_3D", 10}});
    require(!usage.report().at("available"), "An unknown instance layout must not match by prefix alone");
}

void show_missing_intervals() {
    gpu::Usage usage(42, discrete);
    usage.sample(1.0, {});
    usage.sample(2.1, {{L"pid_42_luid_0x00000012_0x000000AB_phys_0_eng_1_engtype_Compute_0", 100}});
    const auto report = usage.report();
    require(report.at("seconds") == 2.1 && report.at("samples") == 1 && report.at("dropped_samples") == 1 &&
            report.at("last_error") == "no_matching_instance" && report.at("mean_percent") == 100,
            "Report gaps without including them in the mean");
}

void require_unique_adapter() {
    for (const auto mask : {0u, 3u}) {
        gpu::Usage usage(42, {0x12, 0xab, mask, "discrete_gpu"});
        usage.sample(1.0, {{L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D", 83}});
        const auto report = usage.report();
        require(!report.at("available") && report.at("reason") == (mask ? "ambiguous_adapter" : "missing_luid") &&
                !report.contains("physical_index"), "Missing or ambiguous Vulkan identity must not select adapter zero");
    }
}

void reject_software_adapter() {
    gpu::Usage usage(42, {0x12, 0xab, 1, "cpu"});
    usage.sample(1.0, {{L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D", 83}});
    const auto report = usage.report();
    require(!report.at("available") && report.at("reason") == "software_adapter" && report.at("adapter_type") == "cpu",
            "A software Vulkan driver is not a GPU measurement");
}

void missing_windows_counter() {
    gpu::Usage usage(42, discrete);
    usage.counter_error(0xc0000bb8);
    const auto report = usage.report();
    require(!report.at("available") && report.at("reason") == "counter_unavailable" &&
            report.at("pdh_status") == "0xc0000bb8" && report.at("samples") == 0,
            "Report the PDH failure separately from an idle engine or short measurement");
    require(report.at("source") == R"(\GPU Engine(*)\Utilization Percentage)" &&
            report.at("metric") == "process_busiest_engine", "Name the counter and scope");
}

void busiest_engine_per_interval() {
    gpu::Usage usage(42, discrete);
    usage.sample(1.0, {{L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D", 70},
                       {L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_1_engtype_Copy", 50}});
    usage.sample(2.0, {{L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_0_engtype_3D", 10},
                       {L"pid_42_luid_0x00000012_0x000000ab_phys_0_eng_1_engtype_Copy", 30}});
    const auto report = usage.report();
    require(report.at("available") && report.at("samples") == 2, "Expected two complete intervals");
    require(report.at("mean_percent") == 50 && report.at("max_percent") == 70,
            "Each interval must contribute only its busiest engine");
}

int main() try {
    busiest_engine_per_interval();
    only_selected_process_and_adapter();
    no_process_counters();
    require_complete_interval();
    reject_invalid_counters();
    include_engines_without_a_type_name();
    reject_malformed_instance_names();
    show_missing_intervals();
    require_unique_adapter();
    reject_software_adapter();
    missing_windows_counter();
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
