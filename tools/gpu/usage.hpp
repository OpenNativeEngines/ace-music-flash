#pragma once

#include "adapter.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <format>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

namespace gpu {

inline constexpr std::string_view counter_path = R"(\GPU Engine(*)\Utilization Percentage)";

struct Counter {
    std::wstring_view instance;
    double value;
    bool valid = true;
};

/// Summarize the busiest engine in each interval, even when the busiest engine changes.
class Usage {
public:
    Usage(std::uint32_t pid, Adapter adapter) : pid(pid), type(adapter.type) {
        if (type != "integrated_gpu" && type != "discrete_gpu") {
            reason = type == "cpu" ? "software_adapter" : "unsupported_adapter";
            return;
        }
        if (!std::has_single_bit(adapter.node_mask)) {
            reason = adapter.node_mask ? "ambiguous_adapter" : "missing_luid";
            return;
        }
        luid = std::format("0x{:08x}_0x{:08x}", adapter.high, adapter.low);
        physical = std::countr_zero(adapter.node_mask);
        const auto pattern = std::format("pid_{}_luid_{}_phys_{}_eng_[0-9]+_engtype_.*", pid, luid, physical);
        engine.assign(std::wstring(pattern.begin(), pattern.end()), std::regex_constants::icase);
    }

    bool has_target() const { return !luid.empty(); }

    void counter_error(std::uint32_t status) {
        pdh_status = std::format("0x{:08x}", status);
        reason = "counter_unavailable";
    }

    void sample(double end_seconds, const std::vector<Counter> &counters) {
        if (!has_target() || end_seconds - seconds < 1) return;
        seconds = end_seconds;
        ++intervals;
        double busiest = -1;
        for (const auto &counter : counters) {
            if (!std::regex_match(counter.instance.begin(), counter.instance.end(), engine)) continue;
            if (!counter.valid || !(counter.value >= 0 && counter.value <= 100)) {
                reason = "invalid_counter";
                return;
            }
            busiest = std::max(busiest, counter.value);
        }
        if (busiest < 0) {
            reason = "no_matching_instance";
            return;
        }
        ++samples;
        sum += busiest;
        peak = std::max(peak, busiest);
    }

    nlohmann::json report() const {
        nlohmann::json result{{"source", counter_path}, {"metric", "process_busiest_engine"},
                              {"available", samples > 0}, {"pid", pid}, {"samples", samples},
                              {"adapter_type", type}, {"seconds", seconds}, {"dropped_samples", intervals - samples}};
        if (!pdh_status.empty()) result["pdh_status"] = pdh_status;
        if (has_target()) {
            result["luid"] = luid;
            result["physical_index"] = physical;
        }
        if (samples) {
            result["mean_percent"] = sum / samples;
            result["max_percent"] = peak;
            if (intervals > samples || !pdh_status.empty()) result["last_error"] = reason;
        } else {
            result["reason"] = reason;
        }
        return result;
    }

private:
    std::uint32_t pid;
    std::string type;
    std::string luid;
    int physical = 0;
    std::wregex engine;
    std::string pdh_status;
    std::string reason = "window_too_short";
    int intervals = 0;
    int samples = 0;
    double seconds = 0;
    double sum = 0;
    double peak = 0;
};

} // namespace gpu
