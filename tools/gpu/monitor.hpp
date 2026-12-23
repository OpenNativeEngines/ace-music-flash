#pragma once

#include "usage.hpp"
#include <chrono>
#include <future>

namespace gpu {

/// Prime PDH once, then retain only complete intervals while the render is in progress.
template<class Query, class Render>
auto monitor(Usage &usage, Query &source, Render render) {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    if (!usage.has_target()) return render(false);
    if (const auto status = source.start()) {
        usage.counter_error(status);
        return render(false);
    }
    const auto start = Clock::now();
    auto task = std::async(std::launch::async, render, true);
    while (task.wait_for(1s) == std::future_status::timeout) {
        std::vector<Counter> values;
        if (const auto status = source.read(values)) {
            usage.counter_error(status);
            break;
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - start);
        if (task.wait_for(0s) == std::future_status::ready) break;
        usage.sample(elapsed.count(), values);
    }
    return task.get();
}

} // namespace gpu
