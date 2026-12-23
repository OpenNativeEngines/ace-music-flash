#include "test.hpp"
#include "pdh_query.hpp"
#include <thread>

/// Exercise the Windows wildcard query and array reader without requiring GPU hardware.
int main() try {
    gpu::PdhQuery query(R"(\Process(*)\ID Process)");
    test::require(query.start() == 0, "Cannot open the Windows process counter");
    std::this_thread::sleep_for(std::chrono::seconds(1));
    std::vector<gpu::Counter> values;
    test::require(query.read(values) == 0, "Cannot read the Windows process counters");
    test::require(std::ranges::any_of(values, [](const auto &value) {
        return value.valid && !value.instance.empty() && value.value == GetCurrentProcessId();
    }), "The wildcard array did not contain the test process");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
