#include "fixture.hpp"
#include "graph.hpp"
#include "tower.hpp"
#include <cmath>

using namespace one::flash;
using namespace test;

/// Saturated FP16 sums stay finite but change the 2:1 ratio of the two active features.
int main(int argc, char **) try {
    Directory dir("encoder");
    make_dit(dir.root / "dit");
    const bool vulkan = argc > 1;
    ggml_backend_ptr backend(vulkan ? ggml_backend_init_by_name("Vulkan0", nullptr) : ggml_backend_cpu_init());
    require(bool(backend), "Selected device unavailable");

    Weights weights(dir.root / "dit");
    Graph<Dit> graph(backend.get(), 8192);
    auto &model = graph.model;
    model.lyric = load_tower(weights, "lyrics_encoder");
    weights.upload(backend.get());
    const std::vector<std::int32_t> ids(16, loud_lyric);
    const auto rows = encode(weights, model, model.lyric, "lyrics_encoder", ids);
    const auto width = rows.size() / ids.size();
    for (std::size_t row = 0; row < rows.size(); row += width) {
        require(std::abs(rows[row] / rows[row + 1] - 2) < 0.01f, "Lyric features saturated");
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
