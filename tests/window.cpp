#include "fixture.hpp"
#include "inference.hpp"
#include <ggml-cpu.h>
#include <ggml-cpp.h>
#include <cmath>

using namespace one::flash;
using namespace test;

int main(int argc, char **) try {
    Directory dir("window");
    make_dit(dir.root / "dit");
    make_decoder(dir.root / "decoder");
    const bool vulkan = argc > 1;
    ggml_backend_ptr backend(vulkan ? ggml_backend_init_by_name("Vulkan0", nullptr) : ggml_backend_cpu_init());
    require(bool(backend), "Selected device unavailable");
    if (!vulkan) ggml_backend_cpu_set_n_threads(backend.get(), 2);

    Window window;
    window.prompt_ids = {2, 1};
    window.lyric_ids = {1, 0};
    window.steps = 1;
    window.sampler = "euler";
    window.noise.assign(768 * 128, 0.125f);
    for (int i = 0; i < 768; ++i) window.music_tokens.push_back(i % 2);
    const auto latent = denoise(dir.root / "dit", window, backend.get());
    require(latent.size() == 768 * 128, "Expected one complete latent window");
    for (std::size_t i = 0; i < latent.size(); ++i) {
        const auto delta = i % 128 ? 0.0f : (i / 128 % 2 ? 1.0f : -1.0f);
        require(std::abs(latent[i] - (0.125f + delta)) < 0.002f, "Unexpected flow result at " + std::to_string(i));
    }
    const auto pcm = decode(dir.root / "decoder", latent, backend.get());
    require(pcm.size() == 768 * 1920 * 2, "Incorrect window duration");
    double energy = 0;
    for (std::size_t i = 0; i < pcm.size(); i += 2) {
        require(std::abs(pcm[i] + pcm[i + 1]) < 0.0001, "Right channel must be the inverse of left");
        energy += pcm[i] * pcm[i];
    }
    require(energy > 0.01, "Decoder produced silence");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
