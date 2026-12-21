#include "fixture.hpp"
#include "inference.hpp"
#include "output.hpp"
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
    const auto wav = dir.root / fs::path(u8"stéréo.wav");
    const auto rows = dir.root / "latent.f32le";
    write_output(wav, rows, pcm, latent);
    require(fs::file_size(rows) == 768 * 128 * 4, "Wrong latent export size");
    require(fs::file_size(wav) == 58 + 768 * 1920 * 8, "Wrong WAV size");
    std::ifstream stream(wav, std::ios::binary);
    std::string header(58, '\0');
    stream.read(header.data(), header.size());
    require(header.starts_with("RIFF") && header.substr(8, 8) == "WAVEfmt " &&
            header.substr(50, 4) == "data", "Invalid WAV header");
    require(header[20] == 3 && header[22] == 2 && header[34] == 32, "Expected stereo Float32");
    std::vector<float> samples(pcm.size());
    stream.read(reinterpret_cast<char *>(samples.data()), samples.size() * sizeof(float));
    require(samples == pcm, "WAV samples do not match decoder output");
    rejects<OutputError>([&] { write_output(wav, {}, pcm, latent); }, "Overwrote an existing WAV");
    rejects<OutputError>([&] { write_output(dir.root / "discard.wav", rows, pcm, latent); }, "Overwrote latents");
    require(!fs::exists(dir.root / "discard.wav"), "Partial output left behind");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
