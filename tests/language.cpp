#include "fixture.hpp"
#include "device.hpp"
#include "language.hpp"
#include "model.hpp"
#include "vocabulary.hpp"
#include "music.hpp"
#include "render.hpp"
#include <ggml-cpu.h>
#include <cmath>

using namespace one::flash;
using namespace test;

/// Generate with only the selected folder, then with a damaged one next to a complete BF16 folder.
void check_quantized(LanguageModel variant, int bits, const std::vector<std::int32_t> &music, ggml_backend_dev_t device) {
    Directory dir("quantized");
    const auto selected = dir.root / folder(variant);
    make_lm(selected, bits);
    Request request;
    request.language_model = variant;
    auto &song = request.song;
    song.caption = "Hi!";
    song.frames = static_cast<int>(music.size());
    check_inputs(request, dir.root);
    condition(request, dir.root, device);
    require(request.window.music_tokens == music, "Different tokens from " + folder(variant));
    make_lm(dir.root / "lm");
    fs::remove(selected / "model.safetensors");
    rejects([&] { condition(request, dir.root, device); }, "Used another language model instead of " + folder(variant));
}

int main(int argc, char **argv) try {
    Directory dir("language");
    const bool example = argc > 1 && std::string_view(argv[1]) == "--example";
    const bool vulkan = argc > 1 && std::string_view(argv[1]) == "--vulkan";
    make_lm(dir.root / "lm");
    ggml_backend_ptr backend(vulkan ? open_device("Vulkan0").release() : ggml_backend_cpu_init());
    require(bool(backend), "Cannot initialize synthesis device");
    const auto device = ggml_backend_get_device(backend.get());
    auto model = load_language_model(dir.root / "lm", device);
    const auto *vocab = llama_model_get_vocab(model.get());
    require(llama_vocab_n_tokens(vocab) == 33028, "Incomplete vocabulary");
    require(tokenize(model.get(), "<|00001|>") == std::vector<llama_token>{261}, "Music token not preserved");
    const auto music = generate_tokens(model.get(), "Hi!\n", 2, 42);
    require(music == std::vector<std::int32_t>{2, 2}, "Feed-forward layer, tied music projection or KV cache failed");
    model.reset();
    Request oversized;
    oversized.song.caption = std::string(600, 'x');
    rejects<RequestError>([&] { check_inputs(oversized, dir.root); }, "Accepted oversized caption");
    oversized.song.caption = "Hi!";
    oversized.song.lyrics = std::string(2100, 'x');
    rejects<RequestError>([&] { check_inputs(oversized, dir.root); }, "Accepted oversized lyrics");
    check_context(24575, 1);
    rejects<RequestError>([] { check_context(24575, 2); }, "Accepted oversized context");
    check_quantized(LanguageModel::int8, 8, music, device);
    check_quantized(LanguageModel::int4, 4, music, device);

    make_dit(dir.root / "dit");
    make_decoder(dir.root / "decoder");
    const auto path = example ? fs::path("piano.json") : dir.root / "song.json";
    if (!example) std::ofstream(path) << R"({"caption":"Hi!","language_model_quantization":"4-bit","duration_seconds":0.08,"seed":5,"steps":1})";
    auto request = read_request(path);
    const auto variant = example ? LanguageModel::bf16 : LanguageModel::int4;
    if (!example) make_lm(dir.root / folder(variant), 4);
    const Generation job{dir.root, path, dir.root / "song.wav", dir.root / "rows.f32le", ggml_backend_dev_name(device), {}};
    const auto report = render(job, request, backend.get());
    const int frames = example ? 480000 : 3840;
    const int tokens = example ? 250 : 2;
    require(report.at("encoding") == "f32le", "Incorrect encoding");
    require(report.at("sample_frames") == frames, "Incorrect synthesis length");
    require(report.at("language_model") == (example ? "lm" : "lm-int4"), "Report names another language model");
    require(report.at("music_tokens") == tokens, "Incorrect token count");
    for (const auto *stage : {"dit", "decoder"}) {
        const auto &graph = report.at("audio_graphs").at(stage);
        require(graph.at("weight_bytes") > 0 && graph.at("compute_bytes") > 0, "Missing model allocation sizes");
        require(graph.at(vulkan ? "vulkan_nodes" : "cpu_nodes") > 0, "Selected device did not execute graph operations");
    }
    require(fs::file_size(job.output) == 58 + frames * 8, "Unexpected song size");
    require(fs::file_size(job.latents) == tokens * 128 * 4, "Unexpected latent size");
    if (!example) require(request.window.music_tokens == music, "Text-to-music path changed tokens");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
