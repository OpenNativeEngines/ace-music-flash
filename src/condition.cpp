#include "render.hpp"
#include "language.hpp"
#include "model.hpp"
#include "music.hpp"
#include "vocabulary.hpp"

namespace one::flash {
namespace {

const std::string instruction = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";

std::string duration(const Song &song) {
    if (song.frames % contract::frames_per_second == 0) {
        return std::to_string(song.frames / contract::frames_per_second);
    }
    return nlohmann::json(static_cast<double>(song.frames) / contract::frames_per_second).dump();
}

/// Supply a fixed plan in Flash's training field order. Quoted JSON strings are valid YAML scalars.
std::string music_prompt(const Song &song) {
    return "<|im_start|>system\n" + instruction + "<|im_end|>\n"
           "<|im_start|>user\n# Caption\n" + song.caption + "\n\n# Lyric\n" + song.lyrics +
           "\n\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n"
           "<think>\nbpm: " + std::to_string(song.bpm) +
           "\ncaption: " + nlohmann::json(song.caption).dump() +
           "\nduration: " + duration(song) +
           "\nkeyscale: " + nlohmann::json(song.keyscale).dump() +
           "\nlanguage: " + (song.language == "no" ? "'no'" : song.language) +
           "\ntimesignature: " + std::to_string(song.timesignature) + "\n</think>\n\n";
}

void text_encoders(Window &window, const Song &song, const std::filesystem::path &path) {
    const auto tokenizer = load_tokenizer(path);
    const auto caption = instruction + "\n\n# Caption\n" + song.caption +
                         "\n\n# Metas\n- bpm: " + std::to_string(song.bpm) +
                         "\n- timesignature: " + std::to_string(song.timesignature) +
                         "\n- keyscale: " + song.keyscale +
                         "\n- duration: " + std::to_string((song.frames + contract::frames_per_second - 1) /
                                                           contract::frames_per_second) + " seconds\n<|endoftext|>\n";
    const auto lyrics = "# Languages\n" + song.language + "\n\n# Lyric\n" + song.lyrics + "<|endoftext|>\n";
    window.prompt_ids = tokenize(tokenizer.get(), caption);
    window.lyric_ids = tokenize(tokenizer.get(), lyrics);
    if (window.prompt_ids.size() > contract::max_prompt || window.lyric_ids.size() > contract::max_lyrics) {
        throw RequestError("Shorten the caption or lyrics to fit the Flash text encoders");
    }
}

} // namespace

void condition(Window &window, const Song &song, const Generation &generation, ggml_backend_dev_t device) {
    text_encoders(window, song, generation.model / "dit" / "tokenizer" / "tokenizer.json");
    const auto model = load_language_model(generation.model / folder(generation.language_model), device);
    window.music_tokens = generate_tokens(model.get(), music_prompt(song), song.frames, window.seed);
}

} // namespace one::flash
