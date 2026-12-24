#include <one/flash.hpp>
#include "model.hpp"
#include "request.hpp"
#include <nlohmann/json.hpp>

namespace one::flash {

std::string describe() {
    using json = nlohmann::json;
#ifdef ONE_TEST_CPU_ONLY
    constexpr bool vulkan_compiled = false;
#else
    constexpr bool vulkan_compiled = true;
#endif
    const Window window;
    const Song song;
    const json audio = {
        {"status", "draft"}, {"opt_in", true}, {"opt_in_flag", "--draft"},
        {"required_options", {"--model", "--request", "--output"}},
        {"optional_options", {"--device", "--latents", "--language-model"}},
        {"modes", {
            {"text", {{"required", {"caption"}}, {"optional", {"lyrics", "language", "bpm",
                "keyscale", "timesignature", "duration_seconds"}}, {"required_with_lyrics", {"language"}}}},
            {"replay", {{"required", {"music_tokens", "prompt_ids", "lyric_ids"}}, {"optional", {"noise"}}}}
        }},
        {"defaults", {{"mode", "text"}, {"seed", window.seed}, {"steps", window.steps}, {"sampler", window.sampler},
            {"duration_seconds", song.frames / contract::frames_per_second}, {"bpm", song.bpm},
            {"keyscale", song.keyscale}, {"timesignature", song.timesignature}}},
        {"language_models", language_models},
        {"options", {{"language_model_quantization", {
            {"name", "Language model quantization"}, {"status", "draft"},
            {"values", {"8-bit", "4-bit"}}, {"default", nullptr}
        }}}},
        {"samplers", {"midpoint", "euler", "ab3"}},
        {"limits", {{"frames_per_second", contract::frames_per_second}, {"max_frames", contract::max_frames},
            {"max_prompt_ids", contract::max_prompt}, {"max_lyric_ids", contract::max_lyrics},
            {"music_vocabulary_size", contract::music_codes}, {"text_vocabulary_size", contract::text_codes},
            {"noise_values_per_frame", contract::latent_width}, {"max_steps", contract::max_steps},
            {"max_text_bytes", contract::max_text_bytes}}},
        {"output", {{"sample_rate_hz", contract::sample_rate}, {"channels", 2}, {"format", "wav"}, {"encoding", "f32le"}}}
    };
    return json{
        {"engine", "ace-music-flash"},
        {"backend", "vulkan"},
        {"default_device", "Vulkan0"},
        {"checks", {{"device", "draft"}, {"model", "draft"}, {"request", "draft"}}},
        {"vulkan_compiled", vulkan_compiled},
        {"model", {{"id", "ACE-Music/ACE-Music-V1-Flash"}, {"revision", revision}}},
        {"target", "windows-x64"},
        {"hardware_validation", {{"radeon", "pending"}, {"geforce", "pending"}}},
        {"operations", {{"generate_audio", audio}}},
        {"attribution", "ACE Music https://acemusic.ai"}
    }.dump(2);
}

} // namespace one::flash
