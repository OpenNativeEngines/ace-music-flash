#include <one/flash.hpp>
#include "model.hpp"
#include <nlohmann/json.hpp>

namespace one::flash {

std::string describe() {
    using json = nlohmann::json;
    const json audio = {
        {"status", "draft"}, {"opt_in", true},
        {"modes", {
            {"text", {{"required", {"caption"}}, {"optional", {"lyrics", "language", "bpm",
                "keyscale", "timesignature", "duration_seconds"}}}},
            {"replay", {{"required", {"music_tokens", "prompt_ids", "lyric_ids"}}, {"optional", {"noise"}}}}
        }},
        {"defaults", {{"mode", "text"}, {"seed", 0}, {"steps", 16}, {"sampler", "midpoint"},
            {"duration_seconds", 30}, {"bpm", 120}, {"keyscale", "C major"}, {"timesignature", 4}}},
        {"samplers", {"midpoint", "euler", "ab3"}},
        {"limits", {{"frames_per_second", 25}, {"max_frames", 768}, {"max_prompt_ids", 512},
            {"max_lyric_ids", 2048}, {"music_vocabulary_size", 32768}, {"noise_values_per_frame", 128}}},
        {"output", {{"sample_rate_hz", 48000}, {"channels", 2}, {"format", "wav"}, {"encoding", "f32le"}}}
    };
    return json{
        {"engine", "ace-music-flash"},
        {"backend", "vulkan"},
        {"model", {{"id", "ACE-Music/ACE-Music-V1-Flash"}, {"revision", revision}}},
        {"target", "windows-x64"},
        {"hardware_validation", {{"radeon", "pending"}, {"geforce", "pending"}}},
        {"operations", {{"generate_audio", audio}}},
        {"attribution", "ACE Music https://acemusic.ai"}
    }.dump(2);
}

} // namespace one::flash
