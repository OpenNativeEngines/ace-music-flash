#include <one/flash.hpp>
#include <nlohmann/json.hpp>

namespace one::flash {

std::string describe() {
    using json = nlohmann::json;
    const json audio = {
        {"status", "draft"}, {"opt_in", true},
        {"output", {{"sample_rate_hz", 48000}, {"channels", 2}, {"format", "wav"}}}
    };
    return json{
        {"engine", "ace-music-flash"},
        {"backend", "vulkan"},
        {"operations", {{"generate_audio", audio}}},
        {"attribution", "ACE Music https://acemusic.ai"}
    }.dump(2);
}

} // namespace one::flash
