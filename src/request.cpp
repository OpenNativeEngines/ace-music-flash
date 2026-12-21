#include "request.hpp"
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <algorithm>

namespace one::flash {
namespace {

using nlohmann::json;

std::uint64_t integer(const json &value, const char *name, std::uint64_t min, std::uint64_t max) {
    if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<std::int64_t>() < 0) ||
        value.get<std::uint64_t>() < min || value.get<std::uint64_t>() > max) {
        throw RequestError(std::string(name) + " must be an integer from " + std::to_string(min) +
                           " to " + std::to_string(max));
    }
    return value.get<std::uint64_t>();
}

std::vector<std::int32_t> ids(const json &input, const char *name, std::size_t limit, int maximum) {
    const auto &array = input.at(name);
    if (!array.is_array() || array.empty() || array.size() > limit) {
        throw RequestError(std::string(name) + " must have 1 to " + std::to_string(limit) + " entries");
    }
    std::vector<std::int32_t> result;
    result.reserve(array.size());
    for (const auto &item : array) result.push_back(static_cast<std::int32_t>(integer(item, name, 0, maximum)));
    return result;
}

void replay_window(Window &window, const json &input) {
    window.music_tokens = ids(input, "music_tokens", 768, 32767);
    window.prompt_ids = ids(input, "prompt_ids", 512, 248319);
    window.lyric_ids = ids(input, "lyric_ids", 2048, 248319);
    if (!input.contains("noise")) return;
    const auto &noise = input.at("noise");
    if (!noise.is_array() || noise.size() != 128 * window.music_tokens.size()) {
        throw RequestError("noise needs 128 floats per music token");
    }
    for (const auto &value : noise) {
        if (!value.is_number() || !std::isfinite(value.get<float>())) {
            throw RequestError("noise must contain finite values");
        }
        window.noise.push_back(value.get<float>());
    }
}

std::string text(const json &input, const char *name, const std::string &fallback = {}) {
    const auto value = input.value(name, fallback);
    if (value.find_first_of("\r\0", 0, 2) != std::string::npos || value.find("<|") != std::string::npos ||
        value.find("<think>") != std::string::npos || value.find("</think>") != std::string::npos) {
        throw RequestError(std::string("Invalid control marker in ") + name);
    }
    return value;
}

Song read_song(const json &input) {
    Song song{};
    song.caption = text(input, "caption");
    song.lyrics = text(input, "lyrics");
    song.language = text(input, "language", song.lyrics.empty() ? "zxx" : "");
    song.keyscale = text(input, "keyscale", "C major");
    if (song.caption.find_first_not_of(" \t\n") == std::string::npos ||
        song.caption.size() + song.lyrics.size() > 4000) {
        throw RequestError("Supply a caption and keep caption plus lyrics within 4000 UTF-8 bytes");
    }
    if (song.keyscale.empty() || song.keyscale.size() > 32 || song.keyscale.find('\n') != std::string::npos) {
        throw RequestError("Expected a short keyscale such as C major");
    }
    if (song.lyrics.empty()) {
        if (song.language != "zxx") throw RequestError("Use zxx for instrumental music");
        song.lyrics = "[Instrumental]";
    } else if (song.language.size() != 2 || song.language.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos) {
        throw RequestError("Supply a lowercase two-letter language code with lyrics");
    }
    song.bpm = static_cast<int>(integer(input.value("bpm", json(120)), "bpm", 1, 300));
    song.timesignature = static_cast<int>(integer(input.value("timesignature", json(4)), "timesignature", 1, 16));
    const double frames = input.value("duration_seconds", 30.0) * 25;
    if (!std::isfinite(frames) || frames < 1 || frames > 768 || std::abs(frames - std::round(frames)) > 1e-8) {
        throw RequestError("duration_seconds must be 0.04 to 30.72 in steps of 0.04");
    }
    song.frames = static_cast<int>(std::round(frames));
    return song;
}

} // namespace

Request parse_request(const json &input) try {
    if (!input.is_object()) throw RequestError("Expected a JSON request object");
    Request request{};
    const auto mode = input.value("mode", "text");
    request.replay = mode == "replay";
    if (!request.replay && mode != "text") throw RequestError("Expected mode text or replay");
    std::set<std::string> fields{"mode", "steps", "sampler", "seed"};
    if (request.replay) fields.insert({"music_tokens", "prompt_ids", "lyric_ids", "noise"});
    else fields.insert({"caption", "lyrics", "language", "keyscale", "bpm", "timesignature", "duration_seconds"});
    for (const auto &[name, value] : input.items()) {
        if (!fields.contains(name)) throw RequestError("Unknown request field: " + name);
    }
    auto &window = request.window;
    if (input.contains("steps")) window.steps = static_cast<int>(integer(input.at("steps"), "steps", 1, 64));
    if (input.contains("seed")) window.seed = integer(input.at("seed"), "seed", 0, std::numeric_limits<std::uint32_t>::max());
    window.sampler = input.value("sampler", window.sampler);
    if (window.sampler != "midpoint" && window.sampler != "euler" && window.sampler != "ab3") {
        throw RequestError("sampler must be midpoint, euler or ab3");
    }
    if (request.replay) replay_window(window, input);
    else request.song = read_song(input);
    return request;
} catch (const json::exception &error) {
    throw RequestError(error.what());
}

Request read_request(const std::filesystem::path &path) try {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || std::filesystem::file_size(path, ec) > 4 * 1024 * 1024) {
        throw RequestError("Expected a local JSON file up to 4 MiB");
    }
    std::ifstream file(path, std::ios::binary);
    return parse_request(json::parse(file, [](int depth, auto, auto &) {
        if (depth > 4) throw RequestError("Unexpected JSON nesting");
        return true;
    }));
} catch (const json::exception &error) {
    throw RequestError(error.what());
}

} // namespace one::flash
