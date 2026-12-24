#include "request.hpp"
#include <charconv>
#include <cmath>
#include <limits>
#include <set>
#include <string_view>

namespace one::flash {
namespace {

using nlohmann::json;

std::uint64_t integer(const json &value, const char *name, std::uint64_t min, std::uint64_t max) {
    if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<std::int64_t>() < 0) ||
        value.get<std::uint64_t>() < min || value.get<std::uint64_t>() > max) {
        throw RequestError(std::string(name) + " must be an integer from " + std::to_string(min) +
                           " to " + std::to_string(max), name, "Use an integer in this range without a decimal point or exponent.");
    }
    return value.get<std::uint64_t>();
}

std::vector<std::int32_t> ids(const json &input, const char *name, std::size_t limit, int maximum) {
    if (!input.contains(name)) throw RequestError("Missing replay IDs", name, "Supply the required array of IDs.");
    const auto &array = input.at(name);
    if (!array.is_array() || array.empty() || array.size() > limit) {
        throw RequestError(std::string(name) + " must have 1 to " + std::to_string(limit) + " entries", name, "Supply an array within the stated limits.");
    }
    std::vector<std::int32_t> result;
    result.reserve(array.size());
    for (const auto &item : array) result.push_back(static_cast<std::int32_t>(integer(item, name, 0, maximum)));
    return result;
}

void replay_window(Window &window, const json &input) {
    window.music_tokens = ids(input, "music_tokens", contract::max_frames, contract::music_codes - 1);
    window.prompt_ids = ids(input, "prompt_ids", contract::max_prompt, contract::text_codes - 1);
    window.lyric_ids = ids(input, "lyric_ids", contract::max_lyrics, contract::text_codes - 1);
    if (!input.contains("noise")) return;
    const auto &noise = input.at("noise");
    if (!noise.is_array() || noise.size() != contract::latent_width * window.music_tokens.size()) {
        throw RequestError("noise needs 128 floats per music token", "noise", "Resize the noise array or omit it.");
    }
    for (const auto &value : noise) {
        if (!value.is_number() || !std::isfinite(value.get<float>())) {
            throw RequestError("noise must contain finite values", "noise", "Use finite float values or omit noise.");
        }
        window.noise.push_back(value.get<float>());
    }
}

std::string text(const json &input, const char *name, const std::string &fallback = {}) {
    if (input.contains(name) && !input.at(name).is_string()) throw RequestError("Expected a string", name, "Supply a JSON string.");
    const auto raw = input.value(name, fallback);
    std::string value;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\r' && i + 1 < raw.size() && raw[i + 1] == '\n') continue;
        value += raw[i] == '\r' ? '\n' : raw[i];
    }
    if (value.find('\0') != std::string::npos || value.find("<|") != std::string::npos ||
        value.find("<think>") != std::string::npos || value.find("</think>") != std::string::npos) {
        throw RequestError(std::string("Invalid control marker in ") + name, name,
                           "Remove NUL, <|, <think> and </think> markers.");
    }
    return value;
}

/// Convert decimal seconds to hundredths before checking the exact 40 ms grid.
int frames(std::string value) {
    const RequestError invalid("Duration is outside the supported range or off the 40 ms grid", "duration_seconds",
                               "Use a multiple of 0.04 seconds from 0.04 through 30.72.");
    if (value.empty() || value.front() == '-') throw invalid;
    int scale = 2;
    if (const auto e = value.find_first_of("eE"); e != std::string::npos) {
        int exponent;
        auto start = value.data() + e + 1;
        if (*start == '+') ++start;
        if (std::from_chars(start, value.data() + value.size(), exponent).ec != std::errc{} ||
            exponent < -4194304 || exponent > 4194304) throw invalid;
        scale += exponent;
        value.resize(e);
    }
    if (const auto dot = value.find('.'); dot != std::string::npos) {
        scale -= static_cast<int>(value.size() - dot - 1);
        value.erase(dot, 1);
    }
    value.erase(0, value.find_first_not_of('0'));
    while (!value.empty() && value.back() == '0') {
        value.pop_back();
        ++scale;
    }
    if (value.empty() || scale < 0 || value.size() + scale > 4) throw invalid;
    value.append(scale, '0');
    const int hundredths = std::stoi(value);
    if (hundredths % 4 || hundredths / 4 > contract::max_frames) throw invalid;
    return hundredths / 4;
}

Song read_song(const json &input, const std::string &duration) {
    Song song{};
    song.caption = text(input, "caption");
    song.lyrics = text(input, "lyrics");
    song.language = text(input, "language", song.lyrics.empty() ? "zxx" : "");
    song.keyscale = text(input, "keyscale", song.keyscale);
    if (song.caption.find_first_not_of(" \t\n") == std::string::npos)
        throw RequestError("Missing or blank caption", "caption", "Supply a nonblank music description.");
    if (song.caption.size() + song.lyrics.size() > contract::max_text_bytes)
        throw RequestError("Caption and lyrics exceed 4000 UTF-8 bytes",
                           song.caption.size() > contract::max_text_bytes ? "caption" : "lyrics",
                           "Shorten the caption or lyrics.");
    if (song.keyscale.empty() || song.keyscale.size() > 32 || song.keyscale.find('\n') != std::string::npos) {
        throw RequestError("Expected a short keyscale such as C major", "keyscale", "Use a single line of 1 to 32 UTF-8 bytes.");
    }
    if (song.lyrics.empty()) {
        if (song.language != "zxx") throw RequestError("Use zxx for instrumental music", "language", "Omit language or set it to zxx.");
        song.lyrics = "[Instrumental]";
    } else if (song.language.size() != 2 || song.language.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos) {
        throw RequestError("Supply a lowercase two-letter language code with lyrics", "language",
                           "Set language to two lowercase ASCII letters.");
    }
    song.bpm = static_cast<int>(integer(input.value("bpm", json(song.bpm)), "bpm", 1, 300));
    song.timesignature = static_cast<int>(integer(input.value("timesignature", json(song.timesignature)), "timesignature", 1, 16));
    if (input.contains("duration_seconds")) {
        const auto &seconds = input.at("duration_seconds");
        if (!seconds.is_number())
            throw RequestError("Expected a finite JSON number", "duration_seconds",
                               "Use a number from 0.04 to 30.72 in steps of 0.04.");
        song.frames = frames(duration.empty() ? seconds.dump() : duration);
    }
    return song;
}

LanguageModel select_language(const json &input, bool replay, std::optional<LanguageModel> legacy) {
    constexpr auto lm = "language_model_quantization";
    if (input.contains("low_vram") && !input.at("low_vram").is_boolean())
        throw RequestError("Expected true or false", "low_vram", "Omit low_vram on this engine.");
    for (std::string_view key : {"dit_precision", lm}) {
        if (!input.contains(key)) continue;
        const auto &choice = input.at(key);
        if (choice != "8-bit" && choice != "4-bit" && !(key != lm && choice == "BF16"))
            throw RequestError("Invalid precision selection", std::string(key),
                               key == lm && !replay ? "Use 8-bit or 4-bit, or omit the option."
                                                    : "Omit this option for the selected engine and mode.");
    }
    if (legacy && input.contains(lm))
        throw RequestError("Two language model selections", lm, "Remove --language-model or omit the JSON field.");
    for (std::string_view key : {"dit_precision", "low_vram", lm}) {
        if (input.contains(key) && (key != lm || replay))
            throw RequestError(key == lm ? "Replay uses no language model" : "This engine does not support this option",
                               std::string(key),
                               "Remove the option or select a compatible engine and mode.", "unsupported_option");
    }
    if (!input.contains(lm)) return legacy.value_or(LanguageModel::bf16);
    return input.at(lm) == "8-bit" ? LanguageModel::int8 : LanguageModel::int4;
}

} // namespace

Request parse_request(const json &input, std::optional<LanguageModel> legacy, std::string duration) {
    if (!input.is_object()) throw RequestError("Expected a JSON request object", "--request", "Supply one JSON object.");
    Request request{};
    const auto mode = text(input, "mode", "text");
    request.replay = mode == "replay";
    if (!request.replay && mode != "text") throw RequestError("Expected mode text or replay", "mode", "Choose text or replay.");
    std::set<std::string> fields{"mode", "steps", "sampler", "seed", "dit_precision", "low_vram", "language_model_quantization"};
    if (request.replay) fields.insert({"music_tokens", "prompt_ids", "lyric_ids", "noise"});
    else fields.insert({"caption", "lyrics", "language", "keyscale", "bpm", "timesignature", "duration_seconds"});
    for (const auto &[name, value] : input.items()) {
        if (!fields.contains(name)) throw RequestError("Unknown request field: " + name, name, "Remove the unknown field.");
    }
    auto &window = request.window;
    if (input.contains("steps")) window.steps = static_cast<int>(integer(input.at("steps"), "steps", 1, contract::max_steps));
    if (input.contains("seed")) window.seed = integer(input.at("seed"), "seed", 0, std::numeric_limits<std::uint32_t>::max());
    window.sampler = text(input, "sampler", window.sampler);
    if (window.sampler != "midpoint" && window.sampler != "euler" && window.sampler != "ab3") {
        throw RequestError("sampler must be midpoint, euler or ab3", "sampler", "Choose one of the listed samplers.");
    }
    if (request.replay) replay_window(window, input);
    else request.song = read_song(input, duration);
    request.language_model = select_language(input, request.replay, legacy);
    return request;
}

} // namespace one::flash
