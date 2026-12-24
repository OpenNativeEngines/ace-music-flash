#pragma once

#include <one/flash.hpp>
#include "inference.hpp"
#include "contract.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace one::flash {

class RequestError : public std::invalid_argument {
public:
    RequestError(std::string message, std::string field = "--request",
                 std::string hint = "Correct the indicated input using the draft request guide.",
                 std::string code = "invalid_request")
        : std::invalid_argument(message), field(field), hint(hint), code(code) {}

    std::string field, hint, code;
};

struct Song {
    std::string caption;
    std::string lyrics;
    std::string language;
    std::string keyscale = "C major";
    int bpm = 120;
    int timesignature = 4;
    int frames = 30 * contract::frames_per_second;
};

struct Request {
    bool replay = false;
    LanguageModel language_model = LanguageModel::bf16;
    Window window;
    Song song;
};

Request parse_request(const nlohmann::json &input, std::optional<LanguageModel> legacy = {},
                      std::string duration = {});
Request read_request(const std::filesystem::path &path, std::optional<LanguageModel> legacy = {});

} // namespace one::flash
