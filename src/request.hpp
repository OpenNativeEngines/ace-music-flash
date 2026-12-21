#pragma once

#include "inference.hpp"
#include "contract.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace one::flash {

class RequestError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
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
    bool replay;
    Window window;
    Song song;
};

Request parse_request(const nlohmann::json &input);
Request read_request(const std::filesystem::path &path);

} // namespace one::flash
