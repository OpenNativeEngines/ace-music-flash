#include "request.hpp"
#include <fstream>
#include <set>

namespace one::flash {
namespace {

using nlohmann::json;
using Parser = nlohmann::detail::json_sax_dom_parser<json, nlohmann::detail::input_stream_adapter>;

/// Preserve the original decimal before conversion to double and reject duplicate keys per object.
class RequestParser : public Parser {
public:
    using Parser::Parser;
    std::string duration;

    bool start_object(std::size_t count) {
        enter();
        keys.emplace_back();
        return Parser::start_object(count);
    }

    bool end_object() {
        --depth;
        keys.pop_back();
        return Parser::end_object();
    }

    bool start_array(std::size_t count) {
        enter();
        return Parser::start_array(count);
    }

    bool end_array() {
        --depth;
        return Parser::end_array();
    }

    bool key(std::string &name) {
        if (!keys.back().insert(name).second) throw RequestError("Duplicate request field: " + name);
        is_duration = depth == 1 && name == "duration_seconds";
        return Parser::key(name);
    }

    bool number_float(double value, const std::string &literal) {
        if (depth == 1 && is_duration) duration = literal;
        return Parser::number_float(value, literal);
    }

private:
    void enter() {
        if (++depth > 5) throw RequestError("Unexpected JSON nesting");
    }

    int depth = 0;
    bool is_duration = false;
    std::vector<std::set<std::string>> keys;
};

} // namespace

Request read_request(const std::filesystem::path &path, std::optional<LanguageModel> legacy) try {
    constexpr auto limit = 4 * 1024 * 1024;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || std::filesystem::file_size(path, ec) > limit)
        throw RequestError("Expected a local JSON file up to 4 MiB");
    std::ifstream file(path, std::ios::binary);
    std::string data(limit + 1, '\0');
    file.read(data.data(), data.size());
    data.resize(file.gcount());
    if (file.bad() || data.empty() || data.size() > limit || data.find('\0') != std::string::npos)
        throw RequestError("Expected a readable UTF-8 JSON file up to 4 MiB");
    json input;
    RequestParser parser(input);
    json::sax_parse(data, &parser);
    return parse_request(input, legacy, parser.duration);
} catch (const json::exception &error) {
    throw RequestError(error.what(), "--request", "Supply one valid UTF-8 JSON object with unique keys.");
}

} // namespace one::flash
