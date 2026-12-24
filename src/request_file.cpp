#include "request.hpp"
#include <algorithm>
#include <fstream>
#include <set>
#include <string_view>

namespace one::flash {
namespace {

using nlohmann::json;

std::string read_file(const std::filesystem::path &path) {
    constexpr auto limit = 4 * 1024 * 1024;
    constexpr auto hint = "Pass a readable local UTF-8 JSON file up to 4 MiB.";
    std::error_code ec;
    const auto status = std::filesystem::status(path, ec);
    if (status.type() == std::filesystem::file_type::not_found)
        throw RequestError("Request file does not exist", "--request", hint);
    if (!std::filesystem::is_regular_file(status))
        throw RequestError("Request path is not a readable regular file", "--request", hint);
    std::ifstream file(path, std::ios::binary);
    if (!file) throw RequestError("Cannot open request file", "--request", hint);
    std::string data(limit + 1, '\0');
    file.read(data.data(), data.size());
    data.resize(file.gcount());
    if (file.bad()) throw RequestError("Cannot read request file", "--request", hint);
    if (data.size() > limit) throw RequestError("Request exceeds 4 MiB", "--request", hint);
    if (data.find('\0') != std::string::npos)
        throw RequestError("Unexpected NUL byte", "--request", hint);
    return data;
}

/// Keep only the root object and flat arrays. Nested values are invalid for every
/// request field, but still need syntax and duplicate-key validation.
class RequestParser final : public nlohmann::json_sax<json> {
public:
    json input;
    std::string duration;
    std::size_t overflow_length = 0;

    bool start_object(std::size_t) override {
        if (depth == 0) input = json::object();
        else add(nullptr);
        ++depth;
        keys.emplace_back();
        return true;
    }

    bool end_object() override {
        --depth;
        keys.pop_back();
        return true;
    }

    bool start_array(std::size_t) override {
        if (depth == 1 && input.is_object()) input[name] = json::array();
        else add(nullptr);
        ++depth;
        return true;
    }

    bool end_array() override {
        --depth;
        return true;
    }

    bool key(std::string &key) override {
        if (!keys.back().insert(key).second)
            throw RequestError("Duplicate request field: " + key, "--request", "Supply each JSON key only once.");
        if (depth == 1) name = key;
        return true;
    }

    bool number_float(double value, const std::string &literal) override {
        if (depth == 1 && name == "duration_seconds") duration = literal;
        return add(value);
    }

    bool number_integer(number_integer_t value) override { return add(value); }
    bool number_unsigned(number_unsigned_t value) override { return add(value); }
    bool boolean(bool value) override { return add(value); }
    bool null() override { return add(nullptr); }
    bool string(std::string &value) override { return add(std::move(value)); }
    bool binary(binary_t &) override { return false; }

    bool parse_error(std::size_t, const std::string &token, const json::exception &error) override {
        if (error.id == 406) {
            overflow_length = token.size();
            return false;
        }
        throw RequestError(error.what(), "--request", "Supply one valid UTF-8 JSON object.");
    }

private:
    bool add(json value) {
        if (!input.is_object()) return true;
        if (depth == 1) input[name] = std::move(value);
        if (depth == 2 && input[name].is_array()) input[name].push_back(std::move(value));
        return true;
    }

    int depth = 0;
    std::string name;
    std::vector<std::set<std::string>> keys;
};

/// Leave syntax errors to the full parser so it reports file-relative positions.
bool overflows(std::string_view literal) try {
    RequestParser number;
    if (json::sax_parse(literal, &number)) return false;
    return number.overflow_length == literal.size();
} catch (const RequestError &) {
    return false;
}

/// JSON numbers can exceed double. On overflow, mark only those literals as null (invalid
/// for every field) so syntax, duplicate keys and mode still take precedence over bounds.
void mark_overflows(std::string &data) {
    bool quoted = false;
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (data[i] == '"') quoted = !quoted;
        else if (quoted && data[i] == '\\') ++i;
        else if (!quoted && (data[i] == '-' || (data[i] >= '0' && data[i] <= '9'))) {
            const auto start = i;
            i = data.find_first_not_of("0123456789+-.eE", start);
            if (i == std::string::npos) i = data.size();
            if (overflows(std::string_view(data).substr(start, i - start))) {
                data.replace(start, 4, "null");
                std::fill(data.begin() + start + 4, data.begin() + i, ' ');
            }
            --i;
        }
    }
}

} // namespace

Request read_request(const std::filesystem::path &path, std::optional<LanguageModel> legacy) {
    auto data = read_file(path);
    RequestParser parser;
    if (!json::sax_parse(data, &parser)) {
        mark_overflows(data);
        parser = RequestParser{};
        if (!json::sax_parse(data, &parser))
            throw RequestError("Malformed number", "--request", "Use valid JSON number syntax.");
    }
    return parse_request(parser.input, legacy, parser.duration);
}

} // namespace one::flash
