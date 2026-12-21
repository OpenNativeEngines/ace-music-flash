#pragma once

#include <one/flash.hpp>
#include "model.hpp"
#include "output.hpp"
#include "request.hpp"
#include <iostream>
#include <llama.h>
#include <map>

namespace one::flash::cli {

using nlohmann::json;
using Path = std::filesystem::path;

inline int failure(int status, const char *code, const std::string &message) {
    const json error{{"code", code}, {"message", message}};
    std::cout << json{{"available", false}, {"error", error}}.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
    return status;
}

class Options {
public:
    Options(int argc, Path::value_type **argv, int first) {
        for (int i = first; i < argc; ++i) {
            const auto key = Path(argv[i]).string();
            if (!key.starts_with("--") || values.contains(key)) throw RequestError("Unexpected argument: " + key);
            if (key == "--draft") {
                values[key] = "yes";
            } else {
                if (++i == argc || Path(argv[i]).empty()) throw RequestError("Missing value for " + key);
                values.emplace(key, argv[i]);
            }
        }
    }

    Path take(const char *key, Path fallback = {}) {
        auto item = values.extract(key);
        return item.empty() ? fallback : item.mapped();
    }

    Path required(const char *key) {
        const auto value = take(key);
        if (value.empty()) throw RequestError(std::string("Missing required argument ") + key);
        return value;
    }

    void validate() const {
        if (!values.empty()) throw RequestError("Unexpected option: " + values.begin()->first);
    }

private:
    std::map<std::string, Path> values;
};

/// Keep command errors and diagnostics identical across the two executables.
inline int invoke(int argc, Path::value_type **argv, auto command) try {
    llama_log_set([](ggml_log_level level, const char *text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    return command(argc, argv);
} catch (const RequestError &e) {
    return failure(2, "invalid_request", e.what());
} catch (const DeviceUnavailable &e) {
    return failure(3, "device_unavailable", e.what());
} catch (const ModelError &e) {
    return failure(4, "model_invalid", e.what());
} catch (const OutputError &e) {
    return failure(5, "output_failed", e.what());
} catch (const std::exception &e) {
    return failure(6, "inference_failed", e.what());
}

} // namespace one::flash::cli
