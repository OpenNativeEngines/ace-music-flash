#pragma once

#include <one/flash.hpp>
#include "model.hpp"
#include "output.hpp"
#include "request.hpp"
#include <algorithm>
#include <iostream>
#include <llama.h>
#include <map>

namespace one::flash::cli {

using nlohmann::json;
using Path = std::filesystem::path;

inline int failure(int status, const std::string &code, const std::string &message,
                   const json &field, const std::string &hint) {
    const json error{{"code", code}, {"message", message}, {"field", field}, {"hint", hint}};
    std::cout << json{{"available", false}, {"error", error}}.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
    return status;
}

class Options {
public:
    Options(int argc, Path::value_type **argv, int first) {
        for (int i = first; i < argc; ++i) {
            const auto key = Path(argv[i]).string();
            if (!key.starts_with("--"))
                throw RequestError("Unexpected positional argument", nullptr, "Remove the extra argument.");
            if (values.contains(key))
                throw RequestError("Unexpected argument: " + key, key, "Use each supported flag once.");
            if (key == "--draft") {
                values[key] = "yes";
            } else {
                if (++i == argc || Path(argv[i]).empty() || Path(argv[i]).native().starts_with(Path("--").native()))
                    throw RequestError("Missing value for " + key, key, "Pass a nonempty value after the flag.");
                values.emplace(key, argv[i]);
            }
        }
    }

    Path take(const char *key, Path fallback = {}) {
        auto item = values.extract(key);
        return item.empty() ? fallback : item.mapped();
    }

    static Path required(const char *key, const Path &value) {
        if (value.empty())
            throw RequestError(std::string("Missing required argument ") + key, key, "Supply the missing flag and its value.");
        return value;
    }

    void validate() const {
        if (!values.empty()) throw RequestError("Unexpected option: " + values.begin()->first,
                                                values.begin()->first, "Remove the unexpected flag.");
    }

private:
    std::map<std::string, Path> values;
};

/// Distinguish an explicit legacy folder from an omitted selection.
inline std::optional<LanguageModel> language_model(Options &options) {
    const auto name = options.take("--language-model").string();
    if (name.empty()) return {};
    const auto match = std::ranges::find(language_models, name);
    if (match == language_models.end())
        throw RequestError("Expected language model lm, lm-int8 or lm-int4", "--language-model",
                           "Select a folder listed in language_models.");
    return static_cast<LanguageModel>(match - language_models.begin());
}

/// Keep command errors and diagnostics identical across the two executables.
inline int invoke(int argc, Path::value_type **argv, auto command) try {
    llama_log_set([](ggml_log_level level, const char *text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    return command(argc, argv);
} catch (const RequestError &e) {
    return failure(2, e.code, e.what(), e.field, e.hint);
} catch (const DeviceUnavailable &e) {
    return failure(3, "device_unavailable", e.what(), "--device", "Select an installed Vulkan adapter and check its driver.");
} catch (const ModelMissing &e) {
    return failure(4, "model_missing", e.what(), "--model", "Supply the complete local checkpoint for the selected variant.");
} catch (const ModelError &e) {
    return failure(4, "model_invalid", e.what(), "--model", "Verify file permissions, integrity and the revision in describe.");
} catch (const OutputError &e) {
    return failure(5, "output_failed", e.what(), e.field, "Choose fresh writable paths and check the audio data.");
} catch (const std::exception &e) {
    return failure(6, "inference_failed", e.what(), nullptr, "Check diagnostics and available device memory.");
}

} // namespace one::flash::cli
