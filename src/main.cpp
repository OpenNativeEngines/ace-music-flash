#include <one/flash.hpp>
#include "model.hpp"
#include "output.hpp"
#include "request.hpp"
#include <algorithm>
#include <iostream>
#include <llama.h>
#include <map>

namespace {

using namespace one::flash;
using nlohmann::json;
using Path = std::filesystem::path;

int failure(int status, const char *code, const std::string &message) {
    const json error{{"code", code}, {"message", message}};
    std::cout << json{{"available", false}, {"error", error}}.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
    return status;
}

class Options {
public:
    Options(int argc, Path::value_type **argv) {
        for (int i = 2; i < argc; ++i) {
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

LanguageModel language_model(Options &options) {
    const auto name = options.take("--language-model", "lm").string();
    const auto match = std::ranges::find(language_models, name);
    if (match == language_models.end()) throw RequestError("Expected language model lm, lm-int8 or lm-int4");
    return static_cast<LanguageModel>(match - language_models.begin());
}

int run(int argc, Path::value_type **argv) {
    llama_log_set([](ggml_log_level level, const char *text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    const auto command = argc > 1 ? Path(argv[1]).string() : "";
    Options options(argc, argv);
    if (command == "describe") {
        options.validate();
        std::cout << describe() << '\n';
        return 0;
    }
    const auto device = options.take("--device", "Vulkan0").string();
    if (command == "check") {
        const auto model = options.take("--model");
        const auto mode = options.take("--mode", "text").string();
        const auto language = language_model(options);
        options.validate();
        if (mode != "replay" && mode != "text") throw RequestError("Expected mode text or replay");
        if (!model.empty()) verify_model(model, mode == "replay", language);
        const auto description = check_device(device);
        std::cout << json{{"device", device}, {"description", description}, {"available", true},
                          {"model_verified", !model.empty()}} << '\n';
        return 0;
    }
    if (command == "generate_audio") {
        if (options.take("--draft").empty()) {
            return failure(2, "draft_required", "Use --draft to opt into this experimental operation");
        }
        const Generation generation{options.required("--model"), options.required("--request"),
                                    options.required("--output"), options.take("--latents"), device, language_model(options)};
        options.validate();
        std::cout << generate_audio(generation) << '\n';
        return 0;
    }
    throw RequestError("Use describe, check or generate_audio");
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) try {
#else
int main(int argc, char **argv) try {
#endif
    return run(argc, argv);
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
