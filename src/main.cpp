#include "cli.hpp"
#include "render.hpp"

namespace {

using namespace one::flash;
using namespace one::flash::cli;

int run(int argc, Path::value_type **argv) {
    const auto command = argc > 1 ? Path(argv[1]).string() : "";
    if (command.empty()) throw RequestError("Missing command", nullptr, "Use describe, check or generate_audio.");
    if (command != "describe" && command != "check" && command != "generate_audio")
        return failure(2, "unsupported_operation", "Unknown operation", nullptr, "Use describe, check or generate_audio.");
    Options options(argc, argv, 2);
    if (command == "describe") {
        options.validate();
        std::cout << describe() << '\n';
        return 0;
    }
    const auto selected = options.take("--device");
    const auto device = selected.empty() ? "Vulkan0" : selected.string();
    const auto model = options.take("--model");
    const auto path = options.take("--request");
    const auto language = language_model(options);
    if (command == "check") {
        const auto mode = options.take("--mode").string();
        options.validate();
        if (!mode.empty() && mode != "replay" && mode != "text")
            throw RequestError("Expected mode text or replay", "--mode", "Use --mode text or --mode replay.");
        Request request;
        request.replay = mode == "replay";
        request.language_model = language.value_or(LanguageModel::bf16);
        if (!path.empty()) {
            request = read_request(path, language);
            if (!mode.empty() && request.replay != (mode == "replay"))
                throw RequestError("Mode disagrees with request", "--mode", "Omit --mode when passing a request.");
        }
        if (!model.empty()) {
            verify_model(model, request.replay, request.language_model);
            if (!path.empty()) check_inputs(request, model);
        }
        json report{{"available", nullptr}, {"device", nullptr}, {"model_verified", !model.empty()},
                    {"request_check", path.empty() ? "unchecked" : model.empty() ? "static" : "verified"}};
        if (path.empty() || !selected.empty() || !model.empty()) {
            report["description"] = check_device(device);
            report["device"] = device;
            report["available"] = true;
        }
        std::cout << report << '\n';
        return 0;
    }
    const auto draft = options.take("--draft");
    const auto output = options.take("--output");
    const auto latents = options.take("--latents");
    options.validate();
    if (draft.empty())
        return failure(2, "draft_required", "Generation is experimental", "--draft", "Pass --draft to opt in.");
    const Generation generation{Options::required("--model", model), Options::required("--request", path),
                                Options::required("--output", output), latents, device, language};
    std::cout << generate_audio(generation) << '\n';
    return 0;
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    return one::flash::cli::invoke(argc, argv, run);
}
