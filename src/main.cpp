#include "cli.hpp"

namespace {

using namespace one::flash;
using namespace one::flash::cli;

int run(int argc, Path::value_type **argv) {
    const auto command = argc > 1 ? Path(argv[1]).string() : "";
    Options options(argc, argv, 2);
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
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    return one::flash::cli::invoke(argc, argv, run);
}
