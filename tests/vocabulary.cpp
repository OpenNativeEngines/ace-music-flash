#include "test.hpp"
#include "vocabulary.hpp"
#include <nlohmann/json.hpp>

using namespace one::flash;
using namespace test;

int main() try {
    Directory dir("vocabulary");
    const auto path = dir.root / "tokenizer.json";
    const nlohmann::json input = {
        {"model", {{"type", "BPE"}, {"vocab", {{"H", 0}, {"i", 1}, {"!", 2}, {"Ċ", 3}, {"Hi", 4}}},
                   {"merges", nlohmann::json::array({nlohmann::json::array({"H", "i"})})}}},
        {"added_tokens", {{{"content", "<|endoftext|>"}, {"id", 5}, {"special", true}},
                          {{"content", "<|im_end|>"}, {"id", 6}, {"special", true}}}}
    };
    std::ofstream(path, std::ios::binary) << input;
    const auto tokenizer = load_tokenizer(path);
    const auto ids = tokenize(tokenizer.get(), "Hi!\n<|endoftext|>");
    require(ids == std::vector<std::int32_t>{4, 2, 3, 5}, "Unexpected BPE IDs: " + nlohmann::json(ids).dump());
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
