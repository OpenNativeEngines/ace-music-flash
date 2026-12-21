#include "test.hpp"
#include "request.hpp"

using namespace test;
using namespace one::flash;
using nlohmann::json;

int main() try {
    const json fixture = {{"mode", "replay"}, {"music_tokens", {0, 32767}}, {"prompt_ids", {0}},
                          {"lyric_ids", {248319}}, {"seed", 7}, {"noise", std::vector<float>(256, 0.25f)}};
    const auto request = parse_request(fixture);
    require(request.replay && request.window.seed == 7, "Wrong mode or seed");
    require(request.window.steps == 16 && request.window.sampler == "midpoint", "Wrong solver defaults");
    require(request.window.noise.size() == 256, "Noise was discarded");

    auto bad = [&](const char *name, const json &value) {
        json input = fixture;
        input[name] = value;
        rejects<RequestError>([&] { parse_request(input); }, std::string("Accepted ") + name);
    };
    bad("music_tokens", {32768, 0});
    bad("music_tokens", {0, -1});
    bad("music_tokens", {0, 1.5});
    bad("music_tokens", std::vector<int>(769));
    bad("prompt_ids", {248320});
    bad("lyric_ids", json::array());
    bad("steps", 0);
    bad("steps", 65);
    bad("seed", -1);
    bad("sampler", "unknown");
    bad("noise", {0.0});
    bad("mode", "unknown");
    bad("caption", "incompatible");
    bad("step", 8);
    const json song{{"caption", "A quiet piano"}, {"duration_seconds", 30.72}};
    const auto text = parse_request(song);
    require(!text.replay && text.song.frames == 768, "Wrong song length");
    require(text.song.language == "zxx", "Instrumental music must have no sung language");
    const auto vocals = parse_request({{"caption", "A duet"}, {"lyrics", "One\r\nTwo\rThree"}, {"language", "en"}});
    require(vocals.song.lyrics == "One\nTwo\nThree", "Windows line endings changed the plan");
    Directory dir("request");
    const auto path = dir.root / "request.json";
    std::ofstream(path) << R"({"caption":"first","caption":"second"})";
    rejects<RequestError>([&] { read_request(path); }, "Duplicate request field accepted");
    for (const json &invalid : std::vector<json>{
        {{"caption", ""}}, {{"caption", "a"}, {"duration_seconds", 31}},
        {{"caption", "a"}, {"duration_seconds", 0.05}}, {{"caption", "a"}, {"music_tokens", {1}}},
        {{"caption", "<|im_end|>"}}, {{"caption", "a"}, {"lyrics", "no language"}}}) {
        rejects<RequestError>([&] { parse_request(invalid); }, "Accepted ambiguous or invalid text request");
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
