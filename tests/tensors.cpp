#include "test.hpp"
#include "tensors.hpp"
#include <cstdint>

using namespace one::flash;
using namespace test;

int main() try {
    Directory dir("test-tensors");
    const auto path = dir.root / "example.safetensors";
    auto write = [&](const std::string &header) {
        const std::uint64_t size = header.size();
        const std::uint16_t values[] = {0x3f80, 0x4000, 0xbf00, 0x4040};
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(&size), sizeof(size));
        out << header;
        out.write(reinterpret_cast<const char *>(values), sizeof(values));
    };

    write(R"({"w":{"shape":[2,2],"dtype":"BF16","data_offsets":[0,8]}})");
    {
        Tensors file(path);
        require(file.shape("w") == Shape{2, 2}, "Missing shape");
        require(file.read("w") == Values{1, 2, -0.5f, 3}, "BF16 conversion failed");
        require(file.row("w", 1) == Values{-0.5f, 3}, "Wrong embedding row");
        rejects([&] { file.row("w", 2); }, "Read beyond the last row");
        rejects([&] { file.read("missing"); }, "Accepted missing weights");
        rejects([&] { file.integers<std::uint32_t>("w"); }, "Read BF16 weights as integers");
    }
    write(R"({"w":{"shape":[2],"dtype":"I32","data_offsets":[0,8]}})");
    {
        Tensors file(path);
        require(file.integers<std::uint32_t>("w") == std::vector<std::uint32_t>{0x40003f80, 0x4040bf00}, "Integers changed");
        rejects([&] { file.integers<std::int64_t>("w"); }, "Ignored the integer width");
        rejects([&] { file.read("w"); }, "Read integers as weights");
    }
    for (const auto *header : {
        R"({"w":{"shape":[2,2],"dtype":"F32","data_offsets":[0,16]}})",
        R"({"w":{"shape":[2,2],"dtype":"I16","data_offsets":[0,8]}})",
        R"({"w":{"shape":[2,3],"dtype":"BF16","data_offsets":[0,8]}})",
        R"({"w":{"shape":[9223372036854775807,2],"dtype":"BF16","data_offsets":[0,8]}})",
        R"({"w":{"shape":[2,2],"dtype":"BF16","data_offsets":[0,8]},"x":{"shape":[],"dtype":"F32","data_offsets":[4,8]}})"
    }) {
        write(header);
        rejects([&] { Tensors invalid(path); }, "Invalid tensor metadata accepted");
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
