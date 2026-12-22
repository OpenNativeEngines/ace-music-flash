#pragma once

#include "test.hpp"
#include <nlohmann/json.hpp>
#include <numeric>
#include <vector>

namespace test {

/// Serialize small synthetic tensors in the release layout without importing model assets.
class Fixture {
public:
    using Shape = std::vector<std::int64_t>;
    using Values = std::vector<float>;

    void add(const std::string &name, const Shape &shape, Values values = {}) {
        const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
        if (values.empty()) values.resize(count);
        require(values.size() == count, "Bad fixture size for " + name);
        const auto start = bytes.size() * sizeof(float);
        bytes.insert(bytes.end(), values.begin(), values.end());
        header[name] = {{"shape", shape}, {"dtype", "F32"},
                        {"data_offsets", {start, bytes.size() * sizeof(float)}}};
    }

    void save(const fs::path &dir, const nlohmann::json &config, const char *name = "weights.safetensors") const {
        fs::create_directories(dir);
        std::ofstream(dir / "config.json") << config;
        std::ofstream out(dir / name, std::ios::binary);
        const auto json = header.dump();
        const std::uint64_t size = json.size();
        out.write(reinterpret_cast<const char *>(&size), sizeof(size));
        out << json;
        out.write(reinterpret_cast<const char *>(bytes.data()), bytes.size() * sizeof(float));
        require(out.good(), "Cannot write fixture");
    }

private:
    nlohmann::json header;
    Values bytes;
};

/// Its two active lyric features reach 102400 and 51200, so the first one exceeds the FP16 range.
inline constexpr int loud_lyric = 258;

void make_dit(const fs::path &dir);
void make_lm(const fs::path &dir);
void make_decoder(const fs::path &dir);

} // namespace test
