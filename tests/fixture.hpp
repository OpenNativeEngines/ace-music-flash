#pragma once

#include "test.hpp"
#include <map>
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
        if (values.empty()) values.resize(volume(shape));
        replace(name, "F32", shape, values);
    }

    /// Store a tensor of any type. A second one with the same name takes the place of the first.
    template<class T>
    void replace(const std::string &name, const char *type, const Shape &shape, const std::vector<T> &values) {
        require(values.size() == volume(shape), "Bad fixture size for " + name);
        const auto *bytes = reinterpret_cast<const char *>(values.data());
        tensors[name] = {type, shape, {bytes, values.size() * sizeof(T)}};
    }

    /// Store a matrix as pack-quantized writes it. The callbacks return unsigned values by row and column
    /// and unsigned zero points by row and group. Only four-bit matrices have zero points.
    template<class Value, class Zero>
    void pack(const std::string &name, const Shape &shape, int bits, const Values &scales, Value &&value, Zero &&zero) {
        const auto rows = static_cast<int>(shape.at(0)), columns = static_cast<int>(shape.at(1)), groups = columns / 32;
        const int per_word = 32 / bits;
        std::vector<std::uint32_t> words(rows * columns / per_word), zeros((rows + 7) / 8 * groups);
        for (int i = 0; i < rows * columns; ++i) {
            words[i / per_word] |= std::uint32_t(value(i / columns, i % columns)) << i % per_word * bits;
        }
        for (int i = 0; i < rows * groups; ++i) {
            const int row = i / groups, group = i % groups;
            zeros[row / 8 * groups + group] |= std::uint32_t(zero(row, group)) << row % 8 * 4;
        }
        replace(name + "_packed", "I32", {rows, columns / per_word}, words);
        replace(name + "_scale", "F32", {rows, groups}, scales);
        replace(name + "_shape", "I64", {2}, shape);
        if (bits == 4) replace(name + "_zero_point", "I32", {(rows + 7) / 8, groups}, zeros);
    }

    void save(const fs::path &dir, const nlohmann::json &config, const char *name = "weights.safetensors") const {
        fs::create_directories(dir);
        std::ofstream(dir / "config.json") << config;
        std::ofstream out(dir / name, std::ios::binary);
        nlohmann::json header;
        std::size_t start = 0;
        for (const auto &[key, tensor] : tensors) {
            const auto end = start + tensor.bytes.size();
            header[key] = {{"shape", tensor.shape}, {"dtype", tensor.type}, {"data_offsets", {start, end}}};
            start = end;
        }
        const auto json = header.dump();
        const std::uint64_t size = json.size();
        out.write(reinterpret_cast<const char *>(&size), sizeof(size));
        out << json;
        for (const auto &[key, tensor] : tensors) out << tensor.bytes;
        require(out.good(), "Cannot write fixture");
    }

private:
    struct Tensor {
        std::string type;
        Shape shape;
        std::string bytes;
    };

    static std::size_t volume(const Shape &shape) {
        return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
    }

    std::map<std::string, Tensor> tensors;
};

inline constexpr int dit_text_rows = 260;
inline constexpr int non_finite_lyric_id = dit_text_rows - 1;

void make_dit(const fs::path &dir);
/// Store linear layers with 32, 8 or 4 bits per value, like the released folders lm, lm-int8 and lm-int4.
void make_lm(const fs::path &dir, int bits = 32);
void make_decoder(const fs::path &dir);

} // namespace test
