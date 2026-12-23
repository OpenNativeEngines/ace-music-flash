#include "tensors.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <ggml.h>
#include <nlohmann/json.hpp>

namespace one::flash {
namespace {

static_assert(std::endian::native == std::endian::little);

unsigned bytes_per_value(const std::string &type) {
    if (type == "I64") return 8;
    if (type == "F32" || type == "I32") return 4;
    if (type == "BF16" || type == "F16") return 2;
    throw std::runtime_error("Unsupported tensor type " + type);
}

std::uint64_t volume(const Shape &shape, std::uint64_t limit) {
    if (shape.size() > 4) throw std::runtime_error("Unexpected tensor rank");
    std::uint64_t count = 1;
    for (auto dim : shape) {
        if (dim <= 0 || std::uint64_t(dim) > limit / count) {
            throw std::runtime_error("Tensor exceeds its data region");
        }
        count *= dim;
    }
    return count;
}

} // namespace

Tensors::Tensors(const std::filesystem::path &path) : file(path, std::ios::binary) {
    file.exceptions(std::ios::badbit | std::ios::failbit);
    const auto size = std::filesystem::file_size(path);
    std::uint64_t length;
    file.read(reinterpret_cast<char *>(&length), sizeof(length));
    if (length > size - 8 || length > 16 * 1024 * 1024) {
        throw std::runtime_error("Invalid safetensors header length");
    }
    std::string header(length, '\0');
    file.read(header.data(), length);
    const auto data_start = 8 + length;
    const auto metadata = nlohmann::json::parse(header);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (const auto &[name, value] : metadata.items()) {
        if (name == "__metadata__") continue;
        const auto shape = value.at("shape").get<Shape>();
        const auto type = value.at("dtype").get<std::string>();
        const auto &offsets = value.at("data_offsets");
        const auto start = offsets.at(0).get<std::uint64_t>();
        const auto end = offsets.at(1).get<std::uint64_t>();
        if (offsets.size() != 2 || start >= end || end > size - data_start) {
            throw std::runtime_error("Invalid data range for " + name);
        }
        const auto bytes = bytes_per_value(type);
        const auto count = volume(shape, (end - start) / bytes);
        if (count * bytes != end - start) throw std::runtime_error("Size mismatch for " + name);
        index.emplace(name, Entry{shape, type, data_start + start, count});
        ranges.emplace_back(start, end);
    }
    std::ranges::sort(ranges);
    std::uint64_t next = 0;
    for (auto [start, end] : ranges) {
        if (start != next) throw std::runtime_error("Overlapping or disjoint tensor data");
        next = end;
    }
    if (index.empty() || next != size - data_start) throw std::runtime_error("Incomplete tensor index");
}

const Tensors::Entry &Tensors::at(const std::string &name) const {
    const auto it = index.find(name);
    if (it == index.end()) throw std::runtime_error("Missing tensor " + name);
    return it->second;
}

const Shape &Tensors::shape(const std::string &name) const {
    return at(name).shape;
}

Values Tensors::slice(const Entry &entry, std::uint64_t start, std::uint64_t count) {
    if (entry.dtype.starts_with('I')) throw std::runtime_error("Expected BF16, F16 or F32 weights");
    const auto bytes = bytes_per_value(entry.dtype);
    file.seekg(entry.offset + start * bytes);
    Values result(count);
    if (entry.dtype == "F32") {
        file.read(reinterpret_cast<char *>(result.data()), count * bytes);
    } else {
        std::vector<std::uint16_t> raw(count);
        file.read(reinterpret_cast<char *>(raw.data()), count * bytes);
        if (entry.dtype == "BF16") {
            std::ranges::transform(raw, result.begin(), [](std::uint32_t x) {
                return std::bit_cast<float>(x << 16);
            });
        } else {
            ggml_fp16_to_fp32_row(raw.data(), result.data(), count);
        }
    }
    return result;
}

Values Tensors::read(const std::string &name) {
    const auto &entry = at(name);
    return slice(entry, 0, entry.count);
}

Values Tensors::block(const std::string &name, std::size_t offset, std::size_t count) {
    const auto &entry = at(name);
    if (offset > entry.count || count > entry.count - offset) throw std::runtime_error("Invalid range for " + name);
    return slice(entry, offset, count);
}

Values Tensors::row(const std::string &name, std::size_t id) {
    const auto &entry = at(name);
    if (entry.shape.size() != 2 || id >= std::size_t(entry.shape.front())) {
        throw std::invalid_argument("Token outside embedding table " + name);
    }
    const auto width = entry.shape.back();
    return slice(entry, id * width, width);
}

template<class T>
std::vector<T> Tensors::integers(const std::string &name) {
    const auto &entry = at(name);
    if (entry.dtype != "I" + std::to_string(8 * sizeof(T))) throw std::runtime_error("Unexpected type of " + name);
    std::vector<T> result(entry.count);
    file.seekg(entry.offset);
    file.read(reinterpret_cast<char *>(result.data()), result.size() * sizeof(T));
    return result;
}

template std::vector<std::int64_t> Tensors::integers(const std::string &);
template std::vector<std::uint32_t> Tensors::integers(const std::string &);

} // namespace one::flash
