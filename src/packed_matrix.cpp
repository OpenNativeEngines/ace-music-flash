#include "packed_matrix.hpp"

#include <bit>
#include <cmath>
#include <ggml-quants.h>
#include <stdexcept>

namespace one::flash {
namespace {

/// Every scale of the released files fits FP16 exactly, except for groups of zeros. Minimums can round.
ggml_fp16_t half(float value) {
    const auto result = ggml_fp32_to_fp16(value);
    if (!std::isfinite(ggml_fp16_to_fp32(result))) throw std::runtime_error("Quantization scale exceeds FP16");
    return result;
}

/// Four-bit values start with the low half of each byte.
unsigned nibble(const std::uint8_t *bytes, std::size_t index) {
    return bytes[index / 2] >> (index % 2 * 4) & 15;
}

template<class Block>
void store(ggml_tensor *tensor, const std::vector<Block> &blocks) {
    if (blocks.size() * sizeof(Block) != ggml_nbytes(tensor)) {
        throw std::runtime_error(std::string("Mismatched quantized weight ") + ggml_get_name(tensor));
    }
    ggml_backend_tensor_set(tensor, blocks.data(), 0, ggml_nbytes(tensor));
}

} // namespace

PackedMatrix::PackedMatrix(Tensors &file, std::string name)
    : file(file), name(std::move(name)), asymmetric(file.contains(this->name + "_zero_point")) {
    const auto &scale = file.shape(this->name + "_scale");
    const auto original = file.integers<std::int64_t>(this->name + "_shape");
    if (scale.size() != 2 || original != Shape{scale[0], scale[1] * group_size}) {
        throw std::runtime_error("Expected quantized groups of 32 values in " + this->name);
    }
    height = scale[0];
    groups = scale[1];
    const auto words = groups * (asymmetric ? 4 : 8);
    if (file.shape(this->name + "_packed") != Shape{height, words} ||
        (asymmetric && file.shape(this->name + "_zero_point") != Shape{(height + 7) / 8, groups})) {
        throw std::runtime_error("Expected symmetric int8 or asymmetric int4 values in " + this->name);
    }
}

void PackedMatrix::upload(ggml_tensor *tensor) const {
    asymmetric ? upload_int4(tensor) : upload_int8(tensor);
}

/// The file adds 128 to each signed value.
void PackedMatrix::upload_int8(ggml_tensor *tensor) const {
    const auto scales = file.read(name + "_scale");
    const auto words = file.integers<std::uint32_t>(name + "_packed");
    const auto *source = reinterpret_cast<const std::uint8_t *>(words.data());
    std::vector<block_q8_0> blocks(scales.size());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        blocks[i].d = half(scales[i]);
        for (auto &value : blocks[i].qs) value = std::bit_cast<std::int8_t>(std::uint8_t(*source++ ^ 128));
    }
    store(tensor, blocks);
}

/// The file adds 8 to values and zero points, which cancels out in value * scale - zero * scale.
/// It packs zero points down the rows, eight to a word. ggml interleaves both halves of a block.
void PackedMatrix::upload_int4(ggml_tensor *tensor) const {
    const auto scales = file.read(name + "_scale");
    const auto words = file.integers<std::uint32_t>(name + "_packed");
    const auto zeros = file.integers<std::uint32_t>(name + "_zero_point");
    const auto *source = reinterpret_cast<const std::uint8_t *>(words.data());
    std::vector<block_q4_1> blocks(scales.size());
    for (std::size_t i = 0; i < blocks.size(); ++i, source += group_size / 2) {
        const auto row = i / groups;
        const auto zero = zeros[row / 8 * groups + i % groups] >> (row % 8 * 4) & 15;
        blocks[i].d = half(scales[i]);
        blocks[i].m = half(-scales[i] * static_cast<float>(zero));
        for (std::size_t j = 0; j < group_size / 2; ++j) {
            blocks[i].qs[j] = static_cast<std::uint8_t>(nibble(source, j) | nibble(source, j + group_size / 2) << 4);
        }
    }
    store(tensor, blocks);
}

} // namespace one::flash
