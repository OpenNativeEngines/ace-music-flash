#include "fixture.hpp"
#include "packed_matrix.hpp"
#include <cmath>
#include <functional>
#include <ggml-cpu.h>
#include <limits>

using namespace one::flash;
using namespace test;

namespace {

constexpr int rows = 9;
constexpr int columns = 64;
constexpr int groups = columns / 32;

/// Include a large scale, one whose minimums round, a subnormal one and one that vanishes in FP16.
float scale(int row, int group) {
    constexpr float edges[] = {1, 4096, 0x1.fep-10f, 0x1p-20f, 0x1p-130f};
    return edges[(row * groups + group) % 5];
}

/// Cover the full range of stored values. The halves of each block differ, and so do adjacent groups.
int stored(int row, int column, int bits) {
    return (row * 37 + column * 5 + column / 16 * 3) % (1 << bits);
}

int zero(int row, int group) {
    return (row * 3 + group * 7) % 16;
}

using Bytes = std::vector<std::uint8_t>;

Bytes upload(const PackedMatrix &matrix, ggml_backend_t backend, ggml_type type, std::int64_t width, std::int64_t height) {
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto *tensor = ggml_new_tensor_2d(ctx.get(), type, width, height);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    matrix.upload(tensor);
    Bytes blocks(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, blocks.data(), 0, blocks.size());
    return blocks;
}

Bytes upload(const PackedMatrix &matrix, ggml_backend_t backend) {
    return upload(matrix, backend, matrix.type(), matrix.columns(), matrix.rows());
}

/// Compare one block of each format with bytes written by hand. The scale 0.5 is 0x3800 in FP16 and the
/// minimum -1.5 is 0xbe00.
void check_blocks(ggml_backend_t backend) {
    Directory dir("block");
    Fixture fixture;
    const std::vector<std::int64_t> shape{1, 32};
    fixture.replace("four_packed", "I32", {1, 4}, std::vector<std::uint32_t>{0x76543210, 0xfedcba98, 0x89abcdef, 0x01234567});
    fixture.replace("four_zero_point", "I32", {1, 1}, std::vector<std::uint32_t>{0x00000003});
    fixture.replace("eight_packed", "I32", {1, 8}, std::vector<std::uint32_t>{0xff818000, 1, 2, 3, 4, 5, 6, 0x07000000});
    for (const std::string name : {"four", "eight"}) {
        fixture.replace(name + "_scale", "F32", {1, 1}, Values{0.5f});
        fixture.replace(name + "_shape", "I64", {2}, shape);
    }
    fixture.save(dir.root, {});
    Tensors file(dir.root / "weights.safetensors");
    require(upload(PackedMatrix(file, "four"), backend) ==
            Bytes{0x00, 0x38, 0x00, 0xbe, 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87,
                  0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f}, "Wrong Q4_1 block");
    require(upload(PackedMatrix(file, "eight"), backend) ==
            Bytes{0x00, 0x38, 0x80, 0x00, 0x01, 0x7f, 0x81, 0x80, 0x80, 0x80, 0x82, 0x80, 0x80, 0x80, 0x83, 0x80, 0x80,
                  0x80, 0x84, 0x80, 0x80, 0x80, 0x85, 0x80, 0x80, 0x80, 0x86, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x87},
            "Wrong Q8_0 block");
}

void check_values(int bits, ggml_backend_t backend) {
    Directory dir("packed");
    Fixture fixture;
    Values scales;
    for (int i = 0; i < rows * groups; ++i) scales.push_back(scale(i / groups, i % groups));
    fixture.pack("w", {rows, columns}, bits, scales, [=](int r, int c) { return stored(r, c, bits); }, zero);
    fixture.save(dir.root, {});
    Tensors file(dir.root / "weights.safetensors");
    const PackedMatrix matrix(file, "w");
    require(matrix.type() == (bits == 8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_1), "Wrong block format");
    const auto blocks = upload(matrix, backend);
    Values values(rows * columns);
    ggml_get_type_traits(matrix.type())->to_float(blocks.data(), values.data(), rows * columns);
    for (int i = 0; i < rows * columns; ++i) {
        const int row = i / columns, column = i % columns;
        const auto step = scale(row, column / 32);
        const auto offset = bits == 8 ? 128 : zero(row, column / 32);
        const auto expected = static_cast<double>(step) * (stored(row, column, bits) - offset);
        if (step < 0x1p-100f) require(values[i] == 0, "An empty group has weights");
        require(std::abs(values[i] - expected) <= step * 0x1p-7 + 0x1p-100, "Wrong value at " + std::to_string(i));
    }
}

/// Damage one tensor of a valid matrix at a time.
void check_errors(int bits, ggml_backend_t backend) {
    using Change = std::function<void(Fixture &)>;
    const auto accepted = [&](const Change &change) {
        Directory dir("damaged");
        Fixture fixture;
        fixture.pack("w", {rows, columns}, bits, Values(rows * groups, 0.5f), [](int, int) { return 1; }, [](int, int) { return 1; });
        change(fixture);
        fixture.save(dir.root, {});
        Tensors file(dir.root / "weights.safetensors");
        upload(PackedMatrix(file, "w"), backend);
    };
    accepted([](Fixture &) {});
    const auto scale = [](float value) {
        return [value](Fixture &f) { f.replace("w_scale", "F32", {rows, groups}, Values(rows * groups, value)); };
    };
    accepted(scale(0x1p-24f));
    accepted(scale(std::nextafter(1e-30f, 0.0f)));
    const std::pair<const char *, Change> changes[] = {
        {"shape", [](Fixture &f) { f.replace("w_shape", "I64", {2}, std::vector<std::int64_t>{rows, columns - 1}); }},
        {"negative shape", [](Fixture &f) { f.replace("w_shape", "I64", {2}, std::vector<std::int64_t>{rows, -columns}); }},
        {"shape length", [](Fixture &f) { f.replace("w_shape", "I64", {1}, std::vector<std::int64_t>{rows}); }},
        {"shape rank", [](Fixture &f) { f.replace("w_shape", "I64", {1, 2}, std::vector<std::int64_t>{rows, columns}); }},
        {"shape type", [](Fixture &f) { f.replace("w_shape", "I32", {2}, std::vector<std::int32_t>{rows, columns}); }},
        {"group size", [](Fixture &f) { f.replace("w_scale", "F32", {rows, 1}, Values(rows)); }},
        {"scale type", [](Fixture &f) { f.replace("w_scale", "I32", {rows, groups}, std::vector<std::int32_t>(rows * groups)); }},
        {"scale above FP16", scale(65536)},
        {"scale below FP16", scale(0x1p-26f)},
        {"scale at the limit for empty groups", scale(1e-30f)},
        {"scale between FP16 values", scale(1.0001f)},
        {"negative scale", scale(-0.5f)},
        {"negative empty scale", scale(-0x1p-130f)},
        {"zero scale", scale(0)},
        {"infinite scale", scale(std::numeric_limits<float>::infinity())},
        {"scale NaN", scale(std::numeric_limits<float>::quiet_NaN())},
        {"value type", [=](Fixture &f) { f.replace("w_packed", "F32", {rows, 2 * bits}, Values(rows * 2 * bits)); }},
        {"value count", [](Fixture &f) { f.replace("w_packed", "I32", {rows, 12}, std::vector<std::int32_t>(rows * 12)); }},
        {"zero points", [](Fixture &f) { f.replace("w_zero_point", "I32", {1, groups}, std::vector<std::int32_t>(groups)); }}
    };
    for (const auto &[name, change] : changes) {
        rejects<std::runtime_error>([&] { accepted(change); }, std::string("Accepted damaged ") + name);
    }
}

/// Targets of the same byte size must not hide a transposed matrix or another block format.
void check_targets(ggml_backend_t backend) {
    Directory dir("target");
    Fixture fixture;
    fixture.pack("w", {32, columns}, 4, Values(32 * groups, 0.5f), [](int, int) { return 1; }, [](int, int) { return 1; });
    fixture.save(dir.root, {});
    Tensors file(dir.root / "weights.safetensors");
    const PackedMatrix matrix(file, "w");
    upload(matrix, backend, GGML_TYPE_Q4_1, columns, 32);
    rejects<std::runtime_error>([&] { upload(matrix, backend, GGML_TYPE_Q4_1, 32, columns); }, "Accepted a transposed target");
    rejects<std::runtime_error>([&] { upload(matrix, backend, GGML_TYPE_Q8_0, columns, 32); }, "Accepted another block format");
}

} // namespace

int main() try {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    check_blocks(backend.get());
    check_targets(backend.get());
    for (const int bits : {8, 4}) {
        check_values(bits, backend.get());
        check_errors(bits, backend.get());
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
