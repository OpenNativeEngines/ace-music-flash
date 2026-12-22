#include "fixture.hpp"
#include "packed_matrix.hpp"
#include <cmath>
#include <functional>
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

/// Cover the full range of stored values, including the lowest one.
int stored(int row, int column, int bits) {
    return (row * 37 + column * 5) % (1 << bits);
}

int zero(int row, int group) {
    return (row * 3 + group * 7) % 16;
}

/// Upload both formats to a tensor and let ggml unpack its blocks.
Values unpack(const PackedMatrix &matrix, ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto *tensor = ggml_new_tensor_2d(ctx.get(), matrix.type(), matrix.columns(), matrix.rows());
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    matrix.upload(tensor);
    std::vector<std::uint8_t> blocks(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, blocks.data(), 0, blocks.size());
    Values result(ggml_nelements(tensor));
    ggml_get_type_traits(matrix.type())->to_float(blocks.data(), result.data(), ggml_nelements(tensor));
    return result;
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
    const auto values = unpack(matrix, backend);
    for (int i = 0; i < rows * columns; ++i) {
        const int row = i / columns, column = i % columns;
        const auto step = scale(row, column / 32);
        const auto offset = bits == 8 ? 128 : zero(row, column / 32);
        const auto expected = static_cast<double>(step) * (stored(row, column, bits) - offset);
        require(std::abs(values[i] - expected) <= step * 0x1p-7 + 0x1p-100, "Wrong value at " + std::to_string(i));
    }
}

/// Damage one tensor of a valid matrix at a time.
void check_errors(int bits, ggml_backend_t backend) {
    using Change = std::function<void(Fixture &)>;
    const auto accepted = [&](const Change &change) {
        Directory dir("damaged");
        Fixture fixture;
        fixture.pack("w", {rows, columns}, bits, Values(rows * groups, 0.5f), [](int, int) { return 1; }, zero);
        change(fixture);
        fixture.save(dir.root, {});
        Tensors file(dir.root / "weights.safetensors");
        unpack(PackedMatrix(file, "w"), backend);
    };
    accepted([](Fixture &) {});
    const std::pair<const char *, Change> changes[] = {
        {"shape", [](Fixture &f) { f.replace("w_shape", "I64", {2}, std::vector<std::int64_t>{rows, columns - 1}); }},
        {"negative shape", [](Fixture &f) { f.replace("w_shape", "I64", {2}, std::vector<std::int64_t>{rows, -columns}); }},
        {"rank", [](Fixture &f) { f.replace("w_shape", "I64", {1}, std::vector<std::int64_t>{rows}); }},
        {"shape type", [](Fixture &f) { f.replace("w_shape", "I32", {2}, std::vector<std::int32_t>{rows, columns}); }},
        {"group size", [](Fixture &f) { f.replace("w_scale", "F32", {rows, 1}, Values(rows)); }},
        {"scale type", [](Fixture &f) { f.replace("w_scale", "I32", {rows, groups}, std::vector<std::int32_t>(rows * groups)); }},
        {"scale range", [](Fixture &f) { f.replace("w_scale", "F32", {rows, groups}, Values(rows * groups, 65536)); }},
        {"scale NaN", [](Fixture &f) {
            f.replace("w_scale", "F32", {rows, groups}, Values(rows * groups, std::numeric_limits<float>::quiet_NaN()));
        }},
        {"value type", [=](Fixture &f) { f.replace("w_packed", "F32", {rows, 2 * bits}, Values(rows * 2 * bits)); }},
        {"value count", [](Fixture &f) { f.replace("w_packed", "I32", {rows, 12}, std::vector<std::int32_t>(rows * 12)); }},
        {"zero points", [](Fixture &f) { f.replace("w_zero_point", "I32", {1, groups}, std::vector<std::int32_t>(groups)); }}
    };
    for (const auto &[name, change] : changes) {
        rejects<std::runtime_error>([&] { accepted(change); }, std::string("Accepted damaged ") + name);
    }
}

} // namespace

int main() try {
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    for (const int bits : {8, 4}) {
        check_values(bits, backend.get());
        check_errors(bits, backend.get());
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
