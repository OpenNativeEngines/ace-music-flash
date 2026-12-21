#include "output.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string_view>

namespace one::flash {
namespace {

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

class NewFile {
public:
    explicit NewFile(const std::filesystem::path &filename) : path(filename) {
#ifdef _WIN32
        file = _wfopen(path.c_str(), L"wbx");
#else
        file = std::fopen(path.c_str(), "wbx");
#endif
        if (!file) throw OutputError("Choose a new file in a writable directory");
    }

    NewFile(const NewFile &) = delete;
    NewFile &operator=(const NewFile &) = delete;

    ~NewFile() {
        if (file) std::fclose(file);
        if (!complete) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }

    void write(const void *data, std::size_t count) {
        if (std::fwrite(data, 1, count, file) != count) throw OutputError("Cannot write output");
    }

    void word(std::uint16_t value) { write(&value, 2); }
    void dword(std::uint32_t value) { write(&value, 4); }

    void finish() {
        const auto result = std::fclose(file);
        file = nullptr;
        if (result != 0) throw OutputError("Could not finish output");
    }

    void keep() { complete = true; }

private:
    std::filesystem::path path;
    std::FILE *file;
    bool complete = false;
};

void wave_header(NewFile &file, std::uint32_t frames) {
    constexpr std::uint32_t rate = 48000;
    constexpr std::uint16_t stride = 2 * sizeof(float);
    const auto bytes = frames * stride;
    file.write("RIFF", 4);
    file.dword(50 + bytes);
    file.write("WAVEfmt ", 8);
    file.dword(18);
    file.word(3);
    file.word(2);
    file.dword(rate);
    file.dword(rate * stride);
    file.word(stride);
    file.word(32);
    file.word(0);
    file.write("fact", 4);
    file.dword(4);
    file.dword(frames);
    file.write("data", 4);
    file.dword(bytes);
}

} // namespace

void write_output(const std::filesystem::path &wav, const std::filesystem::path &rows,
                  std::span<const float> pcm, std::span<const float> latent) {
    const auto finite = [](float x) { return std::isfinite(x); };
    if (pcm.empty() || pcm.size() % 2 || !std::ranges::all_of(pcm, finite) || !std::ranges::all_of(latent, finite)) {
        throw OutputError("Invalid audio or non-finite model output");
    }
    NewFile audio(wav);
    wave_header(audio, static_cast<std::uint32_t>(pcm.size() / 2));
    audio.write(pcm.data(), pcm.size_bytes());
    audio.finish();
    if (!rows.empty()) {
        NewFile data(rows);
        data.write(latent.data(), latent.size_bytes());
        data.finish();
        data.keep();
    }
    audio.keep();
}

} // namespace one::flash
