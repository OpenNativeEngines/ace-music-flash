#include "model.hpp"

#include <hash/sha1/sha1.h>
extern "C" {
#include <hash/sha256/sha256.h>
}
#include <array>
#include <fstream>
#include <vector>

namespace one::flash {
namespace {

// Hugging Face publishes Git blob IDs for small files and SHA-256 for LFS objects.
const ModelFile audio[] = {
    {"dit/config.json", 2580, "4c90aef41a8641daaf941dd71bc6654818bd0d93"},
    {"decoder/config.json", 144, "b3663dca2e9ad1a70c56600c5ed70e7507fe1fb7"},
    {"dit/weights.safetensors", 5875962576, "338b34787ac0dd4b35310de62f6025bd0a1fd4a33e89daf0aa602cc2f1252db9"},
    {"decoder/weights.safetensors", 724341928, "e36eb8810b8eb80ab82de01996c911a3633eeb4b7ddb0c54c7ca469219790d77"}
};

const ModelFile text_tokenizer{
    "dit/tokenizer/tokenizer.json", 12807982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"};

// Every language model folder has identical copies of these files.
const ModelFile language_copies[] = {
    {"loop/config.json", 105, "d10d3adcb9294f326674211774561e873c45e861"},
    {"tokenizer.json", 26084173, "180dc437638af067d84fa6fc44cc14a0073785b6451684dd2a0c25115b4814e9"},
    {"loop/weights.safetensors", 8397032, "c89242cc2f040dc5c845f7c200cc2eb699a5158362968727b1d09ee0beb42c75"}
};

// In the order of LanguageModel.
const std::array<ModelFile, 2> language[] = {{{
    {"config.json", 2671, "4c53a47c4a3270b951241d7ad3791b70264e06bd"},
    {"model.safetensors", 3896914424, "f0349b60748138c2fb4cfade8c14ef9bfb6cb42336664b50470fef64fd213f88"}
}}, {{
    {"config.json", 3736, "bbeff79c65b7f657c1469549a05287a77319b4c1"},
    {"model.safetensors", 2610043320, "134bdb975ccb47ed6bef75d2933a0d51510392d006e2f690111715b5e314763b"}
}}, {{
    {"config.json", 3745, "a705aff5cb5aa8efedd2f65cad2a14c9f75391fc"},
    {"model.safetensors", 1945159008, "042be39c216bf4915600b479dbe13a8541974a2c7d1b20ca90a88280400a145b"}
}}};

std::string hex(const auto &digest) {
    constexpr char digits[] = "0123456789abcdef";
    std::string text;
    for (auto byte : digest) {
        text += digits[byte >> 4];
        text += digits[byte & 15];
    }
    return text;
}

std::string blob_id(std::istream &input, std::uint64_t size) {
    std::string data = "blob " + std::to_string(size) + '\0';
    const auto offset = data.size();
    data.resize(offset + size);
    input.read(data.data() + offset, size);
    vendor_hash::SHA1_CTX context{};
    std::array<unsigned char, 20> digest{};
    vendor_hash::SHA1Init(&context);
    vendor_hash::SHA1Update(&context, reinterpret_cast<const unsigned char *>(data.data()), static_cast<std::uint32_t>(data.size()));
    vendor_hash::SHA1Final(digest.data(), &context);
    return hex(digest);
}

std::string sha256(std::istream &input) {
    sha256_t context{};
    sha256_init(&context);
    std::vector<unsigned char> buffer(1024 * 1024);
    while (input) {
        input.read(reinterpret_cast<char *>(buffer.data()), buffer.size());
        sha256_update(&context, buffer.data(), input.gcount());
    }
    std::array<unsigned char, 32> digest{};
    sha256_final(&context, digest.data());
    return hex(digest);
}

} // namespace

void verify_file(const std::filesystem::path &root, const ModelFile &file) {
    const auto path = root / file.path;
    std::error_code ec;
    if (std::filesystem::status(path, ec).type() == std::filesystem::file_type::not_found &&
        (!ec || ec == std::errc::no_such_file_or_directory)) {
        throw ModelMissing("Missing model file: " + file.path);
    }
    if (!std::filesystem::is_regular_file(path, ec) || std::filesystem::file_size(path, ec) != file.size) {
        throw ModelError(std::string("Unreadable file or incorrect length: ") + file.path);
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) throw ModelError(std::string("Cannot open ") + file.path);
    const auto digest = file.digest.size() == 40 ? blob_id(input, file.size) : sha256(input);
    if (input.bad() || digest != file.digest) {
        throw ModelError(std::string("File differs from the supported Flash revision: ") + file.path);
    }
}

void verify_model(const std::filesystem::path &root, bool replay, LanguageModel language_model) {
    if (!replay) {
        const auto verify = [&, name = folder(language_model) + "/"](const auto &files) {
            for (const auto &file : files) verify_file(root, {name + file.path, file.size, file.digest});
        };
        verify(language_copies);
        verify_file(root, text_tokenizer);
        verify(language[static_cast<std::size_t>(language_model)]);
    }
    for (const auto &file : audio) verify_file(root, file);
}

} // namespace one::flash
