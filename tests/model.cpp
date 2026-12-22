#include "test.hpp"
#include "model.hpp"

using namespace test;
using namespace one::flash;

int main() try {
    Directory dir("model");
    const auto path = dir.root / "sample";
    const ModelFile config{"sample", 3, "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f"};
    const ModelFile weight{"sample", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"};
    rejects<ModelError>([&] { verify_file(dir.root, weight); }, "Missing file accepted");
    std::ofstream(path, std::ios::binary) << "abc";
    verify_file(dir.root, weight);
    verify_file(dir.root, config);
    std::ofstream(path, std::ios::binary) << "abd";
    rejects<ModelError>([&] { verify_file(dir.root, weight); }, "Changed data accepted");
    rejects<ModelError>([&] { verify_file(dir.root, config); }, "Changed config accepted");
    rejects<ModelError>([&] { verify_model(dir.root, true, "lm"); }, "Missing checkpoint accepted");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
