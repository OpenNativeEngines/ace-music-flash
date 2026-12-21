#pragma once

#include <filesystem>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <iostream>

namespace test {
namespace fs = std::filesystem;

inline void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

template<class Error = std::exception, class Function>
void rejects(Function &&call, std::string_view message) {
    try {
        std::forward<Function>(call)();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

class Directory {
public:
    explicit Directory(const std::string &name)
        : root(name + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())) {
        require(fs::create_directory(root), "Test directory already in use");
    }

    ~Directory() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }

    const fs::path root;
};

} // namespace test
