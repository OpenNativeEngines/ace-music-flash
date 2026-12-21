#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace one::flash {

using Shape = std::vector<std::int64_t>;
using Values = std::vector<float>;

/// Keep the index in memory. Read one tensor or embedding row at a time.
class Tensors {
public:
    explicit Tensors(const std::filesystem::path &path);
    bool contains(const std::string &name) const { return index.contains(name); }
    const Shape &shape(const std::string &name) const;
    Values read(const std::string &name);
    Values block(const std::string &name, std::size_t offset, std::size_t count);
    Values row(const std::string &name, std::size_t id);

private:
    struct Entry {
        Shape shape;
        std::string dtype;
        std::uint64_t offset, count;
    };
    const Entry &at(const std::string &name) const;
    Values slice(const Entry &entry, std::uint64_t start, std::uint64_t count);

    std::ifstream file;
    std::map<std::string, Entry> index;
};

} // namespace one::flash
