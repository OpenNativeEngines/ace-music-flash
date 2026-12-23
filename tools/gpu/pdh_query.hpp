#pragma once

#include "usage.hpp"
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>

namespace gpu {

/// Read a language-neutral wildcard counter. The first collection is the baseline.
class PdhQuery {
public:
    explicit PdhQuery(std::string_view path = counter_path) : path(path.begin(), path.end()) {}
    PdhQuery(const PdhQuery &) = delete;
    PdhQuery &operator=(const PdhQuery &) = delete;

    ~PdhQuery() {
        if (query) PdhCloseQuery(query);
    }

    std::uint32_t start() {
        if (const auto status = PdhOpenQueryW(nullptr, 0, &query)) return status;
        if (const auto status = PdhAddEnglishCounterW(query, path.c_str(), 0, &counter)) return status;
        return PdhCollectQueryData(query);
    }

    /// Instance names refer to the current PDH buffer until the next read.
    std::uint32_t read(std::vector<Counter> &values) {
        if (const auto status = PdhCollectQueryData(query)) return status;
        constexpr DWORD format = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100;
        DWORD bytes = 0, count = 0;
        const auto size = PdhGetFormattedCounterArrayW(counter, format, &bytes, &count, nullptr);
        if (size != PDH_MORE_DATA) return size;
        buffer.resize(bytes);
        auto *items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W *>(buffer.data());
        if (const auto status = PdhGetFormattedCounterArrayW(counter, format, &bytes, &count, items)) return status;
        values.reserve(count);
        for (DWORD i = 0; i < count; ++i) {
            const auto &item = items[i];
            const auto status = item.FmtValue.CStatus;
            const bool valid = status == PDH_CSTATUS_VALID_DATA || status == PDH_CSTATUS_NEW_DATA;
            if (item.szName) values.push_back({item.szName, valid ? item.FmtValue.doubleValue : 0, valid});
        }
        return 0;
    }

private:
    std::wstring path;
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER counter = nullptr;
    std::vector<std::byte> buffer;
};

} // namespace gpu
