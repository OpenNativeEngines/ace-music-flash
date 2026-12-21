#pragma once

#include <string>
#include <stdexcept>

namespace one::flash {

/// Describe the draft contract without accessing drivers or model files.
std::string describe();

class DeviceUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Run a known matrix product on the requested adapter and return its driver description.
std::string check_device(const std::string &name);

} // namespace one::flash
