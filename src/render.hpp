#pragma once

#include <one/flash.hpp>
#include "request.hpp"

namespace one::flash {

void condition(Window &window, const Song &song, const Generation &generation, ggml_backend_dev_t device);
nlohmann::json render(const Generation &generation, Request &request, ggml_backend_t backend);

} // namespace one::flash
