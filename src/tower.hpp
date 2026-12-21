#pragma once

#include "weights.hpp"
#include <dit.h>

namespace one::flash {

DitTower load_tower(Weights &weights, const std::string &base);
Values encode(Weights &weights, Dit &model, const DitTower &tower, const std::string &base,
              const std::vector<std::int32_t> &ids);

} // namespace one::flash
