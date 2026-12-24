#pragma once

#include <llama-cpp.h>
#include <string>
#include <vector>

namespace one::flash {

void check_context(std::size_t tokens, int frames);

/// Sample only the Flash music codebook for the requested fixed-length window.
std::vector<std::int32_t> generate_tokens(llama_model *model, const std::string &prompt,
                                          int frames, std::uint64_t seed);

} // namespace one::flash
