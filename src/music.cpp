#include "music.hpp"
#include "request.hpp"
#include "contract.hpp"
#include "vocabulary.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <span>
#include <stdexcept>
#include <thread>

namespace one::flash {
namespace {

constexpr int codebook = contract::music_codes;
constexpr int batch_size = 512;

int first_token(llama_model *model) {
    const auto first = tokenize(model, "<|00000|>");
    const auto last = tokenize(model, "<|32767|>");
    if (first.size() != 1 || last.size() != 1 || last.front() - first.front() != codebook - 1) {
        throw std::runtime_error("Expected a contiguous Flash music vocabulary");
    }
    return first.front();
}

/// Apply the Flash repetition penalty per occurrence, followed by top-k and nucleus sampling.
int sample(const float *logits, std::span<const std::int32_t> history, std::mt19937_64 &random) {
    using Candidate = std::pair<float, int>;
    constexpr int top_k = 100;
    std::vector<Candidate> scores(codebook);
    for (int i = 0; i < codebook; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("Invalid music logits");
        scores[i] = {logits[i], i};
    }
    for (const auto id : history.last(std::min<std::size_t>(history.size(), 50))) {
        auto &score = scores[id].first;
        score = score < 0 ? score * 1.2f : score / 1.2f;
    }
    std::partial_sort(scores.begin(), scores.begin() + top_k, scores.end(), std::greater<>());
    std::array<double, top_k> cumulative{};
    double total = 0;
    for (int i = 0; i < top_k; ++i) {
        total += std::exp(double(scores[i].first) - scores[0].first);
        cumulative[i] = total;
    }
    const auto last = std::lower_bound(cumulative.begin(), cumulative.end(), 0.95 * total);
    const double draw = static_cast<double>(random() >> 11) * 0x1p-53 * *last;
    const auto selected = std::upper_bound(cumulative.begin(), last + 1, draw);
    return scores[std::min(selected, last) - cumulative.begin()].second;
}

void process(llama_context *context, llama_batch_ext *batch, std::span<const llama_token> tokens,
             llama_pos &position) {
    llama_batch_ext_clear(batch);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position) ||
            !llama_batch_ext_set_output_logits(batch, index, i + 1 == tokens.size())) {
            throw std::runtime_error("Cannot prepare the language model batch");
        }
        ++position;
    }
    if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw std::runtime_error("Language model inference failed");
    }
}

} // namespace

void check_context(std::size_t tokens, int frames) {
    if (tokens + frames > 24576)
        throw RequestError("Prompt and output exceed 24576 tokens", "caption", "Shorten the caption or lyrics.");
}

std::vector<std::int32_t> generate_tokens(llama_model *model, const std::string &prompt,
                                          int frames, std::uint64_t seed) {
    const auto first = first_token(model);
    const auto ids = tokenize(model, prompt);
    const auto count = ids.size() + frames;
    check_context(ids.size(), frames);
    auto params = llama_context_default_params();
    params.n_ctx = static_cast<std::uint32_t>((count + 255) / 256 * 256);
    params.n_batch = batch_size;
    params.n_ubatch = batch_size;
    params.n_threads = params.n_threads_batch = std::max(1u, std::thread::hardware_concurrency() / 2);
    llama_context_ptr context(llama_init_from_model(model, params));
    if (!context) throw std::runtime_error("Cannot allocate the language model context");
    llama_set_output_range(context.get(), first, codebook);
    llama_batch_ext_ptr batch(llama_batch_ext_init(context.get()));
    if (!batch) throw std::runtime_error("Cannot allocate the language model batch");

    llama_pos position = 0;
    auto remaining = std::span(ids);
    while (!remaining.empty()) {
        const auto part = remaining.first(std::min<std::size_t>(remaining.size(), llama_n_batch(context.get())));
        process(context.get(), batch.get(), part, position);
        remaining = remaining.subspan(part.size());
    }

    std::mt19937_64 random(seed + 1);
    std::vector<std::int32_t> music;
    music.reserve(frames);
    for (int i = 0; i < frames; ++i) {
        const auto *logits = llama_get_logits_ith(context.get(), -1);
        if (!logits) throw std::runtime_error("Language model did not return logits");
        music.push_back(sample(logits + first, music, random));
        if (i + 1 == frames) break;
        const llama_token next = first + music.back();
        process(context.get(), batch.get(), std::span(&next, 1), position);
    }
    return music;
}

} // namespace one::flash
