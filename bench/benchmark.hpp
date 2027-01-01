#pragma once

#include "distance_engine.hpp"
#include "hnsw_types.hpp"

#include <stdexcept>
#include <utility>

namespace benchmark {

inline hnsw::SearchResult exact_search(const float* query, const float* base,
                                       uint32_t count, size_t stride, size_t dim, size_t k) {
    if (!k) return {};
    hnsw::MaxCandidateHeap heap;
    for (uint32_t id = 0; id < count; ++id) {
        const float distance = DistanceEngine::l2_squared(query, base + id * stride, dim);
        hnsw::Candidate candidate{distance, id};
        if (heap.size() < k || candidate < heap.top()) {
            if (heap.size() == k) heap.pop();
            heap.push(candidate);
        }
    }
    std::vector<hnsw::Candidate> matches(heap.size());
    for (auto it = matches.rbegin(); it != matches.rend(); ++it) {
        *it = heap.top();
        heap.pop();
    }
    return {std::move(matches), count};
}

// Nearest rank on ascending samples, with ranks starting at one.
inline double percentile(const std::vector<double>& sorted, size_t percent) {
    if (sorted.empty() || !percent || percent > 100) {
        throw std::invalid_argument("Invalid percentile or empty sample");
    }
    return sorted[(sorted.size() * percent - 1) / 100];
}

} // namespace benchmark
