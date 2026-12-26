#pragma once

#include "benchmark.hpp"
#include "hnsw_index.hpp"

#include <cmath>
#include <iostream>

// Run only after timing. Compare the geometry and the search misses of the
// same queries against exact neighbors, with the benchmark's original ef=40.
inline void diagnose_recall(const hnsw::HnswIndex& index, const float* base,
                            const float* queries, size_t query_count, size_t stride) {
    const auto& header = index.header();
    const auto n = header.node_count;
    double mean_cv = 0, mean_gap = 0, mean_ratio = 0, mean_error = 0;
    size_t hits = 0, perfect = 0, first_hits = 0, degree = 0;
    for (uint32_t id = 0; id < n; ++id) degree += index.neighbors(id, 0).size();
    for (size_t q = 0; q < query_count; ++q) {
        const float* query = queries + q * stride;
        const auto exact = benchmark::exact_search(query, base, n, stride, header.dim, 10);
        const auto approx = index.search(query, 10, 40);
        double sum = 0, squares = 0;
        for (uint32_t id = 0; id < n; ++id) {
            const double d = DistanceEngine::l2_squared(query, base + id * stride, header.dim);
            sum += d;
            squares += d * d;
        }
        const double mean = sum / n;
        const double tenth = exact.matches.back().distance;
        if (mean == 0 || tenth == 0 || approx.matches.size() < 10) {
            std::cout << "Diagnostics require ten distinct results and positive reference distances\n";
            return;
        }
        mean_cv += std::sqrt(std::max(0.0, squares / n - mean * mean)) / mean;
        mean_gap += (tenth - exact.matches.front().distance) / tenth;
        mean_ratio += tenth / mean;
        mean_error += approx.matches.back().distance / tenth - 1;
        size_t found = 0;
        for (const auto& match : exact.matches) {
            const bool present = std::any_of(approx.matches.begin(), approx.matches.end(),
                [&](const auto& item) { return match.id == item.id; });
            found += present;
            if (match.id == exact.matches.front().id) first_hits += present;
        }
        hits += found;
        perfect += found == 10;
    }
    std::cout << std::setprecision(4)
              << "\nDiagnostics (ef=40, squared L2, independent exact scan)\n"
              << "Mean layer-0 degree: " << double(degree) / n << '\n'
              << "Mean distance CV: " << mean_cv / query_count << '\n'
              << "Mean tenth / mean distance: " << mean_ratio / query_count << '\n'
              << "Mean (tenth - first) / tenth: " << mean_gap / query_count << '\n'
              << "Mean relative tenth-distance error: " << mean_error / query_count << '\n'
              << "Top-10 hits: " << hits << '/' << query_count * 10 << '\n'
              << "Queries containing exact first neighbor: " << first_hits << '/' << query_count << '\n'
              << "Perfect queries: " << perfect << '/' << query_count << '\n';
}
