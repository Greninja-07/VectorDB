#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "distance_engine.hpp"
#include "benchmark.hpp"
#include "recall_diagnostics.hpp"
#include <unistd.h>
#include "hnsw_index.hpp"
#include "vector_io.hpp"

namespace fs = std::filesystem;

struct BenchDataset {
    std::vector<std::vector<float>> base;
    std::vector<std::vector<float>> queries;
    std::vector<std::vector<int32_t>> ground_truth;
    uint32_t dim{0};
};

// Generates synthetic data if real SIFT files are absent
BenchDataset generate_synthetic_dataset(size_t num_base, size_t num_queries, uint32_t dim) {
    std::cout << "[INFO] SIFT files unavailable. Generating "
              << num_base << " synthetic vectors (dim=" << dim << ") for benchmark...\n";

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    BenchDataset dataset;
    dataset.dim = dim;
    dataset.base.resize(num_base, std::vector<float>(dim));
    for (auto& vec : dataset.base) {
        for (uint32_t d = 0; d < dim; ++d) {
            vec[d] = dist(rng);
        }
    }

    dataset.queries.resize(num_queries, std::vector<float>(dim));
    for (auto& vec : dataset.queries) {
        for (uint32_t d = 0; d < dim; ++d) {
            vec[d] = dist(rng);
        }
    }

    return dataset;
}

BenchDataset load_dataset(const std::string& data_dir) {
    std::string base_path = data_dir + "/siftsmall_base.fvecs";
    std::string query_path = data_dir + "/siftsmall_query.fvecs";
    std::string gt_path = data_dir + "/siftsmall_groundtruth.ivecs";

    if (fs::exists(base_path) && fs::exists(query_path) && fs::exists(gt_path)) {
        std::cout << "[INFO] Loading SIFT-small dataset from " << data_dir << "...\n";
        auto base_records = VectorStoreIO::read_vecs<float>(base_path);
        auto query_records = VectorStoreIO::read_vecs<float>(query_path);
        auto gt_records = VectorStoreIO::read_vecs<int32_t>(gt_path);

        if (base_records.empty()) throw std::runtime_error("Empty base dataset");
        BenchDataset dataset;
        dataset.dim = static_cast<uint32_t>(base_records[0].vector.size());
        dataset.base.reserve(base_records.size());
        for (auto& r : base_records) dataset.base.push_back(std::move(r.vector));

        dataset.queries.reserve(query_records.size());
        for (auto& r : query_records) dataset.queries.push_back(std::move(r.vector));

        dataset.ground_truth.reserve(gt_records.size());
        for (auto& r : gt_records) dataset.ground_truth.push_back(std::move(r.vector));

        return dataset;
    }

    return generate_synthetic_dataset(10000, 100, 128);
}

int main(int argc, char** argv) {
    std::string data_dir = (argc > 1) ? argv[1] : "data";
    const size_t K = 10;

    std::cout << "=================================================================\n";
    std::cout << "               VectorDB HNSW Benchmark Suite                    \n";
    std::cout << "=================================================================\n";

    // 1. Load or generate dataset
    BenchDataset dataset = load_dataset(data_dir);
    const size_t num_base = dataset.base.size();
    const size_t num_queries = dataset.queries.size();
    const uint32_t dim = dataset.dim;

    std::cout << "Dataset: " << num_base << " base vectors, " 
              << num_queries << " query vectors, dim = " << dim << "\n\n";

    if (num_base < K || num_base > UINT32_MAX || num_queries == 0 || !dim ||
        (!dataset.ground_truth.empty() && dataset.ground_truth.size() != num_queries)) {
        throw std::runtime_error("Invalid benchmark dataset");
    }
    const size_t stride = (static_cast<size_t>(dim) + 15) & ~size_t(15);
    auto align_rows = [&](const std::vector<std::vector<float>>& rows) {
        auto* data = static_cast<float*>(std::aligned_alloc(
            DistanceEngine::kAssumedAlignment, rows.size() * stride * sizeof(float)));
        if (!data) throw std::bad_alloc();
        std::unique_ptr<float[], decltype(&std::free)> buffer(data, &std::free);
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].size() != dim) throw std::runtime_error("Inconsistent dimensions");
            std::copy(rows[i].begin(), rows[i].end(), data + i * stride);
        }
        return buffer;
    };
    const auto aligned_base = align_rows(dataset.base);
    const auto aligned_queries = align_rows(dataset.queries);
    auto vector_provider = [&](uint32_t id) { return aligned_base.get() + id * stride; };

    char index_path[] = "bench_hnsw-XXXXXX";
    int fd = mkstemp(index_path);
    if (fd < 0) throw std::runtime_error("Cannot create temporary graph");
    close(fd);
    struct Cleanup {
        const char* path;
        ~Cleanup() { std::remove(path); }
    } cleanup{index_path};
    using Clock = std::chrono::steady_clock;
    std::cout << ">>> Building HNSW index (M=16, ef_construction=200)...\n";
    auto t_build_start = Clock::now();

    auto index = hnsw::HnswIndex::create(
        index_path,
        dim,
        static_cast<uint32_t>(num_base),
        vector_provider,
        16,   // M
        200,  // ef_construction
        42    // seed
    );

    for (uint32_t i = 0; i < num_base; ++i) {
        index.add(i);
    }
    index.sync();

    auto t_build_end = Clock::now();
    double build_seconds = std::chrono::duration<double>(t_build_end - t_build_start).count();
    size_t file_size = fs::file_size(index_path);

    std::cout << "Build finished in " << std::fixed << std::setprecision(3) << build_seconds << " s ("
              << static_cast<double>(num_base) / build_seconds << " vectors/sec)\n";
    std::cout << "Index File Size: " << file_size / (1024 * 1024.0) << " MiB ("
              << static_cast<double>(file_size) / num_base << " bytes/node)\n\n";

    constexpr size_t repeats = 5;
    std::cout << "One warm-up pass, " << repeats << " measured passes per method\n"
              << "method | Recall@10 | QPS | Speedup | p50_us | p95_us | p99_us | Avg comparisons\n";

    // For synthetic data the first exact pass supplies the reference IDs.
    const bool synthetic = dataset.ground_truth.empty();
    if (synthetic) dataset.ground_truth.resize(num_queries);
    double flat_qps = 0;
    for (size_t ef : {0, 10, 20, 40, 80, 120, 200, 400}) {
        std::vector<double> timings;
        timings.reserve(repeats * num_queries);
        size_t hits = 0;
        size_t comparisons = 0;
        for (size_t pass = 0; pass <= repeats; ++pass) {
            for (size_t q = 0; q < num_queries; ++q) {
                const float* query = aligned_queries.get() + q * stride;
                const auto start = Clock::now();
                auto result = ef ? index.search(query, K, ef)
                                 : benchmark::exact_search(query, aligned_base.get(), num_base, stride, dim, K);
                const auto end = Clock::now();

                auto& truth = dataset.ground_truth[q];
                if (pass == 0) {
                    if (synthetic && ef == 0) {
                        for (const auto& match : result.matches) truth.push_back(match.id);
                    }
                    if (truth.size() < K) throw std::runtime_error("Incomplete ground truth");
                    continue;
                }
                timings.push_back(std::chrono::duration<double, std::micro>(end - start).count());
                comparisons += result.distance_computations;
                for (const auto& match : result.matches) {
                    if (std::find(truth.begin(), truth.begin() + K, match.id) != truth.begin() + K) {
                        ++hits;
                    }
                }
            }
        }
        const double total_us = std::accumulate(timings.begin(), timings.end(), 0.0);
        const double qps = timings.size() * 1e6 / total_us;
        if (!ef) flat_qps = qps;
        std::sort(timings.begin(), timings.end());
        std::cout << (ef ? "ef=" + std::to_string(ef) : "flat")
                  << " | " << std::fixed << std::setprecision(4) << double(hits) / (timings.size() * K)
                  << " | " << std::setprecision(1) << qps << " | " << qps / flat_qps << "x"
                  << " | " << benchmark::percentile(timings, 50)
                  << " | " << benchmark::percentile(timings, 95)
                  << " | " << benchmark::percentile(timings, 99)
                  << " | " << double(comparisons) / timings.size() << '\n';
    }
    if (argc > 2 && std::string_view(argv[2]) == "--diagnose") {
        diagnose_recall(index, aligned_base.get(), aligned_queries.get(), num_queries, stride);
    }
    return 0;
}
