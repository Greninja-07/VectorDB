#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <vector>

#include "distance_engine.hpp"
#include "flat_search.hpp"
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
BenchDataset generate_synthetic_dataset(size_t num_base, size_t num_queries, uint32_t dim, size_t k) {
    std::cout << "[INFO] Real SIFT data not found in data/. Generating " 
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

    std::cout << "[INFO] Computing brute-force ground truth for " << num_queries << " queries...\n";
    // Convert to VectorRecord format for flat_search
    std::vector<VectorRecord<float>> records;
    records.reserve(num_base);
    for (uint32_t i = 0; i < num_base; ++i) {
        records.push_back(VectorRecord<float>{static_cast<int>(i), dataset.base[i], {}});
    }

    dataset.ground_truth.resize(num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
        dataset.ground_truth[q] = flat_search(dataset.queries[q], records, k);
    }

    return dataset;
}

BenchDataset load_dataset(const std::string& data_dir, size_t k) {
    std::string base_path = data_dir + "/siftsmall_base.fvecs";
    std::string query_path = data_dir + "/siftsmall_query.fvecs";
    std::string gt_path = data_dir + "/siftsmall_groundtruth.ivecs";

    if (fs::exists(base_path) && fs::exists(query_path) && fs::exists(gt_path)) {
        std::cout << "[INFO] Loading SIFT-small dataset from " << data_dir << "...\n";
        auto base_records = VectorStoreIO::read_vecs<float>(base_path);
        auto query_records = VectorStoreIO::read_vecs<float>(query_path);
        auto gt_records = VectorStoreIO::read_vecs<int32_t>(gt_path);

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

    return generate_synthetic_dataset(10000, 100, 128, k);
}

int main(int argc, char** argv) {
    std::string data_dir = (argc > 1) ? argv[1] : "data";
    const size_t K = 10;
    const std::string index_path = "bench_hnsw.bin";

    std::cout << "=================================================================\n";
    std::cout << "               VectorDB HNSW Benchmark Suite                    \n";
    std::cout << "=================================================================\n";

    // 1. Load or generate dataset
    BenchDataset dataset = load_dataset(data_dir, K);
    const size_t num_base = dataset.base.size();
    const size_t num_queries = dataset.queries.size();
    const uint32_t dim = dataset.dim;

    std::cout << "Dataset: " << num_base << " base vectors, " 
              << num_queries << " query vectors, dim = " << dim << "\n\n";

    // Allocate 64-byte aligned base vector buffer for DistanceEngine AVX2 compatibility
    size_t stride = (dim + 15) & ~15;
    size_t total_bytes = num_base * stride * sizeof(float);
    size_t aligned_bytes = ((total_bytes + DistanceEngine::kAssumedAlignment - 1) /
                            DistanceEngine::kAssumedAlignment) * DistanceEngine::kAssumedAlignment;

    auto aligned_deleter = [](float* p) {
        ::operator delete[](p, std::align_val_t{DistanceEngine::kAssumedAlignment});
    };
    std::unique_ptr<float[], decltype(aligned_deleter)> aligned_base(
        static_cast<float*>(::operator new[](aligned_bytes, std::align_val_t{DistanceEngine::kAssumedAlignment})),
        aligned_deleter
    );
    std::memset(aligned_base.get(), 0, aligned_bytes);

    for (size_t i = 0; i < num_base; ++i) {
        std::memcpy(&aligned_base[i * stride], dataset.base[i].data(), dim * sizeof(float));
    }

    auto vector_provider = [&](uint32_t id) -> const float* {
        return &aligned_base[id * stride];
    };

    // 2. Build HNSW Index
    std::remove(index_path.c_str());
    std::cout << ">>> Building HNSW index (M=16, ef_construction=200)...\n";
    auto t_build_start = std::chrono::high_resolution_clock::now();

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

    auto t_build_end = std::chrono::high_resolution_clock::now();
    double build_seconds = std::chrono::duration<double>(t_build_end - t_build_start).count();
    size_t file_size = fs::file_size(index_path);

    std::cout << "Build finished in " << std::fixed << std::setprecision(3) << build_seconds << " s ("
              << static_cast<double>(num_base) / build_seconds << " vectors/sec)\n";
    std::cout << "Index File Size: " << file_size / (1024 * 1024.0) << " MiB ("
              << static_cast<double>(file_size) / num_base << " bytes/node)\n\n";

    // 3. Warm-up Pass
    std::cout << ">>> Running warm-up pass...\n";
    for (size_t q = 0; q < std::min(num_queries, (size_t)50); ++q) {
        index.search(dataset.queries[q].data(), K, 50);
    }

    // 4. Measure Brute Force Flat Search Baseline
    std::cout << ">>> Measuring brute-force flat search baseline...\n";
    std::vector<VectorRecord<float>> flat_records;
    flat_records.reserve(num_base);
    for (uint32_t i = 0; i < num_base; ++i) {
        flat_records.push_back(VectorRecord<float>{static_cast<int>(i), dataset.base[i], {}});
    }

    auto t_flat_start = std::chrono::high_resolution_clock::now();
    for (size_t q = 0; q < num_queries; ++q) {
        flat_search(dataset.queries[q], flat_records, K);
    }
    auto t_flat_end = std::chrono::high_resolution_clock::now();
    double flat_seconds = std::chrono::duration<double>(t_flat_end - t_flat_start).count();
    double flat_qps = num_queries / flat_seconds;
    std::cout << "Flat Search QPS: " << std::setprecision(1) << flat_qps << " queries/sec\n\n";

    // 5. Sweep ef_search
    std::vector<size_t> ef_sweep = {10, 20, 40, 80, 120, 200, 400};

    std::cout << ">>> Sweeping ef_search to evaluate Recall vs. QPS:\n";
    std::cout << "---------------------------------------------------------------------------------------------------------\n";
    std::cout << "| ef_search | Recall@10 | QPS (queries/s) | Speedup vs Flat | Median Lat (us) | p99 Lat (us) | Avg Dist Comps |\n";
    std::cout << "---------------------------------------------------------------------------------------------------------\n";

    for (size_t ef : ef_sweep) {
        std::vector<double> latencies_us;
        latencies_us.reserve(num_queries);
        size_t total_hits = 0;
        size_t total_dist_comps = 0;

        auto t_sweep_start = std::chrono::high_resolution_clock::now();

        for (size_t q = 0; q < num_queries; ++q) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto res = index.search(dataset.queries[q].data(), K, ef);
            auto t1 = std::chrono::high_resolution_clock::now();

            latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            total_dist_comps += res.distance_computations;

            // Compute Recall@K against true top-K ground truth only
            const auto& gt = dataset.ground_truth[q];
            auto gt_end = (gt.size() >= K) ? gt.begin() + K : gt.end();
            for (const auto& match : res.matches) {
                if (std::find(gt.begin(), gt_end, static_cast<int32_t>(match.id)) != gt_end) {
                    total_hits++;
                }
            }
        }

        auto t_sweep_end = std::chrono::high_resolution_clock::now();
        double sweep_sec = std::chrono::duration<double>(t_sweep_end - t_sweep_start).count();
        double qps = num_queries / sweep_sec;
        double recall = static_cast<double>(total_hits) / (num_queries * K);
        double avg_comps = static_cast<double>(total_dist_comps) / num_queries;

        std::sort(latencies_us.begin(), latencies_us.end());
        double med_lat = latencies_us[num_queries / 2];
        double p99_lat = latencies_us[static_cast<size_t>(num_queries * 0.99)];

        std::cout << "| " << std::setw(9) << ef << " | "
                  << std::fixed << std::setprecision(4) << std::setw(9) << recall << " | "
                  << std::setprecision(1) << std::setw(15) << qps << " | "
                  << std::setprecision(1) << std::setw(13) << (qps / flat_qps) << "x | "
                  << std::setprecision(1) << std::setw(15) << med_lat << " | "
                  << std::setprecision(1) << std::setw(12) << p99_lat << " | "
                  << std::setprecision(1) << std::setw(14) << avg_comps << " |\n";
    }

    std::cout << "---------------------------------------------------------------------------------------------------------\n";

    // Clean up temporary benchmark file
    std::remove(index_path.c_str());
    return 0;
}
