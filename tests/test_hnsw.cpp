#include <gtest/gtest.h>
#include "../bench/benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "distance_engine.hpp"
#include "errors.hpp"
#include "hnsw_algorithms.hpp"
#include "hnsw_format.hpp"
#include "hnsw_index.hpp"
#include "hnsw_types.hpp"
#include "vector_io.hpp"

namespace hnsw {
namespace {

// ============================================================================
// PART 1: UNIT TESTS
// ============================================================================

TEST(BenchmarkTest, ExactScanUsesAlignedRowsAndBreaksTiesById) {
    alignas(64) float rows[48] = {1};
    rows[16] = -1;
    alignas(64) float query[16] = {};
    auto result = benchmark::exact_search(query, rows, 3, 16, 2, 2);
    ASSERT_EQ(result.matches.size(), 2u);
    EXPECT_EQ(result.matches[0].id, 2u);
    EXPECT_EQ(result.matches[1].id, 0u);
    EXPECT_FLOAT_EQ(result.matches[1].distance, 1);
    EXPECT_EQ(result.distance_computations, 3u);
    EXPECT_TRUE(benchmark::exact_search(query, rows, 3, 16, 2, 0).matches.empty());
}

TEST(BenchmarkTest, NearestRankPercentiles) {
    std::vector<double> samples;
    for (int i = 1; i <= 100; ++i) samples.push_back(i);
    EXPECT_EQ(benchmark::percentile(samples, 50), 50);
    EXPECT_EQ(benchmark::percentile(samples, 95), 95);
    EXPECT_EQ(benchmark::percentile(samples, 99), 99);
    EXPECT_EQ(benchmark::percentile({4}, 99), 4);
    EXPECT_THROW(benchmark::percentile({}, 99), std::invalid_argument);
}

TEST(CandidateUnitTest, DeterministicOrderingAndTieBreaking) {
    Candidate c1{1.0f, 10};
    Candidate c2{2.0f, 5};
    Candidate c3{1.0f, 5}; // Same distance as c1, but lower ID

    // Different distances
    EXPECT_TRUE(c1 < c2);
    EXPECT_FALSE(c2 < c1);
    EXPECT_TRUE(c2 > c1);

    // Identical distances: tie-break on ID
    EXPECT_TRUE(c3 < c1);
    EXPECT_FALSE(c1 < c3);
    EXPECT_TRUE(c1 > c3);

    // Heaps verify
    MinCandidateHeap min_heap;
    min_heap.push(c1);
    min_heap.push(c2);
    min_heap.push(c3);

    EXPECT_EQ(min_heap.top().id, 5u); // c3 has dist 1.0, id 5
    min_heap.pop();
    EXPECT_EQ(min_heap.top().id, 10u); // c1 has dist 1.0, id 10
    min_heap.pop();
    EXPECT_EQ(min_heap.top().id, 5u); // c2 has dist 2.0, id 5
}

TEST(VisitedTrackerUnitTest, MarkAndFastO1Reset) {
    VisitedTracker tracker(100);
    EXPECT_EQ(tracker.capacity(), 100u);

    tracker.next_query();
    EXPECT_FALSE(tracker.is_visited(10));
    EXPECT_FALSE(tracker.is_visited(42));

    tracker.mark(10);
    tracker.mark(42);
    EXPECT_TRUE(tracker.is_visited(10));
    EXPECT_TRUE(tracker.is_visited(42));
    EXPECT_FALSE(tracker.is_visited(11));

    // Next query must reset in O(1) without touching memory
    tracker.next_query();
    EXPECT_FALSE(tracker.is_visited(10));
    EXPECT_FALSE(tracker.is_visited(42));

    tracker.mark(10);
    EXPECT_TRUE(tracker.is_visited(10));
}

TEST(NeighborRangeUnitTest, RangeIterationAndConcepts) {
    static_assert(std::forward_iterator<NeighborRange::iterator>);

    uint32_t raw_nbrs[] = {4, 8, 15, 16, 23, 42};
    NeighborRange range(raw_nbrs, raw_nbrs + 6);

    EXPECT_EQ(range.size(), 6u);
    EXPECT_FALSE(range.empty());
    EXPECT_EQ(range[0], 4u);
    EXPECT_EQ(range[5], 42u);

    std::vector<uint32_t> collected;
    for (uint32_t nbr : range) {
        collected.push_back(nbr);
    }
    EXPECT_EQ(collected.size(), 6u);
    EXPECT_EQ(collected[2], 15u);

    NeighborRange empty_range(raw_nbrs, raw_nbrs);
    EXPECT_TRUE(empty_range.empty());
    EXPECT_EQ(empty_range.size(), 0u);
}

TEST(FormatLayoutUnitTest, HeaderAndNodeSizeCalculations) {
    EXPECT_EQ(sizeof(HnswHeader), 64u);
    EXPECT_TRUE(std::is_trivially_copyable_v<HnswHeader>);

    // Level 0: 4 (max_level) + (4 + 4*32) = 136 bytes
    EXPECT_EQ(compute_node_size(0, 16, 32), 136u);

    // Level 1: 136 + (4 + 4*16) = 204 bytes
    EXPECT_EQ(compute_node_size(1, 16, 32), 204u);

    // Level 2: 204 + 68 = 272 bytes
    EXPECT_EQ(compute_node_size(2, 16, 32), 272u);

    // Layer offsets
    EXPECT_EQ(compute_layer_offset(0, 16, 32), 4u);
    EXPECT_EQ(compute_layer_offset(1, 16, 32), 136u);
    EXPECT_EQ(compute_layer_offset(2, 16, 32), 204u);
}

TEST(NodeViewUnitTest, ReadWriteAndNeighborMutations) {
    alignas(64) uint8_t buffer[512];
    std::memset(buffer, 0, sizeof(buffer));

    uint32_t M = 4;
    uint32_t M0 = 8;
    NodeView node(buffer, M, M0);

    node.set_max_level(2);
    EXPECT_EQ(node.max_level(), 2u);

    // Layer 0 capacity is M0 = 8
    EXPECT_EQ(node.degree(0), 0u);
    for (uint32_t i = 0; i < 8; ++i) {
        EXPECT_TRUE(node.add_neighbor(0, i * 10));
    }
    EXPECT_EQ(node.degree(0), 8u);
    // Adding 9th neighbor must fail (saturation)
    EXPECT_FALSE(node.add_neighbor(0, 999));

    // Verify neighbors
    auto nbrs0 = node.neighbors(0);
    EXPECT_EQ(nbrs0.size(), 8u);
    EXPECT_EQ(nbrs0[0], 0u);
    EXPECT_EQ(nbrs0[7], 70u);

    // Test set_neighbors overwrite
    std::vector<uint32_t> new_nbrs = {100, 200, 300};
    node.set_neighbors(0, new_nbrs);
    EXPECT_EQ(node.degree(0), 3u);
    EXPECT_EQ(node.neighbors(0)[1], 200u);
}

TEST(RandomLevelUnitTest, DeterministicDecayDistribution) {
    std::mt19937_64 rng1(42);
    std::mt19937_64 rng2(42);
    double mL = 1.0 / std::log(16.0);

    // Two identical seeds must generate identical levels
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(generate_random_level(rng1, mL), generate_random_level(rng2, mL));
    }

    // Statistical check: level 0 should dominate (~93.75%)
    std::mt19937_64 rng_stat(123);
    int count_lvl0 = 0;
    int count_lvl1_plus = 0;
    const int total = 10000;
    for (int i = 0; i < total; ++i) {
        uint32_t lvl = generate_random_level(rng_stat, mL);
        if (lvl == 0) count_lvl0++;
        else count_lvl1_plus++;
    }

    EXPECT_GT(count_lvl0, total * 0.90);
    EXPECT_LT(count_lvl1_plus, total * 0.10);
}

// ============================================================================
// PART 2: INTEGRATION TESTS
// ============================================================================

// Helper to generate synthetic aligned vector datasets (64-byte aligned for DistanceEngine)
class VectorDataset {
public:
    VectorDataset(size_t num_vectors, size_t dim, uint32_t seed = 42)
        : num_vectors_(num_vectors), dim_(dim) {
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        // Stride must be a multiple of 16 floats (64 bytes)
        stride_ = (dim + 15) & ~15;
        size_t total_floats = num_vectors * stride_;
        size_t bytes = total_floats * sizeof(float);
        size_t rounded_bytes = ((bytes + DistanceEngine::kAssumedAlignment - 1) /
                                DistanceEngine::kAssumedAlignment) *
                               DistanceEngine::kAssumedAlignment;

        raw_buf_ = static_cast<float*>(std::aligned_alloc(DistanceEngine::kAssumedAlignment, rounded_bytes));
        std::memset(raw_buf_, 0, rounded_bytes);

        for (size_t i = 0; i < num_vectors; ++i) {
            float* vec = &raw_buf_[i * stride_];
            for (size_t d = 0; d < dim; ++d) {
                vec[d] = dist(gen);
            }
        }
    }

    ~VectorDataset() {
        if (raw_buf_) std::free(raw_buf_);
    }

    VectorDataset(const VectorDataset&) = delete;
    VectorDataset& operator=(const VectorDataset&) = delete;

    VectorDataset(VectorDataset&& other) noexcept
        : num_vectors_(other.num_vectors_), dim_(other.dim_), stride_(other.stride_), raw_buf_(other.raw_buf_) {
        other.raw_buf_ = nullptr;
    }

    VectorDataset& operator=(VectorDataset&& other) noexcept {
        if (this != &other) {
            if (raw_buf_) std::free(raw_buf_);
            num_vectors_ = other.num_vectors_;
            dim_ = other.dim_;
            stride_ = other.stride_;
            raw_buf_ = other.raw_buf_;
            other.raw_buf_ = nullptr;
        }
        return *this;
    }

    const float* get(uint32_t id) const {
        assert(id < num_vectors_);
        return &raw_buf_[id * stride_];
    }

    size_t size() const { return num_vectors_; }
    size_t dim() const { return dim_; }

    // Brute-force ground truth for recall comparison
    std::vector<uint32_t> brute_force_knn(const float* query, size_t k) const {
        std::vector<Candidate> all;
        all.reserve(num_vectors_);
        for (uint32_t i = 0; i < num_vectors_; ++i) {
            float d = DistanceEngine::l2_squared(query, get(i), dim_);
            all.push_back(Candidate{d, i});
        }
        std::sort(all.begin(), all.end());
        std::vector<uint32_t> result;
        for (size_t i = 0; i < std::min(k, all.size()); ++i) {
            result.push_back(all[i].id);
        }
        return result;
    }

private:
    size_t num_vectors_;
    size_t dim_;
    size_t stride_;
    float* raw_buf_{nullptr};
};

class HnswIntegrationTest : public ::testing::Test {
protected:
    std::string test_path_;

    void SetUp() override {
        const auto* const test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string filename = std::string(test_info->test_suite_name()) + "_" + test_info->name() + ".bin";
        test_path_ = (std::filesystem::path(::testing::TempDir()) / filename).string();
        std::remove(test_path_.c_str());
    }

    void TearDown() override {
        std::remove(test_path_.c_str());
    }
};

TEST_F(HnswIntegrationTest, EdgeCasesEmptyAndBoundaryQueries) {
    VectorDataset dataset(10, 16);
    auto index = HnswIndex::create(
        test_path_,
        dataset.dim(),
        100,
        [&](uint32_t id) { return dataset.get(id); }
    );

    // 1. Search on empty index
    float q[16] = {0};
    SearchResult empty_res = index.search(q, 10, 50);
    EXPECT_TRUE(empty_res.matches.empty());
    EXPECT_EQ(empty_res.distance_computations, 0u);

    // Insert 5 nodes
    for (uint32_t i = 0; i < 5; ++i) {
        index.add(i);
    }

    // 2. Query with k = 0
    SearchResult k0_res = index.search(q, 0, 50);
    EXPECT_TRUE(k0_res.matches.empty());

    // 3. Query with k > size() (k=10 on 5 elements)
    SearchResult k_large = index.search(q, 10, 50);
    EXPECT_EQ(k_large.matches.size(), 5u);
}

TEST_F(HnswIntegrationTest, UnalignedQueryAcrossScratchBufferBoundary) {
    for (uint32_t dim : {1024u, 1025u}) {
        VectorDataset dataset(2, dim);
        auto index = HnswIndex::create(test_path_, dim, 2,
            [&](uint32_t id) { return dataset.get(id); });
        index.add(0);
        index.add(1);

        alignas(64) float query[1026];
        std::copy_n(dataset.get(1), dim, query + 1);
        auto result = index.search(query + 1, 1, 2);
        ASSERT_EQ(result.matches.size(), 1u);
        EXPECT_EQ(result.matches[0].id, 1u);
        EXPECT_FLOAT_EQ(result.matches[0].distance, 0);
    }
}

TEST_F(HnswIntegrationTest, GraphInvariantsAndValidation) {
    const size_t N = 300;
    const size_t DIM = 32;
    VectorDataset dataset(N, DIM, 12345);

    uint32_t M = 8;
    uint32_t M0 = 16;
    auto index = HnswIndex::create(
        test_path_,
        DIM,
        N,
        [&](uint32_t id) { return dataset.get(id); },
        M,
        100,
        42
    );

    for (uint32_t i = 0; i < N; ++i) {
        index.add(i);
    }

    const auto& header = index.header();
    EXPECT_EQ(header.node_count, N);
    EXPECT_NE(header.entry_point, INVALID_ID);
    EXPECT_GE(header.entry_point, 0u);
    EXPECT_LT(header.entry_point, N);

    // Validate graph connectivity and degree constraints
    for (uint32_t id = 0; id < N; ++id) {
        auto nbrs0 = index.neighbors(id, 0);
        // Layer 0 degree must never exceed M0
        EXPECT_LE(nbrs0.size(), M0);
        EXPECT_GT(nbrs0.size(), 0u); // Every node should have neighbors

        // Check upper layers
        for (uint32_t layer = 1; layer <= header.max_level; ++layer) {
            auto nbrs_l = index.neighbors(id, layer);
            // Upper layer degree must never exceed M
            EXPECT_LE(nbrs_l.size(), M);
        }
    }
}

TEST_F(HnswIntegrationTest, SearchAccuracyAndRecallOnSyntheticData) {
    const size_t N = 500;
    const size_t DIM = 32;
    VectorDataset dataset(N, DIM, 999);

    auto index = HnswIndex::create(
        test_path_,
        DIM,
        N,
        [&](uint32_t id) { return dataset.get(id); },
        16,
        100,
        42
    );

    for (uint32_t i = 0; i < N; ++i) {
        index.add(i);
    }

    // Run 50 test queries and compare against brute-force
    std::mt19937 rng(54321);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    size_t total_hits = 0;
    const size_t num_queries = 50;
    const size_t K = 10;
    const size_t ef_search = 100;

    for (size_t q = 0; q < num_queries; ++q) {
        alignas(64) float query_vec[32];
        for (size_t d = 0; d < DIM; ++d) {
            query_vec[d] = dist(rng);
        }

        auto ground_truth = dataset.brute_force_knn(query_vec, K);
        auto hnsw_res = index.search(query_vec, K, ef_search);

        EXPECT_EQ(hnsw_res.matches.size(), K);
        EXPECT_GT(hnsw_res.distance_computations, 0u);

        // Count overlap
        for (const auto& match : hnsw_res.matches) {
            if (std::find(ground_truth.begin(), ground_truth.end(), match.id) != ground_truth.end()) {
                total_hits++;
            }
        }
    }

    double recall = static_cast<double>(total_hits) / (num_queries * K);
    // HNSW with ef_search=100 on N=500 should achieve > 95% recall
    EXPECT_GE(recall, 0.95);
}

TEST_F(HnswIntegrationTest, PersistenceRoundTripAndO1Reload) {
    const size_t N = 200;
    const size_t DIM = 16;
    VectorDataset dataset(N, DIM, 777);

    // 1. Create and populate
    {
        auto index = HnswIndex::create(
            test_path_,
            DIM,
            N,
            [&](uint32_t id) { return dataset.get(id); },
            16,
            100,
            42
        );
        for (uint32_t i = 0; i < 150; ++i) {
            index.add(i);
        }
        index.sync();
    }

    // 2. Reopen read-only without rebuilding
    alignas(64) float q[16];
    for (size_t d = 0; d < DIM; ++d) q[d] = 0.5f;

    SearchResult search_before;
    {
        auto index_ro = HnswIndex::load(
            test_path_,
            [&](uint32_t id) { return dataset.get(id); },
            /*read_only=*/true
        );
        EXPECT_EQ(index_ro.header().node_count, 150u);
        search_before = index_ro.search(q, 5, 50);
        EXPECT_EQ(search_before.matches.size(), 5u);
    }

    // 3. Reopen read-write and append missing nodes (from 150 to 200)
    {
        auto index_rw = HnswIndex::load(
            test_path_,
            [&](uint32_t id) { return dataset.get(id); },
            /*read_only=*/false
        );
        for (uint32_t i = 150; i < 200; ++i) {
            index_rw.add(i);
        }
        EXPECT_EQ(index_rw.header().node_count, 200u);
        index_rw.sync();

        SearchResult search_after = index_rw.search(q, 5, 50);
        EXPECT_EQ(search_after.matches.size(), 5u);
    }
}

TEST_F(HnswIntegrationTest, StrictDeterminismSameSeed) {
    const size_t N = 150;
    const size_t DIM = 16;
    VectorDataset dataset(N, DIM, 888);

    std::string path1 = test_path_ + "_1";
    std::string path2 = test_path_ + "_2";

    auto index1 = HnswIndex::create(path1, DIM, N, [&](uint32_t id) { return dataset.get(id); }, 16, 100, 42);
    auto index2 = HnswIndex::create(path2, DIM, N, [&](uint32_t id) { return dataset.get(id); }, 16, 100, 42);

    for (uint32_t i = 0; i < N; ++i) {
        index1.add(i);
        index2.add(i);
    }

    // Compare entry point & levels
    EXPECT_EQ(index1.header().entry_point, index2.header().entry_point);
    EXPECT_EQ(index1.header().max_level, index2.header().max_level);

    // Compare neighbors of every node at every layer
    for (uint32_t id = 0; id < N; ++id) {
        for (uint32_t l = 0; l <= index1.header().max_level; ++l) {
            auto n1 = index1.neighbors(id, l);
            auto n2 = index2.neighbors(id, l);
            ASSERT_EQ(n1.size(), n2.size()) << "Node " << id << " layer " << l;
            for (size_t k = 0; k < n1.size(); ++k) {
                EXPECT_EQ(n1[k], n2[k]) << "Node " << id << " layer " << l << " neighbor " << k;
            }
        }
    }

    std::remove(path1.c_str());
    std::remove(path2.c_str());
}

TEST_F(HnswIntegrationTest, ParameterValidationCreateAndLoad) {
    VectorDataset dataset(10, 16);

    // dim == 0
    EXPECT_THROW(
        HnswIndex::create(test_path_, 0, 100, [&](uint32_t id) { return dataset.get(id); }),
        vectordb::InvalidArgument
    );

    // max_elements == 0
    EXPECT_THROW(
        HnswIndex::create(test_path_, 16, 0, [&](uint32_t id) { return dataset.get(id); }),
        vectordb::InvalidArgument
    );

    // M < 2
    EXPECT_THROW(
        HnswIndex::create(test_path_, 16, 100, [&](uint32_t id) { return dataset.get(id); }, 1),
        vectordb::InvalidArgument
    );

    // null provider on create
    EXPECT_THROW(
        HnswIndex::create(test_path_, 16, 100, nullptr),
        vectordb::InvalidArgument
    );

    // null provider on load
    EXPECT_THROW(
        HnswIndex::load(test_path_, nullptr),
        vectordb::InvalidArgument
    );

    // load nonexistent file in writable mode
    EXPECT_THROW(
        HnswIndex::load(test_path_ + "_nonexistent", [&](uint32_t id) { return dataset.get(id); }, /*read_only=*/false),
        vectordb::StorageError
    );

    // load empty file in writable mode
    std::string empty_path = test_path_ + "_empty";
    FILE* fp = std::fopen(empty_path.c_str(), "wb");
    if (fp) {
        std::fclose(fp);
        EXPECT_THROW(
            HnswIndex::load(empty_path, [&](uint32_t id) { return dataset.get(id); }, /*read_only=*/false),
            vectordb::StorageError
        );
        std::remove(empty_path.c_str());
    }
}

TEST_F(HnswIntegrationTest, AddRuntimeExceptionsAndReadOnlyEnforcement) {
    VectorDataset dataset(10, 16);
    auto index = HnswIndex::create(test_path_, 16, 3, [&](uint32_t id) { return dataset.get(id); });

    // Out-of-order insertion: inserting 1 when node_count is 0
    EXPECT_THROW(index.add(1), vectordb::IndexError);

    // Valid insertions up to capacity
    index.add(0);
    index.add(1);
    index.add(2);

    // Capacity reached: inserting node 3 when max_elements == 3
    EXPECT_THROW(index.add(3), vectordb::IndexError);

    index.sync();

    // Reopen in read-only mode and try add
    auto ro_index = HnswIndex::load(test_path_, [&](uint32_t id) { return dataset.get(id); }, /*read_only=*/true);
    EXPECT_TRUE(ro_index.is_read_only());
    EXPECT_THROW(ro_index.add(0), vectordb::IndexError);
}

TEST_F(HnswIntegrationTest, ConcurrentReadQueriesThreadSafety) {
    const size_t N = 100;
    const size_t DIM = 16;
    VectorDataset dataset(N, DIM, 555);

    auto index = HnswIndex::create(test_path_, DIM, N, [&](uint32_t id) { return dataset.get(id); });
    for (uint32_t i = 0; i < N; ++i) {
        index.add(i);
    }

    alignas(64) float q[16];
    for (size_t d = 0; d < DIM; ++d) q[d] = 0.25f;

    SearchResult expected = index.search(q, 5, 50);

    // Run searches from 4 concurrent threads
    std::vector<std::thread> workers;
    std::vector<SearchResult> results(4);

    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            results[t] = index.search(q, 5, 50);
        });
    }

    for (auto& w : workers) {
        w.join();
    }

    for (int t = 0; t < 4; ++t) {
        ASSERT_EQ(results[t].matches.size(), expected.matches.size());
        for (size_t i = 0; i < expected.matches.size(); ++i) {
            EXPECT_EQ(results[t].matches[i].id, expected.matches[i].id);
            EXPECT_FLOAT_EQ(results[t].matches[i].distance, expected.matches[i].distance);
        }
    }
}

TEST_F(HnswIntegrationTest, SiftSmallRealDatasetRecallOver95) {
    std::string base_path = "data/siftsmall_base.fvecs";
    std::string query_path = "data/siftsmall_query.fvecs";
    std::string gt_path = "data/siftsmall_groundtruth.ivecs";

    if (!std::filesystem::exists(base_path) ||
        !std::filesystem::exists(query_path) ||
        !std::filesystem::exists(gt_path)) {
        GTEST_SKIP() << "SIFT-small dataset files not found in data/, skipping real-dataset test.";
    }

    auto base_records = VectorStoreIO::read_vecs<float>(base_path);
    auto query_records = VectorStoreIO::read_vecs<float>(query_path);
    auto gt_records = VectorStoreIO::read_vecs<int32_t>(gt_path);

    const size_t N = base_records.size();
    const size_t dim = base_records[0].vector.size();
    const size_t stride = (dim + 15) & ~15;

    size_t total_bytes = N * stride * sizeof(float);
    std::unique_ptr<float[], void(*)(void*)> aligned_base(
        static_cast<float*>(std::aligned_alloc(DistanceEngine::kAssumedAlignment, total_bytes)),
        std::free
    );
    std::memset(aligned_base.get(), 0, total_bytes);

    for (size_t i = 0; i < N; ++i) {
        std::memcpy(&aligned_base[i * stride], base_records[i].vector.data(), dim * sizeof(float));
    }

    auto index = HnswIndex::create(
        test_path_,
        static_cast<uint32_t>(dim),
        static_cast<uint32_t>(N),
        [&](uint32_t id) { return &aligned_base[id * stride]; },
        16,   // M
        200,  // ef_construction
        42    // seed
    );

    for (uint32_t i = 0; i < N; ++i) {
        index.add(i);
    }

    // Evaluate on 100 queries with ef_search = 100, k = 10
    const size_t K = 10;
    const size_t ef_search = 100;
    size_t total_hits = 0;

    for (size_t q = 0; q < query_records.size(); ++q) {
        SearchResult res = index.search(query_records[q].vector.data(), K, ef_search);
        EXPECT_EQ(res.matches.size(), K);

        const auto& true_top10 = gt_records[q].vector;
        for (const auto& match : res.matches) {
            if (std::find(true_top10.begin(), true_top10.begin() + 10, static_cast<int32_t>(match.id)) != true_top10.begin() + 10) {
                total_hits++;
            }
        }
    }

    double recall = static_cast<double>(total_hits) / (query_records.size() * K);
    std::cout << "[SIFT-small Result] Recall@10: " << recall << " with ef_search = " << ef_search << std::endl;
    EXPECT_GE(recall, 0.95);
}

} // namespace
} // namespace hnsw
