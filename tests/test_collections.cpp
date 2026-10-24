#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "collection.hpp"
#include "distance_metrics.hpp"
#include "errors.hpp"

namespace vectordb {
namespace {

class CollectionTest : public ::testing::Test {
protected:
    std::string test_dir_;

    void SetUp() override {
        const auto* const test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string dirname = std::string(test_info->test_suite_name()) + "_" + test_info->name();
        test_dir_ = (std::filesystem::path(::testing::TempDir()) / dirname).string();
        std::error_code ec;
        std::filesystem::remove_all(test_dir_, ec);
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(test_dir_, ec);
    }
};

TEST_F(CollectionTest, CreateAndInsert) {
    auto coll = Collection::create(
        test_dir_,
        "faces",
        4,
        DistanceMetric::L2Squared,
        100
    );

    EXPECT_EQ(coll->name(), "faces");
    EXPECT_EQ(coll->dim(), 4u);
    EXPECT_EQ(coll->vector_count(), 0u);
    EXPECT_EQ(coll->metric(), DistanceMetric::L2Squared);

    std::vector<float> v0 = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> v1 = {5.0f, 6.0f, 7.0f, 8.0f};

    coll->add(0, v0);
    coll->add(1, v1);

    EXPECT_EQ(coll->vector_count(), 2u);

    // Search query
    std::vector<float> q = {1.1f, 2.1f, 3.1f, 4.1f};
    auto res = coll->search(q, 2, 50);
    ASSERT_EQ(res.matches.size(), 2u);
    EXPECT_EQ(res.matches[0].id, 0u);
    EXPECT_EQ(res.matches[1].id, 1u);
}

TEST_F(CollectionTest, DimensionMismatchThrows) {
    auto coll = Collection::create(test_dir_, "test", 4, DistanceMetric::L2Squared, 50);

    std::vector<float> wrong_dim = {1.0f, 2.0f, 3.0f}; // 3 instead of 4
    EXPECT_THROW(coll->add(0, wrong_dim), DimensionMismatch);

    std::vector<float> wrong_query = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f}; // 5 instead of 4
    EXPECT_THROW(coll->search(wrong_query, 5, 50), DimensionMismatch);
}

TEST_F(CollectionTest, SearchOnEmptyCollection) {
    auto coll = Collection::create(test_dir_, "empty", 4, DistanceMetric::L2Squared, 50);

    std::vector<float> q = {1.0f, 2.0f, 3.0f, 4.0f};
    auto res = coll->search(q, 10, 50);
    EXPECT_TRUE(res.matches.empty());
    EXPECT_EQ(res.distance_computations, 0u);
}

TEST_F(CollectionTest, SearchKLargerThanCount) {
    auto coll = Collection::create(test_dir_, "few", 4, DistanceMetric::L2Squared, 50);

    for (uint32_t i = 0; i < 3; ++i) {
        std::vector<float> v = {static_cast<float>(i), 0.0f, 0.0f, 0.0f};
        coll->add(i, v);
    }

    std::vector<float> q = {0.1f, 0.0f, 0.0f, 0.0f};
    auto res = coll->search(q, 10, 50); // k=10 on 3 vectors
    EXPECT_EQ(res.matches.size(), 3u);
}

TEST_F(CollectionTest, PersistenceRoundTrip) {
    // 1. Create, populate, sync
    {
        auto coll = Collection::create(test_dir_, "persist", 4, DistanceMetric::L2Squared, 100);
        for (uint32_t i = 0; i < 10; ++i) {
            std::vector<float> v = {static_cast<float>(i), 1.0f, 2.0f, 3.0f};
            coll->add(i, v);
        }
        coll->sync();
    }

    // 2. Reopen read-only
    {
        auto coll_ro = Collection::open(test_dir_, "persist", /*read_only=*/true);
        EXPECT_EQ(coll_ro->dim(), 4u);
        EXPECT_EQ(coll_ro->vector_count(), 10u);
        EXPECT_TRUE(coll_ro->is_read_only());

        std::vector<float> q = {0.1f, 1.0f, 2.0f, 3.0f};
        auto res = coll_ro->search(q, 5, 50);
        ASSERT_EQ(res.matches.size(), 5u);
        EXPECT_EQ(res.matches[0].id, 0u);

        // Read-only cannot mutate
        std::vector<float> v = {10.0f, 1.0f, 2.0f, 3.0f};
        EXPECT_THROW(coll_ro->add(10, v), IndexError);
    }

    // 3. Reopen read-write and append more
    {
        auto coll_rw = Collection::open(test_dir_, "persist", /*read_only=*/false);
        std::vector<float> v10 = {10.0f, 1.0f, 2.0f, 3.0f};
        coll_rw->add(10, v10);
        EXPECT_EQ(coll_rw->vector_count(), 11u);
        coll_rw->sync();
    }
}

TEST_F(CollectionTest, DropInvalidatesOperations) {
    auto coll = Collection::create(test_dir_, "drop_me", 4, DistanceMetric::L2Squared, 50);
    std::vector<float> v0 = {1.0f, 2.0f, 3.0f, 4.0f};
    coll->add(0, v0);

    coll->mark_dropped();
    EXPECT_TRUE(coll->is_dropped());

    // All subsequent operations must throw CollectionDropped
    std::vector<float> v1 = {5.0f, 6.0f, 7.0f, 8.0f};
    EXPECT_THROW(coll->add(1, v1), CollectionDropped);
    EXPECT_THROW(coll->search(v0, 5, 50), CollectionDropped);
    EXPECT_THROW(coll->dim(), CollectionDropped);
    EXPECT_THROW(coll->vector_count(), CollectionDropped);
    EXPECT_THROW(coll->info(), CollectionDropped);
    EXPECT_THROW(coll->sync(), CollectionDropped);
}

TEST_F(CollectionTest, CorruptFilesDetected) {
    auto coll = Collection::create(test_dir_, "corrupt_test", 4, DistanceMetric::L2Squared, 50);
    coll->sync();
    coll.reset();

    // Corrupt vectors.vdb magic
    std::string vdb_path = test_dir_ + "/vectors.vdb";
    FILE* fp = std::fopen(vdb_path.c_str(), "r+b");
    ASSERT_NE(fp, nullptr);
    uint32_t bad_magic = 0xDEADBEEF;
    std::fwrite(&bad_magic, sizeof(bad_magic), 1, fp);
    std::fclose(fp);

    EXPECT_THROW(Collection::open(test_dir_, "corrupt_test"), CorruptFile);
}

TEST_F(CollectionTest, OutOfOrderInsertionThrows) {
    auto coll = Collection::create(test_dir_, "order_test", 4, DistanceMetric::L2Squared, 50);
    std::vector<float> v = {1.0f, 2.0f, 3.0f, 4.0f};

    // First vector must be id 0, inserting 1 must throw IndexError
    EXPECT_THROW(coll->add(1, v), IndexError);
}

} // namespace
} // namespace vectordb
