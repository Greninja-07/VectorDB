#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "distance_metrics.hpp"
#include "errors.hpp"
#include "vectordb.hpp"

namespace vectordb {
namespace {

class VectorDBTest : public ::testing::Test {
protected:
    std::string test_db_path_;

    void SetUp() override {
        const auto* const test_info = ::testing::UnitTest::GetInstance()->current_test_info();
        std::string dirname = std::string(test_info->test_suite_name()) + "_" + test_info->name();
        test_db_path_ = (std::filesystem::path(::testing::TempDir()) / dirname).string();
        std::error_code ec;
        std::filesystem::remove_all(test_db_path_, ec);
    }

    void TearDown() override {
        std::error_code ec;
        std::filesystem::remove_all(test_db_path_, ec);
    }
};

TEST_F(VectorDBTest, CreateAndListCollections) {
    auto db = VectorDB::open(test_db_path_);

    db.create_collection("faces", 128, DistanceMetric::L2Squared, 100);
    db.create_collection("products", 64, DistanceMetric::L2Squared, 200);
    db.create_collection("embeddings", 32, DistanceMetric::L2Squared, 500);

    auto list = db.list_collections();
    EXPECT_EQ(list.size(), 3u);

    EXPECT_TRUE(db.has_collection("faces"));
    EXPECT_TRUE(db.has_collection("products"));
    EXPECT_TRUE(db.has_collection("embeddings"));
    EXPECT_FALSE(db.has_collection("unknown"));

    auto faces = db.get_collection("faces");
    EXPECT_EQ(faces->dim(), 128u);
}

TEST_F(VectorDBTest, RejectsUnsafeNamesBeforeFilesystemAccess) {
    auto db = VectorDB::open(test_db_path_);
    const std::vector<std::string> invalid = {
        "", ".", "..", "../outside", "a/b", "a\\b", "/absolute", "C:drive",
        std::string("alias\0suffix", 12), "line\nbreak", std::string(256, 'a')
    };
    for (const auto& name : invalid) {
        SCOPED_TRACE(name);
        EXPECT_THROW(db.get_collection(name), InvalidArgument);
        EXPECT_THROW(db.drop_collection(name), InvalidArgument);
        EXPECT_FALSE(db.has_collection(name));
    }
    // Exercise creation only inside the test database, even on a broken build.
    EXPECT_THROW(db.create_collection("nested/child", 4), InvalidArgument);
    EXPECT_FALSE(std::filesystem::exists(test_db_path_ + "/nested"));
    EXPECT_THROW(db.create_collection(std::string("alias\0suffix", 12), 4), InvalidArgument);
    EXPECT_FALSE(std::filesystem::exists(test_db_path_ + "/alias"));
}

TEST_F(VectorDBTest, SkipsLinksAndPreservesOrdinaryNames) {
    namespace fs = std::filesystem;
    const auto root = fs::path(test_db_path_);
    {
        auto db = VectorDB::open(test_db_path_);
        db.create_collection("notes.v1 - test", 4);
        fs::create_directory_symlink("notes.v1 - test", root / "alias");
        db.create_collection("linked", 4);
    }
    fs::rename(root / "linked/vectors.vdb", root / "saved");
    fs::create_symlink("../saved", root / "linked/vectors.vdb");
    auto db = VectorDB::open(test_db_path_);
    EXPECT_TRUE(db.has_collection("notes.v1 - test"));
    EXPECT_FALSE(db.has_collection("alias"));
    EXPECT_FALSE(db.has_collection("linked"));
    EXPECT_THROW(db.drop_collection("alias"), CollectionNotFound);
    EXPECT_TRUE(fs::exists(root / "notes.v1 - test/vectors.vdb"));
}

TEST_F(VectorDBTest, StaleHandleCannotDeleteRecreatedCollection) {
    auto db = VectorDB::open(test_db_path_);
    auto stale = db.create_collection("items", 4);
    db.drop_collection("items");
    db.create_collection("items", 4);
    stale.reset();
    EXPECT_TRUE(std::filesystem::exists(test_db_path_ + "/items/graph.hnsw"));
}

TEST_F(VectorDBTest, DuplicateNameThrows) {
    auto db = VectorDB::open(test_db_path_);

    db.create_collection("faces", 128);
    EXPECT_THROW(db.create_collection("faces", 128), CollectionAlreadyExists);
}

TEST_F(VectorDBTest, GetNonexistentThrows) {
    auto db = VectorDB::open(test_db_path_);
    EXPECT_THROW(db.get_collection("nonexistent"), CollectionNotFound);
}

TEST_F(VectorDBTest, DropAndVerifyGone) {
    auto db = VectorDB::open(test_db_path_);

    db.create_collection("faces", 128);
    EXPECT_TRUE(db.has_collection("faces"));

    db.drop_collection("faces");
    EXPECT_FALSE(db.has_collection("faces"));
    EXPECT_EQ(db.list_collections().size(), 0u);

    // On-disk directory must be removed
    std::string coll_dir = test_db_path_ + "/faces";
    EXPECT_FALSE(std::filesystem::exists(coll_dir));

    // Dropping nonexistent throws
    EXPECT_THROW(db.drop_collection("faces"), CollectionNotFound);
}

TEST_F(VectorDBTest, DropWhileReferenceHeld) {
    auto db = VectorDB::open(test_db_path_);

    auto coll = db.create_collection("faces", 4);
    std::vector<float> v0 = {1.0f, 2.0f, 3.0f, 4.0f};
    coll->add(0, v0);

    // Drop collection from database while caller still holds shared_ptr
    db.drop_collection("faces");
    EXPECT_FALSE(db.has_collection("faces"));

    // Operations on held reference must throw CollectionDropped
    std::vector<float> v1 = {5.0f, 6.0f, 7.0f, 8.0f};
    EXPECT_THROW(coll->add(1, v1), CollectionDropped);
    EXPECT_THROW(coll->search(v0, 1, 50), CollectionDropped);
    EXPECT_THROW(coll->dim(), CollectionDropped);

    // Releasing shared_ptr cleans up cleanly without errors
    coll.reset();
}

TEST_F(VectorDBTest, PersistenceAcrossReopen) {
    // 1. Open DB, create collections, add vectors, close
    {
        auto db = VectorDB::open(test_db_path_);
        auto faces = db.create_collection("faces", 4);
        auto products = db.create_collection("products", 2);

        faces->add(0, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
        faces->add(1, std::vector<float>{5.0f, 6.0f, 7.0f, 8.0f});

        products->add(0, std::vector<float>{10.0f, 20.0f});

        db.close();
    }

    // 2. Reopen DB from same path
    {
        auto db = VectorDB::open(test_db_path_);
        auto list = db.list_collections();
        EXPECT_EQ(list.size(), 2u);

        EXPECT_TRUE(db.has_collection("faces"));
        EXPECT_TRUE(db.has_collection("products"));

        auto faces = db.get_collection("faces");
        EXPECT_EQ(faces->dim(), 4u);
        EXPECT_EQ(faces->vector_count(), 2u);

        auto products = db.get_collection("products");
        EXPECT_EQ(products->dim(), 2u);
        EXPECT_EQ(products->vector_count(), 1u);

        // Search still works
        auto res = faces->search(std::vector<float>{1.1f, 2.1f, 3.1f, 4.1f}, 1, 50);
        ASSERT_EQ(res.matches.size(), 1u);
        EXPECT_EQ(res.matches[0].id, 0u);
    }
}

TEST_F(VectorDBTest, CorruptCollectionSkippedOnOpen) {
    // 1. Create a valid collection
    {
        auto db = VectorDB::open(test_db_path_);
        db.create_collection("valid_one", 4);
        db.close();
    }

    // 2. Create a corrupted collection directory
    std::string corrupt_dir = test_db_path_ + "/corrupt_one";
    std::filesystem::create_directories(corrupt_dir);
    // Write garbage to vectors.vdb
    std::string vdb_path = corrupt_dir + "/vectors.vdb";
    FILE* fp = std::fopen(vdb_path.c_str(), "wb");
    ASSERT_NE(fp, nullptr);
    uint32_t garbage = 0x12345678;
    std::fwrite(&garbage, sizeof(garbage), 1, fp);
    std::fclose(fp);

    // 3. Open DB: corrupt_one should be skipped with warning, valid_one loaded
    {
        auto db = VectorDB::open(test_db_path_);
        EXPECT_TRUE(db.has_collection("valid_one"));
        EXPECT_FALSE(db.has_collection("corrupt_one"));
        EXPECT_EQ(db.list_collections().size(), 1u);
    }
}

TEST_F(VectorDBTest, MultipleCollectionsIndependent) {
    auto db = VectorDB::open(test_db_path_);

    auto coll128 = db.create_collection("dim128", 128);
    auto coll16 = db.create_collection("dim16", 16);

    std::vector<float> v128(128, 1.0f);
    std::vector<float> v16(16, 2.0f);

    coll128->add(0, v128);
    coll16->add(0, v16);

    // Cross-dimension insertion must throw DimensionMismatch
    EXPECT_THROW(coll128->add(1, v16), DimensionMismatch);
    EXPECT_THROW(coll16->add(1, v128), DimensionMismatch);

    EXPECT_EQ(coll128->vector_count(), 1u);
    EXPECT_EQ(coll16->vector_count(), 1u);
}

TEST_F(VectorDBTest, UnimplementedMetricThrows) {
    auto db = VectorDB::open(test_db_path_);

    EXPECT_THROW(
        db.create_collection("cosine_test", 128, DistanceMetric::Cosine),
        InvalidArgument
    );
    EXPECT_THROW(
        db.create_collection("ip_test", 128, DistanceMetric::InnerProduct),
        InvalidArgument
    );
}

} // namespace
} // namespace vectordb
