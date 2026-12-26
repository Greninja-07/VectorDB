#include "collection.hpp"

#include <filesystem>
#include <system_error>

#include "errors.hpp"

namespace vectordb {

namespace {

// RAII directory cleanup guard: deletes dir on destruction unless released.
struct DirCleanupGuard {
    std::string path;
    bool active{true};

    ~DirCleanupGuard() {
        if (active) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }

    void release() noexcept {
        active = false;
    }
};

} // namespace

Collection::Collection(std::string name, std::string dir_path, DistanceMetric metric, bool read_only)
    : name_(std::move(name)), dir_path_(std::move(dir_path)), metric_(metric), read_only_(read_only) {}

bool Collection::valid_name(const std::string& name) noexcept {
    if (name.empty() || name.size() > 255 || name == "." || name == "..") {
        return false;
    }
    for (unsigned char c : name) {
        if (c < 32 || c == 127 || c == '/' || c == '\\' || c == ':') return false;
    }
    return true;
}

void Collection::validate_name(const std::string& name) {
    if (!valid_name(name)) {
        throw InvalidArgument("Collection name must be a single safe path component (1-255 bytes)");
    }
}

std::shared_ptr<Collection> Collection::create(
    const std::string& dir_path,
    const std::string& name,
    uint32_t dim,
    DistanceMetric metric,
    uint32_t max_vectors,
    uint32_t M,
    uint32_t ef_construction,
    uint64_t seed)
{
    validate_name(name);
    if (std::filesystem::exists(dir_path)) {
        throw CollectionAlreadyExists(name);
    }

    std::error_code ec;
    if (!std::filesystem::create_directories(dir_path, ec)) {
        throw StorageError("Failed to create collection directory: " + dir_path + " (" + ec.message() + ")");
    }

    DirCleanupGuard cleanup_guard{dir_path, true};

    std::string vdb_path = dir_path + "/vectors.vdb";
    std::string hnsw_path = dir_path + "/graph.hnsw";

    auto coll = std::shared_ptr<Collection>(new Collection(name, dir_path, metric, /*read_only=*/false));

    // 1. Create VectorStore
    coll->vectors_.emplace(VectorStore::create(vdb_path, dim, metric, max_vectors));

    // 2. Create HnswIndex backed by vector store
    coll->index_.emplace(hnsw::HnswIndex::create(
        hnsw_path,
        dim,
        max_vectors,
        [ptr = coll.get()](uint32_t id) -> const float* {
            return ptr->vectors_->get(id);
        },
        M,
        ef_construction,
        seed
    ));

    cleanup_guard.release();
    return coll;
}

std::shared_ptr<Collection> Collection::open(
    const std::string& dir_path,
    const std::string& name,
    bool read_only)
{
    validate_name(name);
    if (!std::filesystem::is_directory(std::filesystem::symlink_status(dir_path))) {
        throw CollectionNotFound(name);
    }

    std::string vdb_path = dir_path + "/vectors.vdb";
    std::string hnsw_path = dir_path + "/graph.hnsw";

    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(vdb_path))) {
        throw CorruptFile("Missing or invalid vectors.vdb in collection: " + name);
    }
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(hnsw_path))) {
        throw CorruptFile("Missing or invalid graph.hnsw in collection: " + name);
    }

    auto coll = std::shared_ptr<Collection>(new Collection(name, dir_path, DistanceMetric::L2Squared, read_only));

    // 1. Open VectorStore
    coll->vectors_.emplace(VectorStore::open(vdb_path, read_only));
    coll->metric_ = coll->vectors_->metric();

    // 2. Open HnswIndex
    coll->index_.emplace(hnsw::HnswIndex::load(
        hnsw_path,
        [ptr = coll.get()](uint32_t id) -> const float* {
            return ptr->vectors_->get(id);
        },
        read_only
    ));

    // Verify consistency between vector store and index
    if (coll->vectors_->dim() != coll->index_->header().dim) {
        throw CorruptFile("Dimensionality mismatch between vectors.vdb (" +
                          std::to_string(coll->vectors_->dim()) + ") and graph.hnsw (" +
                          std::to_string(coll->index_->header().dim) + ") in: " + name);
    }
    if (coll->vectors_->vector_count() != coll->index_->header().node_count) {
        throw CorruptFile("Count mismatch between vectors.vdb (" +
                          std::to_string(coll->vectors_->vector_count()) + ") and graph.hnsw (" +
                          std::to_string(coll->index_->header().node_count) + ") in: " + name);
    }

    return coll;
}

void Collection::add(uint32_t id, std::span<const float> vec) {
    if (dropped_) {
        throw CollectionDropped(name_);
    }
    if (read_only_) {
        throw IndexError("Cannot add vector to read-only collection: " + name_);
    }
    if (vec.size() != dim()) {
        throw DimensionMismatch(dim(), vec.size());
    }

    vectors_->add(id, vec);
    index_->add(id);
}

hnsw::SearchResult Collection::search(std::span<const float> query, size_t k, size_t ef_search) const {
    if (dropped_) {
        throw CollectionDropped(name_);
    }
    if (query.size() != dim()) {
        throw DimensionMismatch(dim(), query.size());
    }
    if (k == 0 || vector_count() == 0) {
        return hnsw::SearchResult{};
    }

    return index_->search(query.data(), k, ef_search);
}

uint32_t Collection::dim() const {
    if (dropped_) {
        throw CollectionDropped(name_);
    }
    return vectors_->dim();
}

uint32_t Collection::vector_count() const {
    if (dropped_) {
        throw CollectionDropped(name_);
    }
    return vectors_->vector_count();
}

CollectionInfo Collection::info() const {
    if (dropped_) {
        throw CollectionDropped(name_);
    }
    return CollectionInfo{
        .name = name_,
        .dim = dim(),
        .metric = metric_,
        .vector_count = vector_count()
    };
}

void Collection::sync() {
    if (dropped_) {
        throw CollectionDropped(name_);
    }
    if (vectors_) vectors_->sync();
    if (index_) index_->sync();
}

void Collection::mark_dropped() noexcept {
    dropped_ = true;
}

} // namespace vectordb
