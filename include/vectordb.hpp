#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "collection.hpp"
#include "distance_metrics.hpp"
#include "errors.hpp"

namespace vectordb {

// ============================================================================
// VectorDB
// ============================================================================
// Top-level database manager that creates, opens, lists, and drops collections.
//
// Catalog Persistence:
//   - Directory-based discovery: each collection is a subdirectory of db_path.
//   - On open(), discovers and loads all valid collections.
//   - Corrupted or partial collections are logged and skipped without crashing
//     the entire database.
//
// Ownership:
//   - Collections are handed to callers as std::shared_ptr<Collection>.
//   - drop_collection() invalidates the collection (operations will throw)
//     and cleans up on-disk storage.
class VectorDB {
public:
    static VectorDB open(const std::string& path);

    ~VectorDB();

    VectorDB(VectorDB&&) noexcept = default;
    VectorDB& operator=(VectorDB&&) noexcept = default;
    VectorDB(const VectorDB&) = delete;
    VectorDB& operator=(const VectorDB&) = delete;

    // Creates a new collection with independent dimension and metric.
    // Throws: CollectionAlreadyExists, InvalidArgument, StorageError.
    std::shared_ptr<Collection> create_collection(
        const std::string& name,
        uint32_t dim,
        DistanceMetric metric = DistanceMetric::L2Squared,
        uint32_t max_vectors = 100000,
        uint32_t M = 16,
        uint32_t ef_construction = 200,
        uint64_t seed = 42);

    // Retrieves an existing collection by name.
    // Throws: CollectionNotFound.
    std::shared_ptr<Collection> get_collection(const std::string& name);

    // Returns true if a collection with the given name exists.
    bool has_collection(const std::string& name) const noexcept;

    // Lists metadata for all active collections in the database.
    std::vector<CollectionInfo> list_collections() const;

    // Drops a collection: removes on-disk directory and invalidates active handles.
    // Throws: CollectionNotFound.
    void drop_collection(const std::string& name);

    // Syncs all open collections to disk and closes the database.
    void close();

    const std::string& path() const noexcept { return db_path_; }

private:
    explicit VectorDB(std::string db_path);

    std::string db_path_;
    std::unordered_map<std::string, std::shared_ptr<Collection>> collections_;
};

} // namespace vectordb
