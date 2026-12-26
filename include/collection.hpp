#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "distance_metrics.hpp"
#include "errors.hpp"
#include "hnsw_index.hpp"
#include "vector_store.hpp"

namespace vectordb {

struct CollectionInfo {
    std::string name;
    uint32_t dim{0};
    DistanceMetric metric{DistanceMetric::L2Squared};
    uint32_t vector_count{0};
};

class VectorDB;

// ============================================================================
// Collection
// ============================================================================
// Manages a self-contained dataset consisting of:
//   - vectors.vdb: memory-mapped aligned raw vector coordinates (VectorStore)
//   - graph.hnsw: memory-mapped HNSW graph index (HnswIndex)
//
// Ownership & Drop semantics:
//   - Managed via std::shared_ptr<Collection>.
//   - When dropped via VectorDB::drop_collection, mark_dropped() is called.
//   - Subsequent operations throw CollectionDropped.
//   - VectorDB removes the files at drop time. A stale handle never deletes files.
class Collection {
public:
    static std::shared_ptr<Collection> create(
        const std::string& dir_path,
        const std::string& name,
        uint32_t dim,
        DistanceMetric metric,
        uint32_t max_vectors,
        uint32_t M = 16,
        uint32_t ef_construction = 200,
        uint64_t seed = 42);

    static std::shared_ptr<Collection> open(
        const std::string& dir_path,
        const std::string& name,
        bool read_only = false);

    ~Collection() = default;

    Collection(const Collection&) = delete;
    Collection& operator=(const Collection&) = delete;
    Collection(Collection&&) = delete;
    Collection& operator=(Collection&&) = delete;

    // Ingest a vector with the given ID.
    // Throws: CollectionDropped, DimensionMismatch, IndexError.
    void add(uint32_t id, std::span<const float> vec);
    void add(uint32_t id, const std::vector<float>& vec) {
        add(id, std::span<const float>(vec));
    }

    // Search top-k nearest neighbors.
    // Returns empty SearchResult if collection is empty or k == 0.
    // If k > vector_count, returns all available vectors.
    // Throws: CollectionDropped, DimensionMismatch.
    hnsw::SearchResult search(std::span<const float> query, size_t k, size_t ef_search) const;
    hnsw::SearchResult search(const std::vector<float>& query, size_t k, size_t ef_search) const {
        return search(std::span<const float>(query), k, ef_search);
    }

    const std::string& name() const noexcept { return name_; }
    const std::string& dir_path() const noexcept { return dir_path_; }
    uint32_t dim() const;
    DistanceMetric metric() const noexcept { return metric_; }
    uint32_t vector_count() const;
    CollectionInfo info() const;

    void sync();

    void mark_dropped() noexcept;
    bool is_dropped() const noexcept { return dropped_; }
    bool is_read_only() const noexcept { return read_only_; }

private:
    static bool valid_name(const std::string& name) noexcept;
    static void validate_name(const std::string& name);
    Collection(std::string name, std::string dir_path, DistanceMetric metric, bool read_only);

    std::string name_;
    std::string dir_path_;
    DistanceMetric metric_;
    bool read_only_{false};
    bool dropped_{false};

    std::optional<VectorStore> vectors_;
    std::optional<hnsw::HnswIndex> index_;

    friend class VectorDB;
};

} // namespace vectordb
