#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "distance_engine.hpp"
#include "hnsw_algorithms.hpp"
#include "hnsw_format.hpp"
#include "hnsw_types.hpp"
#include "mmaparena.hpp"

namespace hnsw {

using VectorProvider = std::function<const float*(uint32_t)>;

class HnswIndex {
public:
    static HnswIndex create(
        const std::string& path,
        uint32_t dim,
        uint32_t max_elements,
        VectorProvider vector_provider,
        uint32_t M = 16,
        uint32_t ef_construction = 200,
        uint64_t seed = 42);

    static HnswIndex load(
        const std::string& path,
        VectorProvider vector_provider,
        bool read_only = false);

    void add(uint32_t node_id);

    // Thread-safety:
    // - search() is thread-safe for concurrent read queries.
    // - add() mutates internal graph structures and requires external synchronization (single writer).
    SearchResult search(const float* query_vec, size_t k, size_t ef_search) const;

    NeighborRange neighbors(uint32_t node_id, uint32_t layer) const;

    const HnswHeader& header() const noexcept;

    bool is_read_only() const noexcept { return read_only_; }

    void sync();

private:
    HnswIndex(MmapArena arena, VectorProvider vector_provider, bool read_only = false);

    void init_pointers();
    NodeView get_node_view(uint32_t node_id) const;
    void ensure_capacity(size_t needed_bytes);
    void re_prune_node(uint32_t node_id, uint32_t layer, uint32_t extra_id);

    MmapArena arena_;
    VectorProvider get_vector_;
    HnswHeader* header_{nullptr};
    uint64_t* offset_table_{nullptr};
    uint64_t next_node_offset_{0};
    bool read_only_{false};

    std::mt19937_64 rng_;
    double m_L_{0.0};
    VisitedTracker visited_;
};

} // namespace hnsw
