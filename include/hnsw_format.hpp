#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "hnsw_types.hpp"

namespace hnsw {

// File magic identifier: 0x57534E48 stores ASCII "HNSW" in little-endian ('H' | 'N'<<8 | 'S'<<16 | 'W'<<24)
inline constexpr uint32_t HNSW_MAGIC = 0x57534E48;

// Format version
inline constexpr uint32_t HNSW_VERSION = 1;

// ============================================================================
// HnswHeader (Requirement R3)
// ============================================================================
// Stored at byte offset 0 of the graph file. Exactly 64 bytes in size.
#pragma pack(push, 1)
struct HnswHeader {
    uint32_t magic{HNSW_MAGIC};           // Magic identifier
    uint32_t version{HNSW_VERSION};       // Format version
    uint32_t dim{0};                      // Vector dimension
    uint32_t element_type{0};             // 0 = Float32
    uint32_t metric{0};                   // 0 = Squared L2
    uint32_t M{16};                       // Max neighbors for layers >= 1
    uint32_t M0{32};                      // Max neighbors for layer 0
    uint32_t ef_construction{200};        // Beam search candidate pool during build
    uint64_t seed{42};                    // RNG seed
    uint32_t node_count{0};               // Number of nodes currently in graph
    uint32_t max_level{0};                // Current highest level in graph
    uint32_t entry_point{INVALID_ID};     // Entry point node ID (INVALID_ID if empty)
    uint32_t max_elements{0};             // Max capacity for offset table
    uint8_t  reserved[8]{0};              // Padding to reach exactly 64 bytes
};
#pragma pack(pop)

static_assert(sizeof(HnswHeader) == 64, "HnswHeader must be exactly 64 bytes");
static_assert(std::is_trivially_copyable_v<HnswHeader>, "HnswHeader must be trivially copyable");

// ============================================================================
// Layout Calculation Formulas
// ============================================================================

// Returns total bytes needed to store a node with top layer `level`.
// Formula: 4 (max_level) + (4 + 4*M0) [Layer 0] + level * (4 + 4*M) [Layers 1..level]
inline constexpr size_t compute_node_size(uint32_t level, uint32_t M, uint32_t M0) {
    size_t layer0_bytes = sizeof(uint32_t) + static_cast<size_t>(M0) * sizeof(uint32_t);
    size_t upper_layer_bytes = sizeof(uint32_t) + static_cast<size_t>(M) * sizeof(uint32_t);
    return sizeof(uint32_t) + layer0_bytes + static_cast<size_t>(level) * upper_layer_bytes;
}

// Returns the byte offset from the start of a node's record to a specific layer.
inline constexpr size_t compute_layer_offset(uint32_t layer, uint32_t M, uint32_t M0) {
    if (layer == 0) {
        return sizeof(uint32_t); // right after max_level
    }
    size_t layer0_bytes = sizeof(uint32_t) + static_cast<size_t>(M0) * sizeof(uint32_t);
    size_t upper_layer_bytes = sizeof(uint32_t) + static_cast<size_t>(M) * sizeof(uint32_t);
    return sizeof(uint32_t) + layer0_bytes + static_cast<size_t>(layer - 1) * upper_layer_bytes;
}

// ============================================================================
// NodeView
// ============================================================================
// Temporary wrapper over a node's raw bytes in the memory-mapped arena.
// Does NOT own memory or store long-term pointers across arena resizes.
class NodeView {
private:
    uint8_t* ptr_;
    uint32_t M_;
    uint32_t M0_;

    uint8_t* layer_ptr(uint32_t layer) const {
        assert(layer <= max_level());
        return ptr_ + compute_layer_offset(layer, M_, M0_);
    }

public:
    NodeView(void* ptr, uint32_t M, uint32_t M0)
        : ptr_(static_cast<uint8_t*>(ptr)), M_(M), M0_(M0) {
        assert(ptr != nullptr);
    }

    // Read or set the node's maximum level
    uint32_t max_level() const {
        return *reinterpret_cast<const uint32_t*>(ptr_);
    }

    void set_max_level(uint32_t level) {
        *reinterpret_cast<uint32_t*>(ptr_) = level;
    }

    // Current neighbor count at layer
    uint32_t degree(uint32_t layer) const {
        return *reinterpret_cast<const uint32_t*>(layer_ptr(layer));
    }

    void set_degree(uint32_t layer, uint32_t deg) {
        *reinterpret_cast<uint32_t*>(layer_ptr(layer)) = deg;
    }

    // Return a zero-copy span of the currently active neighbors (Requirement R12)
    std::span<const uint32_t> neighbors(uint32_t layer) const {
        const uint8_t* lp = layer_ptr(layer);
        uint32_t deg = *reinterpret_cast<const uint32_t*>(lp);
        const uint32_t* ids = reinterpret_cast<const uint32_t*>(lp + sizeof(uint32_t));
        return std::span<const uint32_t>(ids, deg);
    }

    // Return a C++20 NeighborRange view over the stored neighbors (Requirement R12)
    NeighborRange neighbors_range(uint32_t layer) const {
        const uint8_t* lp = layer_ptr(layer);
        uint32_t deg = *reinterpret_cast<const uint32_t*>(lp);
        const uint32_t* ids = reinterpret_cast<const uint32_t*>(lp + sizeof(uint32_t));
        return NeighborRange(ids, ids + deg);
    }

    // Mutable access to neighbor array (for pruning or rewriting)
    std::span<uint32_t> neighbors_mut(uint32_t layer) {
        uint8_t* lp = layer_ptr(layer);
        uint32_t deg = *reinterpret_cast<uint32_t*>(lp);
        uint32_t* ids = reinterpret_cast<uint32_t*>(lp + sizeof(uint32_t));
        return std::span<uint32_t>(ids, deg);
    }

    uint32_t max_degree(uint32_t layer) const noexcept {
        return (layer == 0) ? M0_ : M_;
    }

    // Append a neighbor to a layer (returns false if list is full)
    bool add_neighbor(uint32_t layer, uint32_t neighbor_id) {
        uint8_t* lp = layer_ptr(layer);
        uint32_t* deg_ptr = reinterpret_cast<uint32_t*>(lp);
        if (*deg_ptr >= max_degree(layer)) {
            return false;
        }
        uint32_t* ids = reinterpret_cast<uint32_t*>(lp + sizeof(uint32_t));
        ids[*deg_ptr] = neighbor_id;
        (*deg_ptr)++;
        return true;
    }

    // Overwrite neighbors list for a layer (used during heuristic pruning)
    void set_neighbors(uint32_t layer, std::span<const uint32_t> new_nbrs) {
        assert(new_nbrs.size() <= max_degree(layer));
        uint8_t* lp = layer_ptr(layer);
        uint32_t* deg_ptr = reinterpret_cast<uint32_t*>(lp);
        uint32_t* ids = reinterpret_cast<uint32_t*>(lp + sizeof(uint32_t));
        *deg_ptr = static_cast<uint32_t>(new_nbrs.size());
        for (size_t i = 0; i < new_nbrs.size(); ++i) {
            ids[i] = new_nbrs[i];
        }
    }
};

} // namespace hnsw
