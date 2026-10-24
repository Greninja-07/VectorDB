#pragma once

#include <cassert>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

#include "distance_metrics.hpp"
#include "mmaparena.hpp"

namespace vectordb {

// ============================================================================
// Vector Store Binary File Format
// ============================================================================
// The .vdb file stores raw vector coordinates in a memory-mapped arena.
// Layout:
//   [CollectionHeader, 64 bytes]
//   [Vector 0, stride bytes]
//   [Vector 1, stride bytes]
//   ...
// where stride = align_up(dim * sizeof(float), 64).
// ============================================================================

inline constexpr uint32_t VECTORDB_MAGIC   = 0x56444243;   // "VDBC" little-endian
inline constexpr uint32_t VECTORDB_VERSION = 1;

#pragma pack(push, 1)
struct CollectionHeader {
    uint32_t magic{VECTORDB_MAGIC};         // 0x00: Magic identifier
    uint32_t version{VECTORDB_VERSION};     // 0x04: Format version
    uint32_t dim{0};                        // 0x08: Vector dimensionality
    uint32_t metric{0};                     // 0x0C: DistanceMetric enum value
    uint32_t element_type{0};               // 0x10: Element type (0 = Float32)
    uint32_t vector_count{0};               // 0x14: Number of stored vectors
    uint32_t max_vectors{0};                // 0x18: Maximum capacity
    uint32_t vector_stride{0};              // 0x1C: Bytes per vector slot (aligned)
    uint8_t  reserved[32]{};                // 0x20: Reserved / padding to 64 bytes
};
#pragma pack(pop)

static_assert(sizeof(CollectionHeader) == 64, "CollectionHeader must be exactly 64 bytes");
static_assert(std::is_trivially_copyable_v<CollectionHeader>,
              "CollectionHeader must be trivially copyable for mmap");

// ============================================================================
// VectorStore
// ============================================================================
// Owns a memory-mapped .vdb file containing a CollectionHeader followed by
// densely packed, 64-byte-aligned float vectors.
//
// Thread safety: none.  External synchronization is required for concurrent
// writes.  Concurrent reads are safe after the last write.
class VectorStore {
public:
    // Creates a new vector store file at `path`.
    // Allocates space for `max_vectors` vectors of `dim` dimensions.
    // Throws: InvalidArgument (dim==0, max_vectors==0), StorageError (I/O failure).
    static VectorStore create(const std::string& path, uint32_t dim,
                              DistanceMetric metric, uint32_t max_vectors);

    // Opens an existing vector store file.
    // Validates the header (magic, version, field sanity).
    // Throws: StorageError (I/O), CorruptFile (bad header).
    static VectorStore open(const std::string& path, bool read_only = false);

    // Appends a vector.  `id` must equal vector_count (dense sequential order).
    // Throws: DimensionMismatch, IndexError (out-of-order, capacity, read-only).
    void add(uint32_t id, std::span<const float> vec);

    // Returns a pointer to vector `id`'s data.  The returned pointer is
    // 64-byte aligned and valid until the next add() or destructor call.
    // Precondition (debug assert only): id < vector_count.
    const float* get(uint32_t id) const;

    const CollectionHeader& header() const noexcept;
    uint32_t    dim()          const noexcept;
    uint32_t    vector_count() const noexcept;
    DistanceMetric metric()    const noexcept;

    void sync();

private:
    VectorStore(MmapArena arena, bool read_only);
    void init_pointers();
    void ensure_capacity(uint32_t id);

    MmapArena arena_;
    CollectionHeader* header_{nullptr};
    uint32_t stride_{0};
    bool read_only_{false};
};

} // namespace vectordb
