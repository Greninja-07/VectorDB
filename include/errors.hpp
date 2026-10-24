#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace vectordb {

// ============================================================================
// VectorDB Exception Hierarchy
// ============================================================================
// Every throw in the codebase throws a type derived from VectorDBException.
// This gives callers a single catch-all (catch VectorDBException&) while
// still allowing fine-grained handling via derived types.
//
// Strategy rationale (documented in Module 8 plan):
//   - The codebase already uses exceptions (MmapArena, HnswIndex constructors).
//   - RAII cleanup is automatic on any throw (no manual rollback code).
//   - Failure modes are genuinely exceptional (corrupt files, disk full, etc.).
//   - The hot path (distance computation, graph traversal) never throws.
// ============================================================================

class VectorDBException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Thrown when attempting to create a collection whose name already exists.
class CollectionAlreadyExists : public VectorDBException {
public:
    explicit CollectionAlreadyExists(const std::string& name)
        : VectorDBException("Collection already exists: " + name) {}
};

// Thrown when accessing a collection that does not exist in the database.
class CollectionNotFound : public VectorDBException {
public:
    explicit CollectionNotFound(const std::string& name)
        : VectorDBException("Collection not found: " + name) {}
};

// Thrown when operating on a collection that has been dropped.
class CollectionDropped : public VectorDBException {
public:
    explicit CollectionDropped(const std::string& name)
        : VectorDBException("Collection has been dropped: " + name) {}
};

// Thrown when a vector's dimensionality doesn't match the collection's.
class DimensionMismatch : public VectorDBException {
public:
    DimensionMismatch(uint32_t expected, size_t got)
        : VectorDBException("Dimension mismatch: expected " +
                            std::to_string(expected) + ", got " +
                            std::to_string(got)),
          expected_(expected), got_(got) {}

    uint32_t expected_dim() const noexcept { return expected_; }
    size_t   actual_dim()   const noexcept { return got_; }

private:
    uint32_t expected_;
    size_t   got_;
};

// Thrown when a file's header, magic number, version, or structure is invalid.
class CorruptFile : public VectorDBException {
public:
    using VectorDBException::VectorDBException;
};

// Thrown on I/O or mmap failures (permissions, disk full, address space exhausted).
class StorageError : public VectorDBException {
public:
    using VectorDBException::VectorDBException;
};

// Thrown when a caller-supplied argument is invalid
// (null provider, dim=0, M<2, unknown metric name, etc.).
class InvalidArgument : public VectorDBException {
public:
    using VectorDBException::VectorDBException;
};

// Thrown on index-level logic errors
// (out-of-order insertion, capacity exceeded, read-only mutation).
class IndexError : public VectorDBException {
public:
    using VectorDBException::VectorDBException;
};

} // namespace vectordb
