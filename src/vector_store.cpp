#include "vector_store.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <filesystem>

#include "errors.hpp"

namespace vectordb {

VectorStore::VectorStore(MmapArena arena, bool read_only)
    : arena_(std::move(arena)), read_only_(read_only) {
    init_pointers();
}

void VectorStore::init_pointers() {
    header_ = reinterpret_cast<CollectionHeader*>(arena_.data());
    stride_ = header_->vector_stride;
    assert(stride_ >= header_->dim * sizeof(float));
    assert(stride_ % 64 == 0);
}

VectorStore VectorStore::create(const std::string& path, uint32_t dim,
                                DistanceMetric metric, uint32_t max_vectors) {
    if (dim == 0) {
        throw InvalidArgument("Vector dimension must be greater than 0");
    }
    if (max_vectors == 0) {
        throw InvalidArgument("max_vectors must be greater than 0");
    }

    // Verify distance function exists for the requested metric
    get_distance_fn(metric);

    uint32_t stride = static_cast<uint32_t>(MmapArena::align_up(dim * sizeof(float), 64));
    size_t data_bytes = sizeof(CollectionHeader) + static_cast<size_t>(max_vectors) * stride;
    size_t initial_bytes = MmapArena::align_up(data_bytes, 4096);

    MmapArena arena(path, initial_bytes, /*read_only=*/false);
    std::memset(arena.data(), 0, initial_bytes);

    auto* hdr = reinterpret_cast<CollectionHeader*>(arena.data());
    hdr->magic = VECTORDB_MAGIC;
    hdr->version = VECTORDB_VERSION;
    hdr->dim = dim;
    hdr->metric = static_cast<uint32_t>(metric);
    hdr->element_type = 0; // Float32
    hdr->vector_count = 0;
    hdr->max_vectors = max_vectors;
    hdr->vector_stride = stride;

    arena.sync();
    return VectorStore(std::move(arena), /*read_only=*/false);
}

VectorStore VectorStore::open(const std::string& path, bool read_only) {
    std::error_code ec;
    uintmax_t sz = std::filesystem::file_size(path, ec);
    if (ec) {
        throw StorageError("Failed to open vector store: file does not exist or inaccessible: " + path);
    }
    if (sz < sizeof(CollectionHeader)) {
        throw CorruptFile("Vector store file truncated: size smaller than header (" + path + ")");
    }

    MmapArena arena(path, static_cast<size_t>(sz), read_only);

    const auto* hdr = reinterpret_cast<const CollectionHeader*>(arena.data());
    if (hdr->magic != VECTORDB_MAGIC) {
        throw CorruptFile("Invalid vector store magic identifier in: " + path);
    }
    if (hdr->version != VECTORDB_VERSION) {
        throw CorruptFile("Unsupported vector store format version: " + std::to_string(hdr->version));
    }
    if (hdr->dim == 0) {
        throw CorruptFile("Corrupted vector store: dim is 0 in: " + path);
    }
    if (hdr->max_vectors == 0) {
        throw CorruptFile("Corrupted vector store: max_vectors is 0 in: " + path);
    }
    if (hdr->vector_count > hdr->max_vectors) {
        throw CorruptFile("Corrupted vector store: vector_count exceeds max_vectors in: " + path);
    }
    if (hdr->vector_stride < hdr->dim * sizeof(float) || (hdr->vector_stride % 64 != 0)) {
        throw CorruptFile("Corrupted vector store: invalid vector_stride in: " + path);
    }

    size_t needed = sizeof(CollectionHeader) + static_cast<size_t>(hdr->vector_count) * hdr->vector_stride;
    if (arena.capacity() < needed) {
        throw CorruptFile("Corrupted vector store: file smaller than recorded vector count in: " + path);
    }

    return VectorStore(std::move(arena), read_only);
}

void VectorStore::ensure_capacity(uint32_t id) {
    size_t offset = sizeof(CollectionHeader) + static_cast<size_t>(id) * stride_;
    size_t needed = offset + stride_;
    if (needed > arena_.capacity()) {
        size_t new_cap = std::max(arena_.capacity() * 2, needed);
        new_cap = MmapArena::align_up(new_cap, 4096);
        arena_.resize(new_cap);
        init_pointers();
    }
}

void VectorStore::add(uint32_t id, std::span<const float> vec) {
    if (read_only_) {
        throw IndexError("Cannot add vector to a read-only vector store");
    }
    if (vec.size() != header_->dim) {
        throw DimensionMismatch(header_->dim, vec.size());
    }
    if (id != header_->vector_count) {
        throw IndexError("Vectors must be inserted sequentially (id=" + std::to_string(id) +
                         " != vector_count=" + std::to_string(header_->vector_count) + ")");
    }
    if (id >= header_->max_vectors) {
        throw IndexError("Vector ID " + std::to_string(id) +
                         " exceeds store max_vectors capacity (" +
                         std::to_string(header_->max_vectors) + ")");
    }

    ensure_capacity(id);

    size_t offset = sizeof(CollectionHeader) + static_cast<size_t>(id) * stride_;
    char* dest = arena_.data() + offset;
    assert(reinterpret_cast<uintptr_t>(dest) % 64 == 0);

    std::memcpy(dest, vec.data(), vec.size() * sizeof(float));
    if (stride_ > vec.size() * sizeof(float)) {
        std::memset(dest + vec.size() * sizeof(float), 0, stride_ - vec.size() * sizeof(float));
    }

    header_->vector_count++;
}

const float* VectorStore::get(uint32_t id) const {
    assert(id < header_->vector_count);
    const char* ptr = arena_.data() + sizeof(CollectionHeader) + static_cast<size_t>(id) * stride_;
    assert(reinterpret_cast<uintptr_t>(ptr) % 64 == 0);
    return reinterpret_cast<const float*>(ptr);
}

const CollectionHeader& VectorStore::header() const noexcept {
    return *header_;
}

uint32_t VectorStore::dim() const noexcept {
    return header_->dim;
}

uint32_t VectorStore::vector_count() const noexcept {
    return header_->vector_count;
}

DistanceMetric VectorStore::metric() const noexcept {
    return static_cast<DistanceMetric>(header_->metric);
}

void VectorStore::sync() {
    arena_.sync();
}

} // namespace vectordb
