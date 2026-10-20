#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

// MmapArena
// ---------
// Owns a disk-backed region of virtual memory (via POSIX mmap()) and exposes
// it to callers as a raw, contiguous byte buffer. This class knows nothing
// about vectors, dimensions, or records — it only manages the mapping's
// lifecycle: creation, growth, flushing, and teardown.
//
// Alignment contract:
//   - mmap() always returns a page-aligned address (4 KiB on Linux/x86_64),
//     so data() is unconditionally aligned to kAlignment (64 bytes) or
//     better. This holds on construction AND after every successful
//     resize(), since mmap() is called fresh each time.
//   - Callers that need vectors aligned to kAlignment must place them at
//     offsets that are themselves multiples of kAlignment. align_up() is
//     provided as the building block for that; MmapArena does not compute
//     per-vector offsets itself, since it has no concept of a "vector".
//
// Pointer lifetime:
//   - resize() may move the mapping to a new address. Any raw pointer a
//     caller obtained from data() before a resize() call is invalidated by
//     that call and must not be dereferenced afterward. Callers should
//     store byte offsets (or ids resolved via a higher layer), not raw
//     pointers, across a resize().
//
// Thread-safety: none. A single MmapArena is not safe for concurrent use
// from multiple threads without external synchronization.
class MmapArena {
public:
    // Alignment guarantee this arena's base address satisfies, and the
    // granularity align_up() rounds to. 64 bytes = one cache line on
    // essentially all modern x86_64/ARM64 hardware, which is stricter than
    // (and a superset of) the 32-byte minimum DistanceEngine needs for
    // AVX2's ymm registers. See align_up().
    static constexpr size_t kAlignment = 64;

    // Rounds `n` up to the nearest multiple of `alignment`. `alignment` must
    // be a power of two (enforced in the .cpp via assert in debug builds).
    // Callers building a vector-storage layer on top of MmapArena use this
    // to compute a per-vector stride that keeps every vector's start offset
    // aligned, e.g.:
    //   size_t stride = MmapArena::align_up(dim * sizeof(float));
    //   float* v = reinterpret_cast<float*>(arena.data() + id * stride);
    static constexpr size_t align_up(size_t n, size_t alignment = kAlignment) {
        return (n + alignment - 1) & ~(alignment - 1);
    }

    // Opens (or creates) `path` and maps it.
    //   - read_only = true:  file must already exist and be non-empty;
    //     capacity_ is set to the file's actual size; mapped PROT_READ only.
    //   - read_only = false: file is created if missing; grown to at least
    //     `initial_cap` bytes if it is currently smaller; never shrunk if
    //     it is already larger (so reopening a populated file does not
    //     lose data). Mapped PROT_READ | PROT_WRITE, MAP_SHARED.
    // Throws std::runtime_error on any failure (open/fstat/ftruncate/mmap),
    // cleaning up any fd already opened before rethrowing.
    MmapArena(const std::string& path, size_t initial_cap, bool read_only);

    ~MmapArena();

    // Move-only: the mapping and fd are unique resources.
    MmapArena(const MmapArena&) = delete;
    MmapArena& operator=(const MmapArena&) = delete;
    MmapArena(MmapArena&& other) noexcept;
    MmapArena& operator=(MmapArena&& other) noexcept;

    char* data();
    const char* data() const;

    // Grows the mapping to at least new_capacity bytes. No-op if
    // new_capacity <= capacity(). Throws on a read-only arena.
    //
    // Strong exception guarantee: on failure (ftruncate or mmap), this
    // object is left exactly as it was before the call — still valid,
    // still mapped at its old address and capacity. The old mapping is
    // only torn down after the new one has been established successfully,
    // which also means there is never a window where both the fd and the
    // mapping are simultaneously invalid.
    //
    // Note: a successful call MAY move the mapping to a new address. Any
    // pointer obtained from data() before this call is invalidated.
    void resize(size_t new_capacity);

    // Flushes dirty pages to disk (msync, MS_SYNC). Throws on failure.
    void sync();

    size_t capacity() const;
    bool is_read_only() const noexcept { return read_only_; }

private:
    void release() noexcept;  // unmap + close, used by destructor and move-assign

    int fd_ = -1;
    void* data_ = nullptr;
    size_t capacity_ = 0;
    bool read_only_ = false;
};
