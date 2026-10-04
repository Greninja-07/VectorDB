// Tests for MmapArena: base alignment, resize correctness and pointer
// safety, persistence across reopen, and read-only semantics.
//
// Uses files in the system temp directory so this is runnable standalone.

#include "../include/mmaparena.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

std::string temp_path(const char* name) {
    return "/tmp/mmaparena_test_" + std::string(name) + "_" + std::to_string(getpid()) + ".bin";
}

void test_base_alignment() {
    std::string path = temp_path("align");
    {
        MmapArena arena(path, 4096, /*read_only=*/false);
        CHECK(reinterpret_cast<uintptr_t>(arena.data()) % MmapArena::kAlignment == 0);
        CHECK(arena.capacity() >= 4096);
    }
    unlink(path.c_str());
}

void test_align_up() {
    CHECK(MmapArena::align_up(0) == 0);
    CHECK(MmapArena::align_up(1) == MmapArena::kAlignment);
    CHECK(MmapArena::align_up(MmapArena::kAlignment) == MmapArena::kAlignment);
    CHECK(MmapArena::align_up(MmapArena::kAlignment + 1) == 2 * MmapArena::kAlignment);
    // dim=100 floats -> 400 bytes -> rounds up to 448 for 64-byte alignment
    CHECK(MmapArena::align_up(400, 64) == 448);
    CHECK(MmapArena::align_up(512, 64) == 512);  // dim=128 floats, already aligned
}

void test_resize_preserves_data_and_grows() {
    std::string path = temp_path("resize");
    {
        MmapArena arena(path, 4096, /*read_only=*/false);
        std::memset(arena.data(), 0xAB, 4096);

        arena.resize(1 << 20);  // 1 MiB
        CHECK(arena.capacity() >= (1 << 20));
        CHECK(reinterpret_cast<uintptr_t>(arena.data()) % MmapArena::kAlignment == 0);

        // Original bytes must have survived the resize.
        bool preserved = true;
        for (int i = 0; i < 4096; ++i) {
            if (static_cast<unsigned char>(arena.data()[i]) != 0xAB) { preserved = false; break; }
        }
        CHECK(preserved);

        // A resize to a smaller-or-equal capacity is a documented no-op.
        size_t cap_before = arena.capacity();
        arena.resize(1024);
        CHECK(arena.capacity() == cap_before);
    }
    unlink(path.c_str());
}

void test_persistence_across_reopen() {
    std::string path = temp_path("persist");
    {
        MmapArena arena(path, 4096, /*read_only=*/false);
        std::memcpy(arena.data(), "hello vectordb", 15);
        arena.sync();
    }
    {
        // Reopen read-write with a smaller requested initial_cap than the
        // file already has — existing (larger) size must be respected, not
        // truncated down.
        MmapArena arena(path, 16, /*read_only=*/false);
        CHECK(arena.capacity() >= 4096);
        CHECK(std::memcmp(arena.data(), "hello vectordb", 15) == 0);
    }
    unlink(path.c_str());
}

void test_read_only_mode() {
    std::string path = temp_path("readonly");
    {
        MmapArena arena(path, 4096, /*read_only=*/false);
        std::memcpy(arena.data(), "readonly-data", 13);
        arena.sync();
    }
    {
        MmapArena arena(path, 0, /*read_only=*/true);
        CHECK(arena.capacity() == 4096);
        CHECK(std::memcmp(arena.data(), "readonly-data", 13) == 0);

        bool threw = false;
        try {
            arena.resize(8192);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    unlink(path.c_str());
}

void test_empty_file_read_only_throws() {
    std::string path = temp_path("empty");
    // Create an empty file.
    FILE* f = std::fopen(path.c_str(), "w");
    std::fclose(f);

    bool threw = false;
    try {
        MmapArena arena(path, 0, /*read_only=*/true);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    unlink(path.c_str());
}

void test_move_semantics() {
    std::string path = temp_path("move");
    MmapArena a(path, 4096, /*read_only=*/false);
    std::memcpy(a.data(), "moved", 5);
    void* original_ptr = a.data();

    MmapArena b(std::move(a));
    CHECK(b.data() == original_ptr);
    CHECK(std::memcmp(b.data(), "moved", 5) == 0);

    unlink(path.c_str());
}

}  // namespace

int main() {
    test_base_alignment();
    test_align_up();
    test_resize_preserves_data_and_grows();
    test_persistence_across_reopen();
    test_read_only_mode();
    test_empty_file_read_only_throws();
    test_move_semantics();

    if (g_failures == 0) {
        std::printf("All tests passed.\n");
        return 0;
    }
    std::fprintf(stderr, "%d test(s) failed.\n", g_failures);
    return 1;
}
