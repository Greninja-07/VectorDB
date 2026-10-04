// Tests for DistanceEngine::l2_squared.
//
// Covers:
//   - correctness against a double-precision scalar reference, within the
//     PS's required relative error bound (eps <= 1e-5)
//   - tail handling for dimensions that are NOT multiples of 4 (13, 100, 333)
//   - the exact benchmark dimensions (128, 768, 1536)
//   - dim == 0 edge case
//   - 32-byte alignment of the test buffers themselves (sanity check that
//     our allocation helper actually satisfies the precondition we're
//     testing against — if this fails, the test harness itself is broken,
//     not the engine)
//
// No external test framework dependency: plain asserts + a pass/fail count,
// so this builds with nothing but the standard library.

#include "../include/distance_engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <random>
#include <vector>
#include <memory>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

// Allocates `count` floats aligned to DistanceEngine::kAssumedAlignment.
// std::vector<float> only guarantees ~16-byte alignment from the default
// allocator, which is NOT sufficient for assume_aligned<32> — using a
// std::vector's data() directly here would be undefined behavior. This
// wrapper is the correct way to get a buffer DistanceEngine can legally
// consume.
struct AlignedBuffer {
    float* ptr;
    explicit AlignedBuffer(size_t count) {
        size_t bytes = count * sizeof(float);
        // size must be a multiple of alignment for std::aligned_alloc.
        size_t rounded = ((bytes + DistanceEngine::kAssumedAlignment - 1) /
                           DistanceEngine::kAssumedAlignment) *
                          DistanceEngine::kAssumedAlignment;
        ptr = static_cast<float*>(std::aligned_alloc(DistanceEngine::kAssumedAlignment, rounded));
    }
    ~AlignedBuffer() { std::free(ptr); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
};

// Double-precision scalar reference implementation. This is deliberately
// the "obviously correct" version with no unrolling, no restrict, no
// alignment tricks, computed in double to avoid float rounding compounding
// in the reference itself. DistanceEngine's float result is checked against
// this within relative error 1e-5, per the PS's accuracy requirement.
double reference_l2_squared(const float* a, const float* b, size_t dim) {
    double sum = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

void check_accuracy(size_t dim, std::mt19937& rng) {
    AlignedBuffer a(dim), b(dim);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (size_t i = 0; i < dim; ++i) {
        a.ptr[i] = dist(rng);
        b.ptr[i] = dist(rng);
    }

    float got = DistanceEngine::l2_squared(a.ptr, b.ptr, dim);
    double want = reference_l2_squared(a.ptr, b.ptr, dim);

    double rel_err = (want == 0.0) ? std::abs(static_cast<double>(got))
                                    : std::abs((static_cast<double>(got) - want) / want);

    CHECK(rel_err <= 1e-5);
    if (rel_err > 1e-5) {
        std::fprintf(stderr, "  dim=%zu got=%.6f want=%.6f rel_err=%.8f\n",
                     dim, static_cast<double>(got), want, rel_err);
    }
}

void test_known_values() {
    // Simple hand-checkable case: a - b = [3, 4] -> squared dist = 9+16=25
    AlignedBuffer a(4), b(4);
    a.ptr[0] = 3.0f; a.ptr[1] = 4.0f; a.ptr[2] = 0.0f; a.ptr[3] = 0.0f;
    b.ptr[0] = 0.0f; b.ptr[1] = 0.0f; b.ptr[2] = 0.0f; b.ptr[3] = 0.0f;
    float d = DistanceEngine::l2_squared(a.ptr, b.ptr, 2);  // only first 2 dims
    CHECK(std::abs(d - 25.0f) < 1e-6f);
}

void test_identical_vectors_are_zero() {
    AlignedBuffer a(768);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (size_t i = 0; i < 768; ++i) a.ptr[i] = dist(rng);
    float d = DistanceEngine::l2_squared(a.ptr, a.ptr, 768);
    CHECK(d == 0.0f);
}

void test_dim_zero() {
    AlignedBuffer a(4), b(4);
    float d = DistanceEngine::l2_squared(a.ptr, b.ptr, 0);
    CHECK(d == 0.0f);
}

void test_alignment_of_test_buffers() {
    AlignedBuffer a(100);
    CHECK(reinterpret_cast<uintptr_t>(a.ptr) % DistanceEngine::kAssumedAlignment == 0);
}

}  // namespace

int main() {
    std::mt19937 rng(1234);

    test_known_values();
    test_identical_vectors_are_zero();
    test_dim_zero();
    test_alignment_of_test_buffers();

    // Tail-handling dimensions: not multiples of 4.
    for (size_t dim : {1, 2, 3, 5, 7, 13, 100, 333}) {
        check_accuracy(dim, rng);
    }
    // Benchmark dimensions named in the PS (all happen to be multiples of 4
    // too, so also exercise the pure-unrolled path with no tail).
    for (size_t dim : {128, 768, 1536}) {
        check_accuracy(dim, rng);
    }
    // A spread of random dimensions for extra confidence.
    std::uniform_int_distribution<size_t> dim_dist(1, 4096);
    for (int trial = 0; trial < 200; ++trial) {
        check_accuracy(dim_dist(rng), rng);
    }

    if (g_failures == 0) {
        std::printf("All tests passed.\n");
        return 0;
    }
    std::fprintf(stderr, "%d test(s) failed.\n", g_failures);
    return 1;
}
