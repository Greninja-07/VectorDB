#include "../include/distance_engine.hpp"

#include <cassert>
#include <cstdint>
#include <memory>

float DistanceEngine::l2_squared(const float* a, const float* b, size_t dim) noexcept {
    // Debug-only: verify the caller actually honored the alignment contract.

    assert(reinterpret_cast<uintptr_t>(a) % kAssumedAlignment == 0 &&
           "DistanceEngine::l2_squared: 'a' is not kAssumedAlignment-byte aligned");
    assert(reinterpret_cast<uintptr_t>(b) % kAssumedAlignment == 0 &&
           "DistanceEngine::l2_squared: 'b' is not kAssumedAlignment-byte aligned");


    const float* __restrict__ ra = std::assume_aligned<kAssumedAlignment>(a);
    const float* __restrict__ rb = std::assume_aligned<kAssumedAlignment>(b);

    // 4-way independent accumulators. IEEE 754 addition is not associative,
    // so the compiler cannot reorder a single running `sum += d*d` into a
    // vectorized reduction on its own — doing so could change the result,
    // which the standard forbids without -ffast-math. Four independent
    // accumulators give it four separate, legally-reorderable chains: it
    // can interleave/vectorize across them and only combine at the end,
    // which also hides floating-point add latency (each accumulator's next
    // update doesn't have to wait on the one before it in a different lane).
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    size_t i = 0;
    const size_t unrolled_end = dim - (dim % 4);
    for (; i < unrolled_end; i += 4) {
        const float d0 = ra[i + 0] - rb[i + 0];
        const float d1 = ra[i + 1] - rb[i + 1];
        const float d2 = ra[i + 2] - rb[i + 2];
        const float d3 = ra[i + 3] - rb[i + 3];
        sum0 += d0 * d0;
        sum1 += d1 * d1;
        sum2 += d2 * d2;
        sum3 += d3 * d3;
    }

    float total = (sum0 + sum1) + (sum2 + sum3);

    // Remainder loop: handles any dim % 4 leftover elements 
    for (; i < dim; ++i) {
        const float d = ra[i] - rb[i];
        total += d * d;
    }

    return total;
}
