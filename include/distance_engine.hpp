#pragma once

#include <cstddef>


class DistanceEngine {
public:

    static constexpr size_t kAssumedAlignment = 64;

    // Computes sum((a[i] - b[i])^2) for i in [0, dim).
    //
    // Preconditions (checked via assert() in debug builds only — this is a
    // hot-path function and performs no checks in release builds):
    //   - a and b are each aligned to kAssumedAlignment bytes.
    //   - a and b do not overlap (required for the __restrict__ contract
    //     inside the implementation to be sound; passing overlapping
    //     ranges is undefined behavior).
    //   - a and b each have at least `dim` valid float elements.
    //
    // dim == 0 returns 0.0f.
    static float l2_squared(const float* a, const float* b, size_t dim) noexcept;
};
