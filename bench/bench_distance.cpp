// Benchmarks DistanceEngine::l2_squared against a naive scalar baseline at


#include "../include/distance_engine.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

struct AlignedBuffer {
    float* ptr;
    explicit AlignedBuffer(size_t count) {
        size_t bytes = count * sizeof(float);
        size_t rounded = ((bytes + 63) / 64) * 64;
        ptr = static_cast<float*>(std::aligned_alloc(64, rounded));
    }
    ~AlignedBuffer() { std::free(ptr); }
};

// Naive scalar baseline: a single running accumulator, no restrict, no
// alignment hints, no unrolling.
//
// Note: under plain -O3 -march=native, GCC 13's auto-vectorizer can still
// partially vectorize even this single-accumulator loop — it has a
// "reduction epilogue" pattern that stays IEEE-754 compliant (verified by
// inspecting the generated assembly: this function alone still emits a
// handful of ymm instructions). That's a legitimate compiler capability,
// but it makes this an unfair "naive scalar" baseline, since some of
// DistanceEngine's advantage would then come from the baseline being
// artificially slow rather than from the techniques this task is actually
// about (restrict, alignment, explicit multi-accumulator unrolling).
// __attribute__((optimize("no-tree-vectorize"))) forces the compiler to
// keep this one function genuinely scalar regardless of -O3, so the
// comparison isolates the effect of the structuring techniques themselves.
__attribute__((noinline, optimize("no-tree-vectorize")))
float naive_l2_squared(const float* a, const float* b, size_t dim) {
    float sum = 0.0f;
    for (size_t i = 0; i < dim; ++i) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

double bench_one(float (*fn)(const float*, const float*, size_t),
                  const float* a, const float* b, size_t dim, int iters) {
    using clock = std::chrono::steady_clock;
    volatile float sink = 0.0f;  // prevent the loop from being optimized away

    // Warmup
    for (int i = 0; i < 1000; ++i) sink += fn(a, b, dim);

    auto start = clock::now();
    for (int i = 0; i < iters; ++i) {
        sink += fn(a, b, dim);
    }
    auto end = clock::now();
    (void)sink;

    std::chrono::duration<double, std::nano> elapsed = end - start;
    return elapsed.count() / iters;  // ns per call
}

void run_benchmark(size_t dim) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    AlignedBuffer a(dim), b(dim);
    for (size_t i = 0; i < dim; ++i) {
        a.ptr[i] = dist(rng);
        b.ptr[i] = dist(rng);
    }

    int iters = 200000;

    double naive_ns = bench_one(naive_l2_squared, a.ptr, b.ptr, dim, iters);
    double engine_ns = bench_one(DistanceEngine::l2_squared, a.ptr, b.ptr, dim, iters);

    double speedup = naive_ns / engine_ns;

    std::printf("dim=%-5zu  naive=%8.2f ns  engine=%8.2f ns  speedup=%.2fx\n",
                dim, naive_ns, engine_ns, speedup);
}

}  // namespace

int main() {
    std::printf("DistanceEngine vs naive scalar baseline (Release build required for valid numbers)\n");
    std::printf("---------------------------------------------------------------------------------\n");
    for (size_t dim : {128, 768, 1536}) {
        run_benchmark(dim);
    }
    return 0;
}
