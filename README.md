# VectorDB (Phase 1)

A small C++ vector database, 
This covers Phase 1 up to Task 1.2.

## Tasks completed

- Task 0 - Vector dataset loader (.fvecs/.ivecs) and brute-force kNN baseline
- Task 1.1 - MmapArena: a memory-mapped, disk-backed storage arena
- Task 1.2 - DistanceEngine: auto-vectorized squared Euclidean (L2) distance

## What each task added

**Task 0**
- `types.hpp` - the `VectorRecord<T>` / `Metadata` data model
- `vector_io.hpp` - reads `.fvecs` / `.ivecs` binary files into `VectorRecord<T>`
- `flat_search.hpp` - exact brute-force kNN (max-heap top-k), used as the
  ground-truth baseline for later approximate search

**Task 1.1**
- `mmaparena.hpp` / `mmaparena.cpp` - owns the mmap lifecycle (open, grow,
  flush, teardown) over a disk-backed file. Exposes a raw byte buffer only;
  it does not know about vectors or records.

**Task 1.2**
- `distance_engine.hpp` / `distance_engine.cpp` - squared L2 distance,
  written so the compiler auto-vectorizes it under `-O3` (no hand-written
  intrinsics). Uses `__restrict__`, `std::assume_aligned<32>`, and 4-way
  accumulator unrolling, with a clean remainder loop for arbitrary
  dimensions.
- `bench/bench_distance.cpp` - benchmarks the engine against a plain
  scalar loop at dim 128 / 768 / 1536.

## File overview

| File | Purpose |
|---|---|
| `include/types.hpp` | `VectorRecord<T>`, `Metadata` |
| `include/vector_io.hpp` | `.fvecs`/`.ivecs` loader |
| `include/flat_search.hpp` | brute-force kNN |
| `include/mmaparena.hpp`, `src/mmaparena.cpp` | mmap-backed storage arena |
| `include/distance_engine.hpp`, `src/distance_engine.cpp` | L2 distance kernel |
| `src/main.cpp` | entry point, wires the above together |
| `tests/test_mmaparena.cpp` | arena alignment, resize, persistence, read-only mode |
| `tests/test_distance_engine.cpp` | distance accuracy vs. a double reference, tail dims |
| `bench/bench_distance.cpp` | speed comparison, naive vs. engine |

## Directory structure

```
.
├── CMakeLists.txt
├── bench
│   └── bench_distance.cpp
├── include
│   ├── distance_engine.hpp
│   ├── flat_search.hpp
│   ├── mmaparena.hpp
│   ├── types.hpp
│   └── vector_io.hpp
├── src
│   ├── distance_engine.cpp
│   ├── main.cpp
│   └── mmaparena.cpp
└── tests
    ├── test_distance_engine.cpp
    └── test_mmaparena.cpp
```

## Assumptions / known limitations so far

- All vectors in a given store are assumed to have the same fixed dimension.
  Changing one vector's dimension in place isn't supported - the layout
  doesn't have a per-vector length field.
- `MmapArena` and `DistanceEngine` are independent right now. The arena just
  hands out raw bytes, and the engine just takes two float pointers + a
  dimension. There's no layer yet that places vectors at aligned offsets
  inside the arena - that's expected to come later, before the engine can
  read directly from storage.
- `DistanceEngine::l2_squared` assumes its input pointers are 32-byte
  aligned. Passing a plain `std::vector<float>`'s data() is not safe,
  since the default allocator doesn't guarantee that alignment. Use
  `std::aligned_alloc` or similar for anything fed to the engine directly
  (see the test/bench files for an example).
- No deletion, compaction, or concurrent writers yet. Single writer assumed.
- Metadata (`std::any`) is not stored in the mmap'd region - it can't be,
  since it holds heap pointers. It's kept outside storage for now.

## Running the tests

From the project root:

```
mkdir build
cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make
```

Then run:

```
./test_mmap_unit
./test_distance_engine
```

Both print `All tests passed.` on success.

For the benchmark (needs the Release build above to show real numbers):

```
./bench_distance
```


