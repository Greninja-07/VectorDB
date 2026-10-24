# VectorDB

A high-performance C++20 Vector Database engine implementing memory-mapped disk storage, AVX2/FMA SIMD-accelerated distance computation, a persistent Hierarchical Navigable Small World (HNSW) graph index, and multi-collection management with a comprehensive exception-based error handling hierarchy.

---

## Tasks Completed

- **Task 0**: Vector dataset loader (`.fvecs`/`.ivecs`) and exact brute-force kNN baseline.
- **Task 1.1**: `MmapArena` (`include/mmaparena.hpp`, `src/mmaparena.cpp`) — Memory-mapped, disk-backed storage arena with dynamic growth, sync, and read-only mapping.
- **Task 1.2**: `DistanceEngine` (`include/distance_engine.hpp`, `src/distance_engine.cpp`) — SIMD-optimized squared Euclidean (L2) distance kernel utilizing 64-byte cache-line alignment, `__restrict__`, and 4-way independent accumulators.
- **Task 2.1**: HNSW On-Disk Binary Layout (`include/hnsw_format.hpp`) — Contiguous zero-copy header, aligned offset table, and variable-length layered node records.
- **Task 2.2**: HNSW Core Algorithms (`include/hnsw_algorithms.hpp`) — Heuristic neighbor selection (Algorithm 4), greedy multi-layer search, visited bitset tracker with O(1) generation reset, and deterministic level generation (`level = floor(-ln(U) * mL)`).
- **Task 2.3**: `HnswIndex` Core Orchestrator & Persistence (`include/hnsw_index.hpp`, `src/hnsw_index.cpp`) — Incremental index construction, thread-safe concurrent queries, zero-copy O(1) mmap attachment with integrity validation, and persistence synchronization.
- **Task 3**: GoogleTest Suite & SIFT-small Benchmark (`tests/test_hnsw.cpp`, `bench/bench_hnsw.cpp`) — 15 unit and integration tests (100% passing) and Recall vs. QPS benchmark achieving 0.9980 Recall@10 at ~14,881 queries/sec on SIFT-small.
- **Module 8**: Collections & Error Handling (`include/vectordb.hpp`, `include/collection.hpp`, `include/vector_store.hpp`, `include/errors.hpp`, `include/distance_metrics.hpp`) — Top-level database managing independent collections with runtime dimensionality and metric dispatch, directory-based discovery, `shared_ptr` lifecycle invalidation, RAII partial-failure rollback, and a typed `VectorDBException` hierarchy (17 new GoogleTests, 100% passing).

---

## What Each Task Added

### Task 0: Dataset I/O & Exact Ground-Truth Baseline
- `include/types.hpp` — `VectorRecord<T>` and `Metadata` data structures.
- `include/vector_io.hpp` — Binary loader for `.fvecs` (vectors) and `.ivecs` (ground truth indices).
- `include/flat_search.hpp` — Exact brute-force kNN using a bounded max-heap, providing ground-truth verification for recall calculation.

### Task 1.1: Memory-Mapped Disk Storage
- `include/mmaparena.hpp`, `src/mmaparena.cpp` — Encapsulates `mmap`, `mremap`, `msync`, and file descriptors with POSIX `O_CLOEXEC`. Supports dynamic capacity resizing, persistence synchronization, and zero-copy read-only attachments.

### Task 1.2: SIMD Distance Engine
- `include/distance_engine.hpp`, `src/distance_engine.cpp` — Squared L2 distance engine. Exploits compiler auto-vectorization under `-mavx2 -mfma -O3` using `std::assume_aligned<64>`, `__restrict__` no-alias pointers, and 4 parallel accumulator chains with clean remainder handling.
- `bench/bench_distance.cpp` — Microbenchmark evaluating engine throughput vs. naive scalar loops across dimensions 128, 768, and 1536.

### Task 2.1: HNSW Binary Storage Format
- `include/hnsw_format.hpp` — 64-byte `HnswHeader` (`magic`, `version`, `dim`, `M`, `M0`, `entry_point`), 64-byte aligned offset table, and `NodeView` for zero-copy read/write access to variable-sized layered nodes directly within the mmap buffer.
- `docs/format_spec.md` — Binary file format specification for on-disk persistence.
- `docs/design_notes.md` — Architectural trade-offs, crash semantics, and system design justifications.

### Task 2.2: Core HNSW Graph Algorithms
- `include/hnsw_types.hpp` — `Candidate` struct with deterministic tie-breaking, `SearchResult`, and `CandidateMinHeap` / `CandidateMaxHeap`.
- `include/hnsw_algorithms.hpp` — Heuristic neighbor pruning (`select_neighbors_heuristic`), greedy layer descent (`search_layer`), bidirectional edge linking, and `VisitedTracker` with generation-based O(1) resets.

### Task 2.3: Persistent HNSW Index
- `include/hnsw_index.hpp`, `src/hnsw_index.cpp` — `HnswIndex` class managing lifecycle:
  - `create(...)`: Allocates storage, seeds RNG, sets entry points, and supports incremental vector insertion.
  - `load(...)`: Fast zero-copy index reload featuring O(1) mmap attachment alongside integrity and bounds validation.
  - `search(...)`: High-throughput concurrent querying without locking.
  - `sync()`: Flushes graph mutations to disk.

### Task 3: Test Suite & Benchmark Harness
- `tests/test_hnsw.cpp` — GoogleTest suite containing 15 comprehensive unit and integration tests covering candidate ordering, O(1) resets, format sizing, graph invariants, persistence round-trips, strict determinism, thread safety, and SIFT-small verification.
- `bench/bench_hnsw.cpp` — Benchmark tool that measures index construction throughput, baseline flat search, and sweeps `ef_search` to output Recall@10, QPS, latency percentiles, and speedup ratios.

### Module 8: Collections & Unified Error Handling
- `include/errors.hpp` — Hierarchical `VectorDBException` base class and specific exception types (`CollectionAlreadyExists`, `CollectionNotFound`, `CollectionDropped`, `DimensionMismatch`, `CorruptFile`, `StorageError`, `InvalidArgument`, `IndexError`).
- `include/distance_metrics.hpp` — `DistanceMetric` enum, function pointer dispatch, and case-insensitive metric parsing.
- `include/vector_store.hpp`, `src/vector_store.cpp` — Runtime-dimensioned 64-byte cache-line aligned vector storage arena (`vectors.vdb`) with self-describing 64-byte `CollectionHeader`.
- `include/collection.hpp`, `src/collection.cpp` — Collection orchestrator combining `VectorStore` and `HnswIndex` into an isolated dataset unit with RAII rollback on creation failure and `mark_dropped()` lifetime safety.
- `include/vectordb.hpp`, `src/vectordb.cpp` — Top-level database manager providing collection creation, directory-based discovery, persistent reloads, metadata listing, and collection drops.
- `tests/test_collections.cpp`, `tests/test_vectordb.cpp` — 17 unit and integration tests validating collection operations, cross-collection isolation, drop semantics, corrupted directory resilience, and parameter checking.

---

## File Overview

| File | Purpose |
| :--- | :--- |
| `include/errors.hpp` | Unified `VectorDBException` error hierarchy |
| `include/distance_metrics.hpp` | Distance metric enum & function pointer dispatch |
| `include/vector_store.hpp`, `src/vector_store.cpp` | Runtime-dimensioned vector arena (`vectors.vdb`) |
| `include/collection.hpp`, `src/collection.cpp` | Self-contained collection binding VectorStore + HnswIndex |
| `include/vectordb.hpp`, `src/vectordb.cpp` | Top-level VectorDB manager (create, open, list, drop) |
| `include/types.hpp` | `VectorRecord<T>`, `Metadata` data definitions |
| `include/vector_io.hpp` | Parser for `.fvecs` and `.ivecs` dataset files |
| `include/flat_search.hpp` | Exact brute-force kNN baseline for accuracy verification |
| `include/mmaparena.hpp`, `src/mmaparena.cpp` | Memory-mapped disk storage arena (`mmap`, resizing, sync) |
| `include/distance_engine.hpp`, `src/distance_engine.cpp` | 64-byte aligned AVX2/FMA squared Euclidean (L2) distance |
| `include/hnsw_types.hpp` | `Candidate`, `SearchResult`, min/max heap aliases |
| `include/hnsw_format.hpp` | `HnswHeader`, variable-length node layout, and `NodeView` |
| `include/hnsw_algorithms.hpp` | Graph search, heuristic pruning, and visited bitset tracker |
| `include/hnsw_index.hpp`, `src/hnsw_index.cpp` | `HnswIndex` orchestrator, disk persistence, and thread-safe querying |
| `src/main.cpp` | Sample application entry point |
| `tests/test_collections.cpp` | Collection-level unit & integration tests (GoogleTest) |
| `tests/test_vectordb.cpp` | VectorDB manager unit & integration tests (GoogleTest) |
| `tests/test_hnsw.cpp` | HNSW GoogleTest suite (15 unit & integration tests) |
| `tests/test_mmaparena.cpp` | Arena unit tests (expansion, persistence, read-only mode) |
| `tests/test_distance_engine.cpp` | Distance engine accuracy tests vs. double-precision reference |
| `bench/bench_distance.cpp` | Microbenchmark for AVX2 SIMD distance computation |
| `bench/bench_hnsw.cpp` | Recall vs. QPS benchmark on real or synthetic datasets |

---

## Directory Structure

```text
.
├── CMakeLists.txt
├── README.md
├── bench
│   ├── bench_distance.cpp
│   └── bench_hnsw.cpp
├── data
│   ├── siftsmall_base.fvecs
│   ├── siftsmall_groundtruth.ivecs
│   └── siftsmall_query.fvecs
├── docs
│   ├── HNSW_IMPLEMENTATION_GUIDE.md
│   ├── design_notes.md
│   ├── format_spec.md
│   └── hnsw_implementation_phases.md
├── include
│   ├── collection.hpp
│   ├── distance_engine.hpp
│   ├── distance_metrics.hpp
│   ├── errors.hpp
│   ├── flat_search.hpp
│   ├── hnsw_algorithms.hpp
│   ├── hnsw_format.hpp
│   ├── hnsw_index.hpp
│   ├── hnsw_types.hpp
│   ├── mmaparena.hpp
│   ├── types.hpp
│   ├── vector_io.hpp
│   ├── vector_store.hpp
│   └── vectordb.hpp
├── src
│   ├── collection.cpp
│   ├── distance_engine.cpp
│   ├── hnsw_index.cpp
│   ├── main.cpp
│   ├── mmaparena.cpp
│   ├── vector_store.cpp
│   └── vectordb.cpp
└── tests
    ├── test_collections.cpp
    ├── test_distance_engine.cpp
    ├── test_hnsw.cpp
    ├── test_mmaparena.cpp
    └── test_vectordb.cpp
```

---

## Setup and Building (Windows & WSL)

Because the storage engine utilizes POSIX memory-mapping APIs (`mmap`, `mremap`, `msync`, `sys/mman.h`), **Linux or WSL (Windows Subsystem for Linux)** is required.

### 1. Build Instructions

From the project root inside Ubuntu WSL:

```bash
# 1. Configure the build directory
cmake -B build -S .

# 2. Build all executables (tests, benchmarks, and main binary)
make -C build -j$(nproc)
```

To compile specific targets only:
```bash
make -C build test_vectordb     # VectorDB top-level manager tests
make -C build test_collections  # Collection subsystem tests
make -C build test_hnsw         # Comprehensive HNSW test suite
make -C build bench_hnsw        # HNSW benchmark tool
```

---

## Running Tests

### 1. Run All Tests via CTest
All GoogleTest suites are integrated with CTest:

```bash
ctest --test-dir build --output-on-failure
```

### 2. Run Module 8 Test Suites Directly
```bash
./build/test_collections
./build/test_vectordb
```

### 3. Run HNSW GoogleTest Suite
Running from the project root ensures automated discovery of the SIFT-small dataset files in `data/`:

```bash
./build/test_hnsw
```

### 4. Run Underlying Subsystem Tests
```bash
./build/test_mmap_unit
./build/test_distance_engine
```
