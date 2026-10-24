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
- **Module 8**: Collections & Unified Error Handling (`include/vectordb.hpp`, `include/collection.hpp`, `include/vector_store.hpp`, `include/errors.hpp`, `include/distance_metrics.hpp`) — Top-level database managing independent collections with runtime dimensionality and metric dispatch, directory-based discovery, `shared_ptr` lifecycle invalidation, RAII partial-failure rollback, and a typed `VectorDBException` hierarchy (17 new GoogleTests, 100% passing).

---

## On-Disk Directory Architecture

VectorDB stores collections in a clean, self-contained directory layout without a central manifest file to eliminate corruption risks:

```text
my_database/                         ← VectorDB root path
├── faces/                           ← Collection "faces" (dim=128, L2)
│   ├── vectors.vdb                  ← MmapArena: 64-byte aligned vector coordinates
│   └── graph.hnsw                   ← MmapArena: persistent HNSW graph topology
└── products/                        ← Collection "products" (dim=768, L2)
    ├── vectors.vdb
    └── graph.hnsw
```

- **Zero-Manifest Discovery**: On `VectorDB::open()`, the database scans subdirectories. Each collection's `vectors.vdb` contains a 64-byte self-describing header (`CollectionHeader`) detailing dimensionality, metric, count, and stride.
- **Fault-Tolerant Scanning**: If a collection subdirectory is corrupted or missing files, `VectorDB::open()` logs a warning and skips it without crashing the entire database.
- **Atomic Rollback on Creation**: If creation fails halfway (e.g. disk full), an RAII `DirCleanupGuard` cleans up all partially written files and directories, leaving zero leftover state.

---

## C++ API Usage Examples

### 1. Initializing the Database & Creating Collections
```cpp
#include "vectordb.hpp"
#include <iostream>

using namespace vectordb;

int main() {
    // Open or create a database instance
    auto db = VectorDB::open("my_database");

    // Create collections with independent dimensions & metrics
    auto faces = db.create_collection("faces", 128, DistanceMetric::L2Squared, 50000);
    auto products = db.create_collection("products", 768, DistanceMetric::L2Squared, 100000);

    // List all active collections
    for (const auto& info : db.list_collections()) {
        std::cout << "Collection: " << info.name 
                  << " | Dim: " << info.dim 
                  << " | Vectors: " << info.vector_count << "\n";
    }
}
```

### 2. Ingesting & Searching Vectors
```cpp
// Ingest vectors sequentially into a collection
std::vector<float> face_vec(128, 0.5f);
faces->add(0, face_vec);

// Search top-k nearest neighbors
std::vector<float> query_vec(128, 0.52f);
size_t k = 10;
size_t ef_search = 50;

hnsw::SearchResult result = faces->search(query_vec, k, ef_search);
for (const auto& match : result.matches) {
    std::cout << "Match ID: " << match.id << ", Distance: " << match.distance << "\n";
}

// Persist mutations to disk
faces->sync();
```

### 3. Handling Errors Deliberately
VectorDB provides typed exceptions inheriting from `VectorDBException`:
```cpp
try {
    // Attempting to insert wrong dimensions
    std::vector<float> bad_vec(64, 1.0f);
    faces->add(1, bad_vec); // throws DimensionMismatch
} catch (const DimensionMismatch& ex) {
    std::cerr << "Dimension error: expected " << ex.expected_dim() 
              << ", got " << ex.actual_dim() << "\n";
} catch (const CollectionAlreadyExists& ex) {
    std::cerr << "Collection already exists!\n";
} catch (const CollectionNotFound& ex) {
    std::cerr << "Collection not found!\n";
} catch (const VectorDBException& ex) {
    std::cerr << "VectorDB error: " << ex.what() << "\n";
}
```

### 4. Dropping Collections & Safe Reference Invalidation
```cpp
// Drop collection from database
db.drop_collection("faces");

// If a caller still holds a shared_ptr, operations safely throw CollectionDropped
try {
    faces->add(1, face_vec);
} catch (const CollectionDropped& ex) {
    std::cout << "Safe: operation rejected because collection was dropped.\n";
}
```

---

## Exception Hierarchy

All failure modes in VectorDB are handled via a typed C++ exception hierarchy rooted at `VectorDBException`:

```
std::exception
  └── std::runtime_error
        └── VectorDBException
              ├── CollectionAlreadyExists   (Creating duplicate collection)
              ├── CollectionNotFound        (Opening or dropping nonexistent collection)
              ├── CollectionDropped         (Operating on a dropped collection handle)
              ├── DimensionMismatch         (Vector/query size != collection dim)
              ├── CorruptFile               (Invalid magic, bad header, truncated file)
              ├── StorageError              (I/O, mmap, ftruncate, filesystem failure)
              ├── InvalidArgument          (Empty names, dim=0, unsupported metrics)
              └── IndexError                (Out-of-order adds, capacity overflow, read-only)
```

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

---

## Running Benchmarks

### 1. HNSW Recall vs. QPS Benchmark
Measures index build speed, baseline flat search, and sweeps `ef_search` (10 to 400) to measure recall, throughput, and latencies:

```bash
./build/bench_hnsw
```

*Example Output on SIFT-small (10,000 vectors, 128 dimensions):*
```text
=================================================================
               VectorDB HNSW Benchmark Suite                    
=================================================================
[INFO] Loading SIFT-small dataset from data...
Dataset: 10000 base vectors, 100 query vectors, dim = 128

>>> Building HNSW index (M=16, ef_construction=200)...
Build finished in 1.502 s (6655.706 vectors/sec)
Index File Size: 2.500 MiB (262.144 bytes/node)

>>> Running warm-up pass...
>>> Measuring brute-force flat search baseline...
Flat Search QPS: 2685.3 queries/sec

>>> Sweeping ef_search to evaluate Recall vs. QPS:
---------------------------------------------------------------------------------------------------------
| ef_search | Recall@10 | QPS (queries/s) | Speedup vs Flat | Median Lat (us) | p99 Lat (us) | Avg Dist Comps |
---------------------------------------------------------------------------------------------------------
|        10 |    0.9360 |         44089.5 |          16.4x |            20.5 |         64.9 |          208.8 |
|        20 |    0.9780 |         36988.7 |          13.8x |            24.6 |         62.8 |          311.0 |
|        40 |    0.9970 |         24728.1 |           9.2x |            40.0 |         66.7 |          493.3 |
|        80 |    0.9980 |         14881.1 |           5.5x |            67.0 |        136.8 |          782.6 |
|       120 |    1.0000 |         10967.4 |           4.1x |            88.8 |        180.4 |         1015.8 |
|       200 |    1.0000 |          8163.5 |           3.0x |           125.7 |        204.0 |         1390.6 |
|       400 |    1.0000 |          3995.8 |           1.5x |           239.6 |        553.1 |         2078.0 |
---------------------------------------------------------------------------------------------------------
```

### 2. Raw SIMD Distance Benchmark
Compares the AVX2-vectorized distance engine against a non-vectorized scalar reference:

```bash
./build/bench_distance
```
