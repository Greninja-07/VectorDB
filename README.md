# VectorDB

A high-performance C++20 Vector Database engine implementing memory-mapped disk storage, AVX2/FMA SIMD-accelerated distance computation, and a persistent Hierarchical Navigable Small World (HNSW) graph index for fast approximate nearest neighbor (ANN) search.

---

## Tasks Completed

- **Task 0**: Vector dataset loader (`.fvecs`/`.ivecs`) and exact brute-force kNN baseline.
- **Task 1.1**: `MmapArena` (`include/mmaparena.hpp`, `src/mmaparena.cpp`) — Memory-mapped, disk-backed storage arena with dynamic growth, sync, and read-only mapping.
- **Task 1.2**: `DistanceEngine` (`include/distance_engine.hpp`, `src/distance_engine.cpp`) — SIMD-optimized squared Euclidean (L2) distance kernel utilizing 64-byte cache-line alignment, `__restrict__`, and 4-way independent accumulators.
- **Task 2.1**: HNSW On-Disk Binary Layout (`include/hnsw_format.hpp`) — Contiguous zero-copy header, aligned offset table, and variable-length layered node records.
- **Task 2.2**: HNSW Core Algorithms (`include/hnsw_algorithms.hpp`) — Heuristic neighbor selection (Algorithm 4), greedy multi-layer search, visited bitset tracker with O(1) generation reset, and deterministic level generation (`level = floor(-ln(U) * mL)`).
- **Task 2.3**: `HnswIndex` Core Orchestrator & Persistence (`include/hnsw_index.hpp`, `src/hnsw_index.cpp`) — Incremental index construction, thread-safe concurrent queries, zero-copy O(1) mmap attachment with integrity validation, and persistence synchronization.
- **Task 3**: Comprehensive GoogleTest Suite & SIFT-small Benchmark (`tests/test_hnsw.cpp`, `bench/bench_hnsw.cpp`) — 15 unit and integration tests (100% passing) and Recall vs. QPS benchmark achieving 0.9360 Recall@10 at ~44,089.5 queries/sec (and 0.9980 Recall@10 at ~14,881.1 queries/sec).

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

---

## File Overview

| File | Purpose |
| :--- | :--- |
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
| `tests/test_mmaparena.cpp` | Arena unit tests (expansion, persistence, read-only mode) |
| `tests/test_distance_engine.cpp` | Distance engine accuracy tests vs. double-precision reference |
| `tests/test_hnsw.cpp` | Comprehensive GoogleTest suite (15 unit & integration tests) |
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
│   ├── distance_engine.hpp
│   ├── flat_search.hpp
│   ├── hnsw_algorithms.hpp
│   ├── hnsw_format.hpp
│   ├── hnsw_index.hpp
│   ├── hnsw_types.hpp
│   ├── mmaparena.hpp
│   ├── types.hpp
│   └── vector_io.hpp
├── src
│   ├── distance_engine.cpp
│   ├── hnsw_index.cpp
│   ├── main.cpp
│   └── mmaparena.cpp
└── tests
    ├── test_distance_engine.cpp
    ├── test_hnsw.cpp
    └── test_mmaparena.cpp
```

---

## Setup and Building (Windows & WSL)

Because the storage engine utilizes POSIX memory-mapping APIs (`mmap`, `mremap`, `msync`, `sys/mman.h`), **Linux or WSL (Windows Subsystem for Linux)** is required.

### 1. Opening an Ubuntu Terminal in WSL

If you are on Windows, you need WSL with an Ubuntu distribution installed. You can open it in two ways:

#### Option A: From Windows PowerShell or Command Prompt
Navigate to the cloned project directory and launch WSL:
```powershell
cd path\to\VectorDB
wsl -d Ubuntu
```
This drops you into the Linux environment. Your Windows drives are accessible under `/mnt/` (e.g., `C:\` becomes `/mnt/c/`).

#### Option B: From the Ubuntu Terminal App
Launch **Ubuntu** from the Windows Start menu, then navigate to the project:
```bash
# Windows drives are mounted under /mnt/
cd /mnt/<drive-letter>/path/to/VectorDB
```

---

### 2. Installing Prerequisites in Ubuntu

Ensure your Ubuntu WSL has the required compiler and build tools:
```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git
```

---

### 3. Build Instructions

From the project root inside Ubuntu WSL:

```bash
# 1. Configure the build directory using Ninja
cmake -B build -S . -G Ninja

# 2. Build all executables (tests, benchmarks, and main binary)
ninja -C build
```

To compile specific targets only:
```bash
ninja -C build test_hnsw       # Comprehensive HNSW test suite
ninja -C build bench_hnsw      # HNSW benchmark tool
ninja -C build bench_distance  # SIMD distance benchmark
```

---

## Running Tests

### 1. Run via CTest
All GoogleTest suites are integrated with CTest:

```bash
ctest --test-dir build --output-on-failure
```

### 2. Run the HNSW GoogleTest Suite Directly
Running from the project root ensures automated discovery of the SIFT-small dataset files in `data/`:

```bash
./build/test_hnsw
```

To run a specific test filter:
```bash
./build/test_hnsw --gtest_filter=HnswIntegrationTest.*
./build/test_hnsw --gtest_filter=*SiftSmall*
```

### 3. Run Underlying Subsystem Tests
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
