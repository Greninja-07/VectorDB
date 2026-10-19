# HNSW Implementation Plan & Progress Tracking

This document tracks the phased implementation of the Hierarchical Navigable Small World (HNSW) index for **VectorDB** (Task 1.3), satisfying Requirements **R1 through R12**.

---

## Architecture & Implementation Flow

```
+--------------------------------------------------------------------------+
| Phase 1: Helper Primitives & Data Types                                  |
|   - Candidate (heap ordering with deterministic tie-breaking)            |
|   - VisitedTracker (O(1) version-tag query tracker)                      |
|   - NeighborRange (C++20 forward iterator with static_assert)            |
|   - SearchResult (top-k matches + distance computation metrics)          |
+--------------------------------------------------------------------------+
                                    │
                                    ▼
+--------------------------------------------------------------------------+
| Phase 2: Algorithmic Core                                                |
|   - random_level()                  (Deterministic exponential decay)    |
|   - greedy_descent()                (Fast upper-layer ef=1 routing)      |
|   - search_layer()                  (Paper Algorithm 2: Beam Search)     |
|   - select_neighbors_heuristic()   (Paper Algorithm 4: Diversity)       |
|   - prune_connections()             (Degree capping on back-edges)       |
+--------------------------------------------------------------------------+
                                    │
                                    ▼
+--------------------------------------------------------------------------+
| Phase 3: The Complete HnswIndex Class & Persistence                      |
|   - MmapArena Integration           (R3/R4 address discipline)           |
|   - HnswIndex::add()                (Paper Algorithm 1: Insertion)       |
|   - HnswIndex::search()             (Paper Algorithm 5: K-NN Query)      |
|   - HnswIndex::create() & load()    (O(1) reload without rebuilding)     |
|   - End-to-End Validation           (SIFT1M Recall@10 >= 0.95 & QPS)     |
+--------------------------------------------------------------------------+
```

---

## Phase 1: Helper Primitives & Data Types

**Status:** COMPLETED

### Objectives:
Build the fundamental types needed by the algorithmic core.

- [x] **1. `Candidate` (`include/hnsw_types.hpp`)**:
  - Encapsulates `(float distance, uint32_t id)`.
  - Implements deterministic `operator>` and `operator<` (tie-breaks on `id` when distances are equal to satisfy R8).
- [x] **2. `VisitedTracker` (`include/hnsw_types.hpp`)**:
  - Implements the Version-Tag Array to track visited nodes with `O(1)` per-query reset (satisfies R10).
  - Handles 32-bit counter wrap-around gracefully.
- [x] **3. `NeighborRange` (`include/hnsw_types.hpp`)**:
  - Zero-copy view exposing `const uint32_t*` pointers as a standard C++ range.
  - Compile-time verified with `static_assert(std::forward_iterator<NeighborRange::iterator>)` (satisfies R12).
- [x] **4. `SearchResult` (`include/hnsw_types.hpp`)**:
  - Stores sorted vector of `Candidate` matches and total `distance_computations` count (satisfies R7, R9, R11).

---

## Phase 2: Algorithmic Core

**Status:** PENDING

### Objectives:
Implement the core algorithms from Malkov & Yashunin (2016) in isolation before wiring into disk arenas.

- [ ] **1. Random Level Generator (`random_level`)**:
  - Computes `floor(-ln(U) * mL)` with `mL = 1.0 / ln(M)` using `std::mt19937_64` (satisfies R6.1, R8).
  - Guarantees `U > 0` to prevent `-infinity`.
- [ ] **2. Greedy Descent (`greedy_descent`)**:
  - Fast traversal with `ef = 1` from the entry point down to the target layer.
- [ ] **3. Beam Search (`search_layer`)**:
  - Implementation of Algorithm 2 from the paper using Min-heap `C` and bounded Max-heap `W`.
  - Integrates `VisitedTracker` to prevent duplicate distance calculations.
- [ ] **4. Neighbor Selection Heuristic (`select_neighbors_heuristic`)**:
  - Implementation of Algorithm 4 ensuring directional diversity.
  - Discards candidates that are closer to an already-selected neighbor than to the base node.
- [ ] **5. Connection Pruning (`prune_connections`)**:
  - Re-prunes edge lists when back-edge insertions exceed `M` (or `M0` on Layer 0).
- [ ] **6. Unit Tests (`tests/test_hnsw_algorithms.cpp`)**:
  - Verify deterministic neighbor selection and beam search correctness on synthetic point sets.

---

## Phase 3: Complete HnswIndex & Persistence

**Status:** PENDING

### Objectives:
Combine the graph storage layout (`hnsw_format.hpp`), helper primitives, and algorithmic core into the full disk-backed `HnswIndex` engine.

- [ ] **1. `HnswIndex` Class Definition (`include/hnsw_index.hpp`, `src/hnsw_index.cpp`)**:
  - Encapsulates `MmapArena`, `HnswHeader`, and `NodeView`.
  - Enforces address discipline: no raw memory pointers stored across calls that can grow the arena (satisfies R4).
- [ ] **2. Insertion Engine (`HnswIndex::add`)**:
  - Full implementation of Algorithm 1 from the paper.
  - Multi-layer insertion, bidirectional edge creation, and dynamic entry point updates.
- [ ] **3. Top-K Search Engine (`HnswIndex::search`)**:
  - Upper-layer greedy descent + Layer 0 beam search with `ef = max(ef_search, k)`.
  - Squared L2 distance via `DistanceEngine` (satisfies R9).
  - Distance computation counter instrumentation (satisfies R11).
- [ ] **4. Persistence (`create` and `load`)**:
  - Saves binary graph index to disk.
  - Reopens in `O(1)` time without rebuilding (satisfies R3).
- [ ] **5. Benchmarks & Acceptance Testing**:
  - Run against SIFT dataset: evaluate `Recall@10 >= 0.95` and QPS speedup compared to brute-force flat search.
