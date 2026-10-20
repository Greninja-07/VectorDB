# HNSW Implementation Guide (Task 1.3)

This guide documents the prerequisites, existing codebase dependencies, algorithmic concepts, and implementation roadmap required to build the Hierarchical Navigable Small World (HNSW) graph index for the **VectorDB** project.

---

## 1. Objective and Performance Goals

The goal of Task 1.3 is to implement an on-disk, multi-layer **HNSW index** backed by `MmapArena`. The graph stores **only connectivity structure (node IDs)**, while the raw vector data remains stored in the Task 1.1 `VectorStore`.

### Acceptance Criteria:
* **Recall@10 $\ge$ 0.95** on SIFT1M compared to brute-force ground truth.
* **$\ge$ 20× Speedup in QPS** compared to brute-force flat search at that recall.
* **Persistent:** Must save to disk via memory-mapping and reopen in $O(1)$ without rebuilding.
* **Strict Determinism:** Two builds with the same seed and insertion order must produce identical graphs and search results.

---

## 2. Existing Codebase: What You Need to Know

Before writing HNSW code, understand these three existing components:

### A. `MmapArena` ([include/mmaparena.hpp](../include/mmaparena.hpp), [src/mmaparena.cpp](../src/mmaparena.cpp))
* **Role:** Owns the virtual memory mapping for the `.hnsw` graph file.
* **Zero Raw Pointers:** When the arena grows (`resize()`), the OS may remap the file to a completely different virtual address. Any raw C++ pointer (`Node*`) is invalidated. **Always store node IDs (`uint32_t`) or byte offsets**, and resolve them into memory on-demand via `arena.data() + offset`.
* **Trivially Copyable Layout:** Mapped memory cannot store dynamic heap containers (`std::vector`, `std::string`) or virtual tables. Every structure in the file must be plain binary data.

### B. `DistanceEngine` ([include/distance_engine.hpp](../include/distance_engine.hpp), [src/distance_engine.cpp](../src/distance_engine.cpp))
* **Role:** High-performance vectorized distance calculation using SIMD (AVX2).
* **Squared L2 Only:** Calls `DistanceEngine::l2_squared(vec_a, vec_b, dim)` without taking a square root.
* **64-Byte Alignment Contract:** Both input pointers must be aligned to 64 bytes (`kAssumedAlignment`). If a caller passes an unaligned query vector, allocate a temporary 64-byte aligned scratch buffer, copy the query into it, and pass the scratch buffer to `DistanceEngine`.

### C. `types.hpp` & Vector Storage ([include/types.hpp](../include/types.hpp))
* **Role:** Provides vector records by ID.
* **Decoupled Architecture:** The graph does not duplicate vector floats. When HNSW computes distance between node `u` and neighbor `v`, it looks up vector `v` from the vector storage using `v`'s `uint32_t` ID.

### D. `flat_search.hpp` ([include/flat_search.hpp](../include/flat_search.hpp))
* **Role:** The Phase 0 brute-force $O(N)$ baseline. Used to generate ground-truth `.ivecs` for subsets of SIFT and to compute `Recall@10`.

---

## 3. Essential Research and Documentation

Read these before writing code:

1. **The Core Paper:**
   * *Malkov & Yashunin (2016)*: *"Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"* ([arXiv:1603.09320](https://arxiv.org/abs/1603.09320)).
   * Focus especially on **Section 3 (Algorithms 1, 2, 4, 5)**.
2. **Project Blog:**
   * [`Tasks/hnsw blog.pdf`](../Tasks/hnsw%20blog.pdf): Intuitive visual explanation of greedy routing, multi-layer skip-lists, and neighbor selection.
3. **Project Specification:**
   * [`Tasks/Task 1.3 - HNSW Implementation.pdf`](../Tasks/Task%201.3%20-%20HNSW%20Implementation.pdf): Full specification of interface, parameters, edge cases, and test requirements.

---

## 4. Key HNSW Algorithmic Concepts

```
Layer 2 (Expressway)    [Entry Point] ●────────────────────────► ●
                                      │                          │
Layer 1 (Arterial)                    ●──────────────► ●───────► ●
                                      │                │         │
Layer 0 (Local Streets) ●────► ●────► ●────► ●───► ●───► ●───► ●───► ●  (All N vectors)
```

### 1. Multi-Layer Skip-List Structure
* Upper layers have fewer nodes and long-distance edges (fast routing across the vector space).
* Bottom layer (Layer 0) contains all $N$ nodes with short-distance edges (fine-grained precision).

### 2. Random Level Assignment
When inserting a new node, assign its maximum layer probabilistically:
$$\text{level} = \lfloor -\ln(U) \times m_L \rfloor \quad \text{where } m_L = \frac{1}{\ln(M)}$$
* $U \in (0, 1]$ drawn uniformly using `std::mt19937_64` and `std::uniform_real_distribution<double>`.
* Ensure $U = 0$ never occurs (which would produce $\ln(0) = -\infty$).
* With $M = 16$:
  * $P(\text{level} \ge 1) = \frac{1}{16} \approx 6.25\%$
  * $P(\text{level} \ge 2) = \frac{1}{256} \approx 0.39\%$

### 3. Degree Limits ($M$ vs $M_0$)
* For upper layers ($\text{layer} \ge 1$), a node can have at most **$M$** neighbors.
* For Layer 0, a node can have at most **$M_0 = 2 \times M$** neighbors (extra capacity for high recall).

### 4. Search-Layer (Beam Search)
Used during insertion and query search:
* Maintains two heaps:
  * **Candidates ($C$):** Min-heap of points to explore (closest first).
  * **W-set ($W$):** Bounded Max-heap of the best $ef$ points discovered so far (furthest at the top).
* **Stop condition:** When the distance of the closest unexplored candidate in $C$ is greater than the distance of the worst item currently in $W$, search stops.

### 5. Neighbor Selection Heuristic (`SELECT-NEIGHBORS-HEURISTIC`)
* Simple greedy selection (picking the $M$ nearest neighbors) fails in clustered data because all connections point into the same dense cluster.
* The heuristic ensures **diversity in direction**: A candidate node $e$ is only connected if it is closer to the base node than to any already-selected neighbor.

---

## 5. Architectural & Implementation Requirements

### Requirement R1 & R2: Dense Node IDs & Memory Layout
* Each node has a dense `uint32_t` ID: $0, 1, 2, \dots, N-1$.
* Node ID $i$ corresponds directly to row index $i$ in `VectorStore`.
* Sentinel invalid ID: `static constexpr uint32_t INVALID_ID = UINT32_MAX;`.

### Requirement R3: On-Disk Format Specification
The mapped file must begin with a fixed-size header:
```cpp
struct HnswHeader {
    uint32_t magic;           // 0x00: Magic number (0x57534E48 "HNSW" in little-endian)
    uint32_t version;         // 0x04: Format version (currently 1)
    uint32_t dim;             // 0x08: Vector dimension (e.g. 128)
    uint32_t element_type;    // 0x0C: Type identifier (0 = Float32)
    uint32_t metric;          // 0x10: Metric identifier (0 = Squared L2)
    uint32_t M;               // 0x14: Max degree for layers >= 1
    uint32_t M0;              // 0x18: Max degree for layer 0 (typically 2 * M)
    uint32_t ef_construction; // 0x1C: Construction candidate pool size
    uint64_t seed;            // 0x20: RNG seed used for construction
    uint32_t node_count;      // 0x28: Total nodes currently in the graph
    uint32_t max_level;       // 0x2C: Current maximum level in graph
    uint32_t entry_point;     // 0x30: ID of the entry point node (INVALID_ID if empty)
    uint32_t max_elements;    // 0x34: Max capacity for offset table
    uint8_t  reserved[8];     // 0x38: Reserved / padding to reach exactly 64 bytes
};
static_assert(sizeof(HnswHeader) == 64, "HnswHeader must be exactly 64 bytes");
```


### Requirement R8: Deterministic Heap Comparators
Tie-break on both `(distance, id)` so identical runs produce identical graph topology:
```cpp
struct Candidate {
    float distance;
    uint32_t id;

    // For min-heap: smallest distance first; if tied, smallest ID first
    bool operator>(const Candidate& other) const {
        if (distance != other.distance) return distance > other.distance;
        return id > other.id;
    }
};
```

### Requirement R10: Zero $O(N)$ Visited Set Overhead
* You cannot allocate or `memset` a $1,000,000$-element visited array on every query.
* **Solution (Version Tag Array):**
  Maintain a single pre-allocated `std::vector<uint32_t> visited_tag` sized to $N$. Maintain a counter `uint32_t current_query_id = 0;`.
  * For each query: `++current_query_id;`
  * Check if visited: `if (visited_tag[id] == current_query_id)`
  * Mark visited: `visited_tag[id] = current_query_id;`
  * When `current_query_id` reaches `UINT32_MAX`, zero out the array once and reset.

### Requirement R12: C++20 Neighbor Iterator Concept
Expose node neighbors through a clean range interface without copying memory:
```cpp
auto range = index.neighbors(node_id, layer);
for (uint32_t neighbor_id : range) {
    // iterate directly over mapped memory
}

// Statically verify C++20 compliance:
static_assert(std::forward_iterator<NeighborRange::iterator>);
```

---

## 6. Implementation Roadmap

| Step | Phase | Key Tasks |
| :--- | :--- | :--- |
| **1** | **Design & Format Spec** | Write `docs/format_spec.md` defining binary header and node record layout. |
| **2** | **Core Helpers** | Implement random level generator (`mt19937_64`) and Visited Set tag array. |
| **3** | **Search-Layer** | Implement Algorithm 2 (`SEARCH-LAYER`) using Min-heap and Bounded Max-heap. |
| **4** | **Neighbor Heuristic**| Implement Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC`) with pruning. |
| **5** | **Insertion (`add`)** | Implement multi-layer insertion, back-edge wiring, and entry point updates. |
| **6** | **Top-K Search** | Greedy routing on upper layers + Beam Search on Layer 0 with `ef_search`. |
| **7** | **Validation & Tests** | Implement `validate()` graph integrity checks and run SIFT benchmarks. |
