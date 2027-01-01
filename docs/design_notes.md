# HNSW Architecture & System Design Decisions

This document articulates the architectural choices, trade-offs, and design decisions underpinning the Hierarchical Navigable Small World (HNSW) persistent graph index in **VectorDB**.

---

## 1. Storage Architecture & Decoupled Indexing

### Decoupling Graph Connectivity from Vector Coordinates
In VectorDB, the HNSW graph file stores **only the graph connectivity topology** (node degrees, neighbor IDs, and layer assignments). Raw high-dimensional vector coordinates reside exclusively in the underlying storage engine (`VectorStore` / `MmapArena`).

```
+-----------------------------------+       +-----------------------------------+
|       HNSW Graph Arena (.hnsw)    |       |      Vector Storage Arena         |
|  - 64-byte Header                 |       |  - 64-byte Aligned Vectors        |
|  - Offset Table: uint64_t[N]      |       |  - Continuous Float32 Arrays      |
|  - Layered Connectivity Records   |       |  - Ingestion Order (0 .. N-1)     |
+-----------------------------------+       +-----------------------------------+
                  │                                           ▲
                  │ Node ID (uint32_t)                        │
                  └───────────────────────────────────────────┘
```

This decoupled design is driven by hardware cache efficiency and modular coupling:
* **L1/L2 Cache Line Utilization:** During greedy graph navigation on upper layers, the search algorithm traverses long paths by repeatedly inspecting neighbor lists. A typical 128-dimensional Float32 vector consumes 512 bytes (eight 64-byte cache lines). If vectors were embedded directly inside graph nodes, routing through a node would load 512 bytes of coordinate data into CPU caches before deciding whether to visit that neighbor. By separating connectivity from coordinates, graph navigation accesses compact edge lists (~140 bytes total per node), fetching high-dimensional vector data on-demand only when a node is selected for Euclidean distance evaluation.
* **Architectural Decoupling:** Different vector storage backends (e.g., in-memory buffers, memory-mapped disk arenas, or compressed scalar-quantized vectors) can back the same graph index without mutating the on-disk graph format.

### Memory-Mapped Persistence & Alignment Contract (Task 1.1)
The index operates directly on top of `MmapArena` (`include/mmaparena.hpp`), utilizing POSIX mmap, munmap, and msync. To support hardware SIMD execution (`DistanceEngine`):
* The arena enforces 64-byte alignment on file mappings.
* All graph nodes, offsets, and header structures maintain 4-byte or 8-byte natural alignment, completely avoiding unaligned load penalties or architecture-dependent memory faults.

---

## 2. Memory Layout & Variable-Sized Records

### Dense Node IDs vs. Byte Offsets for Neighbor Pointers
Neighbor connections in edge lists are stored as dense **32-bit integer identifiers (`uint32_t`)**, rather than raw byte offsets or memory pointers:
1. **Direct Relational Mapping:** Node ID `i` maps 1:1 to row index `i` in the vector storage engine and ground-truth validation sets.
2. **Growth and Compaction Resilience:** Because nodes are identified by ID, the storage arena can dynamically grow or relocate in virtual memory by mapping the expanded file without requiring a full graph re-indexing pass to rewrite internal pointers.
3. **Compact Footprint:** Storing 32-bit IDs halves neighbor table overhead compared to 64-bit absolute file offsets (4 bytes per edge vs. 8 bytes per edge), maximizing the number of neighbors held within a single CPU cache line.

### Record Layout and O(1) Multi-Layer Lookups
HNSW nodes span a variable number of layers. Rather than allocating fixed-size records padded to a hypothetical maximum layer (which would waste enormous space), records are variable-sized based on the node's assigned maximum level `L`:

```text
+----------------+-------------------------------+-----------------------------------+
| Node Level     | Layer 0 Block                 | Upper Layer Blocks (1 .. Level)   |
| (4 bytes)      | degree (4B) + neighbors (M0)  | For each l: degree (4B) + nbrs(M) |
+----------------+-------------------------------+-----------------------------------+
```

* **Section 1: Node Header (4 bytes):** `uint32_t max_level` (the top layer this node participates in).
* **Section 2: Layer 0 Connectivity Block:** `uint32_t degree` followed by `M0 * sizeof(uint32_t)` neighbor slots.
* **Section 3: Upper Layer Blocks (Layers 1 to L):** Repeated `L` times: `uint32_t degree` followed by `M * sizeof(uint32_t)` neighbor slots.

To locate a node's layer block and neighbor list at layer `l` in **O(1) time**, we use deterministic pointer arithmetic from the start of the node's memory buffer:
* **Layer 0 Block (starts at `degree`):**
  ```text
  block_offset_0 = 4                          // skips 4-byte max_level; points to degree
  neighbors_offset_0 = block_offset_0 + 4      // points to first neighbor ID (offset 8)
  ```
* **Upper Layer Block (starts at `degree` for 1 <= l <= L):**
  ```text
  block_offset_l = 4 + (4 + 4 * M0) + (l - 1) * (4 + 4 * M)   // points to layer l degree
  neighbors_offset_l = block_offset_l + 4      // points to first neighbor ID of layer l
  ```

### Mathematical Bytes-Per-Node Formula
The exact byte size for a node record with maximum layer `L` is:

```text
Bytes(L) = 4 + (4 + 4 * M0) + L * (4 + 4 * M)
```

With default parameters (`M = 16`, `M0 = 32`):
* **Layer 0 Block:** `4 + 32 * 4` = **132 bytes**
* **Upper Layer Block:** `4 + 16 * 4` = **68 bytes**
* **Level 0 Node:** `4 + 132` = **136 bytes** (represents ~93.75% of all nodes)
* **Level 1 Node:** `136 + 68` = **204 bytes** (represents ~5.86% of all nodes)
* **Level 2 Node:** `136 + 2 * 68` = **272 bytes** (represents ~0.39% of all nodes)

The expected average size across a geometrically distributed graph is **~140.5 bytes/node**, achieving an ~8x memory saving compared to static 16-layer padding (~1,156 bytes/node).

---

## 3. Virtual Memory & Typed Access Discipline

### Zero-Copy Access Without Pointer Invalidation
A central constraint from Task 1.1 is that `MmapArena::resize()` replaces the mapping, moving the entire virtual memory base address. Retaining heap pointers (`Node*`) or persistent references across function calls that allocate space causes undefined behavior (dangling pointers).

To guarantee safety and zero deserialization overhead:
1. **Offset Indirection Table:** An array of `uint64_t node_offsets[max_elements]` is mapped immediately after the 64-byte file header. Resolving node `id` to memory is an `O(1)` lookup:
   ```cpp
   char* node_ptr = arena.data() + offset_table[node_id];
   ```
2. **Ephemeral Views:** All runtime node manipulations operate through lightweight, stack-allocated view wrappers:
   - `NodeView`: Binds directly to `char*` and provides accessors for degrees and neighbors without heap allocation.
   - `NeighborRange`: Exposes contiguous `const uint32_t*` pointers through a C++20 standard forward iterator (`std::forward_iterator`), statically checked via `static_assert`.
3. **No Cross-Call Pointers:** Views are created ephemerally on the stack and discarded prior to any operation that could trigger arena expansion.

---

## 4. Algorithmic Decisions & Search Mechanics

### Fast Vector Distance Kernel (Task 1.2)
Euclidean distance computation constitutes over 90% of execution time during search. The `DistanceEngine` implements:
* **Squared L2 Without Square Root:** Nearest-neighbor ranking is strictly monotonic under squared distance. Omitting `sqrtf()` saves 10-15 CPU clock cycles per candidate comparison.
* **4-Way Independent Accumulators:** Because IEEE-754 floating-point addition is non-associative, compilers cannot auto-vectorize a single running accumulator without `-ffast-math`. Using four explicit accumulators (`sum0` .. `sum3`) allows AVX2/FMA execution units to interleave unrolled multiply-accumulate chains, hiding pipeline latency.
* **`__restrict__` Contracts:** Guarantees non-overlapping vector memory, enabling auto-vectorized 256-bit wide SIMD loads.

### Heuristic Neighbor Selection vs. Closest-M Selection
When inserting nodes, simple greedy selection (connecting to the `M` nearest neighbors) fails in clustered datasets. If all selected neighbors reside inside the same dense cluster, graph exploration becomes trapped in local minima, resulting in catastrophic recall degradation.

VectorDB implements Malkov & Yashunin's **Heuristic Neighbor Selection (Algorithm 4)**:
* A candidate neighbor `e` is retained only if its distance to the base node is smaller than its distance to any neighbor already accepted into the set.
* This enforces **spatial and directional diversity**, creating long-range highway shortcuts that link distinct vector clusters and maintaining global navigability with minimal edge budgets.

### O(1) Generational Visited Tracker
During beam search, candidate nodes must be tracked to prevent cycles. Allocating or zeroing a boolean bitset of size `N = 1,000,000` on every query introduces an unacceptable `O(N)` overhead (~1ms per query).

VectorDB implements a **Generational Version-Tag Array** (`VisitedTracker`):
* A single array `std::vector<uint32_t> visited_tag` of size `max_elements` is allocated once and reused across all queries.
* Each query increments a 32-bit counter `current_query_id`.
* Node `v` is visited if and only if `visited_tag[v] == current_query_id`. Marking a node visited simply writes `visited_tag[v] = current_query_id`.
* **Amortized O(1) Reset:** Clearing the visited state requires only `++current_query_id`. In the rare event that `current_query_id` overflows `UINT32_MAX` (~4.29 billion queries), the array is zeroed once and `current_query_id` resets to 1.

### Level Assignment Persistence & Determinism
A node's maximum level is determined at creation using the exponential decay formula:

```text
level = floor(-ln(U) * mL)    where mL = 1 / ln(M)
```

* **Persistence:** The assigned level is written permanently into the node's record header (`max_level`) in mapped storage. When an existing index is reopened from disk via `load()`, node levels are preserved with zero recomputation.
* **Scope of Determinism:** Level generation uses `std::mt19937_64` seeded with the integer seed stored in `HnswHeader`. Within a fixed hardware architecture and toolchain environment (where floating-point FMA contractions, standard library `std::uniform_real_distribution` implementations, and tie-breaking arithmetic are identical), the resulting level assignments and graph topology are strictly bit-identical for the same seed and insertion order. Across different platforms, compilers, or SIMD vectorization paths, subtle differences in IEEE-754 rounding and standard library distributions may yield divergent floating-point values or tie-break sequences.

---

## 5. Write Ordering & Crash Recovery Semantics

### Insertion Sequence in `add(node_id)`
Incremental graph updates follow a strict write pipeline designed to preserve index integrity:
1. **Capacity Validation:** Verify that `offset_table` and node arena have sufficient capacity; expand via `arena.resize()` if necessary.
2. **Level Generation:** Draw the random maximum level `L` for `node_id`.
3. **Record Allocation:** Bump-allocate `Bytes(L)` bytes at `current_offset`. Initialize node header (`max_level = L`) and zero degrees.
4. **Offset Table Update:** Set `offset_table[node_id] = current_offset`.
5. **Graph Search & Edge Wiring:**
   - Descend greedy layers from entry point with `ef = 1`.
   - Run beam search with `ef_construction` across layers `min(L, max_level)` down to `0`.
   - Select neighbors using the diversity heuristic.
   - Write forward edges from `node_id` into its newly allocated record.
   - Write reciprocal back-edges into each neighbor's edge list (pruning via heuristic if neighbor degree exceeds `M` or `M0`).
6. **Entry Point Update:** If `L > header->max_level`, update `header->entry_point = node_id` and `header->max_level = L`.
7. **In-Memory Visibility Barrier (`node_count` Increment):** Increment `header->node_count`, making the newly wired node visible to concurrent search readers.
8. **Storage Durability Sync:** Invoke `msync()` to flush dirty OS page-cache pages to disk. To guarantee crash durability, data pages (new node records, updated neighbor edge lists, and the offset table) must be committed before the header page containing the updated `node_count` is flushed.

### Durability, Crash Semantics, and Recovery Guarantees
Operating systems flush memory-mapped dirty pages asynchronously and out-of-order. Therefore, the in-memory increment of `header->node_count` is an in-memory visibility barrier, not a standalone durable commit barrier across sudden power loss:
* **Process Crash / Termination (Graceful OS State):** If the process terminates unexpectedly while the OS kernel remains alive, dirty pages in the OS page cache remain coherent. Readers or subsequent processes opening the file observe consistent graph state governed by `header->node_count`; trailing unindexed bytes are ignored.
* **Sudden Power Loss / Host Failure:** If power is cut before an ordered `msync()` completes:
  - An updated `header->node_count` could be flushed while underlying node records or reciprocal back-edges remain unflushed, or vice versa.
  - **Durability Requirement:** To prevent corruption across host failures without a separate write-ahead log (WAL), the engine requires data-before-header durability ordering: `msync()` on the record and offset table byte ranges must complete before `msync()` on the 64-byte `HnswHeader`.
  - **Recovery & Validation:** On startup, `HnswIndex::load()` executes structural integrity checks: verifying header fields, validating offset table ranges, ensuring `node_count` records reside inside file bounds, and flagging or pruning reciprocal edges that point to node IDs `>= node_count`.

---

## 6. Future Extensibility: Metadata Filtering

In Retrieval-Augmented Generation (RAG) and hybrid search applications, queries frequently require boolean metadata filters (e.g., `user_id == 42` or `timestamp >= 2026-01-01`).

A filter predicate `Predicate = std::function<bool(uint32_t node_id)>` integrates cleanly into this architecture without compromising graph navigability:

### Traversal vs. Selection Separation
A common pitfall in graph filtering is pruning non-matching nodes during traversal, which fragments the graph and severs navigational pathways. The correct pattern separates **routing** from **candidate filtering**:
1. **Navigational Routing (Upper Layers & Beam Descent):** Allow greedy search and layer exploration to traverse **all** nodes (matching and non-matching) to preserve small-world connectivity and reach the correct spatial neighborhood.
2. **Result Pool Acceptance (Layer 0):** In the terminal beam search on Layer 0:
   ```cpp
   if (predicate(candidate.id)) {
       result_queue.push(candidate);
   }
   ```
   Candidates that fail the predicate are still added to the exploration set `C` (to route through them), but are excluded from the output priority queue `W`.
3. **Adaptive Candidate Pool:** When selectivity is high (many candidates filtered out), `ef_search` dynamically scales up to ensure the final result set achieves the requested `k` nearest matches.
