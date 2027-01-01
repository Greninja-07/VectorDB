# HNSW Binary Graph File Format Specification

This document defines the on-disk binary format for the Hierarchical Navigable Small World (HNSW) graph index in **VectorDB**, satisfying Requirements **R1, R2, R3, R4, and R5**.

The graph file stores **only graph connectivity (node IDs and layers)**. Raw vector data is decoupled and remains stored in `VectorStore`.

---

## 1. High-Level File Layout

The file is backed by `MmapArena` and is divided into three contiguous sections:

```
+-------------------------------------------------------------------+
| Section 1: File Header (HnswHeader)                               |
| Fixed size: 64 bytes (aligned to 64 bytes)                        |
+-------------------------------------------------------------------+
| Section 2: Offset Table                                           |
| uint64_t node_offsets[max_elements]                               |
| Maps dense node_id (0..N-1) -> byte offset within this file       |
+-------------------------------------------------------------------+
| Section 3: Node Records Arena (Append-Only)                       |
| Node 0 Record (variable size based on node 0 level)               |
| Node 1 Record (variable size based on node 1 level)               |
| Node 2 Record ...                                                 |
| ...                                                               |
+-------------------------------------------------------------------+
```

All integers are stored in **little-endian** byte order using fixed-width standard integer types (`uint32_t`, `uint64_t`). No raw pointers, virtual tables, or heap containers (`std::vector`, `std::string`) are stored anywhere in the file.

---

## 2. Section 1: Header Specification (`HnswHeader`)

The file begins with a 64-byte fixed-size header located at offset `0`.

```cpp
struct HnswHeader {
    uint32_t magic;           // 0x00: Magic number: 0x57534E48 (stores "HNSW" in ASCII little-endian)
    uint32_t version;         // 0x04: Format version (currently 1)
    uint32_t dim;             // 0x08: Vector dimension (e.g., 128 for SIFT)
    uint32_t element_type;    // 0x0C: Element type ID (0 = Float32)
    uint32_t metric;          // 0x10: Metric ID (0 = Squared L2)
    uint32_t M;               // 0x14: Max degree for upper layers (e.g., 16)
    uint32_t M0;              // 0x18: Max degree for Layer 0 (typically 2 * M = 32)
    uint32_t ef_construction; // 0x1C: Beam size during index construction
    uint64_t seed;            // 0x20: RNG seed used for deterministic level generation
    uint32_t node_count;      // 0x28: Total active nodes currently in the graph
    uint32_t max_level;       // 0x2C: Maximum layer present in the graph (0 if empty)
    uint32_t entry_point;     // 0x30: Node ID of graph entry point (INVALID_ID when empty)
    uint32_t max_elements;    // 0x34: Maximum capacity of the offset table
    uint8_t  reserved[8];     // 0x38: Reserved / padding to round to exactly 64 bytes
};
static_assert(sizeof(HnswHeader) == 64, "HnswHeader must be exactly 64 bytes");
```

### Header Invariants:
* **Empty Graph Entry Point:** When `node_count == 0`, `entry_point` must be `INVALID_ID` (`0xFFFFFFFF` / `UINT32_MAX`).
* **Magic Number:** Must match `0x57534E48` (stores ASCII `'H', 'N', 'S', 'W'` in little-endian order). Any mismatch indicates file corruption.
* **Alignment:** `sizeof(HnswHeader) == 64`, aligning cleanly with `MmapArena::kAlignment = 64`.

---

## 3. Section 2: Node Offset Table

Directly following the header at byte offset `64` is the **Node Offset Table**:

```cpp
uint64_t node_offsets[max_elements];
```

* **Purpose:** Maps dense `uint32_t node_id` (`0 <= node_id < node_count`) to the absolute byte offset from the start of the file where that node's record begins.
* **Size:** `max_elements * 8 bytes` (e.g., 8 MB for 1,000,000 vectors).
* **Constant-time node access and graph attachment:**
  - Resolving a node ID to its byte offset is an instant single array lookup: `offsets[node_id]`.
  - On index reopen, the offset table is already in place; no graph scan or pointer rebuilding is required. Opening also initializes a visited array sized to the configured capacity.

---

## 4. Section 3: Node Record Layout

Each node record is variable-sized, sized strictly for the highest layer `L` assigned to that node at birth (from `0` to `max_level`).

A node record consists of:
1. **Top Level** (`uint32_t`, 4 bytes): The maximum layer this node reaches.
2. **Layer 0 Connectivity Block** (`Layer0`, `4 + M0 * 4` bytes):
   * `uint32_t degree`: Number of currently connected neighbors (`0 <= degree <= M0`).
   * `uint32_t neighbors[M0]`: Array of neighbor node IDs.
3. **Upper Layer Connectivity Blocks** (`L` repetitions of `UpperLayer`, each `4 + M * 4` bytes):
   * For each layer `l` from 1 to `L`:
     - `uint32_t degree`: Number of currently connected neighbors (`0 <= degree <= M`).
     - `uint32_t neighbors[M]`: Array of neighbor node IDs.

### Memory Representation:

```
+----------------+-------------------------------+-----------------------------------+
| Node Level     | Layer 0 Block                 | Upper Layer Blocks (1 .. Level)   |
| (4 bytes)      | degree (4B) + neighbors (M0)  | For each l: degree (4B) + nbrs(M) |
+----------------+-------------------------------+-----------------------------------+
```

### Deterministic Bytes-Per-Node Formula:

```text
Bytes(L) = 4 + (4 + 4 * M0) + L * (4 + 4 * M)
           │   └───────────┘   └─────────────┘
           │    Layer 0         Upper Layers (1 to L)
           ▼
       max_level
```

* **Header (4 bytes):** `uint32_t max_level`
* **Layer 0 (4 + 4 * M0 bytes):** `uint32_t degree` + `M0` neighbor IDs
* **Each Upper Layer (4 + 4 * M bytes):** `uint32_t degree` + `M` neighbor IDs for each layer from 1 to `L`

For standard parameters (`M = 16`, `M0 = 32`):
* **Layer 0 Block:** `4 + 32 * 4` = **132 bytes**
* **Upper Layer Block:** `4 + 16 * 4` = **68 bytes**

| Node Max Level (L) | Mathematical Byte Size | Proportion of Nodes (M = 16) |
| :--- | :--- | :--- |
| **Level 0** | 4 + 132 = **136 bytes** | ~93.75% |
| **Level 1** | 136 + 68 = **204 bytes** | ~5.86% |
| **Level 2** | 136 + 2 * 68 = **272 bytes** | ~0.39% |
| **Level 3** | 136 + 3 * 68 = **340 bytes** | ~0.02% |

---

## 5. Design Decisions and Justifications

### 1. Why Variable-Sized Records Over Fixed-Sized Padding?
* **Memory Savings:** In HNSW, over 93% of nodes exist solely at Layer 0. If every node were statically padded for a maximum of 16 layers, each node would consume 4 + 132 + 15 * 68 = 1,156 bytes, producing a **1.16 GB** graph file for SIFT1M. With variable-sized records, the average node size is ~140.5 bytes, shrinking the file to **~140.5 MB** (~8x smaller).
* **Cache Locality:** A 140-byte record occupies just over two 64-byte cache lines. Traversing the graph avoids loading empty, zero-padded memory into CPU L1/L2 caches.
* **Zero Fragmentation:** The arena uses monotonic bump allocation (`current_offset += node_size`). Because nodes are append-only and node levels never change after insertion, there is 0% memory fragmentation.

### 2. Node IDs vs. Byte Offsets for Neighbor References
* Neighbors in edge lists are stored as dense **`uint32_t` IDs**, not byte offsets or memory addresses.
* **Rationale:** 
  1. Node IDs directly correspond to row indices in `VectorStore`, allowing instant vector retrieval for distance calculations.
  2. Byte offsets would couple the neighbor list to internal file positioning and require 64 bits (`uint64_t`), doubling the edge list size from 4 bytes to 8 bytes per neighbor.
  3. Raw pointers are strictly forbidden (R4) because arena resizes invalidate virtual memory addresses.

### 3. Decoupling Graph File from Vector Store
* The graph file contains connectivity data only; vector coordinates remain in `VectorStore`.
* **Cache Rationale:** Graph routing reads neighbor IDs repeatedly. Embedding 512-byte vectors (128 floats) into graph nodes would pollute cache lines during pure graph navigation. Vectors are fetched on-demand only when evaluating candidate distances.

### 4. Typed Access Discipline (Task 1.1 Alignment)
* Following the Task 1.1 architectural pattern, `MmapArena` guarantees 64-byte aligned base pointers.
* Because all header fields, degree counts, and neighbor IDs are 4-byte aligned (`uint32_t`), direct typed access via `reinterpret_cast` on aligned offsets has no alignment penalty or undefined behavior.
* In-memory access is performed through lightweight C++ view wrappers (`NodeRef` / `std::span<uint32_t>`) that hold zero heap state and are completely destroyed before any operation that could invoke `arena.resize()`.
