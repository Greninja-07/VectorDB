# VectorDB

VectorDB is an embedded C++20 vector database. It stores float32 vectors in memory-mapped files and builds a persistent HNSW graph for approximate nearest-neighbor search. Use the C++ API or CLI to create independent collections, append vectors, search by squared Euclidean distance, and reopen a database without rebuilding the graph.

Try [Folio, the semantic document search demo](demo/README.md), with local MiniLM embeddings, a FastAPI backend, and a browser interface for text, Markdown, and PDF files.

## Build and test

Use Linux or WSL on x86-64 with AVX2 and FMA, a C++20 compiler such as GCC 11 or newer, and CMake 3.15 or newer. CMake fetches GoogleTest 1.14.0 during configuration. Run these commands from the repository root.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

The [CI workflow](.github/workflows/ci.yml) runs Release and sanitizer builds on Ubuntu for pushes and pull requests. CTest includes GoogleTest, standalone memory-mapping and distance checks, CLI integration tests, and a benchmark smoke test. The SIFT recall test runs when the three files listed below are available in `data/`. Otherwise it reports a skip.

## Try the CLI

Each command opens the database separately. This example uses a fresh temporary directory and a two-dimensional collection with room for ten vectors.

```bash
db=$(mktemp -d)
./build/vector_db create "$db" points 2 10
./build/vector_db add "$db" points 1 -2
./build/vector_db add "$db" points 3 4
./build/vector_db list "$db"
./build/vector_db search "$db" points 2 10 3 3
```

The query `[3, 3]` returns the nearest IDs first. The squared distance to `[1, -2]` is `2^2 + 5^2 = 29`.

```text
id distance
1 1
0 29
```

Use `./build/vector_db --help` for command syntax. `create` defaults to 100,000 slots. `add` assigns the next ID starting at zero. Supply one finite number per dimension. `search` takes the result count `k`, then `ef_search`, then the query coordinates. A larger `ef_search` explores more candidates and usually improves recall. The engine uses at least `k` candidates.

Exit codes are `0` for success, `2` for syntax or numeric input errors, and `1` for database errors. Errors go to standard error. To permanently delete the example collection, run `./build/vector_db drop "$db" points`. This removes the entire collection directory.

## Storage and limits

- Each collection has a `vectors.vdb` file with a 64-byte header and 64-byte-aligned vector rows. Creation reserves space for the declared capacity. A separate `graph.hnsw` file records node offsets and links. See the [binary format](docs/format_spec.md) and [design notes](docs/design_notes.md).
- Collection names are single path components of 1–255 bytes. Spaces and dots are valid. The engine rejects `.` and `..`, forward and backward slashes, colons, ASCII control bytes, and DEL. Discovery skips invalid names and symlinked directories or backing files. Use a trusted database root and keep other processes from modifying its contents while it is open.
- Only squared L2 is implemented. Cosine and inner product requests raise `InvalidArgument`. The API supports sequential inserts and whole-collection deletion. Individual updates, deletes, and metadata filtering are unavailable.
- Concurrent queries can share an index after writes finish. Coordinate writes, drops, and reads during writes externally. Call `sync()` to flush both files. An interrupted insertion can leave their counts inconsistent. Opening detects that mismatch and skips the affected collection. There is no transaction log or automatic repair.

## C++ API

This example expects a fresh database path. The collection handle stays valid across queries until you drop the collection.

```cpp
#include "vectordb.hpp"
#include <iostream>

int main() {
    using namespace vectordb;
    try {
        auto db = VectorDB::open("my_database");
        auto points = db.create_collection("points", 2, DistanceMetric::L2Squared, 10);
        points->add(0, std::vector<float>{1, -2});
        points->add(1, std::vector<float>{3, 4});
        points->sync();

        auto result = points->search(std::vector<float>{3, 3}, 2, 10);
        for (const auto& match : result.matches) {
            std::cout << match.id << ' ' << match.distance << '\n';
        }
    } catch (const VectorDBException& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
```

Use `db.list_collections()` to inspect dimensions and counts, and `db.get_collection("points")` to reopen a collection. `db.drop_collection("points")` invalidates existing handles. A later search or insert through such a handle throws `CollectionDropped`. A vector with the wrong number of components throws `DimensionMismatch`.

## Benchmark search

Run the benchmark from the repository root in a Release build. Its optional directory argument defaults to `data/`.

```bash
./build/bench_hnsw data
./build/bench_distance
```

For SIFT-small, provide `siftsmall_base.fvecs`, `siftsmall_query.fvecs`, and `siftsmall_groundtruth.ivecs` in that directory. The files are local datasets excluded from Git. With any file missing, the benchmark generates 10,000 uniform random vectors and 100 queries with seed 42 and computes exact reference IDs. The original flat Recall@100 demo is available as `./build/sift_flat` with all three files in `data/`.

Both search methods use the same aligned base vectors, queries, squared L2 kernel, and top-10 ordering. The benchmark measures a single thread with in-memory vectors and a memory-mapped graph. It excludes loading, index construction, recall scoring, and output from query timings.

Each method gets one warm-up pass and five measured passes. QPS divides the number of searches by their summed duration. p50, p95, and p99 are nearest-rank latencies in microseconds. Recall@10 measures the fraction of reference neighbors returned. The five passes repeat the same queries.

### Example results

One local WSL run with GCC 11.4 in Release mode used 10,000 SIFT-small vectors, 100 queries, 128 dimensions, `M=16`, and `ef_construction=200`. The graph took 1.95 seconds to build and occupied 2.50 MiB. These measurements describe this workload and machine.

| Method | Recall@10 | QPS | Speedup | p50 (µs) | p95 (µs) | p99 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact | 100% | 1,389 | 1.0x | 688.5 | 772.9 | 1,733.5 |
| HNSW, ef=20 | 97.8% | 37,202 | 26.8x | 26.6 | 37.4 | 41.0 |
| HNSW, ef=40 | 99.7% | 17,525 | 12.6x | 49.0 | 115.6 | 259.0 |
| HNSW, ef=80 | 99.8% | 12,112 | 8.7x | 82.6 | 116.8 | 147.2 |
| HNSW, ef=120 | 100% | 9,195 | 6.6x | 107.6 | 147.1 | 248.1 |

At `ef_search=40`, the graph averaged 493 distance calculations per query versus 10,000 for exact search. The synthetic dataset reached 65.2% recall at the same setting. Tune on representative queries and repeat runs to assess latency variation.

See the [recall investigation](docs/synthetic-recall.md) for a comparison of the two datasets and a diagnostic run with the original benchmark settings.

## Sanitizers

Use a separate GCC or Clang build for AddressSanitizer and UndefinedBehaviorSanitizer. The option enables debug symbols, frame pointers, and failure on sanitizer findings.

```bash
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DVECTORDB_SANITIZERS=ON
cmake --build build-sanitize --parallel 2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 ctest --test-dir build-sanitize --output-on-failure --no-tests=error
```
