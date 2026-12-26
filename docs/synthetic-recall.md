# Why synthetic Recall@10 was 65.2%

At the original `ef_search=40`, HNSW returned 652 of the 1,000 exact top-ten IDs on the synthetic workload. It returned 997 on SIFT-small. The synthetic vectors are independent uniform samples in 128 dimensions. Their distances are concentrated, so the graph gives the search fewer clear directions toward the closest points. A small distance error can change several IDs in the top ten.

## Reproduce the comparison

Build the Release benchmark as described in the [README](../README.md). Run the commands from the repository root. The first uses a fresh empty directory to trigger the built-in generator. The second requires the three SIFT-small files in `data/`.

```bash
empty=$(mktemp -d)
./build/bench_hnsw "$empty" --diagnose
rmdir "$empty"
./build/bench_hnsw data --diagnose
```

Both runs use 10,000 base vectors, 100 queries, 128 dimensions, squared L2, k=10, M=16, ef_construction=200, and graph seed 42. The synthetic generator uses MT19937 with seed 42 and independent uniform coordinates in [-1, 1]. The diagnostic pass runs **after** the original timing sweep and does one fresh exact scan and one HNSW query per input at ef=40. It uses no stored ground-truth IDs. The benchmark still uses the supplied SIFT IDs and the exact synthetic reference as before.

## Measurements

These are results from GCC 11.4 under WSL. The five timed passes repeat the same 100 queries. The diagnostics count each query once.

| Metric at ef=40 | Synthetic | SIFT-small |
| --- | ---: | ---: |
| Exact top-ten IDs recovered | 652/1,000 | 997/1,000 |
| Exact first neighbor present | 71/100 | 99/100 |
| All ten IDs recovered | 4/100 | 98/100 |
| Mean distance coefficient of variation | 0.0967 | 0.3497 |
| Mean exact tenth distance / mean distance | 0.7131 | 0.2524 |
| Mean relative gap between first and tenth | 8.74% | 42.89% |
| Mean relative error of returned tenth distance | 1.81% | 0.04% |
| Mean layer-zero degree | 28.67 | 16.82 |
| Mean distance calculations per query | 1,245.4 | 493.3 |

All distances are squared L2. For each query, the coefficient of variation is the population standard deviation of distances to all base vectors divided by their mean. The gap is `(exact10 - exact1) / exact10`. The error is `returned10 / exact10 - 1`. Each ratio is averaged across queries.

The synthetic tenth neighbor is about 71% as far away as an average point. On SIFT it is only 25%. The first ten synthetic neighbors also occupy a narrower distance range. A candidate just outside the true top ten can be nearly as close as a missing neighbor, but Recall@10 awards it zero credit. The independent scan reproduced the original result, including the misses. The graph has many links on this workload, so low average degree alone is an unlikely explanation.

The [search implementation](../include/hnsw_algorithms.hpp) descends greedily through upper layers, then keeps a limited set of candidates at layer zero. It stops when the next candidate is farther away than the current worst retained result. On uniform data, reaching a good point gives less information about where to look next. The observed distance distributions and the original sweep support this explanation. They do not isolate every contribution from graph construction or rule out implementation defects.

## What to try next

- Keep the original run as the baseline. The existing sweep already shows the cost of more exploration. At ef=200 synthetic recall reached 96.5% with about 3,965 distance calculations, and at ef=400 it reached 99.4% with about 5,897.
- Compare graph construction variants at fixed query settings. Test whether keeping more diverse links or carrying more entry candidates between layers helps. Report build time, graph size, recall, and tail latency for each variant.
- Check reachability, in-degree skew, and the paths taken on missed queries. Repeat on held-out seeds and real document embeddings. Report each workload separately because the synthetic result says little about the quality of a language model.
- For small collections or strict completeness requirements, measure the cost of exact search. Reranking only the returned candidates cannot recover IDs that the graph never visited.
