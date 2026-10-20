#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "hnsw_types.hpp"

namespace hnsw {

// ============================================================================
// 1. Random Level Generator (Requirement R6.1, R8)
// ============================================================================
// level = floor(-ln(U) * mL) where mL = 1.0 / ln(M).
// Guarantees U > 0.0 to prevent -infinity.
inline uint32_t generate_random_level(std::mt19937_64& rng, double m_L) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double u = dist(rng);
    while (u == 0.0) {
        u = dist(rng);
    }
    return static_cast<uint32_t>(-std::log(u) * m_L);
}

// ============================================================================
// 2. Greedy Descent (Upper Layer Routing with ef = 1)
// ============================================================================
// Descends greedily from from_layer down to to_layer finding the closest node.
template <typename DistFunc, typename GetNeighborsFunc>
uint32_t greedy_descent(
    uint32_t entry_point,
    uint32_t from_layer,
    uint32_t to_layer,
    DistFunc&& dist_fn,
    GetNeighborsFunc&& get_nbrs)
{
    uint32_t curr_node = entry_point;
    float curr_dist = dist_fn(curr_node);

    for (uint32_t lc = from_layer; lc > to_layer; --lc) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (uint32_t nbr : get_nbrs(curr_node, lc)) {
                float d = dist_fn(nbr);
                if (d < curr_dist) {
                    curr_dist = d;
                    curr_node = nbr;
                    changed = true;
                }
            }
        }
    }
    return curr_node;
}

// ============================================================================
// 3. Search-Layer (Algorithm 2: Beam Search)
// ============================================================================
// Maintains Min-Heap C of unexplored nodes and bounded Max-Heap W of best ef results.
template <typename DistFunc, typename GetNeighborsFunc>
MaxCandidateHeap search_layer(
    std::span<const uint32_t> enter_points,
    size_t ef,
    uint32_t layer,
    VisitedTracker& visited,
    DistFunc&& dist_fn,
    GetNeighborsFunc&& get_nbrs)
{
    visited.next_query();

    MinCandidateHeap C;
    MaxCandidateHeap W;

    for (uint32_t ep : enter_points) {
        if (ep == INVALID_ID) continue;
        visited.mark(ep);
        float d = dist_fn(ep);
        C.push(Candidate{d, ep});
        W.push(Candidate{d, ep});
    }

    while (!C.empty()) {
        Candidate curr = C.top();
        C.pop();

        Candidate furthest = W.top();
        if (curr.distance > furthest.distance) {
            break;
        }

        for (uint32_t nbr : get_nbrs(curr.id, layer)) {
            if (!visited.is_visited(nbr)) {
                visited.mark(nbr);

                float d = dist_fn(nbr);
                furthest = W.top();

                if (d < furthest.distance || W.size() < ef) {
                    C.push(Candidate{d, nbr});
                    W.push(Candidate{d, nbr});

                    if (W.size() > ef) {
                        W.pop();
                    }
                }
            }
        }
    }

    return W;
}

// ============================================================================
// 4. Neighbor Selection Heuristic (Algorithm 4)
// ============================================================================
// Selects up to M neighbors ensuring directional diversity.
template <typename DistBetweenNodesFunc>
std::vector<uint32_t> select_neighbors_heuristic(
    uint32_t base_node_id,
    std::vector<Candidate>& candidate_list,
    size_t M,
    DistBetweenNodesFunc&& dist_between)
{
    // Sort candidates closest first
    std::sort(candidate_list.begin(), candidate_list.end());

    std::vector<uint32_t> result;
    result.reserve(M);

    for (const auto& e : candidate_list) {
        if (result.size() >= M) {
            break;
        }
        if (e.id == base_node_id) {
            continue;
        }

        bool keep = true;
        for (uint32_t selected_id : result) {
            float dist_to_selected = dist_between(e.id, selected_id);
            // If candidate is closer to an already-selected neighbor than to base node, discard it
            if (dist_to_selected < e.distance) {
                keep = false;
                break;
            }
        }

        if (keep) {
            result.push_back(e.id);
        }
    }

    return result;
}

} // namespace hnsw
