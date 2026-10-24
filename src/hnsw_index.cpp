#include "hnsw_index.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#include "errors.hpp"

namespace hnsw {

HnswIndex::HnswIndex(MmapArena arena, VectorProvider vector_provider, bool read_only)
    : arena_(std::move(arena)), get_vector_(std::move(vector_provider)), read_only_(read_only) {
    init_pointers();
    m_L_ = 1.0 / std::log(static_cast<double>(header_->M));
    rng_.seed(header_->seed);
    visited_.resize(header_->max_elements);
}

void HnswIndex::init_pointers() {
    header_ = reinterpret_cast<HnswHeader*>(arena_.data());
    offset_table_ = reinterpret_cast<uint64_t*>(arena_.data() + sizeof(HnswHeader));

    size_t table_bytes = sizeof(HnswHeader) + sizeof(uint64_t) * header_->max_elements;
    size_t table_end = MmapArena::align_up(table_bytes, 64);

    if (header_->node_count == 0) {
        next_node_offset_ = table_end;
    } else {
        uint32_t last_id = header_->node_count - 1;
        uint64_t last_off = offset_table_[last_id];
        NodeView last_view(arena_.data() + last_off, header_->M, header_->M0);
        size_t last_size = compute_node_size(last_view.max_level(), header_->M, header_->M0);
        next_node_offset_ = last_off + last_size;
    }
}

HnswIndex HnswIndex::create(
    const std::string& path,
    uint32_t dim,
    uint32_t max_elements,
    VectorProvider vector_provider,
    uint32_t M,
    uint32_t ef_construction,
    uint64_t seed)
{
    if (dim == 0) {
        throw vectordb::InvalidArgument("HNSW dimension must be greater than 0");
    }
    if (max_elements == 0) {
        throw vectordb::InvalidArgument("HNSW max_elements must be greater than 0");
    }
    if (M < 2) {
        throw vectordb::InvalidArgument("HNSW M must be at least 2");
    }
    if (!vector_provider) {
        throw vectordb::InvalidArgument("HNSW vector_provider cannot be null");
    }

    size_t table_bytes = sizeof(HnswHeader) + sizeof(uint64_t) * max_elements;
    size_t initial_bytes = MmapArena::align_up(table_bytes, 4096);

    MmapArena arena(path, initial_bytes, false);
    std::memset(arena.data(), 0, initial_bytes);

    HnswHeader* hdr = reinterpret_cast<HnswHeader*>(arena.data());
    hdr->magic = HNSW_MAGIC;
    hdr->version = HNSW_VERSION;
    hdr->dim = dim;
    hdr->element_type = 0;
    hdr->metric = 0;
    hdr->M = M;
    hdr->M0 = 2 * M;
    hdr->ef_construction = ef_construction;
    hdr->seed = seed;
    hdr->node_count = 0;
    hdr->max_level = 0;
    hdr->entry_point = INVALID_ID;
    hdr->max_elements = max_elements;

    arena.sync();
    return HnswIndex(std::move(arena), std::move(vector_provider), /*read_only=*/false);
}

HnswIndex HnswIndex::load(
    const std::string& path,
    VectorProvider vector_provider,
    bool read_only)
{
    if (!vector_provider) {
        throw vectordb::InvalidArgument("HNSW vector_provider cannot be null");
    }

    size_t initial_cap = 0;
    if (!read_only) {
        std::error_code ec;
        uintmax_t sz = std::filesystem::file_size(path, ec);
        if (ec) {
            throw vectordb::StorageError("Failed to load HNSW index: file does not exist or cannot be accessed");
        }
        if (sz == 0) {
            throw vectordb::StorageError("Failed to load HNSW index: file is empty");
        }
        initial_cap = static_cast<size_t>(sz);
    }

    MmapArena arena(path, initial_cap, read_only);

    if (arena.capacity() < sizeof(HnswHeader)) {
        throw vectordb::CorruptFile("Corrupted HNSW file: size smaller than HnswHeader");
    }

    const HnswHeader* hdr = reinterpret_cast<const HnswHeader*>(arena.data());

    if (hdr->magic != HNSW_MAGIC) {
        throw vectordb::CorruptFile("Invalid HNSW file magic");
    }
    if (hdr->version != HNSW_VERSION) {
        throw vectordb::CorruptFile("Unsupported HNSW format version");
    }
    if (hdr->dim == 0) {
        throw vectordb::CorruptFile("Invalid HNSW file: dimension is 0");
    }
    if (hdr->max_elements == 0) {
        throw vectordb::CorruptFile("Invalid HNSW file: max_elements is 0");
    }
    if (hdr->M < 2) {
        throw vectordb::CorruptFile("Invalid HNSW file: M is less than 2");
    }
    if (hdr->M0 == 0) {
        throw vectordb::CorruptFile("Invalid HNSW file: M0 is 0");
    }

    size_t table_bytes = sizeof(HnswHeader) + sizeof(uint64_t) * static_cast<size_t>(hdr->max_elements);
    if (arena.capacity() < table_bytes) {
        throw vectordb::CorruptFile("Corrupted HNSW file: size smaller than header + offset table");
    }

    if (hdr->node_count > hdr->max_elements) {
        throw vectordb::CorruptFile("Corrupted HNSW file: node_count exceeds max_elements");
    }

    if (hdr->node_count > 0) {
        if (hdr->entry_point >= hdr->node_count) {
            throw vectordb::CorruptFile("Corrupted HNSW file: entry_point out of range");
        }

        size_t table_end = MmapArena::align_up(table_bytes, 64);
        const uint64_t* offsets = reinterpret_cast<const uint64_t*>(arena.data() + sizeof(HnswHeader));
        uint32_t last_id = hdr->node_count - 1;
        uint64_t last_off = offsets[last_id];

        if (last_off < table_end) {
            throw vectordb::CorruptFile("Corrupted HNSW file: last node offset is before offset table end");
        }
        if (last_off > arena.capacity() - sizeof(uint32_t)) {
            throw vectordb::CorruptFile("Corrupted HNSW file: last node offset extends past file bounds");
        }

        NodeView last_view(const_cast<char*>(arena.data()) + last_off, hdr->M, hdr->M0);
        size_t last_size = compute_node_size(last_view.max_level(), hdr->M, hdr->M0);
        if (last_size > arena.capacity() - last_off) {
            throw vectordb::CorruptFile("Corrupted HNSW file: last node record extends past file bounds");
        }
    }

    return HnswIndex(std::move(arena), std::move(vector_provider), read_only);
}

NodeView HnswIndex::get_node_view(uint32_t node_id) const {
    assert(node_id < header_->node_count);
    uint64_t offset = offset_table_[node_id];
    return NodeView(const_cast<char*>(arena_.data()) + offset, header_->M, header_->M0);
}

void HnswIndex::ensure_capacity(size_t needed_bytes) {
    if (next_node_offset_ + needed_bytes > arena_.capacity()) {
        size_t new_cap = std::max(arena_.capacity() * 2, next_node_offset_ + needed_bytes);
        new_cap = MmapArena::align_up(new_cap, 4096);
        arena_.resize(new_cap);
        init_pointers();
    }
}

void HnswIndex::re_prune_node(uint32_t node_id, uint32_t layer, uint32_t extra_id) {
    NodeView node = get_node_view(node_id);
    uint32_t target_M = (layer == 0) ? header_->M0 : header_->M;

    auto dist_between = [&](uint32_t a, uint32_t b) -> float {
        return DistanceEngine::l2_squared(get_vector_(a), get_vector_(b), header_->dim);
    };

    std::vector<Candidate> candidates;
    candidates.reserve(node.degree(layer) + 1);

    for (uint32_t existing : node.neighbors(layer)) {
        candidates.push_back(Candidate{dist_between(node_id, existing), existing});
    }
    candidates.push_back(Candidate{dist_between(node_id, extra_id), extra_id});

    std::vector<uint32_t> pruned = select_neighbors_heuristic(
        node_id,
        candidates,
        target_M,
        dist_between
    );

    node.set_neighbors(layer, pruned);
}

void HnswIndex::add(uint32_t node_id) {
    if (read_only_) {
        throw vectordb::IndexError("Cannot add vectors to a read-only HNSW index");
    }
    if (node_id != header_->node_count) {
        throw vectordb::IndexError("Nodes must be inserted in dense sequential order (node_id != node_count)");
    }
    if (node_id >= header_->max_elements) {
        throw vectordb::IndexError("node_id exceeds index max_elements capacity");
    }

    uint32_t node_level = generate_random_level(rng_, m_L_);
    size_t node_size = compute_node_size(node_level, header_->M, header_->M0);

    ensure_capacity(node_size);

    offset_table_[node_id] = next_node_offset_;
    uint8_t* node_bytes = reinterpret_cast<uint8_t*>(arena_.data()) + next_node_offset_;
    std::memset(node_bytes, 0, node_size);

    NodeView new_view(node_bytes, header_->M, header_->M0);
    new_view.set_max_level(node_level);
    next_node_offset_ += node_size;

    if (header_->node_count == 0) {
        header_->entry_point = node_id;
        header_->max_level = node_level;
        header_->node_count = 1;
        return;
    }

    const float* new_vec = get_vector_(node_id);

    auto dist_to_new = [&](uint32_t id) -> float {
        return DistanceEngine::l2_squared(new_vec, get_vector_(id), header_->dim);
    };

    auto dist_between = [&](uint32_t a, uint32_t b) -> float {
        return DistanceEngine::l2_squared(get_vector_(a), get_vector_(b), header_->dim);
    };

    auto get_nbrs = [&](uint32_t id, uint32_t layer) -> NeighborRange {
        return get_node_view(id).neighbors_range(layer);
    };

    uint32_t curr_ep = header_->entry_point;
    int curr_max_level = static_cast<int>(header_->max_level);

    if (curr_max_level > static_cast<int>(node_level)) {
        curr_ep = greedy_descent(curr_ep, curr_max_level, node_level, dist_to_new, get_nbrs);
    }

    for (int lc = std::min(curr_max_level, static_cast<int>(node_level)); lc >= 0; --lc) {
        uint32_t layer = static_cast<uint32_t>(lc);

        MaxCandidateHeap W = search_layer(
            std::span(&curr_ep, 1),
            header_->ef_construction,
            layer,
            visited_,
            dist_to_new,
            get_nbrs
        );

        std::vector<Candidate> candidate_list;
        candidate_list.reserve(W.size());
        while (!W.empty()) {
            candidate_list.push_back(W.top());
            W.pop();
        }

        uint32_t target_M = (layer == 0) ? header_->M0 : header_->M;
        std::vector<uint32_t> chosen = select_neighbors_heuristic(
            node_id,
            candidate_list,
            target_M,
            dist_between
        );

        for (uint32_t nbr : chosen) {
            new_view.add_neighbor(layer, nbr);
        }

        for (uint32_t nbr : chosen) {
            NodeView nbr_view = get_node_view(nbr);
            if (!nbr_view.add_neighbor(layer, node_id)) {
                re_prune_node(nbr, layer, node_id);
            }
        }

        if (!candidate_list.empty()) {
            auto best_it = std::min_element(candidate_list.begin(), candidate_list.end());
            curr_ep = best_it->id;
        }
    }

    if (node_level > header_->max_level) {
        header_->max_level = node_level;
        header_->entry_point = node_id;
    }

    header_->node_count++;
}

SearchResult HnswIndex::search(const float* query_vec, size_t k, size_t ef_search) const {
    if (header_->node_count == 0 || header_->entry_point == INVALID_ID) {
        return SearchResult{};
    }

    // Ensure 64-byte alignment for query vector
    alignas(DistanceEngine::kAssumedAlignment) float aligned_scratch[1024];
    std::unique_ptr<float[]> dynamic_scratch;
    const float* q_ptr = query_vec;

    if (reinterpret_cast<uintptr_t>(query_vec) % DistanceEngine::kAssumedAlignment != 0) {
        if (header_->dim <= 1024) {
            std::memcpy(aligned_scratch, query_vec, header_->dim * sizeof(float));
            q_ptr = aligned_scratch;
        } else {
            dynamic_scratch = std::make_unique<float[]>(header_->dim + 16);
            uintptr_t addr = reinterpret_cast<uintptr_t>(dynamic_scratch.get());
            size_t offset = (DistanceEngine::kAssumedAlignment - (addr % DistanceEngine::kAssumedAlignment)) % DistanceEngine::kAssumedAlignment;
            float* aligned_ptr = reinterpret_cast<float*>(addr + offset);
            std::memcpy(aligned_ptr, query_vec, header_->dim * sizeof(float));
            q_ptr = aligned_ptr;
        }
    }

    size_t dist_comps = 0;

    auto dist_to_q = [&](uint32_t id) -> float {
        dist_comps++;
        return DistanceEngine::l2_squared(q_ptr, get_vector_(id), header_->dim);
    };

    auto get_nbrs = [&](uint32_t id, uint32_t layer) -> NeighborRange {
        return get_node_view(id).neighbors_range(layer);
    };

    uint32_t curr_ep = header_->entry_point;

    if (header_->max_level > 0) {
        curr_ep = greedy_descent(curr_ep, header_->max_level, 0, dist_to_q, get_nbrs);
    }

    // Thread-local VisitedTracker to ensure search() is thread-safe for concurrent readers
    thread_local VisitedTracker tls_visited;
    if (tls_visited.capacity() < header_->max_elements) {
        tls_visited.resize(header_->max_elements);
    }

    size_t ef = std::max(ef_search, k);
    MaxCandidateHeap W = search_layer(
        std::span(&curr_ep, 1),
        ef,
        0,
        tls_visited,
        dist_to_q,
        get_nbrs
    );

    while (W.size() > k) {
        W.pop();
    }

    std::vector<Candidate> matches;
    matches.reserve(W.size());
    while (!W.empty()) {
        matches.push_back(W.top());
        W.pop();
    }
    std::reverse(matches.begin(), matches.end());

    return SearchResult{matches, dist_comps};
}

NeighborRange HnswIndex::neighbors(uint32_t node_id, uint32_t layer) const {
    NodeView view = get_node_view(node_id);
    if (layer > view.max_level()) {
        return NeighborRange();
    }
    return view.neighbors_range(layer);
}

const HnswHeader& HnswIndex::header() const noexcept {
    return *header_;
}

void HnswIndex::sync() {
    arena_.sync();
}

} // namespace hnsw
