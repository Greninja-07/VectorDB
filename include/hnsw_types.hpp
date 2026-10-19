#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <queue>
#include <span>
#include <vector>

namespace hnsw {

inline constexpr uint32_t INVALID_ID = UINT32_MAX;

struct Candidate {
    float distance{0.0f};
    uint32_t id{INVALID_ID};

    // Tie-break on ID for deterministic heap ordering (Requirement R8)
    bool operator<(const Candidate& other) const noexcept {
        if (distance != other.distance) {
            return distance < other.distance;
        }
        return id < other.id;
    }

    bool operator>(const Candidate& other) const noexcept {
        if (distance != other.distance) {
            return distance > other.distance;
        }
        return id > other.id;
    }
};

using MinCandidateHeap = std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>>;
using MaxCandidateHeap = std::priority_queue<Candidate, std::vector<Candidate>, std::less<Candidate>>;

class VisitedTracker {
private:
    std::vector<uint32_t> tags_;
    uint32_t current_version_{0};

public:
    VisitedTracker() = default;

    explicit VisitedTracker(size_t max_elements)
        : tags_(max_elements, 0), current_version_(0) {}

    void resize(size_t max_elements) {
        tags_.resize(max_elements, 0);
    }

    void next_query() noexcept {
        ++current_version_;
        if (current_version_ == 0) {
            std::fill(tags_.begin(), tags_.end(), 0);
            current_version_ = 1;
        }
    }

    bool is_visited(uint32_t id) const noexcept {
        assert(id < tags_.size());
        return tags_[id] == current_version_;
    }

    void mark(uint32_t id) noexcept {
        assert(id < tags_.size());
        tags_[id] = current_version_;
    }

    size_t capacity() const noexcept {
        return tags_.size();
    }
};

class NeighborRange {
public:
    using iterator = const uint32_t*;
    using const_iterator = const uint32_t*;

    NeighborRange() = default;

    NeighborRange(const uint32_t* begin, const uint32_t* end) noexcept
        : begin_(begin), end_(end) {
        assert(begin <= end);
    }

    iterator begin() const noexcept { return begin_; }
    iterator end() const noexcept { return end_; }

    size_t size() const noexcept {
        return static_cast<size_t>(end_ - begin_);
    }

    bool empty() const noexcept {
        return begin_ == end_;
    }

    uint32_t operator[](size_t index) const noexcept {
        assert(begin_ + index < end_);
        return begin_[index];
    }

private:
    const uint32_t* begin_{nullptr};
    const uint32_t* end_{nullptr};
};

static_assert(std::forward_iterator<NeighborRange::iterator>,
              "NeighborRange::iterator must satisfy std::forward_iterator");

struct SearchResult {
    std::vector<Candidate> matches;
    size_t distance_computations{0};
};

} // namespace hnsw
