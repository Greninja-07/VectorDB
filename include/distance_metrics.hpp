#pragma once

#include <cstdint>
#include <string>

#include "distance_engine.hpp"
#include "errors.hpp"

namespace vectordb {

// ============================================================================
// Distance Metric Abstraction
// ============================================================================
// Provides runtime dispatch from a DistanceMetric enum value to a concrete
// function pointer.  The function pointer is stored once per collection and
// invoked directly — no virtual call, no std::variant, no branch on every
// distance computation.
//
// Only L2Squared is implemented.  Cosine and InnerProduct are declared in the
// enum (so headers/files can record them) but throw InvalidArgument if the
// caller tries to obtain a function pointer for them.
// ============================================================================

enum class DistanceMetric : uint32_t {
    L2Squared    = 0,
    Cosine       = 1,
    InnerProduct = 2,
};

// A raw function pointer to a distance kernel.
// Matches the signature of DistanceEngine::l2_squared.
using DistanceFn = float(*)(const float*, const float*, size_t) noexcept;

// Returns the concrete distance function for the given metric.
// Throws InvalidArgument for unimplemented or unknown metrics.
inline DistanceFn get_distance_fn(DistanceMetric metric) {
    switch (metric) {
        case DistanceMetric::L2Squared:
            return DistanceEngine::l2_squared;
        case DistanceMetric::Cosine:
            throw InvalidArgument("Cosine distance metric is not yet implemented");
        case DistanceMetric::InnerProduct:
            throw InvalidArgument("Inner product distance metric is not yet implemented");
    }
    throw InvalidArgument("Unknown distance metric: " +
                          std::to_string(static_cast<uint32_t>(metric)));
}

// Parses a human-readable metric name into a DistanceMetric enum.
// Accepted names (case-insensitive matching on common variants):
//   "l2", "L2", "l2_squared", "L2Squared"
//   "cosine", "Cosine"
//   "ip", "IP", "inner_product", "InnerProduct"
inline DistanceMetric parse_metric(const std::string& name) {
    if (name == "l2" || name == "L2" ||
        name == "l2_squared" || name == "L2Squared") {
        return DistanceMetric::L2Squared;
    }
    if (name == "cosine" || name == "Cosine") {
        return DistanceMetric::Cosine;
    }
    if (name == "ip" || name == "IP" ||
        name == "inner_product" || name == "InnerProduct") {
        return DistanceMetric::InnerProduct;
    }
    throw InvalidArgument("Unknown distance metric name: " + name);
}

// Returns a stable, human-readable string for a DistanceMetric value.
inline const char* metric_to_string(DistanceMetric m) {
    switch (m) {
        case DistanceMetric::L2Squared:    return "L2Squared";
        case DistanceMetric::Cosine:       return "Cosine";
        case DistanceMetric::InnerProduct: return "InnerProduct";
    }
    return "Unknown";
}

} // namespace vectordb
