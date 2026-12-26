#include "vectordb.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

constexpr uint32_t dimension = 384;
constexpr uint32_t capacity = 10000;

uint32_t number(std::string_view text) {
    uint32_t value{};
    auto end = text.data() + text.size();
    auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end || value > capacity) {
        throw std::invalid_argument("Invalid count");
    }
    return value;
}

std::vector<float> read_vectors(uint32_t count) {
    std::vector<float> rows(count * dimension);
    if (!std::cin.read(reinterpret_cast<char*>(rows.data()), rows.size() * sizeof(float)) ||
        std::cin.peek() != EOF) {
        throw std::invalid_argument("Expected exactly count × 384 float32 values");
    }
    for (float value : rows) {
        if (!std::isfinite(value)) throw std::invalid_argument("Non-finite coordinate");
    }
    return rows;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) throw std::invalid_argument("Expected directory and command");
        const std::string_view command = argv[2];
        auto db = vectordb::VectorDB::open(argv[1]);
        if (command == "create" && argc == 3) {
            db.create_collection("chunks", dimension, vectordb::DistanceMetric::L2Squared, capacity);
            std::cout << "0\n";
            return 0;
        }
        auto collection = db.get_collection("chunks");
        const auto count = collection->vector_count();
        if (collection->dim() != dimension) throw std::runtime_error("Unexpected index dimension");
        if (command == "count" && argc == 3) {
            std::cout << count << '\n';
        } else if (command == "append" && argc == 5) {
            const auto size = number(argv[4]);
            if (number(argv[3]) != count || !size || size > capacity - count) {
                throw std::invalid_argument("Unexpected starting ID or insufficient capacity");
            }
            const auto rows = read_vectors(size);
            for (uint32_t i = 0; i < size; ++i) {
                collection->add(count + i, std::span(rows).subspan(i * dimension, dimension));
            }
            collection->sync();
            std::cout << collection->vector_count() << '\n';
        } else if (command == "search" && argc == 4) {
            const auto k = number(argv[3]);
            if (!k) throw std::invalid_argument("k must be positive");
            const auto query = read_vectors(1);
            const auto start = std::chrono::steady_clock::now();
            const auto result = collection->search(query, k, 64);
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start);
            std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
                      << "{\"retrieval_ms\":" << elapsed.count()
                      << ",\"comparisons\":" << result.distance_computations << ",\"matches\":[";
            bool first = true;
            for (const auto& match : result.matches) {
                if (!first) std::cout << ',';
                std::cout << '[' << match.id << ',' << match.distance << ']';
                first = false;
            }
            std::cout << "]}\n";
        } else {
            throw std::invalid_argument("Unknown command or argument count");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
