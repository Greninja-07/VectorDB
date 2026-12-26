#include "vectordb.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

constexpr auto usage = R"(Usage:
  vector_db create DB NAME DIM [CAPACITY]
  vector_db list DB
  vector_db add DB NAME VALUE...
  vector_db search DB NAME K EF_SEARCH VALUE...
  vector_db drop DB NAME
)";

uint32_t positive(std::string_view input) {
    uint32_t value = 0;
    const auto end = input.data() + input.size();
    auto [ptr, error] = std::from_chars(input.data(), end, value);
    if (error != std::errc{} || ptr != end || value == 0) {
        throw std::invalid_argument("Expected a positive 32-bit integer");
    }
    return value;
}

std::vector<float> coordinates(int argc, char** argv, int start) {
    std::vector<float> values;
    for (int i = start; i < argc; ++i) {
        std::string_view input = argv[i];
        const auto end = input.data() + input.size();
        float value;
        auto [ptr, error] = std::from_chars(input.data(), end, value);
        if (error != std::errc{} || ptr != end || !std::isfinite(value)) {
            throw std::invalid_argument("Expected a finite float");
        }
        values.push_back(value);
    }
    return values;
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (argc == 2 && command == "--help") {
        std::cout << usage;
        return 0;
    }
    const bool valid = (command == "list" && argc == 3) ||
                       (command == "create" && (argc == 5 || argc == 6)) ||
                       (command == "drop" && argc == 4) ||
                       (command == "add" && argc >= 5) ||
                       (command == "search" && argc >= 7);
    if (!valid) {
        std::cerr << usage;
        return 2;
    }

    try {
        auto db = vectordb::VectorDB::open(argv[2]);
        if (command == "list") {
            std::cout << "name dim count\n";
            for (const auto& info : db.list_collections()) {
                std::cout << info.name << ' ' << info.dim << ' ' << info.vector_count << '\n';
            }
        } else if (command == "create") {
            const auto dim = positive(argv[4]);
            if (dim > std::numeric_limits<uint32_t>::max() / sizeof(float) - 15) {
                throw std::invalid_argument("Dimension exceeds the vector stride limit");
            }
            const auto capacity = argc == 6 ? positive(argv[5]) : 100000;
            db.create_collection(argv[3], dim, vectordb::DistanceMetric::L2Squared, capacity);
            std::cout << "Created " << argv[3] << '\n';
        } else if (command == "drop") {
            db.drop_collection(argv[3]);
            std::cout << "Dropped " << argv[3] << '\n';
        } else if (command == "add") {
            auto collection = db.get_collection(argv[3]);
            const auto id = collection->vector_count();
            collection->add(id, coordinates(argc, argv, 4));
            collection->sync();
            std::cout << "id=" << id << '\n';
        } else {
            const auto k = positive(argv[4]);
            const auto ef = positive(argv[5]);
            auto result = db.get_collection(argv[3])->search(coordinates(argc, argv, 6), k, ef);
            std::cout << "id distance\n" << std::setprecision(std::numeric_limits<float>::max_digits10);
            for (const auto& match : result.matches) {
                std::cout << match.id << ' ' << match.distance << '\n';
            }
        }
        return 0;
    } catch (const std::invalid_argument& error) {
        std::cerr << error.what() << '\n';
        return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
