#include "vectordb.hpp"

#include <filesystem>
#include <iostream>
#include <system_error>

namespace vectordb {

VectorDB::VectorDB(std::string db_path) : db_path_(std::move(db_path)) {}

VectorDB::~VectorDB() {
    close();
}

VectorDB VectorDB::open(const std::string& path) {
    if (path.empty()) {
        throw InvalidArgument("Database path cannot be empty");
    }

    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    if (ec) {
        throw StorageError("Failed to create or access database directory: " + path + " (" + ec.message() + ")");
    }

    VectorDB db(path);

    // Directory-based discovery: scan subdirectories for collections
    for (const auto& entry : std::filesystem::directory_iterator(path, ec)) {
        if (std::filesystem::is_directory(entry.symlink_status())) {
            std::string name = entry.path().filename().string();
            if (!Collection::valid_name(name)) continue;
            try {
                auto coll = Collection::open(entry.path().string(), name);
                db.collections_[name] = coll;
            } catch (const CorruptFile& ex) {
                std::cerr << "[VectorDB Warning] Skipping corrupted collection '" << name
                          << "' in " << path << ": " << ex.what() << "\n";
            } catch (const StorageError& ex) {
                std::cerr << "[VectorDB Warning] Skipping inaccessible collection '" << name
                          << "' in " << path << ": " << ex.what() << "\n";
            }
        }
    }

    return db;
}

std::shared_ptr<Collection> VectorDB::create_collection(
    const std::string& name,
    uint32_t dim,
    DistanceMetric metric,
    uint32_t max_vectors,
    uint32_t M,
    uint32_t ef_construction,
    uint64_t seed)
{
    Collection::validate_name(name);
    if (collections_.find(name) != collections_.end()) {
        throw CollectionAlreadyExists(name);
    }

    std::string coll_dir = db_path_ + "/" + name;
    if (std::filesystem::exists(coll_dir)) {
        throw CollectionAlreadyExists(name);
    }

    auto coll = Collection::create(coll_dir, name, dim, metric, max_vectors, M, ef_construction, seed);
    collections_[name] = coll;
    return coll;
}

std::shared_ptr<Collection> VectorDB::get_collection(const std::string& name) {
    Collection::validate_name(name);
    auto it = collections_.find(name);
    if (it == collections_.end()) {
        throw CollectionNotFound(name);
    }
    return it->second;
}

bool VectorDB::has_collection(const std::string& name) const noexcept {
    return Collection::valid_name(name) && collections_.find(name) != collections_.end();
}

std::vector<CollectionInfo> VectorDB::list_collections() const {
    std::vector<CollectionInfo> result;
    result.reserve(collections_.size());
    for (const auto& [_, coll] : collections_) {
        if (!coll->is_dropped()) {
            result.push_back(coll->info());
        }
    }
    return result;
}

void VectorDB::drop_collection(const std::string& name) {
    Collection::validate_name(name);
    auto it = collections_.find(name);
    if (it == collections_.end()) {
        throw CollectionNotFound(name);
    }

    auto coll = it->second;
    collections_.erase(it);

    coll->mark_dropped();
    // Explicitly unmap and delete files immediately
    coll->index_.reset();
    coll->vectors_.reset();

    std::error_code ec;
    std::filesystem::remove_all(coll->dir_path(), ec);
    if (ec) {
        throw StorageError("Failed to delete collection files for: " + name + " (" + ec.message() + ")");
    }
}

void VectorDB::close() {
    for (auto& [_, coll] : collections_) {
        if (!coll->is_dropped()) {
            try {
                coll->sync();
            } catch (...) {
                // Ignore sync errors during teardown
            }
        }
    }
    collections_.clear();
}

} // namespace vectordb
