#include "mmaparena.hpp"

#include <iostream>
#include <fstream>
#include <filesystem>
#include <string>
#include <cstring>
#include <cassert>
#include <type_traits>

namespace fs = std::filesystem;

// Helper to print transparent steps
void print_pass(const std::string& msg) {
    std::cout << "    [PASS] " << msg << "\n";
}

// Independent "Referee" function to read raw bytes from the physical disk using std::ifstream
std::string read_disk_directly(const std::string& filepath, size_t bytes_to_read) {
    // Open file in binary mode just like VectorStoreIO does[cite: 7]
    std::ifstream disk_file(filepath, std::ios::binary); 
    if (!disk_file) return "";
    
    std::string buffer(bytes_to_read, '\0');
    // Read directly into the buffer[cite: 7]
    disk_file.read(reinterpret_cast<char*>(buffer.data()), bytes_to_read);
    return buffer;
}

int main() {
    std::cout << "\n======================================================\n";
    std::cout << "  MmapArena End-to-End Lifecycle Test Suite\n";
    std::cout << "======================================================\n\n";

    const std::string TEST_FILE = "integration_test_data.bin";
    const size_t ARENA_SIZE = 4096;
    const std::string INITIAL_PAYLOAD = "PRE_EXISTING_DISK_DATA_123";
    
    // Clean up any old test runs
    if (fs::exists(TEST_FILE)) fs::remove(TEST_FILE);

    try {
        std::cout << "--- PHASE 1: Independent Environment Setup ---\n";
        {
            std::ofstream setup_file(TEST_FILE, std::ios::binary);
            setup_file.write(INITIAL_PAYLOAD.c_str(), INITIAL_PAYLOAD.size());
            // Pad the rest of the file with null bytes to reach 4096 capacity
            std::string padding(ARENA_SIZE - INITIAL_PAYLOAD.size(), '\0');
            setup_file.write(padding.c_str(), padding.size());
        }
        print_pass("Created pre-existing file: '" + TEST_FILE + "' with size " + std::to_string(ARENA_SIZE));


        std::cout << "\n--- PHASE 2: Class Trait Verification ---\n";
        if constexpr (!std::is_copy_constructible_v<MmapArena>) {
            print_pass("Copy constructor is safely disabled");
        } else { throw std::runtime_error("Copy constructor is NOT disabled!"); }

        if constexpr (std::is_move_constructible_v<MmapArena>) {
            print_pass("Move constructor is enabled");
        } else { throw std::runtime_error("Move constructor is disabled!"); }


        std::cout << "\n--- PHASE 3: Pre-Existing File Loading & Cross-Verification ---\n";
        // Create the arena dynamically so we can control its scope and move it
        MmapArena* original_arena = new MmapArena(TEST_FILE, ARENA_SIZE, false);
        print_pass("MmapArena successfully opened the pre-existing file");

        // Verify data in memory against data physically on disk
        std::string memory_view(original_arena->data(), INITIAL_PAYLOAD.size());
        std::string disk_view = read_disk_directly(TEST_FILE, INITIAL_PAYLOAD.size());
        
        if (memory_view == INITIAL_PAYLOAD && disk_view == memory_view) {
            print_pass("Data verification: MmapArena memory exactly matches physical disk contents (" + memory_view + ")");
        } else { throw std::runtime_error("Data mismatch between memory and disk!"); }


        std::cout << "\n--- PHASE 4: Move Semantics Validation ---\n";
        // Move the arena into a new object
        MmapArena moved_arena(std::move(*original_arena));
        
        if (original_arena->data() == nullptr && original_arena->capacity() == 0) {
            print_pass("Old arena resources successfully nullified after move");
        } else { throw std::runtime_error("Old arena still holds dangling resources!"); }
        
        // Delete the old arena object to prove its destructor doesn't ruin the new one
        delete original_arena; 
        print_pass("Old arena destroyed. File should remain mapped in the new arena.");

        std::string moved_memory_view(moved_arena.data(), INITIAL_PAYLOAD.size());
        if (moved_memory_view == INITIAL_PAYLOAD) {
            print_pass("New arena successfully retained the data mapping");
        } else { throw std::runtime_error("New arena lost the mapping!"); }


        std::cout << "\n--- PHASE 5: Write and Sync Verification ---\n";
        const std::string NEW_PAYLOAD = "NEW_DATA_WRITTEN_IN_MEMORY";
        
        // Write to memory
        std::memcpy(moved_arena.data(), NEW_PAYLOAD.c_str(), NEW_PAYLOAD.size());
        print_pass("Wrote new data to memory mapping");

        // Sync to disk
        moved_arena.sync();
        print_pass("Sync() called");

        // Read physical disk independently again to verify sync worked
        std::string updated_disk_view = read_disk_directly(TEST_FILE, NEW_PAYLOAD.size());
        if (updated_disk_view == NEW_PAYLOAD) {
            print_pass("Cross-verification: Disk successfully received the synced data (" + updated_disk_view + ")");
        } else { throw std::runtime_error("Disk does not match memory after sync!"); }

    } 
    catch (const std::exception& e) {
        std::cerr << "\n[CRITICAL ERROR] Test suite failed: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\n--- PHASE 6: Destructor & Teardown ---\n";
    // At this point, moved_arena goes out of scope, triggering munmap and close[cite: 8]
    
    if (fs::exists(TEST_FILE) && fs::file_size(TEST_FILE) == ARENA_SIZE) {
        print_pass("Destructor completed safely: File still exists on disk with correct size.");
    } else {
        std::cerr << "    [FAIL] Destructor corrupted or deleted the backing file!\n";
        return 1;
    }

    fs::remove(TEST_FILE); // Final cleanup
    std::cout << "\n======================================================\n";
    std::cout << "  ALL LIFECYCLE TESTS PASSED SUCCESSFULLY\n";
    std::cout << "======================================================\n";

    return 0;
}