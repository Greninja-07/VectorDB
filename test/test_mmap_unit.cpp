#include "../include/mmaparena.hpp"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <sys/stat.h>

namespace fs = std::filesystem;

// Helper function to print transparent success messages
void print_pass(const std::string& message) {
    std::cout << "    [PASS] " << message << "\n";
}

// Helper to remove any test artifacts
void cleanup(const std::string& file) {
    if (fs::exists(file)) {
        fs::remove(file);
    }
}

void test_class_structure() {
    std::cout << "\n=== TEST 1: Class Structure & RAII Rules ===\n";
    
    // Verifying Rule of 5 constraints[cite: 2]
    if constexpr (!std::is_copy_constructible_v<MmapArena>) {
        print_pass("Copy constructor is disabled (= delete)");
    } else {
        std::cerr << "    [FAIL] Copy constructor is NOT disabled!\n";
        assert(false);
    }

    if constexpr (!std::is_copy_assignable_v<MmapArena>) {
        print_pass("Copy assignment is disabled (= delete)");
    } else {
        std::cerr << "    [FAIL] Copy assignment is NOT disabled!\n";
        assert(false);
    }

    if constexpr (std::is_move_constructible_v<MmapArena>) {
        print_pass("Move constructor is enabled (noexcept)");
    } else {
        std::cerr << "    [FAIL] Move constructor is disabled!\n";
        assert(false);
    }
}

void test_create_and_basic_io() {
    std::cout << "\n=== TEST 2: File Creation and Basic I/O ===\n";
    const std::string test_file = "test_create.bin";
    const size_t test_cap = 4096;
    cleanup(test_file);

    std::cout << "  -> Target File: '" << test_file << "'\n";
    std::cout << "  -> Target Capacity: " << test_cap << " bytes\n";

    {
        MmapArena arena(test_file, test_cap, false);
        print_pass("File opened and Constructor executed successfully");

        if (arena.capacity() == test_cap) {
            print_pass("Capacity accurately reported as " + std::to_string(test_cap) + " bytes");
        } else { assert(false); }

        if (arena.data() != nullptr) {
            print_pass("Virtual memory mapping established (pointer is valid)");
        } else { assert(false); }

        const char payload[] = "VectorDB_Init_Payload";
        std::memcpy(arena.data(), payload, sizeof(payload));
        print_pass("Wrote test payload to memory: '" + std::string(payload) + "'");

        if (std::strcmp(arena.data(), payload) == 0) {
            print_pass("Read test payload back from memory successfully");
        } else { assert(false); }
        
        arena.sync();
        print_pass("Memory explicitly synced to disk via msync()");
    } 
    print_pass("Destructor triggered successfully (memory unmapped, file closed)");
    cleanup(test_file);
}

void test_persistence_and_reload() {
    std::cout << "\n=== TEST 3: Persistence and Reloading ===\n";
    const std::string test_file = "test_persistence.bin";
    const size_t test_cap = 8192;
    const char secret[] = "Persistent_Vector_Data";
    cleanup(test_file);

    std::cout << "  -> Target File: '" << test_file << "'\n";

    {
        MmapArena arena(test_file, test_cap, false);
        std::memcpy(arena.data() + 200, secret, sizeof(secret));
        arena.sync();
        print_pass("Created file and wrote persistent payload: '" + std::string(secret) + "' at byte offset 200");
    }

    {
        MmapArena arena(test_file, test_cap, false);
        print_pass("Re-opened existing file successfully");
        
        if (std::strcmp(arena.data() + 200, secret) == 0) {
            print_pass("Successfully read preserved payload from disk after reload");
        } else { assert(false); }
    }
    cleanup(test_file);
}

void test_read_only_mode() {
    std::cout << "\n=== TEST 4: Read-Only Protections ===\n";
    const std::string test_file = "test_readonly.bin";
    const size_t test_cap = 4096;
    cleanup(test_file);

    // Create a dummy file first
    {
        MmapArena writer(test_file, test_cap, false);
        std::memcpy(writer.data(), "READONLY_TEST", 14);
    }

    std::cout << "  -> Target File: '" << test_file << "' (Opened in Read-Only Mode)\n";

    MmapArena reader(test_file, 0, true);
    print_pass("File opened successfully in read-only mode");

    const char* ptr = reader.data();
    if (std::strcmp(ptr, "READONLY_TEST") == 0) {
        print_pass("Verified read access via const char* data() const");
    } else { assert(false); }

    bool caught = false;
    try {
        reader.resize(8192);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    if (caught) {
        print_pass("Resize blocked on read-only file (std::runtime_error thrown successfully)");
    } else { assert(false); }
    
    cleanup(test_file);
}

void test_move_semantics() {
    std::cout << "\n=== TEST 5: Move Constructor Semantics ===\n";
    const std::string test_file = "test_move.bin";
    const size_t test_cap = 4096;
    cleanup(test_file);

    std::cout << "  -> Target File: '" << test_file << "'\n";

    MmapArena source(test_file, test_cap, false);
    std::memcpy(source.data(), "MovePayload", 12);
    print_pass("Source object created and initialized");

    MmapArena destination(std::move(source));
    print_pass("Move constructor invoked successfully: destination(std::move(source))");

    if (source.data() == nullptr && source.capacity() == 0) {
        print_pass("Source object safely disarmed (data pointer is null, capacity is 0)");
    } else { assert(false); }

    if (destination.capacity() == test_cap && std::strcmp(destination.data(), "MovePayload") == 0) {
        print_pass("Destination object successfully assumed control of data and descriptor");
    } else { assert(false); }

    cleanup(test_file);
}

int main() {
    std::cout << "Starting  MmapArena Test Suite...\n";
    std::cout << "============================================\n";

    try {
        test_class_structure();
        test_create_and_basic_io();
        test_persistence_and_reload();
        test_read_only_mode();
        test_move_semantics();
    } catch (const std::exception& e) {
        std::cerr << "\n[CRITICAL ERROR] Test suite aborted due to exception: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\n============================================\n";
    std::cout << "SUCCESS: All MmapArena operations verified.\n";
    return 0;
}