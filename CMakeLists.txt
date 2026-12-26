cmake_minimum_required(VERSION 3.15)
project(VectorDB CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (MSVC)
    add_compile_options(/arch:AVX2 /O2)
else()
    add_compile_options(-mavx2 -mfma -O3)
endif()

include_directories(include)

# GoogleTest via FetchContent
include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
enable_testing()

# The Main Engine Executable
add_executable(vector_db
    src/main.cpp
    src/vectordb.cpp
    src/collection.cpp
    src/vector_store.cpp
    src/hnsw_index.cpp
    src/mmaparena.cpp
    src/distance_engine.cpp
)

add_test(NAME cli COMMAND ${CMAKE_COMMAND}
    -DCLI=$<TARGET_FILE:vector_db> -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.cmake)

# Existing Unit Tests
add_executable(test_mmap_unit
    tests/test_mmaparena.cpp
    src/mmaparena.cpp
)

add_executable(test_distance_engine
    tests/test_distance_engine.cpp
    src/distance_engine.cpp
)

# HNSW Comprehensive Unit & Integration Test Suite (GoogleTest)
add_executable(test_hnsw
    tests/test_hnsw.cpp
    src/hnsw_index.cpp
    src/mmaparena.cpp
    src/distance_engine.cpp
)
target_link_libraries(test_hnsw PRIVATE gtest_main)
include(GoogleTest)
gtest_discover_tests(test_hnsw)

# Module 8 Collection Unit & Integration Tests (GoogleTest)
add_executable(test_collections
    tests/test_collections.cpp
    src/collection.cpp
    src/vector_store.cpp
    src/hnsw_index.cpp
    src/mmaparena.cpp
    src/distance_engine.cpp
)
target_link_libraries(test_collections PRIVATE gtest_main)
gtest_discover_tests(test_collections)

# Module 8 VectorDB Top-Level Manager Tests (GoogleTest)
add_executable(test_vectordb
    tests/test_vectordb.cpp
    src/vectordb.cpp
    src/collection.cpp
    src/vector_store.cpp
    src/hnsw_index.cpp
    src/mmaparena.cpp
    src/distance_engine.cpp
)
target_link_libraries(test_vectordb PRIVATE gtest_main)
gtest_discover_tests(test_vectordb)

add_executable(sift_flat bench/sift_flat.cpp)

# Distance Benchmark
add_executable(bench_distance
    bench/bench_distance.cpp
    src/distance_engine.cpp
)

# HNSW Recall vs. QPS Benchmark Executable
add_executable(bench_hnsw
    bench/bench_hnsw.cpp
    src/hnsw_index.cpp
    src/mmaparena.cpp
    src/distance_engine.cpp
)
