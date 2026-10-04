cmake_minimum_required(VERSION 3.15)
project(VectorDB CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)



#  The Main Engine Executable
add_executable(vector_db
    src/main.cpp
    src/mmaparena.cpp
    src/distance_engine.cpp
)


add_executable(test_mmap_unit
    tests/test_mmaparena.cpp
    src/mmaparena.cpp
)



# The DistanceEngine Unit Test Executable
add_executable(test_distance_engine
    tests/test_distance_engine.cpp
    src/distance_engine.cpp
)

# The DistanceEngine Benchmark Executable
add_executable(bench_distance
    bench/bench_distance.cpp
    src/distance_engine.cpp
)