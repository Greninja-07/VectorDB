cmake_minimum_required(VERSION 3.15)
project(VectorDB CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)



#  The Main Engine Executable
add_executable(vector_db
    src/main.cpp
    src/mmaparena.cpp
)

#  The Unit Test Executable
add_executable(test_mmap_unit
    test/test_mmap_unit.cpp
    src/mmaparena.cpp
)

# The End-to-End Workflow Executable
add_executable(test_mmap_e2e
    test/test_mmap_e2e.cpp
    src/mmaparena.cpp
)