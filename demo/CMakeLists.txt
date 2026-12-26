cmake_minimum_required(VERSION 3.15)
project(DocumentSearch LANGUAGES CXX)

# Build the engine directly, without the main CLI or its test dependencies.
add_executable(document_index
    index.cpp
    ../src/vectordb.cpp
    ../src/collection.cpp
    ../src/vector_store.cpp
    ../src/hnsw_index.cpp
    ../src/mmaparena.cpp
    ../src/distance_engine.cpp
)
target_include_directories(document_index PRIVATE ../include)
target_compile_features(document_index PRIVATE cxx_std_20)
target_compile_options(document_index PRIVATE -mavx2 -mfma)
