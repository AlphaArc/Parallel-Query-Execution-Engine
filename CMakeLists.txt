cmake_minimum_required(VERSION 3.20)

project(
    PQEProject
    VERSION 0.1.0
    DESCRIPTION "Parallel Query Execution Engine for Analytical Workloads"
    LANGUAGES CXX
)

# Benchmarks are only meaningful on optimised code: default single-config
# generators (Makefiles, Ninja) to Release when no build type is given.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "No CMAKE_BUILD_TYPE given: defaulting to Release")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Enforce C++20 standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile commands for language servers
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# OpenMP Support
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found: Enabling multi-core parallelism")
else()
    message(WARNING "OpenMP not found: Proceeding with serial CPU execution only")
endif()

# Compiler Configuration
option(USE_SANITIZERS "Enable memory safety sanitizers (ASan, UBSan)" OFF)
set(PQE_WARNING_FLAGS "")

include(CheckCXXCompilerFlag)

if(MSVC)
    set(PQE_WARNING_FLAGS /W4 /permissive-)
    check_cxx_compiler_flag("/arch:AVX2" COMPILER_SUPPORTS_AVX2_MSVC)
    if(COMPILER_SUPPORTS_AVX2_MSVC)
        list(APPEND PQE_WARNING_FLAGS /arch:AVX2)
    endif()
    
    if(USE_SANITIZERS)
        list(APPEND PQE_WARNING_FLAGS /fsanitize=address)
    endif()
else()
    set(PQE_WARNING_FLAGS 
        -Wall 
        -Wextra 
        -Wpedantic 
        -Wshadow 
        -Wunused
    )
    
    check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
    if(COMPILER_SUPPORTS_AVX2)
        list(APPEND PQE_WARNING_FLAGS -mavx2)
    endif()
    
    check_cxx_compiler_flag("-mstackrealign" COMPILER_SUPPORTS_STACKREALIGN)
    if(COMPILER_SUPPORTS_STACKREALIGN)
        list(APPEND PQE_WARNING_FLAGS -mstackrealign)
    endif()

    # GCC on Windows spills 32-byte AVX values to the stack with aligned moves,
    # but Win64 only guarantees 16-byte stack alignment, so such code crashes
    # (GCC bug 54412). Have the assembler emit unaligned moves instead.
    if(MINGW)
        check_cxx_compiler_flag("-Wa,-muse-unaligned-vector-move" COMPILER_SUPPORTS_UNALIGNED_VECTOR_MOVE)
        if(COMPILER_SUPPORTS_UNALIGNED_VECTOR_MOVE)
            list(APPEND PQE_WARNING_FLAGS -Wa,-muse-unaligned-vector-move)
        endif()
    endif()

    if(USE_SANITIZERS)
        list(APPEND PQE_WARNING_FLAGS -fsanitize=address -fsanitize=undefined -fno-omit-frame-pointer -D_GLIBCXX_DEBUG -D_GLIBCXX_DEBUG_PEDANTIC)
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address -fsanitize=undefined")
    endif()
endif()

# ==============================================================================
# Layer 1: Storage Engine Library
# ==============================================================================
add_library(pqe_storage STATIC
    src/layer1_storage/mmap_reader.cpp
    src/layer1_storage/columnar_table.cpp
    src/layer1_storage/morsel_allocator.cpp
)

target_include_directories(pqe_storage
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_options(pqe_storage PRIVATE ${PQE_WARNING_FLAGS})

if(OpenMP_CXX_FOUND)
    target_link_libraries(pqe_storage PUBLIC OpenMP::OpenMP_CXX)
endif()

# ==============================================================================
# Layer 2/3/5: Query Execution & Telemetry Library
# ==============================================================================
add_library(pqe_core STATIC
    src/layer3_execution/sequential/seq_scan.cpp
    src/layer3_execution/sequential/seq_filter.cpp
    src/layer3_execution/sequential/seq_aggregator.cpp
    src/layer3_execution/sequential/seq_group_by.cpp
    src/layer3_execution/parallel/omp_scan.cpp
    src/layer3_execution/parallel/omp_filter.cpp
    src/layer3_execution/parallel/omp_aggregator.cpp
    src/layer3_execution/parallel/omp_group_by.cpp
    src/layer2_planner/expression.cpp
    src/layer2_planner/binder.cpp
    src/layer3_execution/pipeline/expression_executor.cpp
    src/layer2_planner/logical_plan.cpp
    src/layer2_planner/planner.cpp
    src/layer2_planner/sql_parser.cpp
    src/layer3_execution/pipeline/executor.cpp
)

target_include_directories(pqe_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_options(pqe_core PRIVATE ${PQE_WARNING_FLAGS})
target_link_libraries(pqe_core PUBLIC pqe_storage)

if(OpenMP_CXX_FOUND)
    target_link_libraries(pqe_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# ==============================================================================
# Engine Executable & Verification CLI
# ==============================================================================
add_executable(pqe_engine
    src/main.cpp
)

target_include_directories(pqe_engine
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(pqe_engine PRIVATE ${PQE_WARNING_FLAGS})
target_link_libraries(pqe_engine PRIVATE pqe_core pqe_storage)
# Lets the engine print the build type it was compiled with.
target_compile_definitions(pqe_engine PRIVATE PQE_BUILD_TYPE="$<CONFIG>")

if(OpenMP_CXX_FOUND)
    target_link_libraries(pqe_engine PRIVATE OpenMP::OpenMP_CXX)
endif()

# ==============================================================================
# Tests: parallel and SIMD operators must match the sequential reference
# ==============================================================================
include(CTest)
if(BUILD_TESTING)
    add_executable(correctness_test tests/correctness_test.cpp)
    target_compile_options(correctness_test PRIVATE ${PQE_WARNING_FLAGS})
    target_link_libraries(correctness_test PRIVATE pqe_core pqe_storage)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(correctness_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME correctness COMMAND correctness_test)

    add_executable(query_layer_test tests/query_layer_test.cpp)
    target_compile_options(query_layer_test PRIVATE ${PQE_WARNING_FLAGS})
    target_link_libraries(query_layer_test PRIVATE pqe_core pqe_storage)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(query_layer_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME query_layer COMMAND query_layer_test)

    add_executable(sql_test tests/sql_test.cpp)
    target_compile_options(sql_test PRIVATE ${PQE_WARNING_FLAGS})
    target_link_libraries(sql_test PRIVATE pqe_core pqe_storage)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(sql_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME sql COMMAND sql_test)
endif()
