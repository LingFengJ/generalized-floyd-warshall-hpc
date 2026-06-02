cmake_minimum_required(VERSION 3.20)

project(
        fw
        VERSION 0.1.0
        LANGUAGES C CXX
)

# When using a URL download, the timestamps of extracted
# files should preferably be that of the time of extraction,
# otherwise code that depends on the extracted contents might
# not be rebuilt if the URL changes.
cmake_policy(SET CMP0135 NEW)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)
FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

find_package(PkgConfig)
pkg_check_modules(PAPI papi)

find_package(Boost REQUIRED)

if (PAPI_FOUND)
    add_compile_definitions(USE_PAPI)
endif ()

set(CORE_SOURCES
        src/shortest_paths/sp_baseline.cpp
        src/shortest_paths/sp_quick_floyd_warshall.cpp
        src/shortest_paths/sp_tiled.cpp
        src/shortest_paths/sp_blocked.cpp
        src/shortest_paths/sp_avx512.cpp
        src/shortest_paths/sp_blocked_avx512.cpp
        src/transitive_closures/tc_baseline_unpacked.cpp
        src/transitive_closures/tc_baseline_packed.cpp
        src/transitive_closures/tc_sparse_layouts.cpp
        src/transitive_closures/tc_tiled_unpacked.cpp
        src/transitive_closures/tc_tiled_packed.cpp
        src/transitive_closures/tc_avx2.cpp
        src/bottleneck_paths/bp_baseline.cpp
        src/bottleneck_paths/bp_tiled.cpp
        src/transitive_closures/tc_avx512.cpp
        src/transitive_closures/tc_avx512_opt.cpp
        src/util.cpp
)
add_library(fw_core STATIC ${CORE_SOURCES})

# Compile intrinsic-heavy files with their required ISA.
# Runtime guards decide whether AVX512 code is executed.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|amd64)")
        set_source_files_properties(
                src/shortest_paths/sp_tiled.cpp
                src/shortest_paths/sp_quick_floyd_warshall.cpp
                src/bottleneck_paths/bp_tiled.cpp
                src/transitive_closures/tc_avx2.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx2"
        )
        set_source_files_properties(
                src/shortest_paths/sp_avx512.cpp
                src/shortest_paths/sp_blocked_avx512.cpp
                src/shortest_paths/sp_quick_floyd_warshall.cpp
                src/transitive_closures/tc_avx512.cpp
                src/transitive_closures/tc_avx512_opt.cpp
                PROPERTIES COMPILE_OPTIONS "-mavx512f"
        )
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64|AARCH64)$")
        target_compile_options(fw_core PRIVATE
                $<$<CONFIG:Release>:-mcpu=apple-m1>
        )
    endif()
endif ()

target_include_directories(fw_core PUBLIC
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/external/quick_floyd_warshall
)
target_compile_options(fw_core PUBLIC
        -Wall
        -Wextra
        -Wpedantic
        $<$<CONFIG:Debug>:
        -g
        >
        $<$<CONFIG:Release>:
        -O3
        -flto=auto
        -march=native
        -ffast-math
        -fno-finite-math-only
        -fno-tree-vectorize
        >
)

if (PAPI_FOUND)
    target_include_directories(fw_core PUBLIC ${PAPI_INCLUDE_DIRS})
    target_link_libraries(fw_core PUBLIC ${PAPI_LIBRARIES})
endif ()

add_executable(fw src/main.cpp src/benchmarks.cpp)
target_link_libraries(fw PRIVATE fw_core Boost::headers)

add_executable(fw_profiling src/profiling_main.cpp)
target_link_libraries(fw_profiling PRIVATE fw_core)

add_executable(fw_tc_sparse_density EXCLUDE_FROM_ALL
        benchmarks/tc_sparse_density_benchmark.cpp
)
target_link_libraries(fw_tc_sparse_density PRIVATE fw_core)

enable_testing()

add_executable(fw_tests
        tests/test_baselines.cpp
        tests/test_optimizations.cpp
)
target_link_libraries(fw_tests PRIVATE fw_core GTest::gtest_main Boost::headers)

include(GoogleTest)
gtest_discover_tests(fw_tests)
