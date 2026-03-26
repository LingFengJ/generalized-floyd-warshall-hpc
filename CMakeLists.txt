cmake_minimum_required(VERSION 3.20)

project(
        FloydWarshall36
        VERSION 0.1.0
        LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include_directories(${PROJECT_SOURCE_DIR}/include)

set(SOURCES
        src/main.cpp
        src/benchmarks.cpp
        src/shortest_paths/shortest_paths_baseline.cpp
        src/transitive_closures/transitive_closures_baseline.cpp
        src/bottleneck_paths/bottleneck_paths_baseline.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

target_compile_options(${PROJECT_NAME} PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
        $<$<CONFIG:Debug>:
        -g
        >
        $<$<CONFIG:Release>:
        -O3
        -flto=auto
        -ffast-math
        -march=native
        >
)
