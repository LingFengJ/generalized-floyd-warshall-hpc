cmake_minimum_required(VERSION 3.15)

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

include_directories(
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/libs
)

set(SOURCES src/main.cpp src/hello_world.cpp)

add_executable(${PROJECT_NAME} ${SOURCES})
