#pragma once

#include <cstddef>
#include <cstdint>

double* generate_matrix(std::size_t n, std::size_t alignment = 64,
                        double max_value = 1024);

std::uint8_t* generate_binary_matrix(std::size_t n, std::size_t alignment = 64);
std::uint8_t* generate_binary_matrix_unpacked(std::size_t n,
                                              std::size_t alignment = 64);

void destroy_matrix(void* matrix);
