#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

double* generate_matrix_sp(std::size_t n, double edge_prob = 1.0,
                           std::size_t alignment = 64, double max_value = 1024);

double* generate_matrix_bp(std::size_t n, double edge_prob = 1.0,
                           std::size_t alignment = 64, double max_value = 1024);

std::uint64_t* generate_binary_matrix_packed(std::size_t n,
                                             std::size_t alignment = 64);
std::uint8_t* generate_binary_matrix_unpacked(std::size_t n,
                                              std::size_t alignment = 64);

void destroy_matrix(void* matrix);

template <typename T>
void convertToBlockMorton(const T* src, T* dst, std::size_t n, std::size_t block_size,
                          std::size_t r = 0, std::size_t c = 0, std::size_t dst_idx = 0, std::size_t original_stride = 0) {
    if (original_stride == 0) original_stride = n;

    if (n <= block_size) {
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(&dst[dst_idx + i * n],
                        &src[(r + i) * original_stride + c],
                        n * sizeof(T));
        }
        return;
    }

    std::size_t half = n / 2;
    std::size_t q_size = half * half;

    convertToBlockMorton(src, dst, half, block_size, r, c, dst_idx, original_stride);
    convertToBlockMorton(src, dst, half, block_size, r, c + half, dst_idx + q_size, original_stride);
    convertToBlockMorton(src, dst, half, block_size, r + half, c, dst_idx + 2 * q_size, original_stride);
    convertToBlockMorton(src, dst, half, block_size, r + half, c + half, dst_idx + 3 * q_size, original_stride);
}

template <typename T>
void convertFromBlockMorton(const T* src, T* dst, std::size_t n, std::size_t block_size,
                            std::size_t r = 0, std::size_t c = 0, std::size_t src_idx = 0, std::size_t original_stride = 0) {
    if (original_stride == 0) original_stride = n;

    if (n <= block_size) {
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(&dst[(r + i) * original_stride + c],
                        &src[src_idx + i * n],
                        n * sizeof(T));
        }
        return;
    }

    std::size_t half = n / 2;
    std::size_t q_size = half * half;

    convertFromBlockMorton(src, dst, half, block_size, r, c, src_idx, original_stride);
    convertFromBlockMorton(src, dst, half, block_size, r, c + half, src_idx + q_size, original_stride);
    convertFromBlockMorton(src, dst, half, block_size, r + half, c, src_idx + 2 * q_size, original_stride);
    convertFromBlockMorton(src, dst, half, block_size, r + half, c + half, src_idx + 3 * q_size, original_stride);
}

template <typename T>
void convertToBDL(const T* src, T* dst, std::size_t n, std::size_t B) {
    std::size_t blocks_per_row = n / B;

    for (std::size_t br = 0; br < blocks_per_row; ++br) {
        for (std::size_t bc = 0; bc < blocks_per_row; ++bc) {
            std::size_t block_offset = (br * blocks_per_row + bc) * B * B;

            for (std::size_t i = 0; i < B; ++i) {
                std::memcpy(&dst[block_offset + i * B],
                            &src[(br * B + i) * n + bc * B],
                            B * sizeof(T));
            }
        }
    }
}

template <typename T>
void convertFromBDL(const T* src, T* dst, std::size_t n, std::size_t B) {
    std::size_t blocks_per_row = n / B;

    for (std::size_t br = 0; br < blocks_per_row; ++br) {
        for (std::size_t bc = 0; bc < blocks_per_row; ++bc) {
            std::size_t block_offset = (br * blocks_per_row + bc) * B * B;

            for (std::size_t i = 0; i < B; ++i) {
                std::memcpy(&dst[(br * B + i) * n + bc * B],
                            &src[block_offset + i * B],
                            B * sizeof(T));
            }
        }
    }
}
