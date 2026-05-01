#include "util.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>

static std::mt19937 rng(0);

double* generate_matrix_sp(const std::size_t n, const double edge_prob,
                           const std::size_t alignment,
                           const double max_value) {
    const std::size_t bytes = n * n * sizeof(double);
    const std::size_t bytes_alloc =
        ((bytes + alignment - 1) / alignment) * alignment;
    auto* matrix =
        static_cast<double*>(std::aligned_alloc(alignment, bytes_alloc));
    if (!matrix) {
        throw std::bad_alloc();
    }

    std::uniform_real_distribution dist_prob(0.0, 1.0);
    std::uniform_real_distribution dist_weight(0.0, max_value);
    constexpr double pos_inf = std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < n; i++) {
        for (std::size_t j = 0; j < n; j++) {
            const std::size_t idx = i * n + j;

            if (i == j) {
                matrix[idx] = 0.0;
            } else if (dist_prob(rng) <= edge_prob) {
                matrix[idx] = dist_weight(rng);
            } else {
                matrix[idx] = pos_inf;
            }
        }
    }

    return matrix;
}

double* generate_matrix_bp(const std::size_t n, const double edge_prob,
                           const std::size_t alignment,
                           const double max_value) {
    const std::size_t bytes = n * n * sizeof(double);
    const std::size_t bytes_alloc =
        ((bytes + alignment - 1) / alignment) * alignment;
    auto* matrix =
        static_cast<double*>(std::aligned_alloc(alignment, bytes_alloc));
    if (!matrix) {
        throw std::bad_alloc();
    }

    std::uniform_real_distribution dist_prob(0.0, 1.0);
    std::uniform_real_distribution dist_weight(0.0, max_value);
    constexpr double pos_inf = std::numeric_limits<double>::infinity();
    constexpr double neg_inf = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < n; i++) {
        for (std::size_t j = 0; j < n; j++) {
            const std::size_t idx = i * n + j;

            if (i == j) {
                matrix[idx] = pos_inf;
            } else if (dist_prob(rng) <= edge_prob) {
                matrix[idx] = dist_weight(rng);
            } else {
                matrix[idx] = neg_inf;
            }
        }
    }

    return matrix;
}

std::uint64_t* generate_binary_matrix_packed(const std::size_t n,
                                             const std::size_t alignment) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;
    const std::size_t words = words_per_row * n;
    const std::size_t bytes = words * sizeof(std::uint64_t);

    auto* matrix = static_cast<std::uint64_t*>(std::aligned_alloc(
        alignment, ((bytes + alignment - 1) / alignment) * alignment));
    if (!matrix) {
        throw std::bad_alloc();
    }

    std::uniform_int_distribution<std::uint64_t> dist(
        0, std::numeric_limits<std::uint64_t>::max());
    for (std::size_t i = 0; i < words; i++) {
        matrix[i] = dist(rng);
    }

    // Superfluous bits in last word per row should be set to 0
    const std::size_t valid_bits = n % bits_per_word;
    const std::uint64_t mask =
        (valid_bits == 0) ? ~std::uint64_t{0}
                          : ((std::uint64_t{1} << valid_bits) - 1);
    for (std::size_t i = 0; i < n; i++) {
        matrix[i * words_per_row + words_per_row - 1] &= mask;
    }

    for (std::size_t i = 0; i < n; i++) {
        const std::size_t word_idx = i / bits_per_word;
        const std::size_t bit_idx = i % bits_per_word;

        matrix[i * words_per_row + word_idx] |= std::uint64_t{1} << bit_idx;
    }

    return matrix;
}

std::uint8_t* generate_binary_matrix_unpacked(const std::size_t n,
                                              const std::size_t alignment) {
    const std::size_t bytes = n * n * sizeof(std::uint8_t);
    auto* matrix = static_cast<uint8_t*>(std::aligned_alloc(
        alignment, ((bytes + alignment - 1) / alignment) * alignment));
    if (!matrix) {
        throw std::bad_alloc();
    }

    std::bernoulli_distribution dist(0.5);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            matrix[i * n + j] = static_cast<std::uint8_t>(dist(rng));
        }
        matrix[i * n + i] = 1;
    }

    return matrix;
}

void destroy_matrix(void* matrix) { std::free(matrix); }
