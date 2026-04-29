#include "util.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <random>
#include <vector>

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

  std::uniform_real_distribution dist_potential(-max_value / 2.0,
                                                max_value / 2.0);
  std::vector<double> potentials(n);
  for (std::size_t i = 0; i < n; i++) {
    potentials[i] = dist_potential(rng);
  }

  std::uniform_real_distribution dist_prob(0.0, 1.0);
  constexpr double pos_inf = std::numeric_limits<double>::infinity();

  for (std::size_t i = 0; i < n; i++) {
    for (std::size_t j = 0; j < n; j++) {
      const std::size_t idx = i * n + j;

      if (i == j) {
        matrix[idx] = 0.0;
      } else if (dist_prob(rng) <= edge_prob) {
        // Ensures no negative cycles (based on Johnson's algorithm).
        const double min_value = potentials[j] - potentials[i];
        const double lower_bound = std::max(-max_value, min_value);
        const double upper_bound = std::max(max_value, lower_bound);

        std::uniform_real_distribution dist_weight(lower_bound, upper_bound);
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
  std::uniform_real_distribution dist_weight(-max_value, max_value);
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

std::uint8_t* generate_binary_matrix_packed(const std::size_t n,
                                            const std::size_t alignment) {
  const std::size_t bytes_per_row = (n + 7) / 8;
  const std::size_t bytes = bytes_per_row * n;

  auto* matrix = static_cast<uint8_t*>(std::aligned_alloc(
      alignment, ((bytes + alignment - 1) / alignment) * alignment));
  if (!matrix) {
    throw std::bad_alloc();
  }

  std::uniform_int_distribution<std::uint8_t> dist(0, 255);
  for (std::size_t i = 0; i < bytes; i++) {
    matrix[i] = dist(rng);
  }

  // Superfluous bits in last byte per row should be set to 0
  const std::size_t valid_bits = n % 8;
  const std::uint8_t mask =
      (valid_bits == 0) ? 0b11111111
                        : static_cast<std::uint8_t>((1u << valid_bits) - 1);
  for (std::size_t i = 0; i < n; i++) {
    matrix[i * bytes_per_row + bytes_per_row - 1] &= mask;
  }

  // Diagonals should be 1.
  for (std::size_t i = 0; i < n; i++) {
    const std::size_t byte_idx = i / 8;
    const std::size_t bit_idx = i % 8;

    matrix[i * bytes_per_row + byte_idx] |=
        static_cast<std::uint8_t>(1u << bit_idx);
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
