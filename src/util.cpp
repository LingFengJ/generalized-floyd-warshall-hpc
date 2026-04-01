#include "util.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <random>
#include <vector>

static std::mt19937 rng(0);

double* generate_matrix(const std::size_t n, const std::size_t alignment,
                        const double max_value) {
  const std::size_t bytes = n * n * sizeof(double);

  // TODO: Either document or check that bytes must be a multiple of alignment
  auto* matrix = static_cast<double*>(std::aligned_alloc(alignment, bytes));
  if (!matrix) {
    throw std::bad_alloc();
  }

  std::uniform_real_distribution<double> dist_potential(-max_value / 2.0,
                                                        max_value / 2.0);
  std::vector<double> potentials(n);
  for (std::size_t i = 0; i < n; i++) {
    potentials[i] = dist_potential(rng);
  }

  for (std::size_t i = 0; i < n; i++) {
    for (std::size_t j = 0; j < n; j++) {
      const std::size_t idx = i * n + j;

      if (i == j) {
        matrix[idx] = 0.0;
      } else {
        // Ensures no negative cycles (based on Johnson's algorithm).
        // TODO: Check that this actually works.
        double min_value = potentials[j] - potentials[i];
        min_value = std::max(-max_value, min_value);

        std::uniform_real_distribution<double> dist(min_value, max_value);
        matrix[idx] = dist(rng);
      }
    }
  }

  return matrix;
}

std::uint8_t* generate_binary_matrix(const std::size_t n,
                                     const std::size_t alignment) {
  // TODO: How to deal with this discrepancies in the number of rows and
  // columms, because we use packed bits? Or maybe the baselines shouldn't use
  // packed bits?
  const std::size_t bytes_row = n / 8;
  const std::size_t bytes = bytes_row * n;

  // TODO: Either document or check that bytes must be a multiple of alignment
  auto* matrix = static_cast<uint8_t*>(std::aligned_alloc(alignment, bytes));
  if (!matrix) {
    throw std::bad_alloc();
  }

  std::uniform_int_distribution<std::uint8_t> dist(0, 255);
  for (std::size_t i = 0; i < bytes; i++) {
    matrix[i] = dist(rng);
  }

  for (std::size_t i = 0; i < n; i++) {
    const std::size_t byte_idx = i / 8;
    const std::size_t bit_idx = i % 8;

    // TODO: This assumes the LSB (i.e. the first bit) is the right-most one,
    // which should be little-endian and the case on pretty much all modern
    // computers. This might change the algorithm though, or at least how we
    // think about it.
    matrix[i * bytes_row + byte_idx] |= 1 << bit_idx;
  }

  return matrix;
}

void destroy_matrix(void* matrix) { std::free(matrix); }
