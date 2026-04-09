#include "util.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <random>
#include <vector>

static std::mt19937 rng(0);

double* generate_matrix(const std::size_t n, const std::size_t alignment,
                        const double max_value) {
  const std::size_t bytes = n * n * sizeof(double);
  const std::size_t alloc_bytes =
      ((bytes + alignment - 1) / alignment) * alignment;
  auto* matrix =
      static_cast<double*>(std::aligned_alloc(alignment, alloc_bytes));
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
        // TODO: How would we check this? Just run the baselines and check the
        // diagonals?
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
  // columns, because we use packed bits? Or maybe the baselines shouldn't use
  // packed bits? Would affect the code for the baselines and tests (only minor
  // changes probably).
  // For now we assume n is divisible by 8 when using the packed generator.
  const std::size_t bytes_row = n / 8;
  const std::size_t bytes = bytes_row * n;

  auto* matrix =
      static_cast<uint8_t*>(std::aligned_alloc(
          alignment, ((bytes + alignment - 1) / alignment) * alignment));
  if (!matrix) {
    throw std::bad_alloc();
  }

  std::uniform_int_distribution<std::uint8_t> dist(0, 255);
  for (std::size_t i = 0; i < bytes; i++) {
    matrix[i] = dist(rng);
  }

  // Diagonals should be 1.
  for (std::size_t i = 0; i < n; i++) {
    const std::size_t byte_idx = i / 8;
    const std::size_t bit_idx = i % 8;

    // TODO: This assumes the LSB (i.e. the first bit) is the right-most one,
    // which should be the case in little-endian and on pretty much all modern
    // computers or am I misunderstanding something? This might change the
    // algorithm too and how we think about it, so unsure about it all.
    matrix[i * bytes_row + byte_idx] |=
        static_cast<std::uint8_t>(1u << bit_idx);
  }

  return matrix;
}

std::uint8_t* generate_binary_matrix_unpacked(const std::size_t n,
                                              const std::size_t alignment) {
  const std::size_t bytes = n * n * sizeof(std::uint8_t);
  auto* matrix =
      static_cast<uint8_t*>(std::aligned_alloc(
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
