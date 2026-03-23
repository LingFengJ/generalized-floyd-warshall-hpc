#include <algorithm>
#include <cstddef>  // for std::size_t

#include "bottleneck_paths.hpp"

void fw_bp_baseline(double* C, const std::size_t n) {
  for (std::size_t k = 0; k < n; k++) {
    for (std::size_t i = 0; i < n; i++) {
      for (std::size_t j = 0; j < n; j++) {
        C[i * n + j] =
            std::max(C[i * n + j], std::min(C[i * n + k], C[k * n + j]));
      }
    }
  }
}
