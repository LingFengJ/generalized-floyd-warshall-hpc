#include <cstddef>  // for std::size_t
#include <cstdint>  // for std::uint8_t

#include "transitive_closures.hpp"

void fw_tc_baseline_unpacked(std::uint8_t* C, const std::size_t n) {
  for (std::size_t k = 0; k < n; k++) {
    for (std::size_t i = 0; i < n; i++) {
      for (std::size_t j = 0; j < n; j++) {
        C[i * n + j] = C[i * n + j] || (C[i * n + k] && C[k * n + j]);
      }
    }
  }
}
