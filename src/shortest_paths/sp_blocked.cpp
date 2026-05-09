#include <algorithm>
#include <cstddef>

#include "shortest_paths.hpp"


void fw_sp_blocked(double* C, const std::size_t n) {
    const std::size_t B = 64; // Block size

    for (std::size_t kk = 0; kk < n; kk += B) {
        std::size_t k_max = std::min(kk + B, n);

        // 1. Update the diagonal block (kk, kk)
        for (std::size_t k = kk; k < k_max; k++) {
            for (std::size_t i = kk; i < k_max; i++) {
                for (std::size_t j = kk; j < k_max; j++) {
                    C[i * n + j] = std::min(C[i * n + j], C[i * n + k] + C[k * n + j]);
                }
            }
        }

        // 2. Update the "cross" (blocks in the same row and column as the diagonal block)
        for (std::size_t ii = 0; ii < n; ii += B) {
            if (ii == kk) continue;
            std::size_t i_max = std::min(ii + B, n);
            
            for (std::size_t jj = 0; jj < n; jj += B) {
                if (jj != kk && ii != kk) continue;
                if (jj == ii) continue;
                
                std::size_t j_max = std::min(jj + B, n);

                for (std::size_t k = kk; k < k_max; k++) {
                    for (std::size_t i = ii; i < i_max; i++) {
                        for (std::size_t j = jj; j < j_max; j++) {
                            C[i * n + j] = std::min(C[i * n + j], C[i * n + k] + C[k * n + j]);
                        }
                    }
                }
            }
        }

        // 3. Update all other blocks
        for (std::size_t ii = 0; ii < n; ii += B) {
            if (ii == kk) continue;
            std::size_t i_max = std::min(ii + B, n);

            for (std::size_t jj = 0; jj < n; jj += B) {
                if (jj == kk) continue;
                std::size_t j_max = std::min(jj + B, n);

                for (std::size_t k = kk; k < k_max; k++) {
                    for (std::size_t i = ii; i < i_max; i++) {
                        for (std::size_t j = jj; j < j_max; j++) {
                            C[i * n + j] = std::min(C[i * n + j], C[i * n + k] + C[k * n + j]);
                        }
                    }
                }
            }
        }
    }
}