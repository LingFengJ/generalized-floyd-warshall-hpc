#include <algorithm>
#include <cstddef>
#include "shortest_paths.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void fw_sp_blocked_avx512(double* C, const std::size_t n) {
    const std::size_t B = 64; // Block size

    for (std::size_t kk = 0; kk < n; kk += B) {
        std::size_t k_max = std::min(kk + B, n);

        // 1. Update the diagonal block (kk, kk)
        for (std::size_t k = kk; k < k_max; k++) {
            for (std::size_t i = kk; i < k_max; i++) {
                std::size_t j = kk;
                for (; j + 7 < k_max; j += 8) {
                    __m512d c_vec = _mm512_loadu_pd(&C[i * n + j]);
                    __m512d c_ik = _mm512_set1_pd(C[i * n + k]);
                    __m512d c_kj = _mm512_loadu_pd(&C[k * n + j]);
                    __m512d sum = _mm512_add_pd(c_ik, c_kj);
                    __m512d min_vec = _mm512_min_pd(c_vec, sum);
                    _mm512_storeu_pd(&C[i * n + j], min_vec);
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
                        std::size_t j = jj;
                        for (; j + 7 < j_max; j += 8) {
                            __m512d c_vec = _mm512_loadu_pd(&C[i * n + j]);
                            __m512d c_ik = _mm512_set1_pd(C[i * n + k]);
                            __m512d c_kj = _mm512_loadu_pd(&C[k * n + j]);
                            __m512d sum = _mm512_add_pd(c_ik, c_kj);
                            __m512d min_vec = _mm512_min_pd(c_vec, sum);
                            _mm512_storeu_pd(&C[i * n + j], min_vec);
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
                        std::size_t j = jj;
                        for (; j + 7 < j_max; j += 8) {
                            __m512d c_vec = _mm512_loadu_pd(&C[i * n + j]);
                            __m512d c_ik = _mm512_set1_pd(C[i * n + k]);
                            __m512d c_kj = _mm512_loadu_pd(&C[k * n + j]);
                            __m512d sum = _mm512_add_pd(c_ik, c_kj);
                            __m512d min_vec = _mm512_min_pd(c_vec, sum);
                            _mm512_storeu_pd(&C[i * n + j], min_vec);
                        }
                    }
                }
            }
        }
    }
}
#else
void fw_sp_blocked_avx512(double* C, const std::size_t n) {
    fw_sp_blocked(C, n);
}
#endif