#include <algorithm>
#include <cstddef>
#include "shortest_paths.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void fw_sp_avx512(double* C, const std::size_t n) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i++) {
            // 1. Get the pivot value C[i][k]
            double cik = C[i * n + k];
            
            // Broadcast cik into all 8 slots of a 512-bit register
            __m512d v_cik = _mm512_set1_pd(cik);

            std::size_t j = 0;
            // 2. Main Vector Loop (8 doubles at a time)
            for (; j + 8 <= n; j += 8) {
                // Load C[i][j...j+7] and C[k][j...j+7]
                __m512d v_cij = _mm512_loadu_pd(&C[i * n + j]);
                __m512d v_ckj = _mm512_loadu_pd(&C[k * n + j]);

                // v_sum = C[i][k] + C[k][j]
                __m512d v_sum = _mm512_add_pd(v_cik, v_ckj);
                
                // v_res = min(C[i][j], v_sum)
                __m512d v_res = _mm512_min_pd(v_cij, v_sum);

                // Store result back to C[i][j]
                _mm512_storeu_pd(&C[i * n + j], v_res);
            }
        }
    }
}

#else
void fw_sp_avx512(double* C, const std::size_t n) {
    fw_sp_baseline(C, n);
}
#endif