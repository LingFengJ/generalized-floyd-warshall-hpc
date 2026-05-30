#pragma once

#ifndef Ui
#define Ui 8
#endif

#ifndef Uj
#define Uj 8
#endif

#ifndef Ui_abc
#define Ui_abc 8
#endif

#ifndef Uj_abc
#define Uj_abc 8
#endif

#ifndef Uk_abc
#define Uk_abc 8
#endif

#ifndef L1
#define L1 64
#endif

#ifndef L2
#define L2 128
#endif

#ifndef INNER_V
#define INNER_V
#endif

#ifndef OUTER_V
#define OUTER_V
#endif

#include <immintrin.h>

#include <cstddef>

static inline void FWI_AVX2(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i += Ui) {
            for (std::size_t j = 0; j < n; j += Uj) {
                for (std::size_t i1 = i; i1 < i + Ui; i1++) {
                    const double A_i1_k = A[i1 * stride + k];
                    __m256d A_i1_k_v = _mm256_set1_pd(A_i1_k);
                    for (std::size_t j1 = j; j1 < j + Uj; j1 += 4) {
                        __m256d B_k_j1_v = _mm256_load_pd(&B[k * stride + j1]);
                        __m256d C_i1_j1_v =
                            _mm256_load_pd(&C[i1 * stride + j1]);

                        __m256d res_0 = INNER_V(A_i1_k_v, B_k_j1_v);
                        __m256d res_1 = OUTER_V(C_i1_j1_v, res_0);

                        _mm256_store_pd(&C[i1 * stride + j1], res_1);
                    }
                }
            }
        }
    }
}

static inline void FWI_AVX2_skipstore(double* A, double* B, double* C,
                                      const std::size_t n,
                                      const std::size_t stride) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i += Ui) {
            for (std::size_t j = 0; j < n; j += Uj) {
                for (std::size_t i1 = i; i1 < i + Ui; i1++) {
                    const double A_i1_k = A[i1 * stride + k];
                    __m256d A_i1_k_v = _mm256_set1_pd(A_i1_k);
                    for (std::size_t j1 = j; j1 < j + Uj; j1 += 4) {
                        __m256d B_k_j1_v = _mm256_load_pd(&B[k * stride + j1]);
                        __m256d C_i1_j1_v =
                            _mm256_load_pd(&C[i1 * stride + j1]);

                        __m256d res_0 = INNER_V(A_i1_k_v, B_k_j1_v);
                        __m256d res_1 = OUTER_V(C_i1_j1_v, res_0);

                        if (_mm256_movemask_pd(
                                _mm256_cmp_pd(res_1, C_i1_j1_v, _CMP_NEQ_UQ))) {
                            _mm256_store_pd(&C[i1 * stride + j1], res_1);
                        }
                    }
                }
            }
        }
    }
}

static inline void FWI_AVX2_unrolled(double* A, double* B, double* C,
                                     const std::size_t n,
                                     const std::size_t stride) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i += 4) {
            for (std::size_t j = 0; j < n; j += 8) {
                __asm__ volatile("# LLVM-MCA-BEGIN FWI_inner_j_block");

                __m256d c00 = _mm256_load_pd(&C[(i + 0) * stride + j + 0]);
                __m256d c01 = _mm256_load_pd(&C[(i + 0) * stride + j + 4]);

                __m256d c10 = _mm256_load_pd(&C[(i + 1) * stride + j + 0]);
                __m256d c11 = _mm256_load_pd(&C[(i + 1) * stride + j + 4]);

                __m256d c20 = _mm256_load_pd(&C[(i + 2) * stride + j + 0]);
                __m256d c21 = _mm256_load_pd(&C[(i + 2) * stride + j + 4]);

                __m256d c30 = _mm256_load_pd(&C[(i + 3) * stride + j + 0]);
                __m256d c31 = _mm256_load_pd(&C[(i + 3) * stride + j + 4]);

                __m256d a0 = _mm256_set1_pd(A[(i + 0) * stride + k]);
                __m256d a1 = _mm256_set1_pd(A[(i + 1) * stride + k]);
                __m256d a2 = _mm256_set1_pd(A[(i + 2) * stride + k]);
                __m256d a3 = _mm256_set1_pd(A[(i + 3) * stride + k]);

                __m256d b0 = _mm256_load_pd(&B[k * stride + j + 0]);
                __m256d b1 = _mm256_load_pd(&B[k * stride + j + 4]);

                c00 = OUTER_V(c00, INNER_V(a0, b0));
                c01 = OUTER_V(c01, INNER_V(a0, b1));

                c10 = OUTER_V(c10, INNER_V(a1, b0));
                c11 = OUTER_V(c11, INNER_V(a1, b1));

                c20 = OUTER_V(c20, INNER_V(a2, b0));
                c21 = OUTER_V(c21, INNER_V(a2, b1));

                c30 = OUTER_V(c30, INNER_V(a3, b0));
                c31 = OUTER_V(c31, INNER_V(a3, b1));

                _mm256_store_pd(&C[(i + 0) * stride + j + 0], c00);
                _mm256_store_pd(&C[(i + 0) * stride + j + 4], c01);

                _mm256_store_pd(&C[(i + 1) * stride + j + 0], c10);
                _mm256_store_pd(&C[(i + 1) * stride + j + 4], c11);

                _mm256_store_pd(&C[(i + 2) * stride + j + 0], c20);
                _mm256_store_pd(&C[(i + 2) * stride + j + 4], c21);

                _mm256_store_pd(&C[(i + 3) * stride + j + 0], c30);
                _mm256_store_pd(&C[(i + 3) * stride + j + 4], c31);

                __asm__ volatile("# LLVM-MCA-END");
            }
        }
    }
}

static inline void FWI_AVX2_unrolled_skipstore(double* A, double* B, double* C,
                                               const std::size_t n,
                                               const std::size_t stride) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i += 4) {
            for (std::size_t j = 0; j < n; j += 8) {
                __m256d c00 = _mm256_load_pd(&C[(i + 0) * stride + j + 0]);
                __m256d c01 = _mm256_load_pd(&C[(i + 0) * stride + j + 4]);

                __m256d c10 = _mm256_load_pd(&C[(i + 1) * stride + j + 0]);
                __m256d c11 = _mm256_load_pd(&C[(i + 1) * stride + j + 4]);

                __m256d c20 = _mm256_load_pd(&C[(i + 2) * stride + j + 0]);
                __m256d c21 = _mm256_load_pd(&C[(i + 2) * stride + j + 4]);

                __m256d c30 = _mm256_load_pd(&C[(i + 3) * stride + j + 0]);
                __m256d c31 = _mm256_load_pd(&C[(i + 3) * stride + j + 4]);

                __m256d a0 = _mm256_set1_pd(A[(i + 0) * stride + k]);
                __m256d a1 = _mm256_set1_pd(A[(i + 1) * stride + k]);
                __m256d a2 = _mm256_set1_pd(A[(i + 2) * stride + k]);
                __m256d a3 = _mm256_set1_pd(A[(i + 3) * stride + k]);

                __m256d b0 = _mm256_load_pd(&B[k * stride + j + 0]);
                __m256d b1 = _mm256_load_pd(&B[k * stride + j + 4]);

                __m256d n00 = OUTER_V(c00, INNER_V(a0, b0));
                __m256d n01 = OUTER_V(c01, INNER_V(a0, b1));

                __m256d n10 = OUTER_V(c10, INNER_V(a1, b0));
                __m256d n11 = OUTER_V(c11, INNER_V(a1, b1));

                __m256d n20 = OUTER_V(c20, INNER_V(a2, b0));
                __m256d n21 = OUTER_V(c21, INNER_V(a2, b1));

                __m256d n30 = OUTER_V(c30, INNER_V(a3, b0));
                __m256d n31 = OUTER_V(c31, INNER_V(a3, b1));

                if (_mm256_movemask_pd(_mm256_cmp_pd(n00, c00, _CMP_NEQ_UQ)))
                    _mm256_store_pd(&C[(i + 0) * stride + j + 0], n00);
                if (_mm256_movemask_pd(_mm256_cmp_pd(n01, c01, _CMP_NEQ_UQ)))
                    _mm256_store_pd(&C[(i + 0) * stride + j + 4], n01);

                if (_mm256_movemask_pd(_mm256_cmp_pd(n10, c10, _CMP_NEQ_UQ)))
                    _mm256_store_pd(&C[(i + 1) * stride + j + 0], n10);
                if (_mm256_movemask_pd(_mm256_cmp_pd(n11, c11, _CMP_NEQ_UQ)))
                    _mm256_store_pd(&C[(i + 1) * stride + j + 4], n11);

                if (_mm256_movemask_pd(_mm256_cmp_pd(n20, c20, _CMP_NEQ_UQ)))
                    _mm256_store_pd(&C[(i + 2) * stride + j + 0], n20);
                if (_mm256_movemask_pd(_mm256_cmp_pd(n21, c21, _CMP_NEQ_UQ)))
                    _mm256_store_pd(&C[(i + 2) * stride + j + 4], n21);

                if (_mm256_movemask_pd(_mm256_cmp_pd(n30, c30, _CMP_NEQ_UQ)))
                    _mm256_store_pd(&C[(i + 3) * stride + j + 0], n30);
                if (_mm256_movemask_pd(_mm256_cmp_pd(n31, c31, _CMP_NEQ_UQ)))
                    _mm256_store_pd(&C[(i + 3) * stride + j + 4], n31);
            }
        }
    }
}

static inline void FWIabc_AVX2(double* A, double* B, double* C,
                               const std::size_t n, const std::size_t stride) {
    for (std::size_t i = 0; i < n; i += Ui_abc) {
        for (std::size_t j = 0; j < n; j += Uj_abc) {
            for (std::size_t k = 0; k < n; k += Uk_abc) {
                for (std::size_t k1 = k; k1 < k + Uk_abc; k1++) {
                    for (std::size_t i1 = i; i1 < i + Ui_abc; i1++) {
                        const double A_i1_k1 = A[i1 * stride + k1];
                        __m256d A_i1_k1_v = _mm256_set1_pd(A_i1_k1);
                        for (std::size_t j1 = j; j1 < j + Uj_abc; j1 += 4) {
                            __m256d B_k1_j1_v =
                                _mm256_load_pd(&B[k1 * stride + j1]);
                            __m256d C_i1_j1_v =
                                _mm256_load_pd(&C[i1 * stride + j1]);

                            __m256d res_0 = INNER_V(A_i1_k1_v, B_k1_j1_v);
                            __m256d res_1 = OUTER_V(C_i1_j1_v, res_0);

                            _mm256_store_pd(&C[i1 * stride + j1], res_1);
                        }
                    }
                }
            }
        }
    }
}

static inline void FWIabc_AVX2_skipstore(double* A, double* B, double* C,
                                         const std::size_t n,
                                         const std::size_t stride) {
    for (std::size_t i = 0; i < n; i += Ui_abc) {
        for (std::size_t j = 0; j < n; j += Uj_abc) {
            for (std::size_t k = 0; k < n; k += Uk_abc) {
                for (std::size_t k1 = k; k1 < k + Uk_abc; k1++) {
                    for (std::size_t i1 = i; i1 < i + Ui_abc; i1++) {
                        const double A_i1_k1 = A[i1 * stride + k1];
                        __m256d A_i1_k1_v = _mm256_set1_pd(A_i1_k1);
                        for (std::size_t j1 = j; j1 < j + Uj_abc; j1 += 4) {
                            __m256d B_k1_j1_v =
                                _mm256_load_pd(&B[k1 * stride + j1]);
                            __m256d C_i1_j1_v =
                                _mm256_load_pd(&C[i1 * stride + j1]);

                            __m256d res_0 = INNER_V(A_i1_k1_v, B_k1_j1_v);
                            __m256d res_1 = OUTER_V(C_i1_j1_v, res_0);

                            if (_mm256_movemask_pd(_mm256_cmp_pd(
                                    res_1, C_i1_j1_v, _CMP_NEQ_UQ))) {
                                _mm256_store_pd(&C[i1 * stride + j1], res_1);
                            }
                        }
                    }
                }
            }
        }
    }
}

static inline void FWIabc_AVX2_unrolled(double* A, double* B, double* C,
                                        const std::size_t n,
                                        const std::size_t stride) {
    for (std::size_t i = 0; i < n; i += 4) {
        for (std::size_t j = 0; j < n; j += 8) {
            __m256d c00 = _mm256_load_pd(&C[(i + 0) * stride + j + 0]);
            __m256d c01 = _mm256_load_pd(&C[(i + 0) * stride + j + 4]);

            __m256d c10 = _mm256_load_pd(&C[(i + 1) * stride + j + 0]);
            __m256d c11 = _mm256_load_pd(&C[(i + 1) * stride + j + 4]);

            __m256d c20 = _mm256_load_pd(&C[(i + 2) * stride + j + 0]);
            __m256d c21 = _mm256_load_pd(&C[(i + 2) * stride + j + 4]);

            __m256d c30 = _mm256_load_pd(&C[(i + 3) * stride + j + 0]);
            __m256d c31 = _mm256_load_pd(&C[(i + 3) * stride + j + 4]);

            __asm__ volatile("# LLVM-MCA-BEGIN FWIabc_inner_k_loop");

            for (std::size_t k = 0; k < n; ++k) {
                __m256d a0 = _mm256_set1_pd(A[(i + 0) * stride + k]);
                __m256d a1 = _mm256_set1_pd(A[(i + 1) * stride + k]);
                __m256d a2 = _mm256_set1_pd(A[(i + 2) * stride + k]);
                __m256d a3 = _mm256_set1_pd(A[(i + 3) * stride + k]);

                __m256d b0 = _mm256_load_pd(&B[k * stride + j + 0]);
                __m256d b1 = _mm256_load_pd(&B[k * stride + j + 4]);

                c00 = OUTER_V(c00, INNER_V(a0, b0));
                c01 = OUTER_V(c01, INNER_V(a0, b1));

                c10 = OUTER_V(c10, INNER_V(a1, b0));
                c11 = OUTER_V(c11, INNER_V(a1, b1));

                c20 = OUTER_V(c20, INNER_V(a2, b0));
                c21 = OUTER_V(c21, INNER_V(a2, b1));

                c30 = OUTER_V(c30, INNER_V(a3, b0));
                c31 = OUTER_V(c31, INNER_V(a3, b1));
            }

            __asm__ volatile("# LLVM-MCA-END");

            _mm256_store_pd(&C[(i + 0) * stride + j + 0], c00);
            _mm256_store_pd(&C[(i + 0) * stride + j + 4], c01);

            _mm256_store_pd(&C[(i + 1) * stride + j + 0], c10);
            _mm256_store_pd(&C[(i + 1) * stride + j + 4], c11);

            _mm256_store_pd(&C[(i + 2) * stride + j + 0], c20);
            _mm256_store_pd(&C[(i + 2) * stride + j + 4], c21);

            _mm256_store_pd(&C[(i + 3) * stride + j + 0], c30);
            _mm256_store_pd(&C[(i + 3) * stride + j + 4], c31);
        }
    }
}

static inline void FWIabc_AVX2_unrolled_skipstore(double* A, double* B,
                                                  double* C,
                                                  const std::size_t n,
                                                  const std::size_t stride) {
    for (std::size_t i = 0; i < n; i += 4) {
        for (std::size_t j = 0; j < n; j += 8) {
            __m256d c00 = _mm256_load_pd(&C[(i + 0) * stride + j + 0]);
            __m256d c01 = _mm256_load_pd(&C[(i + 0) * stride + j + 4]);

            __m256d c10 = _mm256_load_pd(&C[(i + 1) * stride + j + 0]);
            __m256d c11 = _mm256_load_pd(&C[(i + 1) * stride + j + 4]);

            __m256d c20 = _mm256_load_pd(&C[(i + 2) * stride + j + 0]);
            __m256d c21 = _mm256_load_pd(&C[(i + 2) * stride + j + 4]);

            __m256d c30 = _mm256_load_pd(&C[(i + 3) * stride + j + 0]);
            __m256d c31 = _mm256_load_pd(&C[(i + 3) * stride + j + 4]);

            const __m256d orig00 = c00;
            const __m256d orig01 = c01;
            const __m256d orig10 = c10;
            const __m256d orig11 = c11;
            const __m256d orig20 = c20;
            const __m256d orig21 = c21;
            const __m256d orig30 = c30;
            const __m256d orig31 = c31;

            for (std::size_t k = 0; k < n; ++k) {
                __m256d a0 = _mm256_set1_pd(A[(i + 0) * stride + k]);
                __m256d a1 = _mm256_set1_pd(A[(i + 1) * stride + k]);
                __m256d a2 = _mm256_set1_pd(A[(i + 2) * stride + k]);
                __m256d a3 = _mm256_set1_pd(A[(i + 3) * stride + k]);

                __m256d b0 = _mm256_load_pd(&B[k * stride + j + 0]);
                __m256d b1 = _mm256_load_pd(&B[k * stride + j + 4]);

                c00 = OUTER_V(c00, INNER_V(a0, b0));
                c01 = OUTER_V(c01, INNER_V(a0, b1));

                c10 = OUTER_V(c10, INNER_V(a1, b0));
                c11 = OUTER_V(c11, INNER_V(a1, b1));

                c20 = OUTER_V(c20, INNER_V(a2, b0));
                c21 = OUTER_V(c21, INNER_V(a2, b1));

                c30 = OUTER_V(c30, INNER_V(a3, b0));
                c31 = OUTER_V(c31, INNER_V(a3, b1));
            }

            if (_mm256_movemask_pd(_mm256_cmp_pd(c00, orig00, _CMP_NEQ_UQ)))
                _mm256_store_pd(&C[(i + 0) * stride + j + 0], c00);
            if (_mm256_movemask_pd(_mm256_cmp_pd(c01, orig01, _CMP_NEQ_UQ)))
                _mm256_store_pd(&C[(i + 0) * stride + j + 4], c01);

            if (_mm256_movemask_pd(_mm256_cmp_pd(c10, orig10, _CMP_NEQ_UQ)))
                _mm256_store_pd(&C[(i + 1) * stride + j + 0], c10);
            if (_mm256_movemask_pd(_mm256_cmp_pd(c11, orig11, _CMP_NEQ_UQ)))
                _mm256_store_pd(&C[(i + 1) * stride + j + 4], c11);

            if (_mm256_movemask_pd(_mm256_cmp_pd(c20, orig20, _CMP_NEQ_UQ)))
                _mm256_store_pd(&C[(i + 2) * stride + j + 0], c20);
            if (_mm256_movemask_pd(_mm256_cmp_pd(c21, orig21, _CMP_NEQ_UQ)))
                _mm256_store_pd(&C[(i + 2) * stride + j + 4], c21);

            if (_mm256_movemask_pd(_mm256_cmp_pd(c30, orig30, _CMP_NEQ_UQ)))
                _mm256_store_pd(&C[(i + 3) * stride + j + 0], c30);
            if (_mm256_movemask_pd(_mm256_cmp_pd(c31, orig31, _CMP_NEQ_UQ)))
                _mm256_store_pd(&C[(i + 3) * stride + j + 4], c31);
        }
    }
}

static inline void FWT_AVX2(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWI_AVX2(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWI_AVX2(A_k_k, B + k * L1 * stride + j * L1,
                     C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWI_AVX2(A + i * L1 * stride + k * L1, B_k_k,
                     C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_AVX2(A_i_k, B + k * L1 * stride + j * L1,
                            C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWT_AVX2_skipstore(double* A, double* B, double* C,
                                      const std::size_t n,
                                      const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWI_AVX2_skipstore(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWI_AVX2_skipstore(A_k_k, B + k * L1 * stride + j * L1,
                               C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWI_AVX2_skipstore(A + i * L1 * stride + k * L1, B_k_k,
                               C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_AVX2_skipstore(A_i_k, B + k * L1 * stride + j * L1,
                                      C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWT_AVX2_unrolled(double* A, double* B, double* C,
                                     const std::size_t n,
                                     const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWI_AVX2_unrolled(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWI_AVX2_unrolled(A_k_k, B + k * L1 * stride + j * L1,
                              C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWI_AVX2_unrolled(A + i * L1 * stride + k * L1, B_k_k,
                              C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_AVX2_unrolled(A_i_k, B + k * L1 * stride + j * L1,
                                     C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWT_AVX2_unrolled_skipstore(double* A, double* B, double* C,
                                               const std::size_t n,
                                               const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWI_AVX2_unrolled_skipstore(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWI_AVX2_unrolled_skipstore(A_k_k, B + k * L1 * stride + j * L1,
                                        C + k * L1 * stride + j * L1, L1,
                                        stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWI_AVX2_unrolled_skipstore(A + i * L1 * stride + k * L1, B_k_k,
                                        C + i * L1 * stride + k * L1, L1,
                                        stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_AVX2_unrolled_skipstore(
                    A_i_k, B + k * L1 * stride + j * L1,
                    C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWTabc_AVX2(double* A, double* B, double* C,
                               const std::size_t n, const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc_AVX2(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWIabc_AVX2(A_k_k, B + k * L1 * stride + j * L1,
                        C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWIabc_AVX2(A + i * L1 * stride + k * L1, B_k_k,
                        C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_AVX2(A_i_k, B + k * L1 * stride + j * L1,
                            C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWTabc_AVX2_skipstore(double* A, double* B, double* C,
                                         const std::size_t n,
                                         const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc_AVX2_skipstore(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWIabc_AVX2_skipstore(A_k_k, B + k * L1 * stride + j * L1,
                                  C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWIabc_AVX2_skipstore(A + i * L1 * stride + k * L1, B_k_k,
                                  C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_AVX2_skipstore(A_i_k, B + k * L1 * stride + j * L1,
                                      C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWTabc_AVX2_unrolled(double* A, double* B, double* C,
                                        const std::size_t n,
                                        const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc_AVX2_unrolled(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWIabc_AVX2_unrolled(A_k_k, B + k * L1 * stride + j * L1,
                                 C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWIabc_AVX2_unrolled(A + i * L1 * stride + k * L1, B_k_k,
                                 C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_AVX2_unrolled(A_i_k, B + k * L1 * stride + j * L1,
                                     C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWTabc_AVX2_unrolled_skipstore(double* A, double* B,
                                                  double* C,
                                                  const std::size_t n,
                                                  const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc_AVX2_unrolled_skipstore(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWIabc_AVX2_unrolled_skipstore(A_k_k, B + k * L1 * stride + j * L1,
                                           C + k * L1 * stride + j * L1, L1,
                                           stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWIabc_AVX2_unrolled_skipstore(A + i * L1 * stride + k * L1, B_k_k,
                                           C + i * L1 * stride + k * L1, L1,
                                           stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_AVX2_unrolled_skipstore(
                    A_i_k, B + k * L1 * stride + j * L1,
                    C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWD_AVX2(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L2 * stride + k * L2;
        double* B_k_k = B + k * L2 * stride + k * L2;
        double* C_k_k = C + k * L2 * stride + k * L2;

        FWT_AVX2(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWT_AVX2(A_k_k, B + k * L2 * stride + j * L2,
                     C + k * L2 * stride + j * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWT_AVX2(A + i * L2 * stride + k * L2, B_k_k,
                     C + i * L2 * stride + k * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWTabc_AVX2(A_i_k, B + k * L2 * stride + j * L2,
                            C + i * L2 * stride + j * L2, L2, stride);
            }
        }
    }
}

static inline void FWD_AVX2_skipstore(double* A, double* B, double* C,
                                      const std::size_t n,
                                      const std::size_t stride) {
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L2 * stride + k * L2;
        double* B_k_k = B + k * L2 * stride + k * L2;
        double* C_k_k = C + k * L2 * stride + k * L2;

        FWT_AVX2_skipstore(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWT_AVX2_skipstore(A_k_k, B + k * L2 * stride + j * L2,
                               C + k * L2 * stride + j * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWT_AVX2_skipstore(A + i * L2 * stride + k * L2, B_k_k,
                               C + i * L2 * stride + k * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWTabc_AVX2_skipstore(A_i_k, B + k * L2 * stride + j * L2,
                                      C + i * L2 * stride + j * L2, L2, stride);
            }
        }
    }
}

static inline void FWD_AVX2_unrolled(double* A, double* B, double* C,
                                     const std::size_t n,
                                     const std::size_t stride) {
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L2 * stride + k * L2;
        double* B_k_k = B + k * L2 * stride + k * L2;
        double* C_k_k = C + k * L2 * stride + k * L2;

        FWT_AVX2_unrolled(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWT_AVX2_unrolled(A_k_k, B + k * L2 * stride + j * L2,
                              C + k * L2 * stride + j * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWT_AVX2_unrolled(A + i * L2 * stride + k * L2, B_k_k,
                              C + i * L2 * stride + k * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWTabc_AVX2_unrolled(A_i_k, B + k * L2 * stride + j * L2,
                                     C + i * L2 * stride + j * L2, L2, stride);
            }
        }
    }
}

static inline void FWD_AVX2_unrolled_skipstore(double* A, double* B, double* C,
                                               const std::size_t n,
                                               const std::size_t stride) {
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L2 * stride + k * L2;
        double* B_k_k = B + k * L2 * stride + k * L2;
        double* C_k_k = C + k * L2 * stride + k * L2;

        FWT_AVX2_unrolled_skipstore(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWT_AVX2_unrolled_skipstore(A_k_k, B + k * L2 * stride + j * L2,
                                        C + k * L2 * stride + j * L2, L2,
                                        stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWT_AVX2_unrolled_skipstore(A + i * L2 * stride + k * L2, B_k_k,
                                        C + i * L2 * stride + k * L2, L2,
                                        stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWTabc_AVX2_unrolled_skipstore(
                    A_i_k, B + k * L2 * stride + j * L2,
                    C + i * L2 * stride + j * L2, L2, stride);
            }
        }
    }
}

static inline void FWR_AVX2(double* A, double* B, double* C, std::size_t n) {
    if (n <= L1) {
        if (A == B && B == C) {
            FWI_AVX2_unrolled(A, B, C, n, n);
        } else {
            FWIabc_AVX2_unrolled(A, B, C, n, n);
        }
        return;
    }

    std::size_t half = n / 2;
    std::size_t q_size = half * half;

    double* A11 = A;
    double* A12 = A + q_size;
    double* A21 = A + 2 * q_size;
    double* A22 = A + 3 * q_size;
    double* B11 = B;
    double* B12 = B + q_size;
    double* B21 = B + 2 * q_size;
    double* B22 = B + 3 * q_size;
    double* C11 = C;
    double* C12 = C + q_size;
    double* C21 = C + 2 * q_size;
    double* C22 = C + 3 * q_size;

    FWR_AVX2(A11, B11, C11, half);
    FWR_AVX2(A11, B12, C12, half);
    FWR_AVX2(A21, B11, C21, half);
    FWR_AVX2(A21, B12, C22, half);

    FWR_AVX2(A22, B22, C22, half);
    FWR_AVX2(A22, B21, C21, half);
    FWR_AVX2(A12, B22, C12, half);
    FWR_AVX2(A12, B21, C11, half);
}

static inline void FWR_AVX2_skipstore(double* A, double* B, double* C,
                                      std::size_t n) {
    if (n <= L1) {
        if (A == B && B == C) {
            FWI_AVX2_unrolled_skipstore(A, B, C, n, n);
        } else {
            FWIabc_AVX2_unrolled_skipstore(A, B, C, n, n);
        }
        return;
    }

    std::size_t half = n / 2;
    std::size_t q_size = half * half;

    double* A11 = A;
    double* A12 = A + q_size;
    double* A21 = A + 2 * q_size;
    double* A22 = A + 3 * q_size;
    double* B11 = B;
    double* B12 = B + q_size;
    double* B21 = B + 2 * q_size;
    double* B22 = B + 3 * q_size;
    double* C11 = C;
    double* C12 = C + q_size;
    double* C21 = C + 2 * q_size;
    double* C22 = C + 3 * q_size;

    FWR_AVX2_skipstore(A11, B11, C11, half);
    FWR_AVX2_skipstore(A11, B12, C12, half);
    FWR_AVX2_skipstore(A21, B11, C21, half);
    FWR_AVX2_skipstore(A21, B12, C22, half);

    FWR_AVX2_skipstore(A22, B22, C22, half);
    FWR_AVX2_skipstore(A22, B21, C21, half);
    FWR_AVX2_skipstore(A12, B22, C12, half);
    FWR_AVX2_skipstore(A12, B21, C11, half);
}

static inline void FWD_BDL_AVX2(double* M_bdl, const std::size_t n) {
    const std::size_t B = L2;
    const std::size_t blocks = n / B;
    const std::size_t elements_per_block = B * B;

    auto get_block = [&](std::size_t r, std::size_t c) {
        return M_bdl + (r * blocks + c) * elements_per_block;
    };

    for (std::size_t k = 0; k < blocks; k++) {
        double* M_k_k = get_block(k, k);
        FWT_AVX2_unrolled(M_k_k, M_k_k, M_k_k, B, B);

        for (std::size_t j = 0; j < blocks; j++) {
            if (j == k) continue;
            FWT_AVX2_unrolled(M_k_k, get_block(k, j), get_block(k, j), B, B);
        }

        for (std::size_t i = 0; i < blocks; i++) {
            if (i == k) continue;
            FWT_AVX2_unrolled(get_block(i, k), M_k_k, get_block(i, k), B, B);
        }

        for (std::size_t i = 0; i < blocks; i++) {
            if (i == k) continue;
            double* M_i_k = get_block(i, k);
            for (std::size_t j = 0; j < blocks; j++) {
                if (j == k) continue;
                FWTabc_AVX2_unrolled(M_i_k, get_block(k, j), get_block(i, j), B,
                                     B);
            }
        }
    }
}

static inline void FWD_BDL_AVX2_skipstore(double* M_bdl, const std::size_t n) {
    const std::size_t B = L2;
    const std::size_t blocks = n / B;
    const std::size_t elements_per_block = B * B;

    auto get_block = [&](std::size_t r, std::size_t c) {
        return M_bdl + (r * blocks + c) * elements_per_block;
    };

    for (std::size_t k = 0; k < blocks; k++) {
        double* M_k_k = get_block(k, k);
        FWT_AVX2_unrolled_skipstore(M_k_k, M_k_k, M_k_k, B, B);

        for (std::size_t j = 0; j < blocks; j++) {
            if (j == k) continue;
            FWT_AVX2_unrolled_skipstore(M_k_k, get_block(k, j), get_block(k, j),
                                        B, B);
        }

        for (std::size_t i = 0; i < blocks; i++) {
            if (i == k) continue;
            FWT_AVX2_unrolled_skipstore(get_block(i, k), M_k_k, get_block(i, k),
                                        B, B);
        }

        for (std::size_t i = 0; i < blocks; i++) {
            if (i == k) continue;
            double* M_i_k = get_block(i, k);
            for (std::size_t j = 0; j < blocks; j++) {
                if (j == k) continue;
                FWTabc_AVX2_unrolled_skipstore(M_i_k, get_block(k, j),
                                               get_block(i, j), B, B);
            }
        }
    }
}
