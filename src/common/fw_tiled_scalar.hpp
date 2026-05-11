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
#define L1 16
#endif

#ifndef L2
#define L2 32
#endif

#ifndef INNER
#define INNER
#endif

#ifndef OUTER
#define OUTER
#endif

#ifndef FW_SCALAR_T
#define FW_SCALAR_T double
#endif

#include <cstddef>

static inline void FWI(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, const std::size_t n,
                       const std::size_t stride) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i += Ui) {
            for (std::size_t j = 0; j < n; j += Uj) {
                for (std::size_t i1 = i; i1 < i + Ui; i1++) {
                    const FW_SCALAR_T A_i1_k = A[i1 * stride + k];
                    for (std::size_t j1 = j; j1 < j + Uj; j1++) {
                        const FW_SCALAR_T B_k_j1 = B[k * stride + j1];
                        const FW_SCALAR_T C_i1_j1 = C[i1 * stride + j1];

                        const FW_SCALAR_T res_0 = INNER(A_i1_k, B_k_j1);
                        const FW_SCALAR_T res_1 = OUTER(C_i1_j1, res_0);

                        C[i1 * stride + j1] = res_1;
                    }
                }
            }
        }
    }
}

static inline void FWIabc(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, const std::size_t n,
                          const std::size_t stride) {
    for (std::size_t i = 0; i < n; i += Ui_abc) {
        for (std::size_t j = 0; j < n; j += Uj_abc) {
            for (std::size_t k = 0; k < n; k += Uk_abc) {
                for (std::size_t k1 = k; k1 < k + Uk_abc; k1++) {
                    for (std::size_t i1 = i; i1 < i + Ui_abc; i1++) {
                        const FW_SCALAR_T A_i1_k1 = A[i1 * stride + k1];
                        for (std::size_t j1 = j; j1 < j + Uj_abc; j1++) {
                            const FW_SCALAR_T B_k1_j1 = B[k1 * stride + j1];
                            const FW_SCALAR_T C_i1_j1 = C[i1 * stride + j1];

                            const FW_SCALAR_T res_0 = INNER(A_i1_k1, B_k1_j1);
                            const FW_SCALAR_T res_1 = OUTER(C_i1_j1, res_0);

                            C[i1 * stride + j1] = res_1;
                        }
                    }
                }
            }
        }
    }
}

static inline void FWT(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, const std::size_t n,
                       const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        FW_SCALAR_T* A_k_k = A + k * L1 * stride + k * L1;
        FW_SCALAR_T* B_k_k = B + k * L1 * stride + k * L1;
        FW_SCALAR_T* C_k_k = C + k * L1 * stride + k * L1;

        FWI(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWI(A_k_k, B + k * L1 * stride + j * L1,
                C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWI(A + i * L1 * stride + k * L1, B_k_k,
                C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FW_SCALAR_T* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc(A_i_k, B + k * L1 * stride + j * L1,
                       C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWTabc(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, const std::size_t n,
                          const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        FW_SCALAR_T* A_k_k = A + k * L1 * stride + k * L1;
        FW_SCALAR_T* B_k_k = B + k * L1 * stride + k * L1;
        FW_SCALAR_T* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWIabc(A_k_k, B + k * L1 * stride + j * L1,
                   C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWIabc(A + i * L1 * stride + k * L1, B_k_k,
                   C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FW_SCALAR_T* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc(A_i_k, B + k * L1 * stride + j * L1,
                       C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWD(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, const std::size_t n,
                       const std::size_t stride) {
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {
        FW_SCALAR_T* A_k_k = A + k * L2 * stride + k * L2;
        FW_SCALAR_T* B_k_k = B + k * L2 * stride + k * L2;
        FW_SCALAR_T* C_k_k = C + k * L2 * stride + k * L2;

        FWT(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWT(A_k_k, B + k * L2 * stride + j * L2,
                C + k * L2 * stride + j * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWT(A + i * L2 * stride + k * L2, B_k_k,
                C + i * L2 * stride + k * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FW_SCALAR_T* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWTabc(A_i_k, B + k * L2 * stride + j * L2,
                       C + i * L2 * stride + j * L2, L2, stride);
            }
        }
    }
}
