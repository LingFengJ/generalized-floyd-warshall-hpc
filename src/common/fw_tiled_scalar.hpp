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

static inline void FWI_unrolled(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C,
                                           const std::size_t n, const std::size_t stride) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i += 4) {
            for (std::size_t j = 0; j < n; j += 4) {
                // 16 elements of C
                FW_SCALAR_T c00 = C[(i + 0) * stride + (j + 0)];
                FW_SCALAR_T c01 = C[(i + 0) * stride + (j + 1)];
                FW_SCALAR_T c02 = C[(i + 0) * stride + (j + 2)];
                FW_SCALAR_T c03 = C[(i + 0) * stride + (j + 3)];

                FW_SCALAR_T c10 = C[(i + 1) * stride + (j + 0)];
                FW_SCALAR_T c11 = C[(i + 1) * stride + (j + 1)];
                FW_SCALAR_T c12 = C[(i + 1) * stride + (j + 2)];
                FW_SCALAR_T c13 = C[(i + 1) * stride + (j + 3)];

                FW_SCALAR_T c20 = C[(i + 2) * stride + (j + 0)];
                FW_SCALAR_T c21 = C[(i + 2) * stride + (j + 1)];
                FW_SCALAR_T c22 = C[(i + 2) * stride + (j + 2)];
                FW_SCALAR_T c23 = C[(i + 2) * stride + (j + 3)];

                FW_SCALAR_T c30 = C[(i + 3) * stride + (j + 0)];
                FW_SCALAR_T c31 = C[(i + 3) * stride + (j + 1)];
                FW_SCALAR_T c32 = C[(i + 3) * stride + (j + 2)];
                FW_SCALAR_T c33 = C[(i + 3) * stride + (j + 3)];

                // A's k-th column
                FW_SCALAR_T a0 = A[(i + 0) * stride + k];
                FW_SCALAR_T a1 = A[(i + 1) * stride + k];
                FW_SCALAR_T a2 = A[(i + 2) * stride + k];
                FW_SCALAR_T a3 = A[(i + 3) * stride + k];

                // B's k-th row
                FW_SCALAR_T b0 = B[k * stride + (j + 0)];
                FW_SCALAR_T b1 = B[k * stride + (j + 1)];
                FW_SCALAR_T b2 = B[k * stride + (j + 2)];
                FW_SCALAR_T b3 = B[k * stride + (j + 3)];

                c00 = OUTER(c00, INNER(a0, b0));
                c01 = OUTER(c01, INNER(a0, b1));
                c02 = OUTER(c02, INNER(a0, b2));
                c03 = OUTER(c03, INNER(a0, b3));

                c10 = OUTER(c10, INNER(a1, b0));
                c11 = OUTER(c11, INNER(a1, b1));
                c12 = OUTER(c12, INNER(a1, b2));
                c13 = OUTER(c13, INNER(a1, b3));

                c20 = OUTER(c20, INNER(a2, b0));
                c21 = OUTER(c21, INNER(a2, b1));
                c22 = OUTER(c22, INNER(a2, b2));
                c23 = OUTER(c23, INNER(a2, b3));

                c30 = OUTER(c30, INNER(a3, b0));
                c31 = OUTER(c31, INNER(a3, b1));
                c32 = OUTER(c32, INNER(a3, b2));
                c33 = OUTER(c33, INNER(a3, b3));

                C[(i + 0) * stride + (j + 0)] = c00;
                C[(i + 0) * stride + (j + 1)] = c01;
                C[(i + 0) * stride + (j + 2)] = c02;
                C[(i + 0) * stride + (j + 3)] = c03;

                C[(i + 1) * stride + (j + 0)] = c10;
                C[(i + 1) * stride + (j + 1)] = c11;
                C[(i + 1) * stride + (j + 2)] = c12;
                C[(i + 1) * stride + (j + 3)] = c13;

                C[(i + 2) * stride + (j + 0)] = c20;
                C[(i + 2) * stride + (j + 1)] = c21;
                C[(i + 2) * stride + (j + 2)] = c22;
                C[(i + 2) * stride + (j + 3)] = c23;

                C[(i + 3) * stride + (j + 0)] = c30;
                C[(i + 3) * stride + (j + 1)] = c31;
                C[(i + 3) * stride + (j + 2)] = c32;
                C[(i + 3) * stride + (j + 3)] = c33;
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

static inline void FWIabc_unrolled(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C,
                                   const std::size_t n, const std::size_t stride) {
    for (std::size_t i = 0; i < n; i += 4) {
        for (std::size_t j = 0; j < n; j += 4) {
            FW_SCALAR_T c00 = C[(i + 0) * stride + (j + 0)];
            FW_SCALAR_T c01 = C[(i + 0) * stride + (j + 1)];
            FW_SCALAR_T c02 = C[(i + 0) * stride + (j + 2)];
            FW_SCALAR_T c03 = C[(i + 0) * stride + (j + 3)];

            FW_SCALAR_T c10 = C[(i + 1) * stride + (j + 0)];
            FW_SCALAR_T c11 = C[(i + 1) * stride + (j + 1)];
            FW_SCALAR_T c12 = C[(i + 1) * stride + (j + 2)];
            FW_SCALAR_T c13 = C[(i + 1) * stride + (j + 3)];

            FW_SCALAR_T c20 = C[(i + 2) * stride + (j + 0)];
            FW_SCALAR_T c21 = C[(i + 2) * stride + (j + 1)];
            FW_SCALAR_T c22 = C[(i + 2) * stride + (j + 2)];
            FW_SCALAR_T c23 = C[(i + 2) * stride + (j + 3)];

            FW_SCALAR_T c30 = C[(i + 3) * stride + (j + 0)];
            FW_SCALAR_T c31 = C[(i + 3) * stride + (j + 1)];
            FW_SCALAR_T c32 = C[(i + 3) * stride + (j + 2)];
            FW_SCALAR_T c33 = C[(i + 3) * stride + (j + 3)];

            for (std::size_t k = 0; k < n; ++k) {
                FW_SCALAR_T a0 = A[(i + 0) * stride + k];
                FW_SCALAR_T a1 = A[(i + 1) * stride + k];
                FW_SCALAR_T a2 = A[(i + 2) * stride + k];
                FW_SCALAR_T a3 = A[(i + 3) * stride + k];

                FW_SCALAR_T b0 = B[k * stride + (j + 0)];
                FW_SCALAR_T b1 = B[k * stride + (j + 1)];
                FW_SCALAR_T b2 = B[k * stride + (j + 2)];
                FW_SCALAR_T b3 = B[k * stride + (j + 3)];

                c00 = OUTER(c00, INNER(a0, b0));
                c01 = OUTER(c01, INNER(a0, b1));
                c02 = OUTER(c02, INNER(a0, b2));
                c03 = OUTER(c03, INNER(a0, b3));

                c10 = OUTER(c10, INNER(a1, b0));
                c11 = OUTER(c11, INNER(a1, b1));
                c12 = OUTER(c12, INNER(a1, b2));
                c13 = OUTER(c13, INNER(a1, b3));

                c20 = OUTER(c20, INNER(a2, b0));
                c21 = OUTER(c21, INNER(a2, b1));
                c22 = OUTER(c22, INNER(a2, b2));
                c23 = OUTER(c23, INNER(a2, b3));

                c30 = OUTER(c30, INNER(a3, b0));
                c31 = OUTER(c31, INNER(a3, b1));
                c32 = OUTER(c32, INNER(a3, b2));
                c33 = OUTER(c33, INNER(a3, b3));
            }

            C[(i + 0) * stride + (j + 0)] = c00;
            C[(i + 0) * stride + (j + 1)] = c01;
            C[(i + 0) * stride + (j + 2)] = c02;
            C[(i + 0) * stride + (j + 3)] = c03;

            C[(i + 1) * stride + (j + 0)] = c10;
            C[(i + 1) * stride + (j + 1)] = c11;
            C[(i + 1) * stride + (j + 2)] = c12;
            C[(i + 1) * stride + (j + 3)] = c13;

            C[(i + 2) * stride + (j + 0)] = c20;
            C[(i + 2) * stride + (j + 1)] = c21;
            C[(i + 2) * stride + (j + 2)] = c22;
            C[(i + 2) * stride + (j + 3)] = c23;

            C[(i + 3) * stride + (j + 0)] = c30;
            C[(i + 3) * stride + (j + 1)] = c31;
            C[(i + 3) * stride + (j + 2)] = c32;
            C[(i + 3) * stride + (j + 3)] = c33;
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

static inline void FWT_unrolled(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, const std::size_t n,
                       const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        FW_SCALAR_T* A_k_k = A + k * L1 * stride + k * L1;
        FW_SCALAR_T* B_k_k = B + k * L1 * stride + k * L1;
        FW_SCALAR_T* C_k_k = C + k * L1 * stride + k * L1;

        FWI_unrolled(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWI(A_k_k, B + k * L1 * stride + j * L1,
                C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWI_unrolled(A + i * L1 * stride + k * L1, B_k_k,
                C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FW_SCALAR_T* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_unrolled(A_i_k, B + k * L1 * stride + j * L1,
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

static inline void FWTabc_unrolled(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, const std::size_t n,
                                   const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        FW_SCALAR_T* A_k_k = A + k * L1 * stride + k * L1;
        FW_SCALAR_T* B_k_k = B + k * L1 * stride + k * L1;
        FW_SCALAR_T* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc_unrolled(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWIabc_unrolled(A_k_k, B + k * L1 * stride + j * L1,
                            C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWIabc_unrolled(A + i * L1 * stride + k * L1, B_k_k,
                            C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FW_SCALAR_T* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_unrolled(A_i_k, B + k * L1 * stride + j * L1,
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

static inline void FWD_unrolled(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, const std::size_t n,
                       const std::size_t stride) {
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {
        FW_SCALAR_T* A_k_k = A + k * L2 * stride + k * L2;
        FW_SCALAR_T* B_k_k = B + k * L2 * stride + k * L2;
        FW_SCALAR_T* C_k_k = C + k * L2 * stride + k * L2;

        FWT_unrolled(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWT_unrolled(A_k_k, B + k * L2 * stride + j * L2,
                C + k * L2 * stride + j * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWT_unrolled(A + i * L2 * stride + k * L2, B_k_k,
                C + i * L2 * stride + k * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FW_SCALAR_T* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWTabc_unrolled(A_i_k, B + k * L2 * stride + j * L2,
                       C + i * L2 * stride + j * L2, L2, stride);
            }
        }
    }
}

static inline void FWR_Scalar(FW_SCALAR_T* A, FW_SCALAR_T* B, FW_SCALAR_T* C, std::size_t n) {
    if (n <= L1) {
        if (A == B && B == C) {
            FWI_unrolled(A, B, C, n, n);
        } else {
            FWIabc_unrolled(A, B, C, n, n);
        }
        return;
    }

    std::size_t half = n / 2;
    std::size_t q_size = half * half;

    FW_SCALAR_T* A11 = A; FW_SCALAR_T* A12 = A + q_size; FW_SCALAR_T* A21 = A + 2 * q_size; FW_SCALAR_T* A22 = A + 3 * q_size;
    FW_SCALAR_T* B11 = B; FW_SCALAR_T* B12 = B + q_size; FW_SCALAR_T* B21 = B + 2 * q_size; FW_SCALAR_T* B22 = B + 3 * q_size;
    FW_SCALAR_T* C11 = C; FW_SCALAR_T* C12 = C + q_size; FW_SCALAR_T* C21 = C + 2 * q_size; FW_SCALAR_T* C22 = C + 3 * q_size;

    FWR_Scalar(A11, B11, C11, half);
    FWR_Scalar(A11, B12, C12, half);
    FWR_Scalar(A21, B11, C21, half);
    FWR_Scalar(A21, B12, C22, half);

    FWR_Scalar(A22, B22, C22, half);
    FWR_Scalar(A22, B21, C21, half);
    FWR_Scalar(A12, B22, C12, half);
    FWR_Scalar(A12, B21, C11, half);
}

static inline void FWD_BDL_Scalar(FW_SCALAR_T* M_bdl, const std::size_t n) {
    const std::size_t B = L2;
    const std::size_t blocks = n / B;
    const std::size_t elements_per_block = B * B;

    auto get_block = [&](std::size_t r, std::size_t c) {
        return M_bdl + (r * blocks + c) * elements_per_block;
    };

    for (std::size_t k = 0; k < blocks; k++) {
        FW_SCALAR_T* M_k_k = get_block(k, k);
        FWT_unrolled(M_k_k, M_k_k, M_k_k, B, B);

        for (std::size_t j = 0; j < blocks; j++) {
            if (j == k) continue;
            FWT_unrolled(M_k_k, get_block(k, j), get_block(k, j), B, B);
        }

        for (std::size_t i = 0; i < blocks; i++) {
            if (i == k) continue;
            FWT_unrolled(get_block(i, k), M_k_k, get_block(i, k), B, B);
        }

        for (std::size_t i = 0; i < blocks; i++) {
            if (i == k) continue;
            FW_SCALAR_T* M_i_k = get_block(i, k);
            for (std::size_t j = 0; j < blocks; j++) {
                if (j == k) continue;
                FWTabc_unrolled(M_i_k, get_block(k, j), get_block(i, j), B, B);
            }
        }
    }
}
