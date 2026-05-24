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

// Tuning for M1 Pro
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

#include <arm_neon.h>
#include <cstddef>

static inline void FWI_NEON(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i += Ui) {
            for (std::size_t j = 0; j < n; j += Uj) {
                for (std::size_t i1 = i; i1 < i + Ui; i1++) {
                    const double A_i1_k = A[i1 * stride + k];
                    float64x2_t A_i1_k_v = vdupq_n_f64(A_i1_k);

                    for (std::size_t j1 = j; j1 < j + Uj; j1 += 2) {
                        float64x2_t B_k_j1_v = vld1q_f64(&B[k * stride + j1]);
                        float64x2_t C_i1_j1_v = vld1q_f64(&C[i1 * stride + j1]);

                        float64x2_t res_0 = INNER_V(A_i1_k_v, B_k_j1_v);
                        float64x2_t res_1 = OUTER_V(C_i1_j1_v, res_0);

                        vst1q_f64(&C[i1 * stride + j1], res_1);
                    }
                }
            }
        }
    }
}

static inline void FWI_NEON_unrolled(double* A, double* B, double* C,
                                         const std::size_t n, const std::size_t stride) {
    for (std::size_t k = 0; k < n; k++) {
        for (std::size_t i = 0; i < n; i += 4) {
            for (std::size_t j = 0; j < n; j += 8) {
                float64x2_t c00 = vld1q_f64(&C[(i + 0) * stride + j + 0]);
                float64x2_t c01 = vld1q_f64(&C[(i + 0) * stride + j + 2]);
                float64x2_t c02 = vld1q_f64(&C[(i + 0) * stride + j + 4]);
                float64x2_t c03 = vld1q_f64(&C[(i + 0) * stride + j + 6]);

                float64x2_t c10 = vld1q_f64(&C[(i + 1) * stride + j + 0]);
                float64x2_t c11 = vld1q_f64(&C[(i + 1) * stride + j + 2]);
                float64x2_t c12 = vld1q_f64(&C[(i + 1) * stride + j + 4]);
                float64x2_t c13 = vld1q_f64(&C[(i + 1) * stride + j + 6]);

                float64x2_t c20 = vld1q_f64(&C[(i + 2) * stride + j + 0]);
                float64x2_t c21 = vld1q_f64(&C[(i + 2) * stride + j + 2]);
                float64x2_t c22 = vld1q_f64(&C[(i + 2) * stride + j + 4]);
                float64x2_t c23 = vld1q_f64(&C[(i + 2) * stride + j + 6]);

                float64x2_t c30 = vld1q_f64(&C[(i + 3) * stride + j + 0]);
                float64x2_t c31 = vld1q_f64(&C[(i + 3) * stride + j + 2]);
                float64x2_t c32 = vld1q_f64(&C[(i + 3) * stride + j + 4]);
                float64x2_t c33 = vld1q_f64(&C[(i + 3) * stride + j + 6]);

                float64x2_t a0 = vdupq_n_f64(A[(i + 0) * stride + k]);
                float64x2_t a1 = vdupq_n_f64(A[(i + 1) * stride + k]);
                float64x2_t a2 = vdupq_n_f64(A[(i + 2) * stride + k]);
                float64x2_t a3 = vdupq_n_f64(A[(i + 3) * stride + k]);

                float64x2_t b0 = vld1q_f64(&B[k * stride + j + 0]);
                float64x2_t b1 = vld1q_f64(&B[k * stride + j + 2]);
                float64x2_t b2 = vld1q_f64(&B[k * stride + j + 4]);
                float64x2_t b3 = vld1q_f64(&B[k * stride + j + 6]);

                c00 = OUTER_V(c00, INNER_V(a0, b0));
                c01 = OUTER_V(c01, INNER_V(a0, b1));
                c02 = OUTER_V(c02, INNER_V(a0, b2));
                c03 = OUTER_V(c03, INNER_V(a0, b3));

                c10 = OUTER_V(c10, INNER_V(a1, b0));
                c11 = OUTER_V(c11, INNER_V(a1, b1));
                c12 = OUTER_V(c12, INNER_V(a1, b2));
                c13 = OUTER_V(c13, INNER_V(a1, b3));

                c20 = OUTER_V(c20, INNER_V(a2, b0));
                c21 = OUTER_V(c21, INNER_V(a2, b1));
                c22 = OUTER_V(c22, INNER_V(a2, b2));
                c23 = OUTER_V(c23, INNER_V(a2, b3));

                c30 = OUTER_V(c30, INNER_V(a3, b0));
                c31 = OUTER_V(c31, INNER_V(a3, b1));
                c32 = OUTER_V(c32, INNER_V(a3, b2));
                c33 = OUTER_V(c33, INNER_V(a3, b3));

                vst1q_f64(&C[(i + 0) * stride + j + 0], c00);
                vst1q_f64(&C[(i + 0) * stride + j + 2], c01);
                vst1q_f64(&C[(i + 0) * stride + j + 4], c02);
                vst1q_f64(&C[(i + 0) * stride + j + 6], c03);

                vst1q_f64(&C[(i + 1) * stride + j + 0], c10);
                vst1q_f64(&C[(i + 1) * stride + j + 2], c11);
                vst1q_f64(&C[(i + 1) * stride + j + 4], c12);
                vst1q_f64(&C[(i + 1) * stride + j + 6], c13);

                vst1q_f64(&C[(i + 2) * stride + j + 0], c20);
                vst1q_f64(&C[(i + 2) * stride + j + 2], c21);
                vst1q_f64(&C[(i + 2) * stride + j + 4], c22);
                vst1q_f64(&C[(i + 2) * stride + j + 6], c23);

                vst1q_f64(&C[(i + 3) * stride + j + 0], c30);
                vst1q_f64(&C[(i + 3) * stride + j + 2], c31);
                vst1q_f64(&C[(i + 3) * stride + j + 4], c32);
                vst1q_f64(&C[(i + 3) * stride + j + 6], c33);
            }
        }
    }
}

static inline void FWIabc_NEON(double* A, double* B, double* C,
                               const std::size_t n,
                               const std::size_t stride) {
    for (std::size_t i = 0; i < n; i += Ui_abc) {
        for (std::size_t j = 0; j < n; j += Uj_abc) {
            for (std::size_t k = 0; k < n; k += Uk_abc) {
                for (std::size_t k1 = k; k1 < k + Uk_abc; k1++) {
                    for (std::size_t i1 = i; i1 < i + Ui_abc; i1++) {
                        const double A_i1_k1 = A[i1 * stride + k1];
                        float64x2_t A_i1_k1_v = vdupq_n_f64(A_i1_k1);

                        for (std::size_t j1 = j; j1 < j + Uj_abc; j1 += 2) {
                            float64x2_t B_k1_j1_v = vld1q_f64(&B[k1 * stride + j1]);
                            float64x2_t C_i1_j1_v = vld1q_f64(&C[i1 * stride + j1]);

                            float64x2_t res_0 = INNER_V(A_i1_k1_v, B_k1_j1_v);
                            float64x2_t res_1 = OUTER_V(C_i1_j1_v, res_0);

                            vst1q_f64(&C[i1 * stride + j1], res_1);
                        }
                    }
                }
            }
        }
    }
}

static inline void FWIabc_NEON_unrolled(double* A, double* B, double* C,
                                        const std::size_t n,
                                        const std::size_t stride) {
    for (std::size_t i = 0; i < n; i += 4) {
        for (std::size_t j = 0; j < n; j += 8) {
            float64x2_t c00 = vld1q_f64(&C[(i + 0) * stride + j + 0]);
            float64x2_t c01 = vld1q_f64(&C[(i + 0) * stride + j + 2]);
            float64x2_t c02 = vld1q_f64(&C[(i + 0) * stride + j + 4]);
            float64x2_t c03 = vld1q_f64(&C[(i + 0) * stride + j + 6]);

            float64x2_t c10 = vld1q_f64(&C[(i + 1) * stride + j + 0]);
            float64x2_t c11 = vld1q_f64(&C[(i + 1) * stride + j + 2]);
            float64x2_t c12 = vld1q_f64(&C[(i + 1) * stride + j + 4]);
            float64x2_t c13 = vld1q_f64(&C[(i + 1) * stride + j + 6]);

            float64x2_t c20 = vld1q_f64(&C[(i + 2) * stride + j + 0]);
            float64x2_t c21 = vld1q_f64(&C[(i + 2) * stride + j + 2]);
            float64x2_t c22 = vld1q_f64(&C[(i + 2) * stride + j + 4]);
            float64x2_t c23 = vld1q_f64(&C[(i + 2) * stride + j + 6]);

            float64x2_t c30 = vld1q_f64(&C[(i + 3) * stride + j + 0]);
            float64x2_t c31 = vld1q_f64(&C[(i + 3) * stride + j + 2]);
            float64x2_t c32 = vld1q_f64(&C[(i + 3) * stride + j + 4]);
            float64x2_t c33 = vld1q_f64(&C[(i + 3) * stride + j + 6]);

            for (std::size_t k = 0; k < n; ++k) {
                float64x2_t a0 = vdupq_n_f64(A[(i + 0) * stride + k]);
                float64x2_t a1 = vdupq_n_f64(A[(i + 1) * stride + k]);
                float64x2_t a2 = vdupq_n_f64(A[(i + 2) * stride + k]);
                float64x2_t a3 = vdupq_n_f64(A[(i + 3) * stride + k]);

                float64x2_t b0 = vld1q_f64(&B[k * stride + j + 0]);
                float64x2_t b1 = vld1q_f64(&B[k * stride + j + 2]);
                float64x2_t b2 = vld1q_f64(&B[k * stride + j + 4]);
                float64x2_t b3 = vld1q_f64(&B[k * stride + j + 6]);

                c00 = OUTER_V(c00, INNER_V(a0, b0));
                c01 = OUTER_V(c01, INNER_V(a0, b1));
                c02 = OUTER_V(c02, INNER_V(a0, b2));
                c03 = OUTER_V(c03, INNER_V(a0, b3));

                c10 = OUTER_V(c10, INNER_V(a1, b0));
                c11 = OUTER_V(c11, INNER_V(a1, b1));
                c12 = OUTER_V(c12, INNER_V(a1, b2));
                c13 = OUTER_V(c13, INNER_V(a1, b3));

                c20 = OUTER_V(c20, INNER_V(a2, b0));
                c21 = OUTER_V(c21, INNER_V(a2, b1));
                c22 = OUTER_V(c22, INNER_V(a2, b2));
                c23 = OUTER_V(c23, INNER_V(a2, b3));

                c30 = OUTER_V(c30, INNER_V(a3, b0));
                c31 = OUTER_V(c31, INNER_V(a3, b1));
                c32 = OUTER_V(c32, INNER_V(a3, b2));
                c33 = OUTER_V(c33, INNER_V(a3, b3));
            }

            vst1q_f64(&C[(i + 0) * stride + j + 0], c00);
            vst1q_f64(&C[(i + 0) * stride + j + 2], c01);
            vst1q_f64(&C[(i + 0) * stride + j + 4], c02);
            vst1q_f64(&C[(i + 0) * stride + j + 6], c03);

            vst1q_f64(&C[(i + 1) * stride + j + 0], c10);
            vst1q_f64(&C[(i + 1) * stride + j + 2], c11);
            vst1q_f64(&C[(i + 1) * stride + j + 4], c12);
            vst1q_f64(&C[(i + 1) * stride + j + 6], c13);

            vst1q_f64(&C[(i + 2) * stride + j + 0], c20);
            vst1q_f64(&C[(i + 2) * stride + j + 2], c21);
            vst1q_f64(&C[(i + 2) * stride + j + 4], c22);
            vst1q_f64(&C[(i + 2) * stride + j + 6], c23);

            vst1q_f64(&C[(i + 3) * stride + j + 0], c30);
            vst1q_f64(&C[(i + 3) * stride + j + 2], c31);
            vst1q_f64(&C[(i + 3) * stride + j + 4], c32);
            vst1q_f64(&C[(i + 3) * stride + j + 6], c33);
        }
    }
}

static inline void FWT_NEON(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWI_NEON(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWI_NEON(A_k_k, B + k * L1 * stride + j * L1,
                     C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWI_NEON(A + i * L1 * stride + k * L1, B_k_k,
                     C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_NEON(A_i_k, B + k * L1 * stride + j * L1,
                            C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWT_NEON_unrolled(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWI_NEON_unrolled(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWI_NEON_unrolled(A_k_k, B + k * L1 * stride + j * L1,
                     C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWI_NEON_unrolled(A + i * L1 * stride + k * L1, B_k_k,
                     C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_NEON_unrolled(A_i_k, B + k * L1 * stride + j * L1,
                            C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWTabc_NEON(double* A, double* B, double* C,
                               const std::size_t n,
                               const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc_NEON(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWIabc_NEON(A_k_k, B + k * L1 * stride + j * L1,
                        C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWIabc_NEON(A + i * L1 * stride + k * L1, B_k_k,
                        C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_NEON(A_i_k, B + k * L1 * stride + j * L1,
                            C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWTabc_NEON_unrolled(double* A, double* B, double* C,
                                        const std::size_t n,
                                        const std::size_t stride) {
    const std::size_t M = n / L1;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L1 * stride + k * L1;
        double* B_k_k = B + k * L1 * stride + k * L1;
        double* C_k_k = C + k * L1 * stride + k * L1;

        FWIabc_NEON_unrolled(A_k_k, B_k_k, C_k_k, L1, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWIabc_NEON_unrolled(A_k_k, B + k * L1 * stride + j * L1,
                                 C + k * L1 * stride + j * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWIabc_NEON_unrolled(A + i * L1 * stride + k * L1, B_k_k,
                                 C + i * L1 * stride + k * L1, L1, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L1 * stride + k * L1;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWIabc_NEON_unrolled(A_i_k, B + k * L1 * stride + j * L1,
                                     C + i * L1 * stride + j * L1, L1, stride);
            }
        }
    }
}

static inline void FWD_NEON(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L2 * stride + k * L2;
        double* B_k_k = B + k * L2 * stride + k * L2;
        double* C_k_k = C + k * L2 * stride + k * L2;

        FWT_NEON(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWT_NEON(A_k_k, B + k * L2 * stride + j * L2,
                     C + k * L2 * stride + j * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWT_NEON(A + i * L2 * stride + k * L2, B_k_k,
                     C + i * L2 * stride + k * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWTabc_NEON(A_i_k, B + k * L2 * stride + j * L2,
                            C + i * L2 * stride + j * L2, L2, stride);
            }
        }
    }
}

static inline void FWD_NEON_unrolled(double* A, double* B, double* C,
                            const std::size_t n, const std::size_t stride) {
    const std::size_t M = n / L2;
    for (std::size_t k = 0; k < M; k++) {
        double* A_k_k = A + k * L2 * stride + k * L2;
        double* B_k_k = B + k * L2 * stride + k * L2;
        double* C_k_k = C + k * L2 * stride + k * L2;

        FWT_NEON_unrolled(A_k_k, B_k_k, C_k_k, L2, stride);

        for (std::size_t j = 0; j < M; j++) {
            if (j == k) continue;
            FWT_NEON_unrolled(A_k_k, B + k * L2 * stride + j * L2,
                     C + k * L2 * stride + j * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            FWT_NEON_unrolled(A + i * L2 * stride + k * L2, B_k_k,
                     C + i * L2 * stride + k * L2, L2, stride);
        }

        for (std::size_t i = 0; i < M; i++) {
            if (i == k) continue;
            double* A_i_k = A + i * L2 * stride + k * L2;
            for (std::size_t j = 0; j < M; j++) {
                if (j == k) continue;
                FWTabc_NEON_unrolled(A_i_k, B + k * L2 * stride + j * L2,
                            C + i * L2 * stride + j * L2, L2, stride);
            }
        }
    }
}

static inline void FWR_NEON(double* A, double* B, double* C, std::size_t n) {
    if (n <= L1) {
        if (A == B && B == C) {
            FWI_NEON_unrolled(A, B, C, n, n);
        } else {
            FWIabc_NEON_unrolled(A, B, C, n, n);
        }
        return;
    }

    std::size_t half = n / 2;
    std::size_t q_size = half * half;

    double* A11 = A; double* A12 = A + q_size; double* A21 = A + 2 * q_size; double* A22 = A + 3 * q_size;
    double* B11 = B; double* B12 = B + q_size; double* B21 = B + 2 * q_size; double* B22 = B + 3 * q_size;
    double* C11 = C; double* C12 = C + q_size; double* C21 = C + 2 * q_size; double* C22 = C + 3 * q_size;

    FWR_NEON(A11, B11, C11, half);
    FWR_NEON(A11, B12, C12, half);
    FWR_NEON(A21, B11, C21, half);
    FWR_NEON(A21, B12, C22, half);

    FWR_NEON(A22, B22, C22, half);
    FWR_NEON(A22, B21, C21, half);
    FWR_NEON(A12, B22, C12, half);
    FWR_NEON(A12, B21, C11, half);
}

static inline void FWD_BDL_NEON(double* M_bdl, const std::size_t n) {
    const std::size_t B = L2;
    const std::size_t blocks = n / B;
    const std::size_t elements_per_block = B * B;

    auto get_block = [&](std::size_t r, std::size_t c) {
        return M_bdl + (r * blocks + c) * elements_per_block;
    };

    for (std::size_t k = 0; k < blocks; k++) {
        double* M_k_k = get_block(k, k);
        FWT_NEON_unrolled(M_k_k, M_k_k, M_k_k, B, B);

        for (std::size_t j = 0; j < blocks; j++) {
            if (j == k) continue;
            FWT_NEON_unrolled(M_k_k, get_block(k, j), get_block(k, j), B, B);
        }

        for (std::size_t i = 0; i < blocks; i++) {
            if (i == k) continue;
            FWT_NEON_unrolled(get_block(i, k), M_k_k, get_block(i, k), B, B);
        }

        for (std::size_t i = 0; i < blocks; i++) {
            if (i == k) continue;
            double* M_i_k = get_block(i, k);
            for (std::size_t j = 0; j < blocks; j++) {
                if (j == k) continue;
                FWTabc_NEON_unrolled(M_i_k, get_block(k, j), get_block(i, j), B, B);
            }
        }
    }
}