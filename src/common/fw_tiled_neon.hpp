#pragma once

#ifndef Ui
#define Ui 2
#endif

#ifndef Uj
#define Uj 16
#endif

#ifndef Ui_abc
#define Ui_abc 2
#endif

#ifndef Uj_abc
#define Uj_abc 16
#endif

#ifndef Uk_abc
#define Uk_abc 8
#endif

// Tuning for M1 Pro
#ifndef L1
#define L1 16
#endif

#ifndef L2
#define L2 256
#endif

#ifndef INNER_V
#define INNER_V(a, b) vminnmq_f64(a, b)
#endif

#ifndef OUTER_V
#define OUTER_V(a, b) vmaxnmq_f64(a, b)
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
        for (std::size_t i = 0; i < n; i += 2) {
            for (std::size_t j = 0; j < n; j += 16) {

                __asm__ volatile("# LLVM-MCA-BEGIN FWI_inner_j_block");

                float64x2_t c00 = vld1q_f64(&C[(i + 0) * stride + j + 0]);
                float64x2_t c02 = vld1q_f64(&C[(i + 0) * stride + j + 2]);
                float64x2_t c04 = vld1q_f64(&C[(i + 0) * stride + j + 4]);
                float64x2_t c06 = vld1q_f64(&C[(i + 0) * stride + j + 6]);
                float64x2_t c08 = vld1q_f64(&C[(i + 0) * stride + j + 8]);
                float64x2_t c010 = vld1q_f64(&C[(i + 0) * stride + j + 10]);
                float64x2_t c012 = vld1q_f64(&C[(i + 0) * stride + j + 12]);
                float64x2_t c014 = vld1q_f64(&C[(i + 0) * stride + j + 14]);
                float64x2_t c10 = vld1q_f64(&C[(i + 1) * stride + j + 0]);
                float64x2_t c12 = vld1q_f64(&C[(i + 1) * stride + j + 2]);
                float64x2_t c14 = vld1q_f64(&C[(i + 1) * stride + j + 4]);
                float64x2_t c16 = vld1q_f64(&C[(i + 1) * stride + j + 6]);
                float64x2_t c18 = vld1q_f64(&C[(i + 1) * stride + j + 8]);
                float64x2_t c110 = vld1q_f64(&C[(i + 1) * stride + j + 10]);
                float64x2_t c112 = vld1q_f64(&C[(i + 1) * stride + j + 12]);
                float64x2_t c114 = vld1q_f64(&C[(i + 1) * stride + j + 14]);

                float64x2_t a0 = vdupq_n_f64(A[(i + 0) * stride + k]);
                float64x2_t a1 = vdupq_n_f64(A[(i + 1) * stride + k]);

                float64x2_t b0 = vld1q_f64(&B[k * stride + j + 0]);
                c00 = OUTER_V(c00, INNER_V(a0, b0));
                c10 = OUTER_V(c10, INNER_V(a1, b0));
                float64x2_t b2 = vld1q_f64(&B[k * stride + j + 2]);
                c02 = OUTER_V(c02, INNER_V(a0, b2));
                c12 = OUTER_V(c12, INNER_V(a1, b2));
                float64x2_t b4 = vld1q_f64(&B[k * stride + j + 4]);
                c04 = OUTER_V(c04, INNER_V(a0, b4));
                c14 = OUTER_V(c14, INNER_V(a1, b4));
                float64x2_t b6 = vld1q_f64(&B[k * stride + j + 6]);
                c06 = OUTER_V(c06, INNER_V(a0, b6));
                c16 = OUTER_V(c16, INNER_V(a1, b6));
                float64x2_t b8 = vld1q_f64(&B[k * stride + j + 8]);
                c08 = OUTER_V(c08, INNER_V(a0, b8));
                c18 = OUTER_V(c18, INNER_V(a1, b8));
                float64x2_t b10 = vld1q_f64(&B[k * stride + j + 10]);
                c010 = OUTER_V(c010, INNER_V(a0, b10));
                c110 = OUTER_V(c110, INNER_V(a1, b10));
                float64x2_t b12 = vld1q_f64(&B[k * stride + j + 12]);
                c012 = OUTER_V(c012, INNER_V(a0, b12));
                c112 = OUTER_V(c112, INNER_V(a1, b12));
                float64x2_t b14 = vld1q_f64(&B[k * stride + j + 14]);
                c014 = OUTER_V(c014, INNER_V(a0, b14));
                c114 = OUTER_V(c114, INNER_V(a1, b14));

                vst1q_f64(&C[(i + 0) * stride + j + 0], c00);
                vst1q_f64(&C[(i + 0) * stride + j + 2], c02);
                vst1q_f64(&C[(i + 0) * stride + j + 4], c04);
                vst1q_f64(&C[(i + 0) * stride + j + 6], c06);
                vst1q_f64(&C[(i + 0) * stride + j + 8], c08);
                vst1q_f64(&C[(i + 0) * stride + j + 10], c010);
                vst1q_f64(&C[(i + 0) * stride + j + 12], c012);
                vst1q_f64(&C[(i + 0) * stride + j + 14], c014);
                vst1q_f64(&C[(i + 1) * stride + j + 0], c10);
                vst1q_f64(&C[(i + 1) * stride + j + 2], c12);
                vst1q_f64(&C[(i + 1) * stride + j + 4], c14);
                vst1q_f64(&C[(i + 1) * stride + j + 6], c16);
                vst1q_f64(&C[(i + 1) * stride + j + 8], c18);
                vst1q_f64(&C[(i + 1) * stride + j + 10], c110);
                vst1q_f64(&C[(i + 1) * stride + j + 12], c112);
                vst1q_f64(&C[(i + 1) * stride + j + 14], c114);

                __asm__ volatile("# LLVM-MCA-END");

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
    for (std::size_t i = 0; i < n; i += 2) {
        for (std::size_t j = 0; j < n; j += 16) {
            float64x2_t c00 = vld1q_f64(&C[(i + 0) * stride + j + 0]);
            float64x2_t c02 = vld1q_f64(&C[(i + 0) * stride + j + 2]);
            float64x2_t c04 = vld1q_f64(&C[(i + 0) * stride + j + 4]);
            float64x2_t c06 = vld1q_f64(&C[(i + 0) * stride + j + 6]);
            float64x2_t c08 = vld1q_f64(&C[(i + 0) * stride + j + 8]);
            float64x2_t c010 = vld1q_f64(&C[(i + 0) * stride + j + 10]);
            float64x2_t c012 = vld1q_f64(&C[(i + 0) * stride + j + 12]);
            float64x2_t c014 = vld1q_f64(&C[(i + 0) * stride + j + 14]);
            float64x2_t c10 = vld1q_f64(&C[(i + 1) * stride + j + 0]);
            float64x2_t c12 = vld1q_f64(&C[(i + 1) * stride + j + 2]);
            float64x2_t c14 = vld1q_f64(&C[(i + 1) * stride + j + 4]);
            float64x2_t c16 = vld1q_f64(&C[(i + 1) * stride + j + 6]);
            float64x2_t c18 = vld1q_f64(&C[(i + 1) * stride + j + 8]);
            float64x2_t c110 = vld1q_f64(&C[(i + 1) * stride + j + 10]);
            float64x2_t c112 = vld1q_f64(&C[(i + 1) * stride + j + 12]);
            float64x2_t c114 = vld1q_f64(&C[(i + 1) * stride + j + 14]);

            __asm__ volatile("# LLVM-MCA-BEGIN FWIabc_inner_k_loop");

            for (std::size_t k = 0; k < n; ++k) {
                float64x2_t a0 = vdupq_n_f64(A[(i + 0) * stride + k]);
                float64x2_t a1 = vdupq_n_f64(A[(i + 1) * stride + k]);

                float64x2_t b0 = vld1q_f64(&B[k * stride + j + 0]);
                c00 = OUTER_V(c00, INNER_V(a0, b0));
                c10 = OUTER_V(c10, INNER_V(a1, b0));
                float64x2_t b2 = vld1q_f64(&B[k * stride + j + 2]);
                c02 = OUTER_V(c02, INNER_V(a0, b2));
                c12 = OUTER_V(c12, INNER_V(a1, b2));
                float64x2_t b4 = vld1q_f64(&B[k * stride + j + 4]);
                c04 = OUTER_V(c04, INNER_V(a0, b4));
                c14 = OUTER_V(c14, INNER_V(a1, b4));
                float64x2_t b6 = vld1q_f64(&B[k * stride + j + 6]);
                c06 = OUTER_V(c06, INNER_V(a0, b6));
                c16 = OUTER_V(c16, INNER_V(a1, b6));
                float64x2_t b8 = vld1q_f64(&B[k * stride + j + 8]);
                c08 = OUTER_V(c08, INNER_V(a0, b8));
                c18 = OUTER_V(c18, INNER_V(a1, b8));
                float64x2_t b10 = vld1q_f64(&B[k * stride + j + 10]);
                c010 = OUTER_V(c010, INNER_V(a0, b10));
                c110 = OUTER_V(c110, INNER_V(a1, b10));
                float64x2_t b12 = vld1q_f64(&B[k * stride + j + 12]);
                c012 = OUTER_V(c012, INNER_V(a0, b12));
                c112 = OUTER_V(c112, INNER_V(a1, b12));
                float64x2_t b14 = vld1q_f64(&B[k * stride + j + 14]);
                c014 = OUTER_V(c014, INNER_V(a0, b14));
                c114 = OUTER_V(c114, INNER_V(a1, b14));
            }

            __asm__ volatile("# LLVM-MCA-END");

            vst1q_f64(&C[(i + 0) * stride + j + 0], c00);
            vst1q_f64(&C[(i + 0) * stride + j + 2], c02);
            vst1q_f64(&C[(i + 0) * stride + j + 4], c04);
            vst1q_f64(&C[(i + 0) * stride + j + 6], c06);
            vst1q_f64(&C[(i + 0) * stride + j + 8], c08);
            vst1q_f64(&C[(i + 0) * stride + j + 10], c010);
            vst1q_f64(&C[(i + 0) * stride + j + 12], c012);
            vst1q_f64(&C[(i + 0) * stride + j + 14], c014);
            vst1q_f64(&C[(i + 1) * stride + j + 0], c10);
            vst1q_f64(&C[(i + 1) * stride + j + 2], c12);
            vst1q_f64(&C[(i + 1) * stride + j + 4], c14);
            vst1q_f64(&C[(i + 1) * stride + j + 6], c16);
            vst1q_f64(&C[(i + 1) * stride + j + 8], c18);
            vst1q_f64(&C[(i + 1) * stride + j + 10], c110);
            vst1q_f64(&C[(i + 1) * stride + j + 12], c112);
            vst1q_f64(&C[(i + 1) * stride + j + 14], c114);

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