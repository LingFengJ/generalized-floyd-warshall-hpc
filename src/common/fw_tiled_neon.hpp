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
                    // NEON: Broadcast di un singolo double in un vettore da 2 double
                    float64x2_t A_i1_k_v = vdupq_n_f64(A_i1_k);
                    
                    // NEON: Il loop avanza di 2 alla volta
                    for (std::size_t j1 = j; j1 < j + Uj; j1 += 2) {
                        // NEON: Caricamento
                        float64x2_t B_k_j1_v = vld1q_f64(&B[k * stride + j1]);
                        float64x2_t C_i1_j1_v = vld1q_f64(&C[i1 * stride + j1]);

                        float64x2_t res_0 = INNER_V(A_i1_k_v, B_k_j1_v);
                        float64x2_t res_1 = OUTER_V(C_i1_j1_v, res_0);

                        // NEON: Salvataggio
                        vst1q_f64(&C[i1 * stride + j1], res_1);
                    }
                }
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
                        
                        // NEON: Il loop avanza di 2 alla volta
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