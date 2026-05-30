#include <cstddef>
#include <vector>
#include <cstdlib>
#include "bottleneck_paths/bottleneck_paths.hpp"

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// MUST BE DEFINED BEFORE common/fw_tiled_scalar.hpp IS INCLUDED!!!
#define INNER(a, b) MIN(a, b)
#define OUTER(a, b) MAX(a, b)

#include "common/fw_tiled_scalar.hpp"
#include "util.hpp"

void fw_bp_tiled_fwi(double* C, const std::size_t n) { FWI(C, C, C, n, n); }
void fw_bp_tiled_fwi_unrolled(double* C, std::size_t n) { FWI_unrolled(C, C, C, n, n); }
void fw_bp_tiled_fwt(double* C, const std::size_t n) { FWT(C, C, C, n, n); }
void fw_bp_tiled_fwt_unrolled(double* C, const std::size_t n) { FWT_unrolled(C, C, C, n, n); }
void fw_bp_tiled_fwd(double* C, const std::size_t n) { FWD(C, C, C, n, n); }
void fw_bp_tiled_fwd_unrolled(double* C, const std::size_t n) { FWD_unrolled(C, C, C, n, n); }

void fw_bp_morton(double* C, const std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* morton_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBlockMorton(C, morton_matrix, n, L1);
    FWR_Scalar(morton_matrix, morton_matrix, morton_matrix, n);
    convertFromBlockMorton(morton_matrix, C, n, L1);

    std::free(morton_matrix);
}

void fw_bp_tiled_bdl(double* C, const std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* bdl_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBDL(C, bdl_matrix, n, L2);
    FWD_BDL_Scalar(bdl_matrix, n);
    convertFromBDL(bdl_matrix, C, n, L2);

    std::free(bdl_matrix);
}

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

// MUST BE DEFINED BEFORE common/fw_tiled_avx2.hpp IS INCLUDED!!!
#define INNER_V(a, b) _mm256_min_pd(a, b)
#define OUTER_V(a, b) _mm256_max_pd(a, b)
#include "common/fw_tiled_avx2.hpp"

void fw_bp_tiled_fwi_avx2(double* C, const std::size_t n) { FWI_AVX2(C, C, C, n, n); }
void fw_bp_tiled_fwi_avx2_unrolled(double* C, const std::size_t n) { FWI_AVX2_unrolled(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx2(double* C, const std::size_t n) { FWT_AVX2(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx2_unrolled(double* C, const std::size_t n) { FWT_AVX2_unrolled(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx2(double* C, const std::size_t n) { FWD_AVX2(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx2_unrolled(double* C, const std::size_t n) { FWD_AVX2_unrolled(C, C, C, n, n); }

void fw_bp_tiled_fwi_avx2_skipstore(double* C, const std::size_t n) { FWI_AVX2_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwi_avx2_unrolled_skipstore(double* C, const std::size_t n) { FWI_AVX2_unrolled_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx2_skipstore(double* C, const std::size_t n) { FWT_AVX2_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx2_unrolled_skipstore(double* C, const std::size_t n) { FWT_AVX2_unrolled_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx2_skipstore(double* C, const std::size_t n) { FWD_AVX2_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx2_unrolled_skipstore(double* C, const std::size_t n) { FWD_AVX2_unrolled_skipstore(C, C, C, n, n); }

void fw_bp_morton_avx2(double* C, std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* morton_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBlockMorton(C, morton_matrix, n, L1);
    FWR_AVX2(morton_matrix, morton_matrix, morton_matrix, n);
    convertFromBlockMorton(morton_matrix, C, n, L1);

    std::free(morton_matrix);
}

void fw_bp_morton_avx2_skipstore(double* C, std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* morton_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBlockMorton(C, morton_matrix, n, L1);
    FWR_AVX2_skipstore(morton_matrix, morton_matrix, morton_matrix, n);
    convertFromBlockMorton(morton_matrix, C, n, L1);

    std::free(morton_matrix);
}

void fw_bp_tiled_bdl_avx2(double* C, const std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* bdl_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBDL(C, bdl_matrix, n, L2);
    FWD_BDL_AVX2(bdl_matrix, n);
    convertFromBDL(bdl_matrix, C, n, L2);

    std::free(bdl_matrix);
}

void fw_bp_tiled_bdl_avx2_skipstore(double* C, const std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* bdl_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBDL(C, bdl_matrix, n, L2);
    FWD_BDL_AVX2_skipstore(bdl_matrix, n);
    convertFromBDL(bdl_matrix, C, n, L2);

    std::free(bdl_matrix);
}

#undef INNER_V
#undef OUTER_V

#if defined(__AVX512F__)
#define INNER_V(a, b) _mm512_min_pd(a, b)
#define OUTER_V(a, b) _mm512_max_pd(a, b)
#include "common/fw_tiled_avx512.hpp"

void fw_bp_tiled_fwi_avx512(double* C, const std::size_t n) { FWI_AVX512(C, C, C, n, n); }
void fw_bp_tiled_fwi_avx512_unrolled(double* C, const std::size_t n) { FWI_AVX512_unrolled(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx512(double* C, const std::size_t n) { FWT_AVX512(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx512_unrolled(double* C, const std::size_t n) { FWT_AVX512_unrolled(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx512(double* C, const std::size_t n) { FWD_AVX512(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx512_unrolled(double* C, const std::size_t n) { FWD_AVX512_unrolled(C, C, C, n, n); }

void fw_bp_tiled_fwi_avx512_skipstore(double* C, const std::size_t n) { FWI_AVX512_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwi_avx512_unrolled_skipstore(double* C, const std::size_t n) { FWI_AVX512_unrolled_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx512_skipstore(double* C, const std::size_t n) { FWT_AVX512_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx512_unrolled_skipstore(double* C, const std::size_t n) { FWT_AVX512_unrolled_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx512_skipstore(double* C, const std::size_t n) { FWD_AVX512_skipstore(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx512_unrolled_skipstore(double* C, const std::size_t n) { FWD_AVX512_unrolled_skipstore(C, C, C, n, n); }

void fw_bp_morton_avx512(double* C, std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* morton_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBlockMorton(C, morton_matrix, n, L1);
    FWR_AVX512(morton_matrix, morton_matrix, morton_matrix, n);
    convertFromBlockMorton(morton_matrix, C, n, L1);

    std::free(morton_matrix);
}

void fw_bp_morton_avx512_skipstore(double* C, std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* morton_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBlockMorton(C, morton_matrix, n, L1);
    FWR_AVX512_skipstore(morton_matrix, morton_matrix, morton_matrix, n);
    convertFromBlockMorton(morton_matrix, C, n, L1);

    std::free(morton_matrix);
}

void fw_bp_tiled_bdl_avx512(double* C, const std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* bdl_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBDL(C, bdl_matrix, n, L2);
    FWD_BDL_AVX512(bdl_matrix, n);
    convertFromBDL(bdl_matrix, C, n, L2);

    std::free(bdl_matrix);
}

void fw_bp_tiled_bdl_avx512_skipstore(double* C, const std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* bdl_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBDL(C, bdl_matrix, n, L2);
    FWD_BDL_AVX512_skipstore(bdl_matrix, n);
    convertFromBDL(bdl_matrix, C, n, L2);

    std::free(bdl_matrix);
}
#else
void fw_bp_tiled_fwi_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }
void fw_bp_tiled_fwi_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }
void fw_bp_morton_avx512(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_morton_avx512_skipstore(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_avx512(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }
void fw_bp_tiled_bdl_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }
#endif

// Fallback for NEON if compiled on x86
void fw_bp_tiled_fwi_neon(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_neon_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_neon(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_neon_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_neon(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_neon_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }

void fw_bp_morton_neon(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_neon(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }

#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>

#define INNER_V(a, b) vminnmq_f64(a, b)
#define OUTER_V(a, b) vmaxnmq_f64(a, b)
#include "common/fw_tiled_neon.hpp"

void fw_bp_tiled_fwi_neon(double* C, const std::size_t n) { FWI_NEON(C, C, C, n, n); }
void fw_bp_tiled_fwi_neon_unrolled(double* C, std::size_t n) { FWI_NEON_unrolled(C, C, C, n, n); }
void fw_bp_tiled_fwt_neon(double* C, const std::size_t n) { FWT_NEON(C, C, C, n, n); }
void fw_bp_tiled_fwt_neon_unrolled(double* C, const std::size_t n) { FWT_NEON_unrolled(C, C, C, n, n); }
void fw_bp_tiled_fwd_neon(double* C, const std::size_t n) { FWD_NEON(C, C, C, n, n); }
void fw_bp_tiled_fwd_neon_unrolled(double* C, const std::size_t n) { FWD_NEON_unrolled(C, C, C, n, n); }

void fw_bp_morton_neon(double* C, std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* morton_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBlockMorton(C, morton_matrix, n, L1);
    FWR_NEON(morton_matrix, morton_matrix, morton_matrix, n);
    convertFromBlockMorton(morton_matrix, C, n, L1);

    std::free(morton_matrix);
}

void fw_bp_tiled_bdl_neon(double* C, const std::size_t n) {
    std::size_t bytes = n * n * sizeof(double);
    double* bdl_matrix = static_cast<double*>(std::aligned_alloc(64, bytes));

    convertToBDL(C, bdl_matrix, n, L2);
    FWD_BDL_NEON(bdl_matrix, n);
    convertFromBDL(bdl_matrix, C, n, L2);

    std::free(bdl_matrix);
}

// Fallback for AVX
void fw_bp_tiled_fwi_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx2_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx2_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx2_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }

void fw_bp_morton_avx2(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_avx2(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }

void fw_bp_tiled_fwi_avx2_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx2_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx2_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx2_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx2_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx2_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }
void fw_bp_morton_avx2_skipstore(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_avx2_skipstore(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }

void fw_bp_tiled_fwi_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }
void fw_bp_tiled_fwi_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }
void fw_bp_morton_avx512(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_morton_avx512_skipstore(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_avx512(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }
void fw_bp_tiled_bdl_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }

#else
void fw_bp_tiled_fwi_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx2_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx2_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx2_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }

void fw_bp_morton_avx2(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_avx2(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }

void fw_bp_tiled_fwi_avx2_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx2_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx2_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx2_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx2_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx2_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }
void fw_bp_morton_avx2_skipstore(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_avx2_skipstore(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }

void fw_bp_tiled_fwi_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx512(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx512_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }
void fw_bp_tiled_fwi_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_avx512_unrolled_skipstore(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }
void fw_bp_morton_avx512(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_morton_avx512_skipstore(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_avx512(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }
void fw_bp_tiled_bdl_avx512_skipstore(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }

void fw_bp_tiled_fwi_neon(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwi_neon_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwi_unrolled(C, n); }
void fw_bp_tiled_fwt_neon(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwt_neon_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwt_unrolled(C, n); }
void fw_bp_tiled_fwd_neon(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }
void fw_bp_tiled_fwd_neon_unrolled(double* C, const std::size_t n) { fw_bp_tiled_fwd_unrolled(C, n); }

void fw_bp_morton_neon(double* C, std::size_t n) { fw_bp_morton(C, n); }
void fw_bp_tiled_bdl_neon(double* C, const std::size_t n) { fw_bp_tiled_bdl(C, n); }

#endif
