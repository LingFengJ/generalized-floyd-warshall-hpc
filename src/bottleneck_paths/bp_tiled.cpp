#include <cstddef>
#include "bottleneck_paths/bottleneck_paths.hpp"

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// MUST BE DEFINED BEFORE common/fw_tiled_scalar.hpp IS INCLUDED!!!
#define INNER(a, b) MIN(a, b)
#define OUTER(a, b) MAX(a, b)

#include "common/fw_tiled_scalar.hpp"

void fw_bp_tiled_fwi(double* C, const std::size_t n) { FWI(C, C, C, n, n); }
void fw_bp_tiled_fwt(double* C, const std::size_t n) { FWT(C, C, C, n, n); }
void fw_bp_tiled_fwd(double* C, const std::size_t n) { FWD(C, C, C, n, n); }

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

// MUST BE DEFINED BEFORE common/fw_tiled_avx2.hpp IS INCLUDED!!!
#define INNER_V(a, b) _mm256_min_pd(a, b)
#define OUTER_V(a, b) _mm256_max_pd(a, b)
#include "common/fw_tiled_avx2.hpp"

void fw_bp_tiled_fwi_avx2(double* C, const std::size_t n) { FWI_AVX2(C, C, C, n, n); }
void fw_bp_tiled_fwt_avx2(double* C, const std::size_t n) { FWT_AVX2(C, C, C, n, n); }
void fw_bp_tiled_fwd_avx2(double* C, const std::size_t n) { FWD_AVX2(C, C, C, n, n); }

#elif defined(__aarch64__) || defined(_M_ARM64)
// TODO: include <arm_neon.h> e develop "common/fw_tiled_neon.hpp"

// Fallback to scalar tiled version
void fw_bp_tiled_fwi_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwt_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwd_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }

#else
// Fallback to scalar tiled version
void fw_bp_tiled_fwi_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwi(C, n); }
void fw_bp_tiled_fwt_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwt(C, n); }
void fw_bp_tiled_fwd_avx2(double* C, const std::size_t n) { fw_bp_tiled_fwd(C, n); }

#endif