#pragma once

#include <cstddef>

void fw_bp_baseline(double* C, std::size_t n);

void fw_bp_tiled_fwi(double* C, std::size_t n);
void fw_bp_tiled_fwi_unrolled(double* C, std::size_t n);
void fw_bp_tiled_fwt(double* C, std::size_t n);
void fw_bp_tiled_fwt_unrolled(double* C, std::size_t n);
void fw_bp_tiled_fwd(double* C, std::size_t n);
void fw_bp_tiled_fwd_unrolled(double* C, std::size_t n);
void fw_bp_morton(double* C, std::size_t n);
void fw_bp_tiled_bdl(double* C, std::size_t n);

void fw_bp_tiled_fwi_avx2(double* C, std::size_t n);
void fw_bp_tiled_fwi_avx2_unrolled(double* C, std::size_t n);
void fw_bp_tiled_fwt_avx2(double* C, std::size_t n);
void fw_bp_tiled_fwt_avx2_unrolled(double* C, std::size_t n);
void fw_bp_tiled_fwd_avx2(double* C, std::size_t n);
void fw_bp_tiled_fwd_avx2_unrolled(double* C, std::size_t n);
void fw_bp_morton_avx2(double* C, std::size_t n);
void fw_bp_tiled_bdl_avx2(double* C, std::size_t n);

void fw_bp_tiled_fwi_avx2_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwi_avx2_unrolled_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwt_avx2_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwt_avx2_unrolled_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwd_avx2_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwd_avx2_unrolled_skipstore(double* C, std::size_t n);
void fw_bp_morton_avx2_skipstore(double* C, std::size_t n);
void fw_bp_tiled_bdl_avx2_skipstore(double* C, std::size_t n);

void fw_bp_tiled_fwi_avx512(double* C, std::size_t n);
void fw_bp_tiled_fwi_avx512_unrolled(double* C, std::size_t n);
void fw_bp_tiled_fwt_avx512(double* C, std::size_t n);
void fw_bp_tiled_fwt_avx512_unrolled(double* C, std::size_t n);
void fw_bp_tiled_fwd_avx512(double* C, std::size_t n);
void fw_bp_tiled_fwd_avx512_unrolled(double* C, std::size_t n);
void fw_bp_morton_avx512(double* C, std::size_t n);
void fw_bp_tiled_bdl_avx512(double* C, std::size_t n);

void fw_bp_tiled_fwi_avx512_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwi_avx512_unrolled_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwt_avx512_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwt_avx512_unrolled_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwd_avx512_skipstore(double* C, std::size_t n);
void fw_bp_tiled_fwd_avx512_unrolled_skipstore(double* C, std::size_t n);
void fw_bp_morton_avx512_skipstore(double* C, std::size_t n);
void fw_bp_tiled_bdl_avx512_skipstore(double* C, std::size_t n);

void fw_bp_tiled_fwi_neon(double* C, std::size_t n);
void fw_bp_tiled_fwi_neon_unrolled(double* C, std::size_t n);
void fw_bp_tiled_fwt_neon(double* C, std::size_t n);
void fw_bp_tiled_fwt_neon_unrolled(double* C, std::size_t n);
void fw_bp_tiled_fwd_neon(double* C, std::size_t n);
void fw_bp_tiled_fwd_neon_unrolled(double* C, std::size_t n);
void fw_bp_morton_neon(double* C, std::size_t n);
void fw_bp_tiled_bdl_neon(double* C, std::size_t n);
