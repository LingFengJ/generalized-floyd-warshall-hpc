#pragma once

#include <cstddef>
#include <cstdint>

void fw_sp_baseline(double* C, std::size_t n);

void fw_sp_tiled_fwi(double* C, std::size_t n);
void fw_sp_tiled_fwi_unrolled(double* C, std::size_t n);
void fw_sp_tiled_fwt(double* C, std::size_t n);
void fw_sp_tiled_fwt_unrolled(double* C, std::size_t n);
void fw_sp_tiled_fwd(double* C, std::size_t n);
void fw_sp_tiled_fwd_unrolled(double* C, std::size_t n);
void fw_sp_morton(double* C, std::size_t n);
void fw_sp_tiled_bdl(double* C, std::size_t n);

void fw_sp_tiled_fwi_avx2(double* C, std::size_t n);
void fw_sp_tiled_fwi_avx2_unrolled(double* C, std::size_t n);
void fw_sp_tiled_fwt_avx2(double* C, std::size_t n);
void fw_sp_tiled_fwt_avx2_unrolled(double* C, std::size_t n);
void fw_sp_tiled_fwd_avx2(double* C, std::size_t n);
void fw_sp_tiled_fwd_avx2_unrolled(double* C, std::size_t n);
void fw_sp_morton_avx2(double* C, std::size_t n);
void fw_sp_tiled_bdl_avx2(double* C, std::size_t n);

void fw_sp_tiled_fwi_avx2_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwi_avx2_unrolled_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwt_avx2_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwt_avx2_unrolled_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwd_avx2_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwd_avx2_unrolled_skipstore(double* C, std::size_t n);
void fw_sp_morton_avx2_skipstore(double* C, std::size_t n);
void fw_sp_tiled_bdl_avx2_skipstore(double* C, std::size_t n);

void fw_sp_tiled_fwi_avx512(double* C, std::size_t n);
void fw_sp_tiled_fwi_avx512_unrolled(double* C, std::size_t n);
void fw_sp_tiled_fwt_avx512(double* C, std::size_t n);
void fw_sp_tiled_fwt_avx512_unrolled(double* C, std::size_t n);
void fw_sp_tiled_fwd_avx512(double* C, std::size_t n);
void fw_sp_tiled_fwd_avx512_unrolled(double* C, std::size_t n);
void fw_sp_morton_avx512(double* C, std::size_t n);
void fw_sp_tiled_bdl_avx512(double* C, std::size_t n);

void fw_sp_tiled_fwi_avx512_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwi_avx512_unrolled_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwt_avx512_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwt_avx512_unrolled_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwd_avx512_skipstore(double* C, std::size_t n);
void fw_sp_tiled_fwd_avx512_unrolled_skipstore(double* C, std::size_t n);
void fw_sp_morton_avx512_skipstore(double* C, std::size_t n);
void fw_sp_tiled_bdl_avx512_skipstore(double* C, std::size_t n);

void fw_sp_tiled_fwi_neon(double* C, std::size_t n);
void fw_sp_tiled_fwi_neon_unrolled(double* C, std::size_t n);
void fw_sp_tiled_fwt_neon(double* C, std::size_t n);
void fw_sp_tiled_fwt_neon_unrolled(double* C, std::size_t n);
void fw_sp_tiled_fwd_neon(double* C, std::size_t n);
void fw_sp_tiled_fwd_neon_unrolled(double* C, std::size_t n);
void fw_sp_morton_neon(double* C, std::size_t n);
void fw_sp_tiled_bdl_neon(double* C, std::size_t n);

void fw_sp_external_comparison(std::int64_t* C, std::size_t n);

// basic optimizations
void fw_sp_blocked(double* C, const std::size_t n);
void fw_sp_avx512(double* C, const std::size_t n);
void fw_sp_blocked_avx512(double* C, const std::size_t n);