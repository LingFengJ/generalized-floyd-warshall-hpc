#pragma once

#include <cstddef>

void fw_sp_baseline(double* C, std::size_t n);

void fw_sp_tiled_fwi(double* C, std::size_t n);

void fw_sp_tiled_fwi_avx2(double* C, std::size_t n);

void fw_sp_tiled_fwt(double* C, std::size_t n);

void fw_sp_tiled_fwt_avx2(double* C, std::size_t n);

void fw_sp_tiled_fwd(double* C, std::size_t n);

void fw_sp_tiled_fwd_avx2(double* C, std::size_t n);
