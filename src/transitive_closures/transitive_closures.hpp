#pragma once

#include <cstddef>
#include <cstdint>

void fw_tc_baseline_unpacked(std::uint8_t* C, std::size_t n);
void fw_tc_baseline_packed(std::uint64_t* C, std::size_t n);
void fw_tc_baseline_packed_unrolled(std::uint64_t* C, std::size_t n);
void fw_tc_baseline_packed_row_block4_basic(std::uint64_t* C, std::size_t n);
void fw_tc_baseline_packed_row_block4(std::uint64_t* C, std::size_t n);
void fw_tc_baseline_packed_row_block4_early_stop(std::uint64_t* C,
                                                 std::size_t n);
void fw_tc_unpacked_csr(std::uint8_t* C, std::size_t n);
void fw_tc_unpacked_bcsr(std::uint8_t* C, std::size_t n);
void fw_tc_unpacked_tiled_fwi(std::uint8_t* C, std::size_t n);
void fw_tc_unpacked_tiled_fwt(std::uint8_t* C, std::size_t n);
void fw_tc_unpacked_tiled_fwd(std::uint8_t* C, std::size_t n);
void fw_tc_unpacked_morton(std::uint8_t* C, std::size_t n);
void fw_tc_unpacked_bdl_layout(std::uint8_t* C, std::size_t n);
void fw_tc_unpacked_avx2(std::uint8_t* C, std::size_t n);
void fw_tc_packed_csr(std::uint64_t* C, std::size_t n);
void fw_tc_packed_bcsr(std::uint64_t* C, std::size_t n);
void fw_tc_packed_tiled(std::uint64_t* C, std::size_t n);
void fw_tc_packed_bdl_word(std::uint64_t* C, std::size_t n);
void fw_tc_packed_avx2(std::uint64_t* C, std::size_t n);
void fw_tc_packed_avx2_unrolled(std::uint64_t* C, std::size_t n);
void fw_tc_packed_avx2_tiled(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_packed(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_packed_unrolled(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_packed_store_skip(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_packed_row_block4_basic(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_packed_row_block4(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_packed_row_block8_basic(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_packed_row_block8_early_stop(std::uint64_t* C,
                                               std::size_t n);
void fw_tc_avx512_packed_bdl_word(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_optimized(std::uint64_t* __restrict__ C, const std::size_t n, const std::size_t words_per_row);
