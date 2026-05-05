#pragma once

#include <cstddef>
#include <cstdint>

void fw_tc_baseline_unpacked(std::uint8_t* C, std::size_t n);
void fw_tc_baseline_packed(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_packed(std::uint64_t* C, std::size_t n);
void fw_tc_avx512_optimized(std::uint64_t* __restrict__ C, const std::size_t n, const std::size_t words_per_row);