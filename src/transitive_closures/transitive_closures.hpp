#pragma once

#include <cstddef>
#include <cstdint>

void fw_tc_baseline_unpacked(std::uint8_t* C, std::size_t n);
void fw_tc_baseline_packed(std::uint64_t* C, std::size_t n);
void fw_tc_avx512(std::uint64_t* C, std::size_t n);