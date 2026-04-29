#pragma once

#include <cstddef>  // for std::size_t
#include <cstdint>  // for std::uint8_t

void fw_tc_baseline_unpacked(std::uint8_t* C, std::size_t n);
void fw_tc_baseline_packed(std::uint8_t* C, std::size_t n);
