#include <cstddef>
#include <cstdint>

#include "transitive_closures.hpp"

void fw_tc_baseline_packed(std::uint8_t* C, const std::size_t n) {
    const std::size_t bytes_per_row = (n + 7) / 8;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_byte = k / 8;
        const std::uint8_t k_mask = static_cast<std::uint8_t>(1u << (k % 8));
        const std::uint8_t* row_k = C + k * bytes_per_row;

        for (std::size_t i = 0; i < n; ++i) {
            std::uint8_t* row_i = C + i * bytes_per_row;
            if ((row_i[k_byte] & k_mask) == 0) {
                continue;
            }

            for (std::size_t byte = 0; byte < bytes_per_row; ++byte) {
                row_i[byte] |= row_k[byte];
            }
        }
    }
}
