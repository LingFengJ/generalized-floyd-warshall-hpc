#include <cstddef>
#include <cstdint>

#include "transitive_closures.hpp"

void fw_tc_baseline_packed(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}

void fw_tc_baseline_packed_unrolled(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t unroll = 8;
    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            std::size_t word = 0;
            for (; word + unroll <= words_per_row; word += unroll) {
                row_i[word + 0] |= row_k[word + 0];
                row_i[word + 1] |= row_k[word + 1];
                row_i[word + 2] |= row_k[word + 2];
                row_i[word + 3] |= row_k[word + 3];
                row_i[word + 4] |= row_k[word + 4];
                row_i[word + 5] |= row_k[word + 5];
                row_i[word + 6] |= row_k[word + 6];
                row_i[word + 7] |= row_k[word + 7];
            }

            for (; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}
