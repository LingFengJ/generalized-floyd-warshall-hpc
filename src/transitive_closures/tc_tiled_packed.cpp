#include <cstddef>
#include <cstdint>

#include "transitive_closures.hpp"

namespace {

constexpr std::size_t kBitsPerWord = 64;
constexpr std::size_t kTileBits = 64;

void update_tile(std::uint64_t* C, const std::size_t words_per_row,
                 const std::size_t row_begin, const std::size_t k_begin,
                 const std::size_t col_word) {
    for (std::size_t k = k_begin; k < k_begin + kTileBits; ++k) {
        const std::size_t k_word = k / kBitsPerWord;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % kBitsPerWord);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = row_begin; i < row_begin + kTileBits; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) != 0) {
                row_i[col_word] |= row_k[col_word];
            }
        }
    }
}

}  // namespace

void fw_tc_packed_tiled(std::uint64_t* C, const std::size_t n) {
    const std::size_t words_per_row = n / kBitsPerWord;
    const std::size_t tiles = n / kTileBits;

    for (std::size_t k_tile = 0; k_tile < tiles; ++k_tile) {
        const std::size_t k_begin = k_tile * kTileBits;

        update_tile(C, words_per_row, k_begin, k_begin, k_tile);

        for (std::size_t j_tile = 0; j_tile < tiles; ++j_tile) {
            if (j_tile == k_tile) continue;
            update_tile(C, words_per_row, k_begin, k_begin, j_tile);
        }

        for (std::size_t i_tile = 0; i_tile < tiles; ++i_tile) {
            if (i_tile == k_tile) continue;
            update_tile(C, words_per_row, i_tile * kTileBits, k_begin, k_tile);
        }

        for (std::size_t i_tile = 0; i_tile < tiles; ++i_tile) {
            if (i_tile == k_tile) continue;
            const std::size_t row_begin = i_tile * kTileBits;
            for (std::size_t j_tile = 0; j_tile < tiles; ++j_tile) {
                if (j_tile == k_tile) continue;
                update_tile(C, words_per_row, row_begin, k_begin, j_tile);
            }
        }
    }
}
