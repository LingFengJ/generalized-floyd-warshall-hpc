#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "transitive_closures.hpp"
#include "tc_packed_bdl_layout.hpp"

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

void fw_tc_packed_bdl_word(std::uint64_t* C, const std::size_t n) {
    const std::size_t words = tc_packed_bdl::words_per_row(n);
    const std::size_t row_blocks = n / tc_packed_bdl::kRowBlock;
    const std::size_t word_blocks = words / tc_packed_bdl::kWordBlock;
    const std::size_t bytes = n * words * sizeof(std::uint64_t);
    auto* bdl_matrix = static_cast<std::uint64_t*>(
        std::aligned_alloc(64, bytes));

    tc_packed_bdl::convert_to_bdl(C, bdl_matrix, n);

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / tc_packed_bdl::kBitsPerWord;
        const std::uint64_t k_mask =
            std::uint64_t{1} << (k % tc_packed_bdl::kBitsPerWord);
        const std::size_t k_row_block = k / tc_packed_bdl::kRowBlock;
        const std::size_t k_row = k % tc_packed_bdl::kRowBlock;
        const std::size_t k_word_block = k_word / tc_packed_bdl::kWordBlock;
        const std::size_t k_word_offset = k_word % tc_packed_bdl::kWordBlock;

        for (std::size_t br = 0; br < row_blocks; ++br) {
            const std::uint64_t* active_block = tc_packed_bdl::block(
                bdl_matrix, br, k_word_block, word_blocks);

            bool active[tc_packed_bdl::kRowBlock] = {};
            unsigned active_mask = 0;
            for (std::size_t r = 0; r < tc_packed_bdl::kRowBlock; ++r) {
                active[r] =
                    (active_block[r * tc_packed_bdl::kWordBlock +
                                  k_word_offset] &
                     k_mask) != 0;
                active_mask |= static_cast<unsigned>(active[r]) << r;
            }
            if (active_mask == 0) {
                continue;
            }

            for (std::size_t bw = 0; bw < word_blocks; ++bw) {
                const std::uint64_t* row_k_block = tc_packed_bdl::block(
                    bdl_matrix, k_row_block, bw, word_blocks);
                const std::uint64_t* row_k =
                    row_k_block + k_row * tc_packed_bdl::kWordBlock;
                std::uint64_t* dest_block =
                    tc_packed_bdl::block(bdl_matrix, br, bw, word_blocks);

                for (std::size_t r = 0; r < tc_packed_bdl::kRowBlock; ++r) {
                    if (!active[r]) {
                        continue;
                    }
                    std::uint64_t* row_i =
                        dest_block + r * tc_packed_bdl::kWordBlock;
                    for (std::size_t w = 0; w < tc_packed_bdl::kWordBlock; ++w) {
                        row_i[w] |= row_k[w];
                    }
                }
            }
        }
    }

    tc_packed_bdl::convert_from_bdl(bdl_matrix, C, n);
    std::free(bdl_matrix);
}
