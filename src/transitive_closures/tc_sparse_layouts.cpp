#include <cstddef>
#include <cstdint>
#include <vector>

#include "transitive_closures.hpp"

void fw_tc_unpacked_csr(std::uint8_t* C, const std::size_t n) {
    std::vector<std::vector<std::uint32_t>> rows(n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (C[i * n + j] != 0) {
                rows[i].push_back(static_cast<std::uint32_t>(j));
            }
        }
    }

    for (std::size_t k = 0; k < n; ++k) {
        const auto& row_k = rows[k];

        for (std::size_t i = 0; i < n; ++i) {
            std::uint8_t* row_i_dense = C + i * n;
            if (row_i_dense[k] == 0) {
                continue;
            }

            auto& row_i = rows[i];
            for (const std::uint32_t j : row_k) {
                if (row_i_dense[j] == 0) {
                    row_i_dense[j] = 1;
                    row_i.push_back(j);
                }
            }
        }
    }
}

void fw_tc_unpacked_bcsr(std::uint8_t* C, const std::size_t n) {
    constexpr std::size_t block_cols = 8;
    const std::size_t blocks_per_row = n / block_cols;

    std::vector<std::vector<std::uint32_t>> row_blocks(n);
    std::vector<std::uint8_t> block_masks(n * blocks_per_row, 0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            std::uint8_t mask = 0;
            for (std::size_t bit = 0; bit < block_cols; ++bit) {
                if (C[i * n + block * block_cols + bit] != 0) {
                    mask |= static_cast<std::uint8_t>(1u << bit);
                }
            }
            if (mask != 0) {
                row_blocks[i].push_back(static_cast<std::uint32_t>(block));
                block_masks[i * blocks_per_row + block] = mask;
            }
        }
    }

    for (std::size_t k = 0; k < n; ++k) {
        const auto& row_k_blocks = row_blocks[k];

        for (std::size_t i = 0; i < n; ++i) {
            std::uint8_t* row_i_dense = C + i * n;
            if (row_i_dense[k] == 0) {
                continue;
            }

            for (const std::uint32_t block : row_k_blocks) {
                const std::size_t mask_idx = i * blocks_per_row + block;
                const std::uint8_t row_k_mask =
                    block_masks[k * blocks_per_row + block];
                const std::uint8_t old_mask = block_masks[mask_idx];
                const std::uint8_t new_bits =
                    static_cast<std::uint8_t>(row_k_mask & ~old_mask);

                if (new_bits == 0) {
                    continue;
                }

                if (old_mask == 0) {
                    row_blocks[i].push_back(block);
                }
                block_masks[mask_idx] =
                    static_cast<std::uint8_t>(old_mask | row_k_mask);

                for (std::size_t bit = 0; bit < block_cols; ++bit) {
                    if ((new_bits & (1u << bit)) != 0) {
                        row_i_dense[block * block_cols + bit] = 1;
                    }
                }
            }
        }
    }
}

void fw_tc_packed_csr(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = n / bits_per_word;

    std::vector<std::vector<std::uint32_t>> rows(n);

    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t* row_i = C + i * words_per_row;
        for (std::size_t word = 0; word < words_per_row; ++word) {
            std::uint64_t bits = row_i[word];
            while (bits != 0) {
                const std::size_t bit =
                    static_cast<std::size_t>(__builtin_ctzll(bits));
                rows[i].push_back(
                    static_cast<std::uint32_t>(word * bits_per_word + bit));
                bits &= bits - 1;
            }
        }
    }

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const auto& row_k = rows[k];

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            auto& row_i_sparse = rows[i];
            for (const std::uint32_t j : row_k) {
                const std::size_t word = j / bits_per_word;
                const std::uint64_t bit_mask =
                    std::uint64_t{1} << (j % bits_per_word);
                if ((row_i[word] & bit_mask) == 0) {
                    row_i[word] |= bit_mask;
                    row_i_sparse.push_back(j);
                }
            }
        }
    }
}

void fw_tc_packed_bcsr(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = n / bits_per_word;

    std::vector<std::vector<std::uint32_t>> row_words(n);

    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t* row_i = C + i * words_per_row;
        for (std::size_t word = 0; word < words_per_row; ++word) {
            if (row_i[word] != 0) {
                row_words[i].push_back(static_cast<std::uint32_t>(word));
            }
        }
    }

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;
        const auto& row_k_words = row_words[k];

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            auto& row_i_words = row_words[i];
            for (const std::uint32_t word : row_k_words) {
                const std::uint64_t old_word = row_i[word];
                const std::uint64_t new_word = old_word | row_k[word];
                if (new_word == old_word) {
                    continue;
                }

                if (old_word == 0) {
                    row_i_words.push_back(word);
                }
                row_i[word] = new_word;
            }
        }
    }
}
