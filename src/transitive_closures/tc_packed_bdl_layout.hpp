#pragma once

#include <cstddef>
#include <cstdint>

namespace tc_packed_bdl {

constexpr std::size_t kBitsPerWord = 64;
constexpr std::size_t kRowBlock = 8;
constexpr std::size_t kWordBlock = 8;

inline std::size_t words_per_row(const std::size_t n) {
    return n / kBitsPerWord;
}

inline std::size_t block_offset(const std::size_t row_block,
                                const std::size_t word_block,
                                const std::size_t word_blocks) {
    return (row_block * word_blocks + word_block) * kRowBlock * kWordBlock;
}

inline std::uint64_t* block(std::uint64_t* matrix,
                            const std::size_t row_block,
                            const std::size_t word_block,
                            const std::size_t word_blocks) {
    return matrix + block_offset(row_block, word_block, word_blocks);
}

inline const std::uint64_t* block(const std::uint64_t* matrix,
                                  const std::size_t row_block,
                                  const std::size_t word_block,
                                  const std::size_t word_blocks) {
    return matrix + block_offset(row_block, word_block, word_blocks);
}

inline void convert_to_bdl(const std::uint64_t* src, std::uint64_t* dst,
                           const std::size_t n) {
    const std::size_t words = words_per_row(n);
    const std::size_t row_blocks = n / kRowBlock;
    const std::size_t word_blocks = words / kWordBlock;

    for (std::size_t br = 0; br < row_blocks; ++br) {
        for (std::size_t bw = 0; bw < word_blocks; ++bw) {
            std::uint64_t* dst_block = block(dst, br, bw, word_blocks);
            for (std::size_t r = 0; r < kRowBlock; ++r) {
                for (std::size_t w = 0; w < kWordBlock; ++w) {
                    dst_block[r * kWordBlock + w] =
                        src[(br * kRowBlock + r) * words + bw * kWordBlock + w];
                }
            }
        }
    }
}

inline void convert_from_bdl(const std::uint64_t* src, std::uint64_t* dst,
                             const std::size_t n) {
    const std::size_t words = words_per_row(n);
    const std::size_t row_blocks = n / kRowBlock;
    const std::size_t word_blocks = words / kWordBlock;

    for (std::size_t br = 0; br < row_blocks; ++br) {
        for (std::size_t bw = 0; bw < word_blocks; ++bw) {
            const std::uint64_t* src_block = block(src, br, bw, word_blocks);
            for (std::size_t r = 0; r < kRowBlock; ++r) {
                for (std::size_t w = 0; w < kWordBlock; ++w) {
                    dst[(br * kRowBlock + r) * words + bw * kWordBlock + w] =
                        src_block[r * kWordBlock + w];
                }
            }
        }
    }
}

}  // namespace tc_packed_bdl
