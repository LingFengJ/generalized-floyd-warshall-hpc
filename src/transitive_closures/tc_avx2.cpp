#include <cstddef>
#include <cstdint>

#include "transitive_closures.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace {

constexpr std::size_t kBitsPerWord = 64;
constexpr std::size_t kWordsPerAvx2Vec = 4;
constexpr std::size_t kTileBits = 64;

void update_word_tile(std::uint64_t* C, const std::size_t words_per_row,
                      const std::size_t row_begin,
                      const std::size_t k_begin,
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

void update_avx2_tile(std::uint64_t* C, const std::size_t words_per_row,
                      const std::size_t row_begin,
                      const std::size_t k_begin,
                      const std::size_t col_word) {
    for (std::size_t k = k_begin; k < k_begin + kTileBits; ++k) {
        const std::size_t k_word = k / kBitsPerWord;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % kBitsPerWord);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = row_begin; i < row_begin + kTileBits; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            const __m256i current = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(row_i + col_word));
            const __m256i via_k = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(row_k + col_word));
            _mm256_store_si256(reinterpret_cast<__m256i*>(row_i + col_word),
                               _mm256_or_si256(current, via_k));
        }
    }
}

void update_tiled_columns(std::uint64_t* C, const std::size_t words_per_row,
                          const std::size_t row_begin,
                          const std::size_t k_begin,
                          const std::size_t k_word) {
    std::size_t col_word = 0;
    while (col_word < words_per_row) {
        if (col_word % kWordsPerAvx2Vec == 0 &&
            col_word + kWordsPerAvx2Vec <= words_per_row &&
            (k_word < col_word || k_word >= col_word + kWordsPerAvx2Vec)) {
            update_avx2_tile(C, words_per_row, row_begin, k_begin, col_word);
            col_word += kWordsPerAvx2Vec;
        } else {
            if (col_word != k_word) {
                update_word_tile(C, words_per_row, row_begin, k_begin, col_word);
            }
            ++col_word;
        }
    }
}

}  // namespace

void fw_tc_unpacked_avx2(std::uint8_t* C, const std::size_t n) {
    constexpr std::size_t bytes_per_vec = 32;

    for (std::size_t k = 0; k < n; ++k) {
        const std::uint8_t* row_k = C + k * n;
        for (std::size_t i = 0; i < n; ++i) {
            std::uint8_t* row_i = C + i * n;
            if (row_i[k] == 0) {
                continue;
            }

            for (std::size_t j = 0; j < n; j += bytes_per_vec) {
                const __m256i current =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_i + j));
                const __m256i via_k =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_k + j));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row_i + j),
                                    _mm256_or_si256(current, via_k));
            }
        }
    }
}

void fw_tc_packed_avx2(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t words_per_vec = 4;
    const std::size_t words_per_row = n / bits_per_word;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + k * words_per_row;

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word < words_per_row; word += words_per_vec) {
                const __m256i current = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(row_i + word));
                const __m256i via_k = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(row_k + word));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row_i + word),
                                    _mm256_or_si256(current, via_k));
            }
        }
    }
}

void fw_tc_packed_avx2_unrolled(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t words_per_vec = 4;
    constexpr std::size_t unroll = 4;
    const std::size_t words_per_row = n / bits_per_word;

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
            for (; word + unroll * words_per_vec <= words_per_row;
                 word += unroll * words_per_vec) {
                const __m256i current0 = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_i + word));
                const __m256i via_k0 = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_k + word));
                const __m256i current1 = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_i + word + words_per_vec));
                const __m256i via_k1 = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_k + word + words_per_vec));
                const __m256i current2 = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_i + word + 2 * words_per_vec));
                const __m256i via_k2 = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_k + word + 2 * words_per_vec));
                const __m256i current3 = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_i + word + 3 * words_per_vec));
                const __m256i via_k3 = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_k + word + 3 * words_per_vec));

                _mm256_store_si256(reinterpret_cast<__m256i*>(row_i + word),
                                   _mm256_or_si256(current0, via_k0));
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(row_i + word + words_per_vec),
                    _mm256_or_si256(current1, via_k1));
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(row_i + word + 2 * words_per_vec),
                    _mm256_or_si256(current2, via_k2));
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(row_i + word + 3 * words_per_vec),
                    _mm256_or_si256(current3, via_k3));
            }

            for (; word + words_per_vec <= words_per_row; word += words_per_vec) {
                const __m256i current = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_i + word));
                const __m256i via_k = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(row_k + word));
                _mm256_store_si256(reinterpret_cast<__m256i*>(row_i + word),
                                   _mm256_or_si256(current, via_k));
            }
        }
    }
}

void fw_tc_packed_avx2_tiled(std::uint64_t* C, const std::size_t n) {
    const std::size_t words_per_row = n / kBitsPerWord;
    const std::size_t tiles = n / kTileBits;

    for (std::size_t k_tile = 0; k_tile < tiles; ++k_tile) {
        const std::size_t k_begin = k_tile * kTileBits;

        update_word_tile(C, words_per_row, k_begin, k_begin, k_tile);

        update_tiled_columns(C, words_per_row, k_begin, k_begin, k_tile);

        for (std::size_t i_tile = 0; i_tile < tiles; ++i_tile) {
            if (i_tile == k_tile) {
                continue;
            }
            update_word_tile(C, words_per_row, i_tile * kTileBits, k_begin,
                             k_tile);
        }

        for (std::size_t i_tile = 0; i_tile < tiles; ++i_tile) {
            if (i_tile == k_tile) {
                continue;
            }
            update_tiled_columns(C, words_per_row, i_tile * kTileBits,
                                 k_begin, k_tile);
        }
    }
}

#else

void fw_tc_unpacked_avx2(std::uint8_t* C, const std::size_t n) {
    fw_tc_baseline_unpacked(C, n);
}

void fw_tc_packed_avx2(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_packed_avx2_unrolled(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

void fw_tc_packed_avx2_tiled(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

#endif
