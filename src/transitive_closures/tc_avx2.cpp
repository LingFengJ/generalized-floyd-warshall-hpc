#include <cstddef>
#include <cstdint>

#include "transitive_closures.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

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

#else

void fw_tc_unpacked_avx2(std::uint8_t* C, const std::size_t n) {
    fw_tc_baseline_unpacked(C, n);
}

void fw_tc_packed_avx2(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

#endif
