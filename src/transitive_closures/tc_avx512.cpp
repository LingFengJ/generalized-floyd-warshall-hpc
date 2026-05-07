#include <cstddef>
#include <cstdint>
#include "transitive_closures.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void fw_tc_avx512_packed(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8; // 8 * 64-bit = 512 bits

    const std::size_t words_per_row =
        (n + bits_per_word - 1) / bits_per_word;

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

            // --- AVX-512 vector loop ---
            for (; word + vec_width <= words_per_row; word += vec_width) {
                __m512i vi = _mm512_loadu_si512((__m512i const*)(row_i + word));
                __m512i vk = _mm512_loadu_si512((__m512i const*)(row_k + word));

                vi = _mm512_or_si512(vi, vk);

                _mm512_storeu_si512((__m512i*)(row_i + word), vi);
            }
        }
    }
}

#elif defined(__aarch64__) || defined(_M_ARM64)
void fw_tc_avx512_packed(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}

#else
void fw_tc_avx512_packed(std::uint64_t* C, const std::size_t n) {
    fw_tc_baseline_packed(C, n);
}
#endif