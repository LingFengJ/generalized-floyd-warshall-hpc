#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

void fw_tc_avx512_optimized(std::uint64_t* __restrict__ C, const std::size_t n, const std::size_t words_per_row) {
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / 64;
        const std::uint64_t k_mask = 1ULL << (k % 64);
        const std::uint64_t* __restrict__ row_k = C + (k * words_per_row);

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* __restrict__ row_i = C + (i * words_per_row);
            if (!(row_i[k_word] & k_mask)) {
                continue;
            }

            for (std::size_t word = 0; word < words_per_row; word += 8) {
                __m512i v_k = _mm512_load_si512((const __m512i*)&row_k[word]);
                __m512i v_i = _mm512_load_si512((const __m512i*)&row_i[word]);

                __m512i v_res = _mm512_or_si512(v_i, v_k);

                _mm512_store_si512((__m512i*)&row_i[word], v_res);
            }
        }
    }
}

#elif defined(__aarch64__) || defined(_M_ARM64)
void fw_tc_avx512_optimized(std::uint64_t* __restrict__ C, const std::size_t n, const std::size_t words_per_row) {
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / 64;
        const std::uint64_t k_mask = 1ULL << (k % 64);
        const std::uint64_t* __restrict__ row_k = C + (k * words_per_row);

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* __restrict__ row_i = C + (i * words_per_row);
            if (!(row_i[k_word] & k_mask)) continue;

            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}

#else
void fw_tc_avx512_optimized(std::uint64_t* __restrict__ C, const std::size_t n, const std::size_t words_per_row) {
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / 64;
        const std::uint64_t k_mask = 1ULL << (k % 64);
        const std::uint64_t* __restrict__ row_k = C + (k * words_per_row);

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* __restrict__ row_i = C + (i * words_per_row);
            if (!(row_i[k_word] & k_mask)) continue;

            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}
#endif