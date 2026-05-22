#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <new>
#include <string>
#include <vector>

#include <immintrin.h>

#include "timing/tsc_x86.h"
#include "transitive_closures/transitive_closures.hpp"
#include "util.hpp"

namespace {

using TcPackedFunction = void (*)(std::uint64_t*, std::size_t);

struct Variant {
    const char* name;
    TcPackedFunction fn;
};

std::uint64_t* clone_matrix(const std::uint64_t* source, std::size_t words) {
    constexpr std::size_t alignment = 64;
    const std::size_t bytes = words * sizeof(std::uint64_t);
    const std::size_t aligned_bytes =
        ((bytes + alignment - 1) / alignment) * alignment;
    auto* copy = static_cast<std::uint64_t*>(
        std::aligned_alloc(alignment, aligned_bytes));
    if (!copy) {
        throw std::bad_alloc();
    }
    std::copy(source, source + words, copy);
    return copy;
}

bool matrices_equal(const std::uint64_t* lhs,
                    const std::uint64_t* rhs,
                    const std::size_t words) {
    return std::memcmp(lhs, rhs, words * sizeof(std::uint64_t)) == 0;
}

std::size_t fp_row_offset(const std::size_t row,
                          const double words_per_row) {
    return static_cast<std::size_t>(
        static_cast<double>(row) * words_per_row);
}

void fw_tc_baseline_packed_local(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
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

            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}

void fw_tc_baseline_packed_fp_index(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = n / bits_per_word;
    const double words_per_row_fp = static_cast<double>(words_per_row);

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + fp_row_offset(k, words_per_row_fp);

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + fp_row_offset(i, words_per_row_fp);
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word < words_per_row; ++word) {
                row_i[word] |= row_k[word];
            }
        }
    }
}

void fw_tc_avx512_packed_fp_index(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8;
    const std::size_t words_per_row = n / bits_per_word;
    const double words_per_row_fp = static_cast<double>(words_per_row);

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / bits_per_word;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % bits_per_word);
        const std::uint64_t* row_k = C + fp_row_offset(k, words_per_row_fp);

        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t* row_i = C + fp_row_offset(i, words_per_row_fp);
            if ((row_i[k_word] & k_mask) == 0) {
                continue;
            }

            for (std::size_t word = 0; word + vec_width <= words_per_row;
                 word += vec_width) {
                const __m512i vi =
                    _mm512_load_si512((__m512i const*)(row_i + word));
                const __m512i vk =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                _mm512_store_si512((__m512i*)(row_i + word),
                                   _mm512_or_si512(vi, vk));
            }
        }
    }
}

void fw_tc_avx512_packed_local(std::uint64_t* C, const std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    constexpr std::size_t vec_width = 8;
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

            for (std::size_t word = 0; word + vec_width <= words_per_row;
                 word += vec_width) {
                const __m512i vi =
                    _mm512_load_si512((__m512i const*)(row_i + word));
                const __m512i vk =
                    _mm512_load_si512((__m512i const*)(row_k + word));
                _mm512_store_si512((__m512i*)(row_i + word),
                                   _mm512_or_si512(vi, vk));
            }
        }
    }
}

}  // namespace

int main() {
    constexpr std::size_t bits_per_word = 64;
    constexpr int reps = 3;
    const std::vector<std::size_t> sizes = {1024, 2048, 4096};
    const std::vector<Variant> variants = {
        {"fw_tc_baseline_packed", &fw_tc_baseline_packed},
        {"fw_tc_baseline_packed_local", &fw_tc_baseline_packed_local},
        {"fw_tc_baseline_packed_fp_index", &fw_tc_baseline_packed_fp_index},
        {"fw_tc_baseline_packed_row_block4",
         &fw_tc_baseline_packed_row_block4},
        {"fw_tc_avx512_packed", &fw_tc_avx512_packed},
        {"fw_tc_avx512_packed_local", &fw_tc_avx512_packed_local},
        {"fw_tc_avx512_packed_fp_index", &fw_tc_avx512_packed_fp_index},
        {"fw_tc_avx512_packed_row_block8_basic",
         &fw_tc_avx512_packed_row_block8_basic},
    };

    for (const std::size_t n : sizes) {
        const std::size_t words_per_row = n / bits_per_word;
        const std::size_t words = n * words_per_row;
        std::vector<std::vector<double>> measurements(variants.size());

        for (int rep = 0; rep < reps; ++rep) {
            std::uint64_t* base = generate_binary_matrix_packed(n);
            std::uint64_t* reference = nullptr;

            for (std::size_t variant = 0; variant < variants.size(); ++variant) {
                std::uint64_t* work = clone_matrix(base, words);
                const myInt64 start = start_tsc();
                variants[variant].fn(work, n);
                const myInt64 cycles = stop_tsc(start);
                measurements[variant].push_back(static_cast<double>(cycles));

                if (variant == 0) {
                    reference = clone_matrix(work, words);
                } else if (!matrices_equal(reference, work, words)) {
                    std::cerr << "Correctness mismatch for "
                              << variants[variant].name << " at n = " << n
                              << "\n";
                    destroy_matrix(reference);
                    destroy_matrix(work);
                    destroy_matrix(base);
                    return 2;
                }

                destroy_matrix(work);
            }

            destroy_matrix(reference);
            destroy_matrix(base);
        }

        for (std::size_t variant = 0; variant < variants.size(); ++variant) {
            auto& values = measurements[variant];
            std::sort(values.begin(), values.end());
            const double median = values[values.size() / 2];
            std::cout << std::left << std::setw(42)
                      << ("[" + std::string(variants[variant].name) + "]")
                      << " n = " << std::right << std::setw(4) << n
                      << ", x86_64 TSC-fp-index (median): "
                      << std::scientific << std::setprecision(6) << median
                      << " cycles\n";
        }
    }
}
