// Standalone search over the early-stop convergence-check frequency (period).
//
// Each measurement runs on a FRESH clone of the input matrix (matching the
// fixed benchmark harness), so the closure has to genuinely converge every
// time instead of measuring an already-saturated matrix.
//
// The kernel is the current best AVX-512 packed early-stop variant
// (row_block = 16, single-word inner loop) with the convergence check period
// taken as a runtime argument. period == 0 means "never check" (i.e. the plain
// row-block8/16 kernel with no early stop).
//
// Build:
//   g++ -O3 -march=native -mavx512f -std=c++17 -I include \
//       benchmarks/tc_early_stop_period.cpp -o /tmp/fw_tc_period

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <immintrin.h>

#include "timing/tsc_x86.h"

namespace {

constexpr std::size_t kBitsPerWord = 64;
constexpr std::size_t kVecWidth = 8;      // 8 * 64-bit = 512-bit register
constexpr std::size_t kRowBlock = 16;

bool all_packed_rows_full(const std::uint64_t* C, const std::size_t n,
                          const std::size_t words_per_row) {
    const std::size_t words = n * words_per_row;
    for (std::size_t word = 0; word < words; ++word) {
        if (C[word] != UINT64_MAX) return false;
    }
    return true;
}

// row_block16 AVX-512 packed early-stop kernel with a runtime check period.
void tc_early_stop_period(std::uint64_t* C, const std::size_t n,
                          const std::size_t period) {
    const std::size_t words_per_row =
        (n + kBitsPerWord - 1) / kBitsPerWord;

    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t k_word = k / kBitsPerWord;
        const std::uint64_t k_mask = std::uint64_t{1} << (k % kBitsPerWord);
        const std::uint64_t* row_k = C + k * words_per_row;

        std::size_t i = 0;
        for (; i + kRowBlock <= n; i += kRowBlock) {
            std::uint64_t* row[kRowBlock];
            unsigned active_mask = 0;
            for (std::size_t b = 0; b < kRowBlock; ++b) {
                row[b] = C + (i + b) * words_per_row;
                if ((row[b][k_word] & k_mask) != 0)
                    active_mask |= (1u << b);
            }
            if (active_mask == 0) continue;

            for (std::size_t word = 0; word + kVecWidth <= words_per_row;
                 word += kVecWidth) {
                const __m512i vk =
                    _mm512_loadu_si512((__m512i const*)(row_k + word));
                if (active_mask == 0xFFFFu) {
                    for (std::size_t b = 0; b < kRowBlock; ++b)
                        _mm512_storeu_si512(
                            (__m512i*)(row[b] + word),
                            _mm512_or_si512(_mm512_loadu_si512(
                                                (__m512i const*)(row[b] + word)),
                                            vk));
                } else {
                    for (std::size_t b = 0; b < kRowBlock; ++b)
                        if (active_mask & (1u << b))
                            _mm512_storeu_si512(
                                (__m512i*)(row[b] + word),
                                _mm512_or_si512(
                                    _mm512_loadu_si512(
                                        (__m512i const*)(row[b] + word)),
                                    vk));
                }
            }
        }

        for (; i < n; ++i) {
            std::uint64_t* row_i = C + i * words_per_row;
            if ((row_i[k_word] & k_mask) == 0) continue;
            for (std::size_t word = 0; word + kVecWidth <= words_per_row;
                 word += kVecWidth) {
                const __m512i vi =
                    _mm512_loadu_si512((__m512i const*)(row_i + word));
                const __m512i vk =
                    _mm512_loadu_si512((__m512i const*)(row_k + word));
                _mm512_storeu_si512((__m512i*)(row_i + word),
                                    _mm512_or_si512(vi, vk));
            }
        }

        if (period != 0 && (k + 1) % period == 0 &&
            all_packed_rows_full(C, n, words_per_row)) {
            return;
        }
    }
}

std::vector<double> parse_list(const std::string& text) {
    std::vector<double> values;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) values.push_back(std::stod(token));
    return values;
}

std::uint64_t* allocate_words(const std::size_t words) {
    constexpr std::size_t alignment = 64;
    const std::size_t bytes = words * sizeof(std::uint64_t);
    const std::size_t aligned = ((bytes + alignment - 1) / alignment) * alignment;
    auto* m = static_cast<std::uint64_t*>(std::aligned_alloc(alignment, aligned));
    if (!m) throw std::bad_alloc();
    return m;
}

std::uint64_t* generate_density_packed(const std::size_t n, const double density,
                                       const unsigned seed) {
    const std::size_t words_per_row = n / kBitsPerWord;
    const std::size_t words = n * words_per_row;
    std::uint64_t* m = allocate_words(words);
    std::fill(m, m + words, std::uint64_t{0});
    std::mt19937 rng(seed);
    std::bernoulli_distribution dist(density);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j)
            if (dist(rng))
                m[i * words_per_row + j / kBitsPerWord] |=
                    std::uint64_t{1} << (j % kBitsPerWord);
        m[i * words_per_row + i / kBitsPerWord] |=
            std::uint64_t{1} << (i % kBitsPerWord);
    }
    return m;
}

std::uint64_t* clone(const std::uint64_t* src, std::size_t words) {
    std::uint64_t* c = allocate_words(words);
    std::copy(src, src + words, c);
    return c;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t n = 4096;
    int reps = 5;
    std::vector<double> densities = {0.01, 0.05, 0.10, 0.30, 0.50};
    std::vector<double> periods = {0, 1, 2, 3, 4, 6, 8, 16, 32, 64};

    for (int a = 1; a < argc; ++a) {
        const std::string opt = argv[a];
        if (opt == "--size" && a + 1 < argc)
            n = std::stoull(argv[++a]);
        else if (opt == "--reps" && a + 1 < argc)
            reps = std::stoi(argv[++a]);
        else if (opt == "--densities" && a + 1 < argc)
            densities = parse_list(argv[++a]);
        else if (opt == "--periods" && a + 1 < argc)
            periods = parse_list(argv[++a]);
        else {
            std::cerr << "Usage: " << argv[0]
                      << " [--size N] [--reps R] [--densities ...] [--periods ...]\n";
            return 1;
        }
    }

    if (n % kBitsPerWord != 0) {
        std::cerr << "n must be divisible by 64\n";
        return 1;
    }
    const std::size_t words_per_row = n / kBitsPerWord;
    const std::size_t words = n * words_per_row;

    for (const double density : densities) {
        // Reference closure (period = 1) for correctness checking.
        std::vector<std::uint64_t*> bases(reps);
        for (int r = 0; r < reps; ++r)
            bases[r] = generate_density_packed(n, density,
                                               0x36u + static_cast<unsigned>(r));
        std::uint64_t* reference = clone(bases[0], words);
        tc_early_stop_period(reference, n, 1);

        for (const double period_d : periods) {
            const std::size_t period = static_cast<std::size_t>(period_d);
            std::vector<double> measurements;
            for (int r = 0; r < reps; ++r) {
                std::uint64_t* work = clone(bases[r], words);
                const myInt64 start = start_tsc();
                tc_early_stop_period(work, n, period);
                const myInt64 cycles = stop_tsc(start);
                measurements.push_back(static_cast<double>(cycles));
                if (r == 0 && period != 0 &&
                    std::memcmp(work, reference, words * sizeof(std::uint64_t)) != 0) {
                    std::cerr << "Correctness mismatch period=" << period
                              << " density=" << density << "\n";
                }
                std::free(work);
            }
            std::sort(measurements.begin(), measurements.end());
            const double median = measurements[measurements.size() / 2];
            std::cout << "[period=" << std::setw(3) << period << "]"
                      << " density = " << std::fixed << std::setprecision(2)
                      << density << ", n = " << std::setw(5) << n
                      << ", x86_64 TSC (median): " << std::scientific
                      << std::setprecision(6) << median << " cycles\n";
        }
        std::free(reference);
        for (auto* b : bases) std::free(b);
        std::cout << "\n";
    }
    return 0;
}
