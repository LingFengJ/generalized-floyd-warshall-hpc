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

#include "timing/tsc_x86.h"
#include "transitive_closures/transitive_closures.hpp"
#include "util.hpp"

namespace {

using TcPackedFunction = void (*)(std::uint64_t*, std::size_t);

struct Variant {
    const char* name;
    TcPackedFunction fn;
};

std::vector<double> parse_densities(const std::string& text) {
    std::vector<double> densities;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        densities.push_back(std::stod(token));
    }
    return densities;
}

std::uint64_t* allocate_words(const std::size_t words) {
    constexpr std::size_t alignment = 64;
    const std::size_t bytes = words * sizeof(std::uint64_t);
    const std::size_t aligned_bytes =
        ((bytes + alignment - 1) / alignment) * alignment;
    auto* matrix = static_cast<std::uint64_t*>(
        std::aligned_alloc(alignment, aligned_bytes));
    if (!matrix) {
        throw std::bad_alloc();
    }
    return matrix;
}

std::uint64_t* generate_density_packed(const std::size_t n,
                                       const double density,
                                       const unsigned seed) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = n / bits_per_word;
    const std::size_t words = n * words_per_row;
    std::uint64_t* matrix = allocate_words(words);
    std::fill(matrix, matrix + words, std::uint64_t{0});

    std::mt19937 rng(seed);
    std::bernoulli_distribution dist(density);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (dist(rng)) {
                matrix[i * words_per_row + j / bits_per_word] |=
                    std::uint64_t{1} << (j % bits_per_word);
            }
        }
        matrix[i * words_per_row + i / bits_per_word] |=
            std::uint64_t{1} << (i % bits_per_word);
    }

    return matrix;
}

std::uint64_t* clone_matrix(const std::uint64_t* source, std::size_t words) {
    std::uint64_t* copy = allocate_words(words);
    std::copy(source, source + words, copy);
    return copy;
}

bool matrices_equal(const std::uint64_t* lhs,
                    const std::uint64_t* rhs,
                    const std::size_t words) {
    return std::memcmp(lhs, rhs, words * sizeof(std::uint64_t)) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t n = 4096;
    int reps = 3;
    std::vector<double> densities = {0.10, 0.50, 0.90};

    for (int arg = 1; arg < argc; ++arg) {
        const std::string option = argv[arg];
        if (option == "--size" && arg + 1 < argc) {
            n = static_cast<std::size_t>(std::stoull(argv[++arg]));
        } else if (option == "--reps" && arg + 1 < argc) {
            reps = std::stoi(argv[++arg]);
        } else if (option == "--densities" && arg + 1 < argc) {
            densities = parse_densities(argv[++arg]);
        } else {
            std::cerr << "Usage: " << argv[0]
                      << " [--size N] [--reps R]"
                      << " [--densities 0.10,0.50,0.90]\n";
            return 1;
        }
    }

    constexpr std::size_t bits_per_word = 64;
    if (n % bits_per_word != 0) {
        std::cerr << "n must be divisible by 64 for packed TC experiments\n";
        return 1;
    }

    const std::size_t words_per_row = n / bits_per_word;
    const std::size_t words = n * words_per_row;
    const std::vector<Variant> variants = {
        {"fw_tc_baseline_packed_row_block4",
         &fw_tc_baseline_packed_row_block4},
        {"fw_tc_baseline_packed_row_block4_early_stop",
         &fw_tc_baseline_packed_row_block4_early_stop},
        {"fw_tc_avx512_packed_row_block8_basic",
         &fw_tc_avx512_packed_row_block8_basic},
        {"fw_tc_avx512_packed_row_block8_early_stop",
         &fw_tc_avx512_packed_row_block8_early_stop},
    };

    for (const double density : densities) {
        std::vector<std::vector<double>> measurements(variants.size());

        for (int rep = 0; rep < reps; ++rep) {
            std::uint64_t* base =
                generate_density_packed(n, density,
                                        0x36u + static_cast<unsigned>(rep));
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
                              << variants[variant].name
                              << " at density " << density << "\n";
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
            std::cout << std::left << std::setw(46)
                      << ("[" + std::string(variants[variant].name) + "]")
                      << " density = " << std::fixed << std::setprecision(2)
                      << density << ", n = " << std::right << std::setw(5)
                      << n << ", x86_64 TSC-density (median): "
                      << std::scientific << std::setprecision(6) << median
                      << " cycles\n";
        }
    }
}
