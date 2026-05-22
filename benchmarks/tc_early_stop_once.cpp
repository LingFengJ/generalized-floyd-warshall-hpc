#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <new>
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

}  // namespace

int main() {
    constexpr std::size_t bits_per_word = 64;
    constexpr int reps = 3;
    const std::vector<std::size_t> sizes = {512, 1024, 2048, 4096, 5120, 6144};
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

    for (const std::size_t n : sizes) {
        const std::size_t words_per_row = n / bits_per_word;
        const std::size_t words = n * words_per_row;
        std::vector<std::vector<double>> measurements(variants.size());

        for (int rep = 0; rep < reps; ++rep) {
            std::uint64_t* base = generate_binary_matrix_packed(n);

            for (std::size_t variant = 0; variant < variants.size(); ++variant) {
                std::uint64_t* work = clone_matrix(base, words);
                const myInt64 start = start_tsc();
                variants[variant].fn(work, n);
                const myInt64 cycles = stop_tsc(start);
                measurements[variant].push_back(static_cast<double>(cycles));
                destroy_matrix(work);
            }

            destroy_matrix(base);
        }

        for (std::size_t variant = 0; variant < variants.size(); ++variant) {
            auto& values = measurements[variant];
            std::sort(values.begin(), values.end());
            const double median = values[values.size() / 2];
            std::cout << std::left << std::setw(42)
                      << ("[" + std::string(variants[variant].name) + "]")
                      << " n = " << std::right << std::setw(4) << n
                      << ", x86_64 TSC-once (median): " << std::setw(11)
                      << median << " cycles\n";
        }
    }
}
