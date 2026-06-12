#include "benchmarks.hpp"

#include <timing/timing.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "bgl_wrappers.h"
#include "bottleneck_paths/bottleneck_paths.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"
#include "util.hpp"

struct Benchmark {
    std::string name;
    std::size_t required_multiple;
    std::function<void(std::size_t)> run;
};

struct AdHocBenchmark {
    std::string name;
    std::size_t n;
    std::function<void()> fn;
    std::function<void()> cleanup_fn;
    std::function<void()> reset_fn;
};

static std::vector<Benchmark> benchmarks;
static std::vector<AdHocBenchmark> ad_hoc_benchmarks;
static bool benchmarks_registered = false;

enum class InputKind {
    ShortestPath,
    TransitiveClosureUnpacked,
    TransitiveClosurePacked,
    BottleneckPath,
};

using DoubleMatrixFunction = void (*)(double*, std::size_t);
using TcUnpackedFunction = void (*)(std::uint8_t*, std::size_t);
using TcPackedFunction = void (*)(std::uint64_t*, std::size_t);

bool cpu_supports_avx512() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

bool cpu_supports_avx2() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

void init_hardware_counters() {
#if defined(__x86_64__) && defined(USE_PAPI)
    init_papi();
#endif
}

inline bool is_power_of_two(std::size_t x) {
    return (x > 0) && ((x & (x - 1)) == 0);
}

void flush_cache(const void* ptr, std::size_t size) {
    const std::size_t CACHE_LINE_SIZE = 64;
    const char* p = static_cast<const char*>(ptr);

    for (std::size_t i = 0; i < size; i += CACHE_LINE_SIZE) {
#if defined(__x86_64__)
        _mm_clflush(p + i);
#elif defined(__aarch64__)
        __asm__ volatile("dc civac, %0" :: "r"(p + i) : "memory");
#else
        (void)p;
#endif
    }
}

bool should_run_for_size(const Benchmark& benchmark, const std::size_t n) {
    if (benchmark.name.find("morton") != std::string::npos)
        if (!is_power_of_two(n))
            return false;

    return benchmark.required_multiple == 0 ||
           n % benchmark.required_multiple == 0;
}

void add_function(InputKind input_kind, DoubleMatrixFunction fn,
                  std::string name, std::size_t required_multiple = 1) {
    benchmarks.push_back(
        {name, required_multiple, [input_kind, fn, name](const std::size_t n) {
             double* C = (input_kind == InputKind::ShortestPath)
                             ? generate_matrix_sp(n)
                             : generate_matrix_bp(n);
             const std::size_t bytes = n * n * sizeof(double);
             auto* copy = static_cast<double*>(std::malloc(bytes));
             std::memcpy(copy, C, bytes);
             run_benchmark(
                 name, n, [=] { fn(C, n); },
                 [=] { destroy_matrix(C); std::free(copy); },
                 [=] {
                     std::memcpy(C, copy, bytes);
                     flush_cache(C, bytes);
                 });
         }});
}

void add_function(InputKind input_kind, TcUnpackedFunction fn,
                  std::string name, std::size_t required_multiple = 1) {
    benchmarks.push_back({name, required_multiple,
                          [input_kind, fn, name](const std::size_t n) {
             if (input_kind != InputKind::TransitiveClosureUnpacked) {
                 return;
             }

             std::uint8_t* C = generate_binary_matrix_unpacked(n);
             const std::size_t bytes = n * n * sizeof(std::uint8_t);
             auto* copy = static_cast<std::uint8_t*>(std::malloc(bytes));
             std::memcpy(copy, C, bytes);
             run_benchmark(
                 name, n, [=] { fn(C, n); },
                 [=] { destroy_matrix(C); std::free(copy); },
                 [=] {
                     std::memcpy(C, copy, bytes);
                     flush_cache(C, bytes);
                 });
         }});
}

void add_function(InputKind input_kind, TcPackedFunction fn, std::string name,
                  std::size_t required_multiple = 1) {
    benchmarks.push_back({name, required_multiple,
                          [input_kind, fn, name](const std::size_t n) {
             if (input_kind != InputKind::TransitiveClosurePacked) {
                 return;
             }

             std::uint64_t* C = generate_binary_matrix_packed(n);
             const std::size_t words_per_row = (n + 63) / 64;
             const std::size_t bytes =
                 words_per_row * n * sizeof(std::uint64_t);
             auto* copy = static_cast<std::uint64_t*>(std::malloc(bytes));
             std::memcpy(copy, C, bytes);
             run_benchmark(
                 name, n, [=] { fn(C, n); },
                 [=] { destroy_matrix(C); std::free(copy); },
                 [=] {
                     std::memcpy(C, copy, bytes);
                     flush_cache(C, bytes);
                 });
         }});
}

void add_quick_floyd_warshall_benchmark() {
    benchmarks.push_back({"fw_sp_external_comparison", 1,
        [](const std::size_t n) {
            double* C = generate_matrix_sp(n, 1.0, 64, 1024.0);
            const std::size_t bytes = n * n * sizeof(std::int64_t);
            const std::size_t alignment = 64;
            const std::size_t bytes_alloc =
                ((bytes + alignment - 1) / alignment) * alignment;

            auto* source = static_cast<std::int64_t*>(
                std::aligned_alloc(alignment, bytes_alloc));
            if (source == nullptr) {
                destroy_matrix(C);
                throw std::bad_alloc();
            }

            auto* matrix = static_cast<std::int64_t*>(
                std::aligned_alloc(alignment, bytes_alloc));
            if (matrix == nullptr) {
                std::free(source);
                destroy_matrix(C);
                throw std::bad_alloc();
            }

            for (std::size_t idx = 0; idx < n * n; ++idx) {
                source[idx] = static_cast<std::int64_t>(std::llround(C[idx]));

                if (!std::isfinite(C[idx]))
                    std::abort();
            }

            std::memcpy(matrix, source, bytes);
            run_benchmark(
                "fw_sp_external_comparison", n,
                [=] { fw_sp_external_comparison(matrix, n); },
                [=] {
                    std::free(matrix);
                    std::free(source);
                    destroy_matrix(C);
                },
                [=] {
                    std::memcpy(matrix, source, bytes);
                    flush_cache(matrix, bytes);
                });
        }});
}

void register_functions(bool include_bgl = false) {
    add_function(InputKind::ShortestPath, &fw_sp_baseline, "fw_sp_baseline");
    add_quick_floyd_warshall_benchmark();
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi, "fw_sp_tiled_fwi");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_unrolled, "fw_sp_tiled_fwi_unrolled", 4);
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx2,
                 "fw_sp_tiled_fwi_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx2_skipstore,
                 "fw_sp_tiled_fwi_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx2_unrolled,
                 "fw_sp_tiled_fwi_avx2_unrolled", 8);
    add_function(InputKind::ShortestPath,
                 &fw_sp_tiled_fwi_avx2_unrolled_skipstore,
                 "fw_sp_tiled_fwi_avx2_unrolled_skipstore", 8);
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_neon,
                 "fw_sp_tiled_fwi_neon");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_neon_unrolled,
                 "fw_sp_tiled_fwi_neon_unrolled", 8);
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt, "fw_sp_tiled_fwt");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_unrolled, "fw_sp_tiled_fwt_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx2,
                 "fw_sp_tiled_fwt_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx2_skipstore,
                 "fw_sp_tiled_fwt_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx2_unrolled,
                 "fw_sp_tiled_fwt_avx2_unrolled");
    add_function(InputKind::ShortestPath,
                 &fw_sp_tiled_fwt_avx2_unrolled_skipstore,
                 "fw_sp_tiled_fwt_avx2_unrolled_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_neon,
                 "fw_sp_tiled_fwt_neon");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_neon_unrolled,
                 "fw_sp_tiled_fwt_neon_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd, "fw_sp_tiled_fwd");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_unrolled, "fw_sp_tiled_fwd_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx2,
                 "fw_sp_tiled_fwd_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx2_skipstore,
                 "fw_sp_tiled_fwd_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx2_unrolled,
                 "fw_sp_tiled_fwd_avx2_unrolled");
    add_function(InputKind::ShortestPath,
                 &fw_sp_tiled_fwd_avx2_unrolled_skipstore,
                 "fw_sp_tiled_fwd_avx2_unrolled_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_neon,
                 "fw_sp_tiled_fwd_neon");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_neon_unrolled,
                 "fw_sp_tiled_fwd_neon_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_morton, "fw_sp_morton");
    add_function(InputKind::ShortestPath, &fw_sp_morton_avx2, "fw_sp_morton_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_morton_avx2_skipstore,
                 "fw_sp_morton_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_morton_neon, "fw_sp_morton_neon");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl, "fw_sp_tiled_bdl");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl_avx2, "fw_sp_tiled_bdl_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl_avx2_skipstore,
                 "fw_sp_tiled_bdl_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl_neon, "fw_sp_tiled_bdl_neon");

    // sp - basic optimizations & AVX512
    add_function(InputKind::ShortestPath, &fw_sp_blocked, "fw_sp_blocked");
    if (cpu_supports_avx512()) {
        add_function(InputKind::ShortestPath, &fw_sp_avx512, "fw_sp_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_blocked_avx512, "fw_sp_blocked_avx512");

        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx512, "fw_sp_tiled_fwi_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx512_skipstore, "fw_sp_tiled_fwi_avx512_skipstore");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx512_unrolled, "fw_sp_tiled_fwi_avx512_unrolled", 16);
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx512_unrolled_skipstore, "fw_sp_tiled_fwi_avx512_unrolled_skipstore", 16);

        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx512, "fw_sp_tiled_fwt_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx512_skipstore, "fw_sp_tiled_fwt_avx512_skipstore");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx512_unrolled, "fw_sp_tiled_fwt_avx512_unrolled");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx512_unrolled_skipstore, "fw_sp_tiled_fwt_avx512_unrolled_skipstore");

        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx512, "fw_sp_tiled_fwd_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx512_skipstore, "fw_sp_tiled_fwd_avx512_skipstore");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx512_unrolled, "fw_sp_tiled_fwd_avx512_unrolled");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx512_unrolled_skipstore, "fw_sp_tiled_fwd_avx512_unrolled_skipstore");

        add_function(InputKind::ShortestPath, &fw_sp_morton_avx512, "fw_sp_morton_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_morton_avx512_skipstore, "fw_sp_morton_avx512_skipstore");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl_avx512, "fw_sp_tiled_bdl_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl_avx512_skipstore, "fw_sp_tiled_bdl_avx512_skipstore");
    }

    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_baseline_unpacked, "fw_tc_baseline_unpacked");
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_csr, "fw_tc_unpacked_csr", 64);
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_bcsr, "fw_tc_unpacked_bcsr", 64);
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_tiled_fwi, "fw_tc_unpacked_tiled_fwi", 64);
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_tiled_fwt, "fw_tc_unpacked_tiled_fwt", 64);
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_tiled_fwd, "fw_tc_unpacked_tiled_fwd", 64);
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_morton, "fw_tc_unpacked_morton", 64);
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_bdl_layout, "fw_tc_unpacked_bdl_layout", 64);
    if (cpu_supports_avx2()) {
        add_function(InputKind::TransitiveClosureUnpacked,
                     &fw_tc_unpacked_avx2, "fw_tc_unpacked_avx2", 32);
    }
    add_function(InputKind::TransitiveClosurePacked, &fw_tc_baseline_packed,
                 "fw_tc_baseline_packed");
    add_function(InputKind::TransitiveClosurePacked,
                 &fw_tc_baseline_packed_unrolled,
                 "fw_tc_baseline_packed_unrolled");
    add_function(InputKind::TransitiveClosurePacked,
                 &fw_tc_baseline_packed_row_block4_basic,
                 "fw_tc_baseline_packed_row_block4_basic");
    add_function(InputKind::TransitiveClosurePacked,
                 &fw_tc_baseline_packed_row_block4,
                 "fw_tc_baseline_packed_row_block4");
    add_function(InputKind::TransitiveClosurePacked,
                 &fw_tc_baseline_packed_row_block4_early_stop,
                 "fw_tc_baseline_packed_row_block4_early_stop", 64);
    add_function(InputKind::TransitiveClosurePacked, &fw_tc_packed_csr,
                 "fw_tc_packed_csr", 64);
    add_function(InputKind::TransitiveClosurePacked, &fw_tc_packed_bcsr,
                 "fw_tc_packed_bcsr", 64);
    add_function(InputKind::TransitiveClosurePacked, &fw_tc_packed_tiled,
                 "fw_tc_packed_tiled", 64);
    add_function(InputKind::TransitiveClosurePacked, &fw_tc_packed_bdl_word,
                 "fw_tc_packed_bdl_word", 512);
    if (cpu_supports_avx2()) {
        add_function(InputKind::TransitiveClosurePacked, &fw_tc_packed_avx2,
                     "fw_tc_packed_avx2", 256);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_packed_avx2_tiled,
                     "fw_tc_packed_avx2_tiled", 256);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_packed_avx2_unrolled,
                     "fw_tc_packed_avx2_unrolled", 256);
    }
    if (cpu_supports_avx512()) {
        add_function(InputKind::TransitiveClosurePacked, &fw_tc_avx512_packed,
                     "fw_tc_avx512_packed", 512);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_avx512_packed_unrolled,
                     "fw_tc_avx512_packed_unrolled", 512);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_avx512_packed_store_skip,
                     "fw_tc_avx512_packed_store_skip", 512);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_avx512_packed_row_block4_basic,
                     "fw_tc_avx512_packed_row_block4_basic", 512);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_avx512_packed_row_block4,
                     "fw_tc_avx512_packed_row_block4", 512);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_avx512_packed_row_block8_basic,
                     "fw_tc_avx512_packed_row_block8_basic", 512);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_avx512_packed_row_block8_early_stop,
                     "fw_tc_avx512_packed_row_block8_early_stop", 512);
        add_function(InputKind::TransitiveClosurePacked,
                     &fw_tc_avx512_packed_bdl_word,
                     "fw_tc_avx512_packed_bdl_word", 512);
    }

    add_function(InputKind::BottleneckPath, &fw_bp_baseline, "fw_bp_baseline");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi, "fw_bp_tiled_fwi");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_unrolled, "fw_bp_tiled_fwi_unrolled", 4);
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx2,
                 "fw_bp_tiled_fwi_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx2_skipstore,
                 "fw_bp_tiled_fwi_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx2_unrolled,
                 "fw_bp_tiled_fwi_avx2_unrolled", 8);
    add_function(InputKind::BottleneckPath,
                 &fw_bp_tiled_fwi_avx2_unrolled_skipstore,
                 "fw_bp_tiled_fwi_avx2_unrolled_skipstore", 8);
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_neon,
                 "fw_bp_tiled_fwi_neon");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_neon_unrolled,
                 "fw_bp_tiled_fwi_neon_unrolled", 8);
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt, "fw_bp_tiled_fwt");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_unrolled, "fw_bp_tiled_fwt_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx2,
                 "fw_bp_tiled_fwt_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx2_skipstore,
                 "fw_bp_tiled_fwt_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx2_unrolled,
                 "fw_bp_tiled_fwt_avx2_unrolled");
    add_function(InputKind::BottleneckPath,
                 &fw_bp_tiled_fwt_avx2_unrolled_skipstore,
                 "fw_bp_tiled_fwt_avx2_unrolled_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_neon,
                 "fw_bp_tiled_fwt_neon");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_neon_unrolled,
                 "fw_bp_tiled_fwt_neon_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd, "fw_bp_tiled_fwd");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_unrolled, "fw_bp_tiled_fwd_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx2,
                 "fw_bp_tiled_fwd_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx2_skipstore,
                 "fw_bp_tiled_fwd_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx2_unrolled,
                 "fw_bp_tiled_fwd_avx2_unrolled");
    add_function(InputKind::BottleneckPath,
                 &fw_bp_tiled_fwd_avx2_unrolled_skipstore,
                 "fw_bp_tiled_fwd_avx2_unrolled_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_neon,
                 "fw_bp_tiled_fwd_neon");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_neon_unrolled,
                 "fw_bp_tiled_fwd_neon_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_morton, "fw_bp_morton");
    add_function(InputKind::BottleneckPath, &fw_bp_morton_avx2, "fw_bp_morton_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_morton_avx2_skipstore,
                 "fw_bp_morton_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_morton_neon, "fw_bp_morton_neon");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl, "fw_bp_tiled_bdl");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl_avx2, "fw_bp_tiled_bdl_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl_avx2_skipstore,
                 "fw_bp_tiled_bdl_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl_neon, "fw_bp_tiled_bdl_neon");

    // bp - AVX512 Optimizations
    if (cpu_supports_avx512()) {
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx512, "fw_bp_tiled_fwi_avx512");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx512_skipstore, "fw_bp_tiled_fwi_avx512_skipstore");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx512_unrolled, "fw_bp_tiled_fwi_avx512_unrolled", 16);
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx512_unrolled_skipstore, "fw_bp_tiled_fwi_avx512_unrolled_skipstore", 16);

        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx512, "fw_bp_tiled_fwt_avx512");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx512_skipstore, "fw_bp_tiled_fwt_avx512_skipstore");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx512_unrolled, "fw_bp_tiled_fwt_avx512_unrolled");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx512_unrolled_skipstore, "fw_bp_tiled_fwt_avx512_unrolled_skipstore");

        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx512, "fw_bp_tiled_fwd_avx512");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx512_skipstore, "fw_bp_tiled_fwd_avx512_skipstore");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx512_unrolled, "fw_bp_tiled_fwd_avx512_unrolled");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx512_unrolled_skipstore, "fw_bp_tiled_fwd_avx512_unrolled_skipstore");

        add_function(InputKind::BottleneckPath, &fw_bp_morton_avx512, "fw_bp_morton_avx512");
        add_function(InputKind::BottleneckPath, &fw_bp_morton_avx512_skipstore, "fw_bp_morton_avx512_skipstore");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl_avx512, "fw_bp_tiled_bdl_avx512");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl_avx512_skipstore, "fw_bp_tiled_bdl_avx512_skipstore");
    }

    if (include_bgl) {
        add_function(InputKind::ShortestPath, &fw_sp_bgl, "fw_sp_bgl");
        add_function(InputKind::TransitiveClosureUnpacked, &fw_tc_bgl_unpacked, "fw_tc_bgl_unpacked");
        add_function(InputKind::BottleneckPath, &fw_bp_bgl, "fw_bp_bgl");
    }
}

void ensure_benchmarks_registered(bool include_bgl = false) {
    if (benchmarks_registered) {
        return;
    }

    register_functions(include_bgl);
    benchmarks_registered = true;
}

void run_benchmarks_for_size(std::size_t n, const std::string& filter, bool include_bgl) {
    ensure_benchmarks_registered(include_bgl);

    std::regex filter_regex;
    bool use_regex = false;

    if (!filter.empty()) {
        try {
            filter_regex = std::regex(filter);
            use_regex = true;
        } catch (const std::regex_error& e) {
            std::cerr << "Error in the provided regex: " << e.what() << "\n"
                << "Running all the registered benchmarks." << std::endl;
        }
    }

    for (const auto& benchmark : benchmarks) {
        if (use_regex && !std::regex_search(benchmark.name, filter_regex)) {
            continue;
        }

        if (should_run_for_size(benchmark, n)) {
            benchmark.run(n);
        }
    }
};

void run_benchmark(const std::string& name, const std::size_t n,
                   const std::function<void()>& fn,
                   const std::function<void()>& cleanup_fn,
                   const std::function<void()>& reset_fn) {
    BenchmarkResults res;
    std::string label = "[" + name + "]";

#if defined(__x86_64__)
#ifdef USE_PAPI
    res = rdpapi(fn, reset_fn);

    if (res.used_papi) {
        /*
        std::cout << std::left << std::setw(34) << label
                  << " n = " << std::right << std::setw(4) << n
                  << ", x86_64 PAPI (median): " << std::setw(11) << res.cycles << " cycles"
                  << " | L1_DCM: " << std::setw(10) << res.l1_dcm
                  << " | L2_DCM: " << std::setw(10) << res.l2_dcm
                  << " | L3_TCM: " << std::setw(10) << res.l3_tcm << "\n";
        */
        std::cout << std::left << std::setw(34) << label
                  << " n = " << std::right << std::setw(4) << n
                  << ", x86_64 PAPI (median): " << std::setw(11) << static_cast<uint64_t>(res.cycles) << " cycles"
                  << " | L1_DCM: " << std::setw(10) << res.l1_dcm
                  << " | IPC: " << std::setw(10) << std::fixed << std::setprecision(2) << res.ipc
                  << " | L3_TCM: " << std::setw(10) << res.l3_tcm << "\n";
    } else {
        std::cout << std::left << std::setw(34) << label
                  << " n = " << std::right << std::setw(4) << n
                  << ", x86_64 TSC  (median): " << std::setw(11) << res.cycles << " cycles\n";
    }
#else
    res = rdtsc(fn, reset_fn);
    std::cout << std::left << std::setw(34) << label
              << " n = " << std::right << std::setw(4) << n
              << ", x86_64 TSC  (median): " << std::setw(11) << static_cast<uint64_t>(res.cycles) << " cycles\n";
#endif

#elif defined(__aarch64__) && defined(PMU)
    res = rdpmu(fn, reset_fn);
    std::cout << std::left << std::setw(34) << label
              << " n = " << std::right << std::setw(4) << n
              << ", aarch64 PMU (median): " << std::setw(11) << static_cast<uint64_t>(res.cycles)
              << " cycles\n";
#endif

    cleanup_fn();
}

void run_benchmarks() {
    for (const auto& [name, n, fn, cleanup_fn, reset_fn] : ad_hoc_benchmarks) {
        run_benchmark(name, n, fn, cleanup_fn, reset_fn);
    }
}

void register_benchmark(std::string name, std::size_t n,
                        std::function<void()> fn,
                        std::function<void()> cleanup_fn,
                        std::function<void()> reset_fn) {
    ad_hoc_benchmarks.push_back({std::move(name), n, std::move(fn),
                                 std::move(cleanup_fn), std::move(reset_fn)});
}

void clear_benchmarks() { ad_hoc_benchmarks.clear(); }
