#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "bottleneck_paths/bottleneck_paths.hpp"
#include "fw_test_utils.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"

namespace {

enum class InputKind {
    ShortestPath,
    TransitiveClosureUnpacked,
    TransitiveClosurePacked,
    BottleneckPath,
};

struct DoubleFunction {
    InputKind input_kind;
    fw_test::DoubleMatrixFunction fn;
    std::string name;
};

struct TcUnpackedFunction {
    fw_test::TcUnpackedFunction fn;
    std::string name;
    std::size_t n;
};

struct TcPackedFunction {
    fw_test::TcPackedFunction fn;
    std::string name;
    std::size_t n;
};

std::vector<DoubleFunction> double_functions;
std::vector<TcUnpackedFunction> tc_unpacked_functions;
std::vector<TcPackedFunction> tc_packed_functions;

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

void add_function(InputKind input_kind, fw_test::DoubleMatrixFunction fn,
                  std::string name) {
    double_functions.push_back({input_kind, fn, std::move(name)});
}

[[maybe_unused]] void add_function(InputKind input_kind,
                                   fw_test::TcUnpackedFunction fn,
                                   std::string name, std::size_t n = 64) {
    if (input_kind == InputKind::TransitiveClosureUnpacked) {
        tc_unpacked_functions.push_back({fn, std::move(name), n});
    }
}

[[maybe_unused]] void add_function(InputKind input_kind,
                                   fw_test::TcPackedFunction fn,
                                   std::string name, std::size_t n = 64) {
    if (input_kind == InputKind::TransitiveClosurePacked) {
        tc_packed_functions.push_back({fn, std::move(name), n});
    }
}

void register_functions() {
    double_functions.clear();
    tc_unpacked_functions.clear();
    tc_packed_functions.clear();

    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi, "fw_sp_tiled_fwi");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_unrolled, "fw_sp_tiled_fwi_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx2, "fw_sp_tiled_fwi_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_neon, "fw_sp_tiled_fwi_neon");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx2_unrolled, "fw_sp_tiled_fwi_avx2_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_neon_unrolled, "fw_sp_tiled_fwi_neon_unrolled");

    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt, "fw_sp_tiled_fwt");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_unrolled, "fw_sp_tiled_fwt_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx2, "fw_sp_tiled_fwt_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_neon, "fw_sp_tiled_fwt_neon");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx2_unrolled, "fw_sp_tiled_fwt_avx2_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_neon_unrolled, "fw_sp_tiled_fwt_neon_unrolled");

    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd, "fw_sp_tiled_fwd");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_unrolled, "fw_sp_tiled_fwd_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx2, "fw_sp_tiled_fwd_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_neon, "fw_sp_tiled_fwd_neon");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx2_unrolled, "fw_sp_tiled_fwd_avx2_unrolled");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_neon_unrolled, "fw_sp_tiled_fwd_neon_unrolled");

    add_function(InputKind::ShortestPath, &fw_sp_morton, "fw_sp_morton");
    add_function(InputKind::ShortestPath, &fw_sp_morton_avx2, "fw_sp_morton_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_morton_neon, "fw_sp_morton_neon");

    add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl, "fw_sp_tiled_bdl");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl_avx2, "fw_sp_tiled_bdl_avx2");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl_neon, "fw_sp_tiled_bdl_neon");

    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx2_skipstore, "fw_sp_tiled_fwi_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx2_unrolled_skipstore, "fw_sp_tiled_fwi_avx2_unrolled_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx2_skipstore, "fw_sp_tiled_fwt_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwt_avx2_unrolled_skipstore, "fw_sp_tiled_fwt_avx2_unrolled_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx2_skipstore, "fw_sp_tiled_fwd_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_fwd_avx2_unrolled_skipstore, "fw_sp_tiled_fwd_avx2_unrolled_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_morton_avx2_skipstore, "fw_sp_morton_avx2_skipstore");
    add_function(InputKind::ShortestPath, &fw_sp_tiled_bdl_avx2_skipstore, "fw_sp_tiled_bdl_avx2_skipstore");

    add_function(InputKind::ShortestPath, &fw_sp_blocked, "fw_sp_blocked");

    if (cpu_supports_avx512()) {
        add_function(InputKind::ShortestPath, &fw_sp_avx512, "fw_sp_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_blocked_avx512, "fw_sp_blocked_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx512, "fw_sp_tiled_fwi_avx512");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx512_skipstore, "fw_sp_tiled_fwi_avx512_skipstore");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx512_unrolled, "fw_sp_tiled_fwi_avx512_unrolled");
        add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi_avx512_unrolled_skipstore, "fw_sp_tiled_fwi_avx512_unrolled_skipstore");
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

    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi, "fw_bp_tiled_fwi");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_unrolled, "fw_bp_tiled_fwi_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx2, "fw_bp_tiled_fwi_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_neon, "fw_bp_tiled_fwi_neon");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx2_unrolled, "fw_bp_tiled_fwi_avx2_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_neon_unrolled, "fw_bp_tiled_fwi_neon_unrolled");

    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt, "fw_bp_tiled_fwt");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_unrolled, "fw_bp_tiled_fwt_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx2, "fw_bp_tiled_fwt_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_neon, "fw_bp_tiled_fwt_neon");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx2_unrolled, "fw_bp_tiled_fwt_avx2_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_neon_unrolled, "fw_bp_tiled_fwt_neon_unrolled");

    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd, "fw_bp_tiled_fwd");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_unrolled, "fw_bp_tiled_fwd_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx2, "fw_bp_tiled_fwd_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_neon, "fw_bp_tiled_fwd_neon");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx2_unrolled, "fw_bp_tiled_fwd_avx2_unrolled");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_neon_unrolled, "fw_bp_tiled_fwd_neon_unrolled");

    add_function(InputKind::BottleneckPath, &fw_bp_morton, "fw_bp_morton");
    add_function(InputKind::BottleneckPath, &fw_bp_morton_avx2, "fw_bp_morton_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_morton_neon, "fw_bp_morton_neon");

    add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl, "fw_bp_tiled_bdl");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl_avx2, "fw_bp_tiled_bdl_avx2");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl_neon, "fw_bp_tiled_bdl_neon");

    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx2_skipstore, "fw_bp_tiled_fwi_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx2_unrolled_skipstore, "fw_bp_tiled_fwi_avx2_unrolled_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx2_skipstore, "fw_bp_tiled_fwt_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwt_avx2_unrolled_skipstore, "fw_bp_tiled_fwt_avx2_unrolled_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx2_skipstore, "fw_bp_tiled_fwd_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwd_avx2_unrolled_skipstore, "fw_bp_tiled_fwd_avx2_unrolled_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_morton_avx2_skipstore, "fw_bp_morton_avx2_skipstore");
    add_function(InputKind::BottleneckPath, &fw_bp_tiled_bdl_avx2_skipstore, "fw_bp_tiled_bdl_avx2_skipstore");

    if (cpu_supports_avx512()) {
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx512, "fw_bp_tiled_fwi_avx512");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx512_skipstore, "fw_bp_tiled_fwi_avx512_skipstore");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx512_unrolled, "fw_bp_tiled_fwi_avx512_unrolled");
        add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi_avx512_unrolled_skipstore, "fw_bp_tiled_fwi_avx512_unrolled_skipstore");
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

    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_tiled_fwi, "fw_tc_unpacked_tiled_fwi");
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_tiled_fwt, "fw_tc_unpacked_tiled_fwt");
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_tiled_fwd, "fw_tc_unpacked_tiled_fwd");
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_morton, "fw_tc_unpacked_morton");
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_bdl_layout, "fw_tc_unpacked_bdl_layout");
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_csr, "fw_tc_unpacked_csr", 64);
    add_function(InputKind::TransitiveClosureUnpacked,
                 &fw_tc_unpacked_bcsr, "fw_tc_unpacked_bcsr", 64);
    if (cpu_supports_avx2()) {
        add_function(InputKind::TransitiveClosureUnpacked,
                     &fw_tc_unpacked_avx2, "fw_tc_unpacked_avx2", 64);
    }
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
}

}

TEST(FloydWarshallOptimizations, RegisteredFunctionsMatchOracles) {
    register_functions();

    for (const DoubleFunction& function : double_functions) {
        if (function.input_kind == InputKind::ShortestPath) {
            fw_test::expect_shortest_path_correct(function.fn, function.name);
        } else if (function.input_kind == InputKind::BottleneckPath) {
            fw_test::expect_bottleneck_path_correct(function.fn, function.name);
        } else {
            FAIL() << function.name
                   << " has a double-matrix signature but a TC input kind";
        }
    }

    for (const TcUnpackedFunction& function : tc_unpacked_functions) {
        fw_test::expect_tc_unpacked_correct(function.fn, function.name,
                                            function.n);
    }

    for (const TcPackedFunction& function : tc_packed_functions) {
        fw_test::expect_tc_packed_correct(function.fn, function.name,
                                          function.n);
    }
}
