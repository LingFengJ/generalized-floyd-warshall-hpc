#include <gtest/gtest.h>

#include "bottleneck_paths/bottleneck_paths.hpp"
#include "fw_test_utils.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"

TEST(FloydWarshallBaselines, ShortestPathsOracle) {
    fw_test::expect_shortest_path_correct(&fw_sp_baseline, "fw_sp_baseline");
}

TEST(FloydWarshallBaselines, TransitiveClosureUnpackedOracle) {
    fw_test::expect_tc_unpacked_correct(&fw_tc_baseline_unpacked,
                                        "fw_tc_baseline_unpacked");
}

TEST(FloydWarshallBaselines, TransitiveClosurePackedOracle) {
    fw_test::expect_tc_packed_correct(&fw_tc_baseline_packed,
                                      "fw_tc_baseline_packed");
}

TEST(FloydWarshallBaselines, BottleneckPathsOracle) {
    fw_test::expect_bottleneck_path_correct(&fw_bp_baseline, "fw_bp_baseline");
}
