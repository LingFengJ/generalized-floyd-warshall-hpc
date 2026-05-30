#include "shortest_paths.hpp"
#include "quick_floyd_warshall/qfw.h"

namespace {
    using qfw_runner = quick_floyd_warshall::floyd_warshall<
    quick_floyd_warshall::InstSet::AVX2, std::int64_t, 0>;
}

void fw_sp_external_comparison(std::int64_t* C, const std::size_t n) {
    qfw_runner::run(static_cast<int>(n), C, C);
}
