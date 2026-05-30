#include "shortest_paths.hpp"
#if defined(__x86_64__) || defined(__amd64__)
    #include "quick_floyd_warshall/qfw.h"
#else
    #include <iostream>
#endif

namespace {
#if defined(__x86_64__) || defined(__amd64__)
    using qfw_runner = quick_floyd_warshall::floyd_warshall<
    quick_floyd_warshall::InstSet::AVX2, std::int64_t, 0>;
#endif

}

void fw_sp_external_comparison(std::int64_t* C, const std::size_t n) {
#if defined(__x86_64__) || defined(__amd64__)
    qfw_runner::run(static_cast<int>(n), C, C);
#else
    std::cout << "[Warning] Skipping Quick Floyd-Warshall on this architecture." << std::endl;
#endif
}
