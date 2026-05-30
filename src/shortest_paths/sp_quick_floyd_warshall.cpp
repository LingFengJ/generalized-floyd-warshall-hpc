#include "shortest_paths.hpp"
#if defined(__x86_64__) || defined(__amd64__)
    #include "quick_floyd_warshall/qfw.h"
#else
    #include <iostream>
#endif



void fw_sp_external_comparison(std::int64_t* matrix, const std::size_t n) {
#if defined(__x86_64__) || defined(__amd64__)
    quick_floyd_warshall::floyd_warshall<
        quick_floyd_warshall::InstSet::SSE4_2, std::int64_t, 0>::run(
        static_cast<int>(n), matrix, matrix);
#else
    std::cout << "[Warning] Skipping Quick Floyd-Warshall on this architecture." << std::endl;
#endif
}
