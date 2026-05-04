#include <cstddef>

#include "bottleneck_paths.hpp"

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// MUST BE DEFINED BEFORE common/fw_tiled.hpp IS INCLUDED!!!
#define INNER(a, b) MIN(a, b)
#define OUTER(a, b) MAX(a, b)

#include "common/fw_tiled.hpp"

void fw_bp_tiled_fwi(double* C, const std::size_t n) { FWI(C, C, C, n, n); }

void fw_bp_tiled_fwt(double* C, const std::size_t n) { FWT(C, C, C, n, n); }

void fw_bp_tiled_fwd(double* C, const std::size_t n) { FWD(C, C, C, n, n); }
