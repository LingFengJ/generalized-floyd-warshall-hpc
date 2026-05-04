#include <cstddef>

#include "shortest_paths.hpp"

#define ADD(a, b) ((a) + (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

// MUST BE DEFINED BEFORE common/fw_tiled.hpp IS INCLUDED!!!
#define INNER(a, b) ADD(a, b)
#define OUTER(a, b) MIN(a, b)

#include "common/fw_tiled.hpp"

void fw_sp_tiled_fwi(double* C, const std::size_t n) { FWI(C, C, C, n, n); }

void fw_sp_tiled_fwt(double* C, const std::size_t n) { FWT(C, C, C, n, n); }

void fw_sp_tiled_fwd(double* C, const std::size_t n) { FWD(C, C, C, n, n); }
