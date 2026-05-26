#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "transitive_closures.hpp"
#include "util.hpp"

#define BOOL_AND(a, b) static_cast<std::uint8_t>((a) & (b))
#define BOOL_OR(a, b) static_cast<std::uint8_t>((a) | (b))

#define FW_SCALAR_T std::uint8_t
#define Ui 16
#define Uj 16
#define Ui_abc 16
#define Uj_abc 16
#define Uk_abc 16
#define L1 32
#define L2 64

// MUST BE DEFINED BEFORE common/fw_tiled_scalar.hpp IS INCLUDED!!!
#define INNER(a, b) BOOL_AND(a, b)
#define OUTER(a, b) BOOL_OR(a, b)

#include "common/fw_tiled_scalar.hpp"

void fw_tc_unpacked_tiled_fwi(std::uint8_t* C, const std::size_t n) {
    FWI(C, C, C, n, n);
}

void fw_tc_unpacked_tiled_fwt(std::uint8_t* C, const std::size_t n) {
    FWT(C, C, C, n, n);
}

void fw_tc_unpacked_tiled_fwd(std::uint8_t* C, const std::size_t n) {
    FWD(C, C, C, n, n);
}

void fw_tc_unpacked_morton(std::uint8_t* C, const std::size_t n) {
    const std::size_t bytes = n * n * sizeof(std::uint8_t);
    auto* morton_matrix = static_cast<std::uint8_t*>(
        std::aligned_alloc(64, bytes));

    convertToBlockMorton(C, morton_matrix, n, L1);
    FWR_Scalar(morton_matrix, morton_matrix, morton_matrix, n);
    convertFromBlockMorton(morton_matrix, C, n, L1);

    std::free(morton_matrix);
}

void fw_tc_unpacked_bdl_layout(std::uint8_t* C, const std::size_t n) {
    const std::size_t bytes = n * n * sizeof(std::uint8_t);
    auto* bdl_matrix = static_cast<std::uint8_t*>(
        std::aligned_alloc(64, bytes));

    convertToBDL(C, bdl_matrix, n, L2);
    FWD_BDL_Scalar(bdl_matrix, n);
    convertFromBDL(bdl_matrix, C, n, L2);

    std::free(bdl_matrix);
}
