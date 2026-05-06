#include <CLI11/CLI11.hpp>
#include <cstddef>
#include <iostream>
#include <string>

#include "bottleneck_paths/bottleneck_paths.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"
#include "util.hpp"

const std::string PROFILING_DESCRIPTION =
    "fw Profiler\n"
    "Executes a single run of a specific variant of the algorithm\n"
    "to allow external analysis wih profiling tools.";

int main(int argc, char* argv[]) {
    CLI::App app{"fw Profiler"};
    app.description(PROFILING_DESCRIPTION);
    argv = app.ensure_utf8(argv);

    std::size_t size = 500;
    app.add_option("-n,--size", size, "Size n of the matrix")
        ->check(CLI::PositiveNumber);

    std::string variant = "sp";
    app.add_option("-v,--variant", variant,
                   "Variant to be profiled: sp, tc_unpacked, tc_packed, bp")
        ->check(CLI::IsMember({"sp", "tc_unpacked", "tc_packed", "bp"}));

    CLI11_PARSE(app, argc, argv);

    std::cout << "--- Starting profiling run ---" << std::endl;
    std::cout << "Variant: " << variant << " | Size (n): " << size << std::endl;

    if (variant == "sp") {
        auto* C = generate_matrix_sp(size);
        fw_sp_baseline(C, size);
        destroy_matrix(C);
    } else if (variant == "bp") {
        auto* C = generate_matrix_bp(size);
        fw_bp_baseline(C, size);
        destroy_matrix(C);
    } else if (variant == "tc_unpacked") {
        auto* C = generate_binary_matrix_unpacked(size);
        fw_tc_baseline_unpacked(C, size);
        destroy_matrix(C);
    } else if (variant == "tc_packed") {
        if (size % 64 != 0) {
            std::cerr << "Error: for tc_packed, n must be divisible by 64."
                      << std::endl;
            return 1;
        }
        auto* C = generate_binary_matrix_packed(size);
        fw_tc_baseline_packed(C, size);
        destroy_matrix(C);
    }

    std::cout << "--- Profiling run completed ---" << std::endl;
    return 0;
}