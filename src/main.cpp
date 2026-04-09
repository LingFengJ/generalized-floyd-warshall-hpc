#include <CLI11/CLI11.hpp>
#include <cstddef>  // for std::size_t
#include <cstdint>  // for std::uint8_t
#include <random>

#include "benchmarks.h"
#include "bottleneck_paths/bottleneck_paths.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"
#include "util.hpp"

const std::string APP_DESCRIPTION =
    "FloydWarshall36\n"
    "\n"
    "FloydWarshall36 is a CLI application that runs three different variants "
    "of the Floyd-Warshall algorithm. "
    "These three different variants compute all-pairs shortest paths (SP), "
    "all-pairs bottleneck paths (BP) and transitive closures (TC). "
    "The main goal is to implement optimized, single-core versions of these "
    "three variants.";

int main(int argc, char* argv[]) {
  // Parse CLI options
  CLI::App app{"FloydWarshall36"};
  app.description(APP_DESCRIPTION);
  argv = app.ensure_utf8(argv);

  std::size_t size = 24;
  CLI::Option* size_opt = app.add_option("-n,--size", size, "Size n of the matrix (positive integer)")
      ->check(CLI::PositiveNumber);

  CLI11_PARSE(app, argc, argv);

  std::vector<double*> C1_allocs;
  std::vector<std::uint8_t*> C2_allocs;
  std::vector<std::uint8_t*> C2_packed_allocs;
  std::vector<double*> C3_allocs;

  auto setup_benchmarks_for_size = [&](std::size_t current_size) {
    // SP
    auto* C1 = generate_matrix(current_size);
    register_benchmark("fw_sp_baseline", current_size,
                       [=] { fw_sp_baseline(C1, current_size); });
    C1_allocs.push_back(C1);

    // TC (unpacked)
    auto* C2 = generate_binary_matrix_unpacked(current_size);
    register_benchmark("fw_tc_baseline", current_size,
                       [=] { fw_tc_baseline(C2, current_size); });
    C2_allocs.push_back(C2);

    // TC (bit-packed)
    if (current_size % 8 == 0) {
      auto* C2_packed = generate_binary_matrix(current_size);
      register_benchmark("fw_tc_bitpacked_baseline", current_size,
                         [=] { fw_tc_bitpacked_baseline(C2_packed, current_size); });
      C2_packed_allocs.push_back(C2_packed);
    }

    // BP
    auto* C3 = generate_matrix(current_size);
    register_benchmark("fw_bp_baseline", current_size,
                       [=] { fw_bp_baseline(C3, current_size); });
    C3_allocs.push_back(C3);
  };

  if (*size_opt) {
    setup_benchmarks_for_size(size);
  } else {
    for (std::size_t s = 100; s <= 1000; s += 100) {
      setup_benchmarks_for_size(s);
    }
  }

  run_benchmarks();

  for (auto* ptr : C1_allocs) destroy_matrix(ptr);
  for (auto* ptr : C2_allocs) destroy_matrix(ptr);
  for (auto* ptr : C2_packed_allocs) destroy_matrix(ptr);
  for (auto* ptr : C3_allocs) destroy_matrix(ptr);
}
