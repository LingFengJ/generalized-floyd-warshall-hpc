#include <CLI11/CLI11.hpp>
#include <cstddef>  // for std::size_t
#include <cstdint>  // for std::uint8_t
#include <random>
#include <string>

#include "bottleneck_paths/bottleneck_paths.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"
#include "benchmark.h"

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

  std::string variant = "SP";
  std::size_t size = 20;

  app.add_option("-v,--variant", variant, "Variant to run (SP, BP, TC)")
      ->check(CLI::IsMember({"SP", "TC", "BP"}));

  app.add_option("-n,--size", size, "Size n of the matrix (positive integer)")
      ->check(CLI::PositiveNumber);

  CLI11_PARSE(app, argc, argv);

  // Run variant
  std::mt19937 rng(0);
  std::uniform_real_distribution dist_double(-1024.0, 1024.0);
  std::uniform_int_distribution dist_int(0, 1024);

  // SP
  auto* C1 = new double[size * size];
  for (std::size_t i = 0; i < size * size; i++) {
    C1[i] = dist_double(rng);
  }
  register_benchmark("fw_sp_baseline", fw_sp_baseline, C1, size);

  // TC
  auto* C2 = new std::uint8_t[size * size];
  for (std::size_t i = 0; i < size * size; i++) {
    C2[i] = static_cast<std::uint8_t>(dist_int(rng));
  }
  register_benchmark("fw_tc_baseline", fw_tc_baseline, C2, size);

  // BP
  auto* C3 = new double[size * size];
  for (std::size_t i = 0; i < size * size; i++) {
    C3[i] = dist_double(rng);
  }
  register_benchmark("fw_bp_baseline", fw_bp_baseline, C3, size);

  run_jobs();

  delete[] C1;
  delete[] C2;
  delete[] C3;

}
