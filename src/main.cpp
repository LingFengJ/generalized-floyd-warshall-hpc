#include <CLI11/CLI11.hpp>
#include <cstddef>
#include <string>

#include "benchmarks.hpp"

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
    init_hardware_counters();

    // Parse CLI options
    CLI::App app{"FloydWarshall36"};
    app.description(APP_DESCRIPTION);
    argv = app.ensure_utf8(argv);

    std::size_t size = 24;
    CLI::Option* size_opt =
        app.add_option("-n,--size", size,
                       "Size n of the matrix (positive integer)")
            ->check(CLI::PositiveNumber);

    CLI11_PARSE(app, argc, argv);

    if (*size_opt) {
        run_benchmarks_for_size(size);
    } else {
        for (std::size_t s = 64; s <= 20 * 64; s += 64) {
            run_benchmarks_for_size(s);
        }
    }
}
