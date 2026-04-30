#include "benchmarks.hpp"

#include <timing/timing.h>

#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "bottleneck_paths/bottleneck_paths.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"
#include "util.hpp"

struct Benchmark {
    std::string name;
    std::size_t n;
    std::function<void()> fn;
    std::function<void()> cleanup_fn;
};

static std::vector<Benchmark> benchmarks;

void run_benchmarks_for_size(const std::size_t n) {
    // SP
    auto* C1 = generate_matrix_sp(n);
    run_benchmark(
        "fw_sp_baseline", n, [=] { fw_sp_baseline(C1, n); },
        [=] { destroy_matrix(C1); });

    // TC (unpacked)
    auto* C2_unpacked = generate_binary_matrix_unpacked(n);
    run_benchmark(
        "fw_tc_baseline_unpacked", n,
        [=] { fw_tc_baseline_unpacked(C2_unpacked, n); },
        [=] { destroy_matrix(C2_unpacked); });

    // TC (packed)
    auto* C2_packed = generate_binary_matrix_packed(n);
    run_benchmark(
        "fw_tc_baseline_packed", n,
        [=] { fw_tc_baseline_packed(C2_packed, n); },
        [=] { destroy_matrix(C2_packed); });

    // BP
    auto* C3 = generate_matrix_bp(n);
    run_benchmark(
        "fw_bp_baseline", n, [=] { fw_bp_baseline(C3, n); },
        [=] { destroy_matrix(C3); });
};

void run_benchmark(const std::string& name, const std::size_t n,
                   const std::function<void()>& fn,
                   const std::function<void()>& cleanup_fn) {
    double cycles;

#ifdef __x86_64__
    cycles = rdtsc(fn);
    std::cout << "[" << name << "] n = " << n
              << ", x86_64 TSC (median): " << cycles << " cycles" << std::endl;
#endif

#if defined(__aarch64__) && defined(PMU)
    cycles = rdpmu(fn);
    std::cout << "[" << name << "] n = " << n
              << ", aarch64 PMU (median): " << static_cast<uint64_t>(cycles)
              << " cycles" << std::endl;
#endif

    cleanup_fn();
}

void run_benchmarks() {
    for (const auto& [name, n, fn, cleanup_fn] : benchmarks) {
        run_benchmark(name, n, fn, cleanup_fn);
    }
}

void register_benchmark(std::string name, std::size_t n,
                        std::function<void()> fn,
                        std::function<void()> cleanup_fn) {
    benchmarks.push_back(
        {std::move(name), n, std::move(fn), std::move(cleanup_fn)});
}

void clear_benchmarks() { benchmarks.clear(); }
