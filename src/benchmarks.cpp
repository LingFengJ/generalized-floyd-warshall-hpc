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

void init_hardware_counters() {
#if defined(__x86_64__) && defined(USE_PAPI)
    init_papi();
#endif
}

void run_benchmarks_for_size(const std::size_t n) {
    // SP
    auto* C1 = generate_matrix_sp(n);
    run_benchmark(
        "fw_sp_baseline", n, [=] { fw_sp_baseline(C1, n); },
        [=] { destroy_matrix(C1); });

    C1 = generate_matrix_sp(n);
    run_benchmark(
        "fw_sp_tiled_fwi", n, [=] { fw_sp_tiled_fwi(C1, n); },
        [=] { destroy_matrix(C1); });

    C1 = generate_matrix_sp(n);
    run_benchmark(
        "fw_sp_tiled_fwi_avx2", n, [=] { fw_sp_tiled_fwi_avx2(C1, n); },
        [=] { destroy_matrix(C1); });

    C1 = generate_matrix_sp(n);
    run_benchmark(
        "fw_sp_tiled_fwt", n, [=] { fw_sp_tiled_fwt(C1, n); },
        [=] { destroy_matrix(C1); });

    C1 = generate_matrix_sp(n);
    run_benchmark(
        "fw_sp_tiled_fwt_avx2", n, [=] { fw_sp_tiled_fwt_avx2(C1, n); },
        [=] { destroy_matrix(C1); });

    C1 = generate_matrix_sp(n);
    run_benchmark(
        "fw_sp_tiled_fwd", n, [=] { fw_sp_tiled_fwd(C1, n); },
        [=] { destroy_matrix(C1); });

    C1 = generate_matrix_sp(n);
    run_benchmark(
        "fw_sp_tiled_fwd_avx2", n, [=] { fw_sp_tiled_fwd_avx2(C1, n); },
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

    C3 = generate_matrix_bp(n);
    run_benchmark(
        "fw_bp_tiled_fwi", n, [=] { fw_bp_tiled_fwi(C3, n); },
        [=] { destroy_matrix(C3); });

    C3 = generate_matrix_bp(n);
    run_benchmark(
        "fw_bp_tiled_fwi_avx2", n, [=] { fw_bp_tiled_fwi_avx2(C3, n); },
        [=] { destroy_matrix(C3); });

    C3 = generate_matrix_bp(n);
    run_benchmark(
        "fw_bp_tiled_fwt", n, [=] { fw_bp_tiled_fwt(C3, n); },
        [=] { destroy_matrix(C3); });

    C3 = generate_matrix_bp(n);
    run_benchmark(
        "fw_bp_tiled_fwt_avx2", n, [=] { fw_bp_tiled_fwt_avx2(C3, n); },
        [=] { destroy_matrix(C3); });

    C3 = generate_matrix_bp(n);
    run_benchmark(
        "fw_bp_tiled_fwd", n, [=] { fw_bp_tiled_fwd(C3, n); },
        [=] { destroy_matrix(C3); });

    C3 = generate_matrix_bp(n);
    run_benchmark(
        "fw_bp_tiled_fwd_avx2", n, [=] { fw_bp_tiled_fwd_avx2(C3, n); },
        [=] { destroy_matrix(C3); });
};

void run_benchmark(const std::string& name, const std::size_t n,
                   const std::function<void()>& fn,
                   const std::function<void()>& cleanup_fn) {
    BenchmarkResults res;

#if defined(__x86_64__)
#ifdef USE_PAPI
    res = rdpapi(fn);
    // double ipc = (res.cycles > 0) ? ((double)res.tot_ins / res.cycles) : 0.0;

    std::cout << "[" << name << "] n = " << n
              << ", x86_64 PAPI (median): " << res.cycles << " cycles | "
              << "L1_DCM: " << res.l1_dcm << " | "
              << "L2_DCM: " << res.l2_dcm << " | "
              << "L3_TCM: " << res.l3_tcm << std::endl;
#else
    res = rdtsc(fn);
    std::cout << "[" << name << "] n = " << n
              << ", x86_64 TSC (median): " << res.cycles << " cycles"
              << std::endl;
#endif

#elif defined(__aarch64__) && defined(PMU)
    res = rdpmu(fn);
    std::cout << "[" << name << "] n = " << n
              << ", aarch64 PMU (median): " << static_cast<uint64_t>(res.cycles)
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
