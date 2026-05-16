#include <timing/timing.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "transitive_closures/transitive_closures.hpp"

namespace {

using TcUnpackedFunction = void (*)(std::uint8_t*, std::size_t);
using TcPackedFunction = void (*)(std::uint64_t*, std::size_t);

struct Measurement {
    BenchmarkResults counters;
    double output_density = -1.0;
};

std::vector<std::size_t> parse_sizes(const std::string& text) {
    std::vector<std::size_t> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) {
            values.push_back(static_cast<std::size_t>(std::stoull(item)));
        }
    }
    return values;
}

std::vector<double> parse_densities(const std::string& text) {
    std::vector<double> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) {
            values.push_back(std::stod(item));
        }
    }
    return values;
}

std::vector<std::uint8_t> generate_unpacked(std::size_t n, double density,
                                            std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::bernoulli_distribution dist(density);
    std::vector<std::uint8_t> matrix(n * n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            matrix[i * n + j] = static_cast<std::uint8_t>(dist(rng));
        }
        matrix[i * n + i] = 1;
    }

    return matrix;
}

std::vector<std::uint64_t> pack_matrix(const std::vector<std::uint8_t>& matrix,
                                       std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = n / bits_per_word;
    std::vector<std::uint64_t> packed(n * words_per_row, 0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (matrix[i * n + j] != 0) {
                packed[i * words_per_row + j / bits_per_word] |=
                    std::uint64_t{1} << (j % bits_per_word);
            }
        }
    }

    return packed;
}

double density_of_unpacked(const std::vector<std::uint8_t>& matrix) {
    const auto ones = std::count(matrix.begin(), matrix.end(),
                                 static_cast<std::uint8_t>(1));
    return static_cast<double>(ones) / static_cast<double>(matrix.size());
}

Measurement measure_tsc_unpacked(TcUnpackedFunction fn,
                                 const std::vector<std::uint8_t>& input,
                                 std::size_t n, int reps,
                                 bool capture_density) {
    Measurement measurement;
    std::vector<double> cycles;

    for (int rep = 0; rep < reps; ++rep) {
        std::vector<std::uint8_t> work = input;
        const myInt64 start = start_tsc();
        fn(work.data(), n);
        cycles.push_back(static_cast<double>(stop_tsc(start)));

        if (capture_density && rep == 0) {
            measurement.output_density = density_of_unpacked(work);
        }
    }

    std::sort(cycles.begin(), cycles.end());
    measurement.counters.cycles = cycles[cycles.size() / 2];
    return measurement;
}

Measurement measure_tsc_packed(TcPackedFunction fn,
                               const std::vector<std::uint64_t>& input,
                               std::size_t n, int reps) {
    Measurement measurement;
    std::vector<double> cycles;

    for (int rep = 0; rep < reps; ++rep) {
        std::vector<std::uint64_t> work = input;
        const myInt64 start = start_tsc();
        fn(work.data(), n);
        cycles.push_back(static_cast<double>(stop_tsc(start)));
    }

    std::sort(cycles.begin(), cycles.end());
    measurement.counters.cycles = cycles[cycles.size() / 2];
    return measurement;
}

#if defined(__x86_64__) && defined(USE_PAPI)
bool setup_density_events(int& EventSet) {
    EventSet = PAPI_NULL;
    if (PAPI_create_eventset(&EventSet) != PAPI_OK) {
        return false;
    }

    const bool events_added =
        add_papi_event_with_fallbacks(
            EventSet, PAPI_TOT_CYC,
            {"ix86arch::UNHALTED_CORE_CYCLES", "perf::CPU-CYCLES",
             "perf::CYCLES"},
            "cycles") &&
        add_papi_event_with_fallbacks(
            EventSet, PAPI_L1_DCM,
            {"perf::L1-DCACHE-LOAD-MISSES", "MEM_LOAD_RETIRED:L1_MISS"},
            "L1 data misses") &&
        add_papi_event_with_fallbacks(
            EventSet, PAPI_L2_DCM, {"MEM_LOAD_RETIRED:L2_MISS"},
            "L2 data misses") &&
        add_papi_event_with_fallbacks(
            EventSet, PAPI_L3_TCM,
            {"perf::LLC-LOAD-MISSES", "ix86arch::LLC_MISSES",
             "perf::CACHE-MISSES", "MEM_LOAD_RETIRED:L3_MISS"},
            "LLC misses", false);

    if (!events_added) {
        cleanup_papi_eventset(EventSet);
        return false;
    }

    return true;
}

Measurement measure_papi_unpacked(TcUnpackedFunction fn,
                                  const std::vector<std::uint8_t>& input,
                                  std::size_t n, int reps,
                                  bool capture_density) {
    int EventSet = PAPI_NULL;
    if (!setup_density_events(EventSet)) {
        return measure_tsc_unpacked(fn, input, n, reps, capture_density);
    }

    Measurement measurement;
    std::vector<double> cycles;
    std::vector<long long> l1, l2, l3;
    long long values[4] = {0, 0, 0, 0};

    for (int rep = 0; rep < reps; ++rep) {
        std::vector<std::uint8_t> work = input;
        if (PAPI_start(EventSet) != PAPI_OK) {
            cleanup_papi_eventset(EventSet);
            return measure_tsc_unpacked(fn, input, n, reps, capture_density);
        }
        fn(work.data(), n);
        if (PAPI_stop(EventSet, values) != PAPI_OK) {
            cleanup_papi_eventset(EventSet);
            return measure_tsc_unpacked(fn, input, n, reps, capture_density);
        }

        cycles.push_back(static_cast<double>(values[0]));
        l1.push_back(values[1]);
        l2.push_back(values[2]);
        l3.push_back(values[3]);

        if (capture_density && rep == 0) {
            measurement.output_density = density_of_unpacked(work);
        }
    }

    cleanup_papi_eventset(EventSet);
    std::sort(cycles.begin(), cycles.end());
    std::sort(l1.begin(), l1.end());
    std::sort(l2.begin(), l2.end());
    std::sort(l3.begin(), l3.end());

    const std::size_t mid = cycles.size() / 2;
    measurement.counters.cycles = cycles[mid];
    measurement.counters.l1_dcm = l1[mid];
    measurement.counters.l2_dcm = l2[mid];
    measurement.counters.l3_tcm = l3[mid];
    measurement.counters.used_papi = true;
    return measurement;
}

Measurement measure_papi_packed(TcPackedFunction fn,
                                const std::vector<std::uint64_t>& input,
                                std::size_t n, int reps) {
    int EventSet = PAPI_NULL;
    if (!setup_density_events(EventSet)) {
        return measure_tsc_packed(fn, input, n, reps);
    }

    Measurement measurement;
    std::vector<double> cycles;
    std::vector<long long> l1, l2, l3;
    long long values[4] = {0, 0, 0, 0};

    for (int rep = 0; rep < reps; ++rep) {
        std::vector<std::uint64_t> work = input;
        if (PAPI_start(EventSet) != PAPI_OK) {
            cleanup_papi_eventset(EventSet);
            return measure_tsc_packed(fn, input, n, reps);
        }
        fn(work.data(), n);
        if (PAPI_stop(EventSet, values) != PAPI_OK) {
            cleanup_papi_eventset(EventSet);
            return measure_tsc_packed(fn, input, n, reps);
        }

        cycles.push_back(static_cast<double>(values[0]));
        l1.push_back(values[1]);
        l2.push_back(values[2]);
        l3.push_back(values[3]);
    }

    cleanup_papi_eventset(EventSet);
    std::sort(cycles.begin(), cycles.end());
    std::sort(l1.begin(), l1.end());
    std::sort(l2.begin(), l2.end());
    std::sort(l3.begin(), l3.end());

    const std::size_t mid = cycles.size() / 2;
    measurement.counters.cycles = cycles[mid];
    measurement.counters.l1_dcm = l1[mid];
    measurement.counters.l2_dcm = l2[mid];
    measurement.counters.l3_tcm = l3[mid];
    measurement.counters.used_papi = true;
    return measurement;
}
#endif

Measurement measure_unpacked(TcUnpackedFunction fn,
                             const std::vector<std::uint8_t>& input,
                             std::size_t n, int reps,
                             bool capture_density) {
#if defined(__x86_64__) && defined(USE_PAPI)
    return measure_papi_unpacked(fn, input, n, reps, capture_density);
#else
    return measure_tsc_unpacked(fn, input, n, reps, capture_density);
#endif
}

Measurement measure_packed(TcPackedFunction fn,
                           const std::vector<std::uint64_t>& input,
                           std::size_t n, int reps) {
#if defined(__x86_64__) && defined(USE_PAPI)
    return measure_papi_packed(fn, input, n, reps);
#else
    return measure_tsc_packed(fn, input, n, reps);
#endif
}

void print_result(const std::string& name, double density, std::size_t n,
                  const Measurement& measurement) {
    const BenchmarkResults& res = measurement.counters;
    std::cout << std::left << std::setw(34) << ("[" + name + "]")
              << " density = " << std::fixed << std::setprecision(4)
              << density << ", n = " << std::right << std::setw(4) << n;

    if (res.used_papi) {
        std::cout << ", x86_64 PAPI (median): " << std::scientific
                  << std::setprecision(6) << res.cycles << " cycles"
                  << " | L1_DCM: " << std::fixed << std::setprecision(0)
                  << res.l1_dcm
                  << " | L2_DCM: " << res.l2_dcm
                  << " | L3_TCM: " << res.l3_tcm;
    } else {
        std::cout << ", x86_64 TSC  (median): " << std::scientific
                  << std::setprecision(6) << res.cycles << " cycles";
    }

    if (measurement.output_density >= 0.0) {
        std::cout << " | closure_density: " << std::fixed
                  << std::setprecision(6) << measurement.output_density;
    }
    std::cout << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string sizes_arg = "64,128,192,256,320,384,448,512,640,768,896,1024";
    std::string densities_arg = "0.10,0.20";
    int reps = 3;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--sizes" && i + 1 < argc) {
            sizes_arg = argv[++i];
        } else if (arg == "--densities" && i + 1 < argc) {
            densities_arg = argv[++i];
        } else if (arg == "--reps" && i + 1 < argc) {
            reps = std::stoi(argv[++i]);
        } else {
            std::cerr << "Usage: " << argv[0]
                      << " [--sizes 64,128,...] [--densities 0.10,0.20]"
                      << " [--reps 3]\n";
            return 1;
        }
    }

#if defined(__x86_64__) && defined(USE_PAPI)
    init_papi();
#endif

    const std::vector<std::size_t> sizes = parse_sizes(sizes_arg);
    const std::vector<double> densities = parse_densities(densities_arg);

    for (const double density : densities) {
        for (const std::size_t n : sizes) {
            if (n % 64 != 0) {
                std::cerr << "Skipping n = " << n
                          << " because TC packed layouts require n % 64 == 0.\n";
                continue;
            }

            const auto unpacked = generate_unpacked(
                n, density,
                static_cast<std::uint32_t>(1000000 * density) +
                    static_cast<std::uint32_t>(n));
            const auto packed = pack_matrix(unpacked, n);

            print_result("fw_tc_baseline_unpacked", density, n,
                         measure_unpacked(&fw_tc_baseline_unpacked, unpacked, n,
                                          reps, true));
            print_result("fw_tc_unpacked_csr", density, n,
                         measure_unpacked(&fw_tc_unpacked_csr, unpacked, n,
                                          reps, false));
            print_result("fw_tc_unpacked_bcsr", density, n,
                         measure_unpacked(&fw_tc_unpacked_bcsr, unpacked, n,
                                          reps, false));
            print_result("fw_tc_baseline_packed", density, n,
                         measure_packed(&fw_tc_baseline_packed, packed, n,
                                        reps));
            print_result("fw_tc_packed_csr", density, n,
                         measure_packed(&fw_tc_packed_csr, packed, n, reps));
            print_result("fw_tc_packed_bcsr", density, n,
                         measure_packed(&fw_tc_packed_bcsr, packed, n, reps));
        }
    }

    return 0;
}
