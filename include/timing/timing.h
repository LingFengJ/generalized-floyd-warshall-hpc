#pragma once

#include <algorithm>
#include <functional>
#include <vector>

/**
 * NUM_REPS: The number of times the measurement block is repeated. The final
 * reported value will be the median of these repetitions to mitigate outliers
 * and OS noise.
 *
 * NUM_RUNS: The initial number of times the workload is executed
 * before taking a measurement. During calibration, this number will dynamically
 * double until the total runtime exceeds CYCLES_REQUIRED.
 *
 * CYCLES_REQUIRED: The minimum number of CPU cycles that a measurement block
 * must take. Modern CPUs are so fast that measuring a single short function
 * call is ruined by the overhead of the timer itself. We force the code to run
 * long enough (e.g., 100 million cycles) so the timer's own delay becomes
 * statistically negligible.
 *
 * FREQUENCY: The assumed clock frequency of the CPU in Hertz (e.g., 2e9 = 2
 * GHz). Hardware timers often return raw "cycles". We divide cycles by this
 * frequency to figure out how many actual seconds elapsed.
 *
 * CALIBRATE: Comment out this line to disable the calibration phase. When
 * enabled, the program will automatically figure out how many NUM_RUNS are
 * needed to hit CYCLES_REQUIRED.
 *
 * PMU: Uncomment out this line to enable the use of the Performance Monitoring
 * Unit (PMU). This is only available on ARM and requires sudo privileges on
 * macOS.
 */

#define NUM_REPS 10
#define NUM_RUNS 1
#define CYCLES_REQUIRED 1e8
#define FREQUENCY 2e9
#define CALIBRATE
#define PMU

#ifdef __x86_64__
#include "tsc_x86.h"
#endif

#ifdef __aarch64__
#include "vct_arm.h"
#endif

#if defined(__aarch64__) && defined(PMU)
#include "kperf.h"
#endif

#if defined(__x86_64__) && defined(USE_PAPI)
#include <papi.h>
#include <iostream>
#include <cstdlib>

// To be initialized in main.cpp
inline void init_papi() {
  int retval = PAPI_library_init(PAPI_VER_CURRENT);
  if (retval != PAPI_VER_CURRENT) {
    std::cerr << "Error initializing PAPI" << std::endl;
    exit(1);
  }
}
#endif

/* =========================================================================
 * Metrics struct
 * ========================================================================= */

struct BenchmarkResults {
  double cycles = 0.0;
  long long l1_dcm = 0;  // L1 Data Cache Misses
  double ipc = 0.0;      // Instructions Per Cycle
  //long long l2_dcm = 0;  // L2 Data Cache Misses
  long long l3_tcm = 0;  // L3 Total Cache Misses
  bool used_papi = false;
};

/* =========================================================================
 * Timing Functions
 * ========================================================================= */

#ifdef __x86_64__

#ifdef USE_PAPI
BenchmarkResults rdtsc(const std::function<void()>& fn,
                       const std::function<void()>& reset);

inline void cleanup_papi_eventset(int& EventSet) {
  if (EventSet != PAPI_NULL) {
    PAPI_cleanup_eventset(EventSet);
    PAPI_destroy_eventset(&EventSet);
  }
}

inline bool add_papi_event_with_fallbacks(
    int EventSet, int preset_event, const std::vector<const char*>& fallbacks,
    const char* label, bool preset_first = true) {
  if (preset_first && PAPI_add_event(EventSet, preset_event) == PAPI_OK) {
    return true;
  }

  for (const char* fallback : fallbacks) {
    if (PAPI_add_named_event(EventSet, fallback) == PAPI_OK) {
      return true;
    }
  }

  if (!preset_first && PAPI_add_event(EventSet, preset_event) == PAPI_OK) {
    return true;
  }

  std::cerr << "PAPI event unavailable: " << label << std::endl;
  return false;
}

BenchmarkResults rdpapi(const std::function<void()>& fn,
                        const std::function<void()>& reset) {
  int i, num_runs = NUM_RUNS;
  BenchmarkResults res;
  int EventSet = PAPI_NULL;
  long long values[4] = {0, 0, 0, 0};
  enum class PapiMetric { Cycles, L1Misses, Instructions, L3Misses };
  std::vector<PapiMetric> metrics;

  auto fallback_to_tsc = [&](const char* operation, int retval) {
    if (retval == PAPI_OK) {
      std::cerr << "PAPI " << operation
                << " unavailable; falling back to TSC timing." << std::endl;
    } else {
      std::cerr << "PAPI " << operation << " failed: "
                << PAPI_strerror(retval)
                << ". Falling back to TSC timing." << std::endl;
    }
    cleanup_papi_eventset(EventSet);
    return rdtsc(fn, reset);
  };

  int retval = PAPI_create_eventset(&EventSet);
  if (retval != PAPI_OK) {
    return fallback_to_tsc("create_eventset", retval);
  }

  auto add_metric = [&](PapiMetric metric, int preset_event,
                        const std::vector<const char*>& fallbacks,
                        const char* label, bool preset_first = true,
                        bool required = true) {
    if (add_papi_event_with_fallbacks(EventSet, preset_event, fallbacks, label,
                                      preset_first)) {
      metrics.push_back(metric);
      return true;
    }
    return !required;
  };

  bool events_added =
      add_metric(
          PapiMetric::Cycles,
          PAPI_TOT_CYC,
          {"ix86arch::UNHALTED_CORE_CYCLES", "perf::CPU-CYCLES",
           "perf::CYCLES"},
          "cycles") &&
      add_metric(
          PapiMetric::L1Misses,
          PAPI_L1_DCM,
          {"perf::L1-DCACHE-LOAD-MISSES", "MEM_LOAD_RETIRED:L1_MISS"},
          "L1 data misses") &&
      add_metric(
          PapiMetric::L3Misses,
          PAPI_L3_TCM,
          {"perf::LLC-LOAD-MISSES", "ix86arch::LLC_MISSES",
           "perf::CACHE-MISSES", "MEM_LOAD_RETIRED:L3_MISS"},
          "LLC misses", false);

  if (!events_added) {
    return fallback_to_tsc("event setup", PAPI_OK);
  }

  const bool has_instructions =
      add_metric(
          PapiMetric::Instructions,
          PAPI_TOT_INS,
          {"ix86arch::INSTRUCTION_RETIRED", "perf::INSTRUCTIONS",
           "perf::PERF_COUNT_HW_INSTRUCTIONS"},
          "instructions/IPC", true, false);

  auto metric_index = [&](PapiMetric metric) {
    for (std::size_t idx = 0; idx < metrics.size(); ++idx) {
      if (metrics[idx] == metric) return static_cast<int>(idx);
    }
    return -1;
  };

  const int cycles_idx = metric_index(PapiMetric::Cycles);
  const int l1_idx = metric_index(PapiMetric::L1Misses);
  const int instructions_idx = has_instructions
                                   ? metric_index(PapiMetric::Instructions)
                                   : -1;
  const int l3_idx = metric_index(PapiMetric::L3Misses);

#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    long long total_cycles = 0;
    for (i = 0; i < num_runs; ++i) {
      if (reset) reset();
      retval = PAPI_start(EventSet);
      if (retval != PAPI_OK) {
        return fallback_to_tsc("start", retval);
      }
      fn();
      retval = PAPI_stop(EventSet, values);
      if (retval != PAPI_OK) {
        return fallback_to_tsc("stop", retval);
      }
      total_cycles += values[cycles_idx];
    }

    if (total_cycles >= CYCLES_REQUIRED) break;
    num_runs *= 2;
  }
#endif

  long long overhead_cyc = 0;
  long long overhead_ins = 0;
  for (i = 0; i < num_runs; ++i) {
    retval = PAPI_start(EventSet);
    if (retval != PAPI_OK) {
      return fallback_to_tsc("start", retval);
    }
    retval = PAPI_stop(EventSet, values);
    if (retval != PAPI_OK) {
      return fallback_to_tsc("stop", retval);
    }
    overhead_cyc += values[cycles_idx];
    if (instructions_idx >= 0) overhead_ins += values[instructions_idx];
  }
  const double overhead_cyc_per_call = (double)overhead_cyc / num_runs;
  const double overhead_ins_per_call =
      instructions_idx >= 0 ? (double)overhead_ins / num_runs : 0.0;

  // Measurement phase
  std::vector<double> cycle_results;
  //std::vector<long long> l1_results, l2_results, l3_results;
  std::vector<long long> l1_results, l3_results;
  std::vector<double> ipc_results;

  for (int rep = 0; rep < NUM_REPS; rep++) {
    long long acc[4] = {0, 0, 0, 0};
    for (i = 0; i < num_runs; ++i) {
      if (reset) reset();
      retval = PAPI_start(EventSet);
      if (retval != PAPI_OK) {
        return fallback_to_tsc("start", retval);
      }
      fn();
      retval = PAPI_stop(EventSet, values);
      if (retval != PAPI_OK) {
        return fallback_to_tsc("stop", retval);
      }
      for (std::size_t k = 0; k < metrics.size(); ++k) acc[k] += values[k];
    }

    const double cyc =
        (double)acc[cycles_idx] / num_runs - overhead_cyc_per_call;
    const double ins =
        instructions_idx >= 0
            ? (double)acc[instructions_idx] / num_runs - overhead_ins_per_call
            : 0.0;

    cycle_results.push_back(cyc < 0.0 ? 0.0 : cyc);

    l1_results.push_back(acc[l1_idx] / num_runs);
    //l2_results.push_back(acc[2] / num_runs);
    l3_results.push_back(acc[l3_idx] / num_runs);

    double ipc = (cyc > 0.0 && ins > 0.0) ? (ins / cyc) : 0.0;
    ipc_results.push_back(ipc);
  }

  cleanup_papi_eventset(EventSet);

  std::sort(cycle_results.begin(), cycle_results.end());
  std::sort(l1_results.begin(), l1_results.end());
  //std::sort(l2_results.begin(), l2_results.end());
  std::sort(ipc_results.begin(), ipc_results.end());
  std::sort(l3_results.begin(), l3_results.end());

  res.cycles = cycle_results[NUM_REPS / 2];
  res.l1_dcm = l1_results[NUM_REPS / 2];
  //res.l2_dcm = l2_results[NUM_REPS / 2];
  res.ipc = ipc_results[NUM_REPS / 2];
  res.l3_tcm = l3_results[NUM_REPS / 2];
  res.used_papi = true;

  return res;
}
#endif

// Fallback to rdtsc (past implementation without PAPI)
BenchmarkResults rdtsc(const std::function<void()>& fn,
                       const std::function<void()>& reset) {
  int i, num_runs;
  myInt64 cycles;
  myInt64 start;
  num_runs = NUM_RUNS;
  std::vector<double> results;
  BenchmarkResults res;

  /* CALIBRATION PHASE:
   * We run the computation repeatedly until enough cycles have passed
   * (CYCLES_REQUIRED). start_tsc() usually contains a serializing instruction
   * (like CPUID) to prevent the CPU from executing instructions out of order
   * across the timer boundary.
   */
#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    cycles = 0;
    for (i = 0; i < num_runs; ++i) {
      if (reset) reset();
      start = start_tsc();
      fn();
      cycles += stop_tsc(start);
    }

    if (cycles >= CYCLES_REQUIRED) break;

    num_runs *= 2;
  }
#endif

  myInt64 overhead = 0;
  for (i = 0; i < num_runs; ++i) {
    start = start_tsc();
    overhead += stop_tsc(start);
  }
  const double overhead_per_call = (double)overhead / num_runs;

  // Measurement phase
  for (int rep = 0; rep < NUM_REPS; rep++) {
    cycles = 0;
    for (i = 0; i < num_runs; ++i) {
      if (reset) reset();
      start = start_tsc();
      fn();
      cycles += stop_tsc(start);
    }
    const double avg = (double)cycles / num_runs - overhead_per_call;
    results.push_back(avg < 0.0 ? 0.0 : avg);
  }

  std::sort(results.begin(), results.end());
  res.cycles = results[NUM_REPS / 2];
  return res;
}
#endif

#ifdef __aarch64__
BenchmarkResults rdvct(const std::function<void()>& fn,
                       const std::function<void()>& reset) {
  int i, num_runs = NUM_RUNS;
  TIMESTAMP cycles, start;
  std::vector<double> results;
  BenchmarkResults res;

#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    cycles = 0;
    for (i = 0; i < num_runs; ++i) {
      if (reset) reset();
      start = start_vct();
      fn();
      cycles += stop_vct(start);
    }

    if (cycles >= CYCLES_REQUIRED) break;
    num_runs *= 2;
  }
#endif

  TIMESTAMP overhead = 0;
  for (i = 0; i < num_runs; ++i) {
    start = start_vct();
    overhead += stop_vct(start);
  }
  const double overhead_per_call = (double)overhead / num_runs;

  // Measurement phase
  for (int rep = 0; rep < NUM_REPS; rep++) {
    cycles = 0;
    for (i = 0; i < num_runs; ++i) {
      if (reset) reset();
      start = start_vct();
      fn();
      cycles += stop_vct(start);
    }
    const double avg = (double)cycles / num_runs - overhead_per_call;
    results.push_back(avg < 0.0 ? 0.0 : avg);
  }

  std::sort(results.begin(), results.end());
  res.cycles = results[NUM_REPS / 2];
  return res;
}

#ifdef PMU
BenchmarkResults rdpmu(const std::function<void()>& fn,
                       const std::function<void()>& reset) {
  kperf_init();
  int i, num_runs = NUM_RUNS;
  struct performance_counters startperf, endperf;
  std::vector<double> results;
  BenchmarkResults res;

#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    double cycles = 0;
    for (i = 0; i < num_runs; ++i) {
      if (reset) reset();
      startperf = kperf_get_counters();
      fn();
      endperf = kperf_get_counters();
      cycles += endperf.cycles - startperf.cycles;
    }

    if (cycles >= CYCLES_REQUIRED) break;
    num_runs *= 2;
  }
#endif

  double overhead = 0;
  for (i = 0; i < num_runs; ++i) {
    startperf = kperf_get_counters();
    endperf = kperf_get_counters();
    overhead += endperf.cycles - startperf.cycles;
  }
  const double overhead_per_call = overhead / num_runs;

  // Measurement phase
  for (int rep = 0; rep < NUM_REPS; rep++) {
    double cycles = 0;
    for (i = 0; i < num_runs; ++i) {
      if (reset) reset();
      startperf = kperf_get_counters();
      fn();
      endperf = kperf_get_counters();
      cycles += endperf.cycles - startperf.cycles;
    }

    const double avg = cycles / num_runs - overhead_per_call;
    results.push_back(avg < 0.0 ? 0.0 : avg);
  }

  std::sort(results.begin(), results.end());
  res.cycles = results[NUM_REPS / 2];
  return res;
}
#endif
#endif
