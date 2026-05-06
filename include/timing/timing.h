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
  long long l2_dcm = 0;  // L2 Data Cache Misses
  long long l3_tcm = 0;  // L3 Total Cache Misses
};

/* =========================================================================
 * Timing Functions
 * ========================================================================= */

#ifdef __x86_64__

#ifdef USE_PAPI
inline void add_event_with_fallback(int EventSet, int std_event, const char* native_event) {
  if (PAPI_add_event(EventSet, std_event) != PAPI_OK) {
    if (PAPI_add_named_event(EventSet, native_event) != PAPI_OK) {
      std::cerr << "Error adding PAPI event: annot add standard event or fallback "
        << native_event << std::endl;
      exit(1);
    }
  }
}

BenchmarkResults rdpapi(const std::function<void()>& fn) {
  int i, num_runs = NUM_RUNS;
  BenchmarkResults res;
  int EventSet = PAPI_NULL;
  long long values[4];

  if (PAPI_create_eventset(&EventSet) != PAPI_OK) {
    std::cerr << "Error creating PAPI event set" << std::endl;
    exit(1);
  }
  add_event_with_fallback(EventSet, PAPI_TOT_CYC, "ix86arch::UNHALTED_CORE_CYCLES");
  add_event_with_fallback(EventSet, PAPI_L1_DCM, "MEM_LOAD_RETIRED:L1_MISS");
  add_event_with_fallback(EventSet, PAPI_L2_DCM, "MEM_LOAD_RETIRED:L2_MISS");
  add_event_with_fallback(EventSet, PAPI_L3_TCM, "MEM_LOAD_RETIRED:L3_MISS");

#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    PAPI_start(EventSet);
    for (i = 0; i < num_runs; ++i) {
      fn();
    }
    PAPI_stop(EventSet, values);

    if (values[0] >= CYCLES_REQUIRED) break;
    num_runs *= 2;
  }
#endif

  // Measurement phase
  std::vector<double> cycle_results;
  std::vector<long long> l1_results, l2_results, l3_results;

  for (int rep = 0; rep < NUM_REPS; rep++) {
    PAPI_start(EventSet);
    for (i = 0; i < num_runs; ++i) {
      fn();
    }
    PAPI_stop(EventSet, values);

    cycle_results.push_back((double)values[0] / num_runs);
    l1_results.push_back(values[1] / num_runs);
    l2_results.push_back(values[2] / num_runs);
    l3_results.push_back(values[3] / num_runs);
  }

  PAPI_cleanup_eventset(EventSet);
  PAPI_destroy_eventset(&EventSet);

  std::sort(cycle_results.begin(), cycle_results.end());
  std::sort(l1_results.begin(), l1_results.end());
  std::sort(l2_results.begin(), l2_results.end());
  std::sort(l3_results.begin(), l3_results.end());

  res.cycles = cycle_results[NUM_REPS / 2];
  res.l1_dcm = l1_results[NUM_REPS / 2];
  res.l2_dcm = l2_results[NUM_REPS / 2];
  res.l3_tcm = l3_results[NUM_REPS / 2];

  return res;
}
#endif

// Fallback to rdtsc (past implementation without PAPI)
BenchmarkResults rdtsc(const std::function<void()>& fn) {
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
    start = start_tsc();
    for (i = 0; i < num_runs; ++i) {
      fn();
    }
    cycles = stop_tsc(start);

    if (cycles >= CYCLES_REQUIRED) break;

    num_runs *= 2;
  }
#endif

  // Measurement phase
  for (int rep = 0; rep < NUM_REPS; rep++) {
    start = start_tsc();
    for (i = 0; i < num_runs; ++i) {
      fn();
    }
    cycles = stop_tsc(start) / num_runs;
    results.push_back(cycles);
  }

  std::sort(results.begin(), results.end());
  res.cycles = results[NUM_REPS / 2];
  return res;
}
#endif

#ifdef __aarch64__
BenchmarkResults rdvct(const std::function<void()>& fn) {
  int i, num_runs = NUM_RUNS;
  TIMESTAMP cycles, start;
  std::vector<double> results;
  BenchmarkResults res;

#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    start = start_vct();
    for (i = 0; i < num_runs; ++i) {
      fn();
    }
    cycles = stop_vct(start);

    if (cycles >= CYCLES_REQUIRED) break;
    num_runs *= 2;
  }
#endif

  // Measurement phase
  for (int rep = 0; rep < NUM_REPS; rep++) {
    start = start_vct();
    for (i = 0; i < num_runs; ++i) {
      fn();
    }
    cycles = stop_vct(start) / num_runs;
    results.push_back((double)cycles);
  }

  std::sort(results.begin(), results.end());
  res.cycles = results[NUM_REPS / 2];
  return res;
}

#ifdef PMU
BenchmarkResults rdpmu(const std::function<void()>& fn) {
  kperf_init();
  int i, num_runs = NUM_RUNS;
  struct performance_counters startperf, endperf;
  std::vector<double> results;
  BenchmarkResults res;

#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    startperf = kperf_get_counters();
    for (i = 0; i < num_runs; ++i) {
      fn();
    }
    endperf = kperf_get_counters();

    double cycles = endperf.cycles - startperf.cycles;
    if (cycles >= CYCLES_REQUIRED) break;
    num_runs *= 2;
  }
#endif

  // Measurement phase
  for (int rep = 0; rep < NUM_REPS; rep++) {
    startperf = kperf_get_counters();
    for (i = 0; i < num_runs; ++i) {
      fn();
    }
    endperf = kperf_get_counters();

    double cycles = (endperf.cycles - startperf.cycles) / num_runs;
    results.push_back(cycles);
  }

  std::sort(results.begin(), results.end());
  res.cycles = results[NUM_REPS / 2];
  return res;
}
#endif
#endif
