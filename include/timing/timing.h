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

/* =========================================================================
 * Timing Functions
 * ========================================================================= */

#ifdef __x86_64__
double rdtsc(const std::function<void()>& fn) {
  int i, num_runs;
  myInt64 cycles;
  myInt64 start;
  num_runs = NUM_RUNS;
  std::vector<double> results;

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
  return results[NUM_REPS / 2];
}
#endif

#ifdef __aarch64__
double rdvct(const std::function<void()>& fn) {
  int i, num_runs = NUM_RUNS;
  TIMESTAMP cycles, start;
  std::vector<double> results;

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
  return results[NUM_REPS / 2];
}

#ifdef PMU
double rdpmu(const std::function<void()>& fn) {
  kperf_init();
  int i, num_runs = NUM_RUNS;
  struct performance_counters startperf, endperf;
  std::vector<double> results;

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
  return results[NUM_REPS / 2];
}
#endif
#endif
