#include "benchmark.h"

// ==== NOTE ====
// Timing headers are included only here. Apparently, it's important
// they're included in a single translation unit.
// ==============

#ifdef __x86_64__
#include "timing/tsc_x86.h"
#endif

#if defined(__aarch64__) && defined(PMU)
#include "timing/kperf.h"
#endif

// Wrapper functions for initialization, used in benchmark.h

#if defined(__aarch64__) && defined(PMU)
void init_arm_pmu() {
  kperf_init();
}

unsigned long long read_arm_pmu_cycles() {
  return kperf_get_counters().cycles;
}
#else
void init_arm_pmu() {}
unsigned long long read_arm_pmu_cycles() { return 0; }
#endif

#ifdef __x86_64__
unsigned long long start_x86_tsc() { return start_tsc(); }
unsigned long long stop_x86_tsc(unsigned long long start) { return stop_tsc(start); }
#else
unsigned long long start_x86_tsc() { return 0; }
unsigned long long stop_x86_tsc(unsigned long long start) { return 0; }
#endif

std::vector<BenchmarkJob> benchmark_registry;

void run_jobs() {
  for (auto& bench: benchmark_registry) {
    bench.run_job();
  }
}