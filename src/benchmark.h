#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#define NUM_REPS 10
#define NUM_RUNS 1
#define CYCLES_REQUIRED 1e7
#define CALIBRATE
#define PMU

void init_arm_pmu();
unsigned long long read_arm_pmu_cycles();
unsigned long long start_x86_tsc();
unsigned long long stop_x86_tsc(unsigned long long start);



#ifdef __aarch64__
#ifdef PMU
template <typename Callable>
double rdpmu(Callable&& func) {
  init_arm_pmu();
  int i, num_runs = NUM_RUNS;
  unsigned long long start_cycles, end_cycles;
  std::vector<double> results;

#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    start_cycles = read_arm_pmu_cycles();
    for (i = 0; i < num_runs; ++i) { func(); }
    end_cycles = read_arm_pmu_cycles();

    double cycles = end_cycles - start_cycles;
    if (cycles >= CYCLES_REQUIRED) break;
    num_runs *= 2;
  }
#endif

  for (int rep = 0; rep < NUM_REPS; rep++) {
    start_cycles = read_arm_pmu_cycles();
    for (i = 0; i < num_runs; ++i) { func(); }
    end_cycles = read_arm_pmu_cycles();

    double cycles = (end_cycles - start_cycles) / (double)num_runs;
    results.push_back(cycles);
  }

  std::sort(results.begin(), results.end());
  return results[NUM_REPS / 2];
}
#endif
#endif

#ifdef __x86_64__
template <typename Callable>
double rdtsc(Callable&& func) {
  int i, num_runs = NUM_RUNS;
  unsigned long long start, cycles;
  std::vector<double> results;

#ifdef CALIBRATE
  while (num_runs < (1 << 14)) {
    start = start_x86_tsc();
    for (i = 0; i < num_runs; ++i) { func(); }
    cycles = stop_x86_tsc(start);

    if (cycles >= CYCLES_REQUIRED) break;
    num_runs *= 2;
  }
#endif

  for (int rep = 0; rep < NUM_REPS; rep++) {
    start = start_x86_tsc();
    for (i = 0; i < num_runs; ++i) { func(); }
    cycles = stop_x86_tsc(start);

    results.push_back(cycles / (double)num_runs);
  }

  std::sort(results.begin(), results.end());
  return results[NUM_REPS / 2];
}
#endif



struct BenchmarkJob {
  std::string name;
  std::function<void()> run_job;
};

extern std::vector<BenchmarkJob> benchmark_registry;

template <typename Func, typename... Args>
void register_benchmark(const std::string& name, Func&& func, Args&&... args) {
  benchmark_registry.push_back({name, [=]() mutable {
    auto workload = [=]() mutable {
      func(args...);
    };

    double median_cycles = 0;

#ifdef __x86_64__
    median_cycles = rdtsc(workload);
    printf("[%s] x86 RDTSC Median: %lf cycles.\n", name.c_str(), median_cycles);
#elif defined(__aarch64__) && defined(PMU)
    median_cycles = rdpmu(workload);
    printf("[%s] ARM PMU Median: %lf cycles.\n", name.c_str(), median_cycles);
#else
    printf("[%s] No timing backend selected.\n", name.c_str());
#endif
  }});
}

void run_jobs();