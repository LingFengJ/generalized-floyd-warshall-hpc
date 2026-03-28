#include "benchmarks.h"

#include <timing/timing.h>

#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

struct Benchmark {
  std::string name;;
  std::size_t n;
  std::function<void()> fn;
};

static std::vector<Benchmark> benchmarks;

void register_benchmark(std::string name, std::size_t n, std::function<void()> fn) {
  benchmarks.push_back({std::move(name), n, std::move(fn)});
}

void run_benchmarks() {
  for (auto& [name, n, fn] : benchmarks) {
    double cycles;

#ifdef __x86_64__
    cycles = rdtsc(fn);
    std::cout << "[" << name << "] n = " << n << ", x86_64 TSC (median): " << cycles << " cycles"
              << std::endl;
#endif

#if defined(__aarch64__) && defined(PMU)
    cycles = rdpmu(fn);
    std::cout << "[" << name << "] n = " << n << ", aarch64 PMU (median): " << static_cast<uint64_t>(cycles)
              << " cycles" << std::endl;
#endif
  }
}
