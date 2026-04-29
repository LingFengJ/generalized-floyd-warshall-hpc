#pragma once

#include <functional>
#include <string>

void run_benchmarks_for_size(std::size_t n);
void run_benchmark(std::string name, std::size_t n, std::function<void()> fn,
                   std::function<void()> cleanup_fn);
void run_benchmarks();

void register_benchmark(std::string name, std::size_t n,
                        std::function<void()> fn,
                        std::function<void()> cleanup_fn);

void clear_benchmarks();
