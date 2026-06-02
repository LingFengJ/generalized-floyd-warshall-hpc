#pragma once

#include <functional>
#include <string>

void init_hardware_counters();

void run_benchmarks_for_size(std::size_t n, const std::string& filter = "", bool include_bgl = false);
void run_benchmark(const std::string& name, std::size_t n,
                   const std::function<void()>& fn,
                   const std::function<void()>& cleanup_fn,
                   const std::function<void()>& reset_fn = {});
void run_benchmarks();

void register_benchmark(std::string name, std::size_t n,
                        std::function<void()> fn,
                        std::function<void()> cleanup_fn,
                        std::function<void()> reset_fn = {});

void clear_benchmarks();
