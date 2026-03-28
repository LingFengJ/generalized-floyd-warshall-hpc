#pragma once

#include <functional>
#include <string>

void register_benchmark(std::string name, std::size_t n, std::function<void()> fn);
void run_benchmarks();
