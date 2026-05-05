# Registered Benchmarks

The normal benchmark executable is `fw`. It uses the registry in
`src/benchmarks.cpp`, so adding a new implementation should only require:

1. Include the implementation header if the function is declared somewhere new.
2. Add one line in `register_functions()`.

Examples:

```cpp
add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi, "fw_sp_tiled_fwi");
add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi, "fw_bp_tiled_fwi");
add_function(InputKind::TransitiveClosurePacked, &fw_tc_baseline_packed,
             "fw_tc_baseline_packed");
```

`InputKind` is the local enum in `src/benchmarks.cpp` that selects the input
matrix generator. It is not a macro and should not be replaced with `double` or
`uint64_t`; choose the value matching the function's input matrix type.

Use the matching input kind for the function signature:

```text
ShortestPath              void(double*, std::size_t)
BottleneckPath            void(double*, std::size_t)
TransitiveClosureUnpacked void(std::uint8_t*, std::size_t)
TransitiveClosurePacked   void(std::uint64_t*, std::size_t)
```

## Example: New Packed TC Optimization

Suppose the new implementation is in
`src/transitive_closures/tc_scalar_replacement.cpp` and has this signature:

```cpp
void fw_tc_scalar_replacement(std::uint64_t* C, std::size_t n);
```

Steps:

1. Declare it in `src/transitive_closures/transitive_closures.hpp`.
2. Add `src/transitive_closures/tc_scalar_replacement.cpp` to `CORE_SOURCES` in
   `CMakeLists.txt` because it is a new source file.
3. Add one benchmark registration line in `src/benchmarks.cpp`:

```cpp
add_function(InputKind::TransitiveClosurePacked, &fw_tc_scalar_replacement,
             "fw_tc_scalar_replacement");
```

4. Use input sizes divisible by 64 when running it.

If an implementation has a stricter size requirement, pass the required
multiple as the fourth argument. The AVX512 TC implementation is registered this
way because it currently only handles rows whose packed width is a full 512-bit
vector:

```cpp
add_function(InputKind::TransitiveClosurePacked, &fw_tc_avx512_packed,
             "fw_tc_avx512_packed", 512);
```

The benchmark runner silently skips that function for non-matching sizes, so a
normal `--size 64` run still works and the default sweep only includes AVX512 at
`n = 512, 1024, ...`. It is also registered only when the CPU reports AVX512F
support.

## Running

From the repository root:

```bash
bash benchmarks/run_registered_benchmarks.sh
```

This builds the `fw` target in `cmake-build-release` and runs the default size
sweep. The default sweep is controlled by `src/main.cpp` and currently uses
`n = 64, 128, ..., 1280`.

To run one size:

```bash
bash benchmarks/run_registered_benchmarks.sh --size 256
```

Use sizes divisible by 64 for packed transitive closure experiments. That keeps
the benchmark inputs compatible with the planned no-padding packed path.

## PAPI

PAPI support is optional. CMake enables it only when `pkg-config` can find
`papi`.

On Ubuntu:

```bash
sudo apt update
sudo apt install libpapi-dev papi-tools
pkg-config --modversion papi
cmake -S . -B cmake-build-release -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-release --target fw
```

When PAPI is enabled, benchmark output includes `L1_DCM`, `L2_DCM`, and
`L3_TCM` counters. Without PAPI, the benchmark still runs with TSC cycles.

## Output

The benchmark prints one line per registered function and input size. Without
PAPI it reports TSC cycles. With PAPI available at configure time it also prints
IPC and cache-miss counters.

To save results for plotting:

```bash
mkdir -p benchmarks/results
bash benchmarks/run_registered_benchmarks.sh > benchmarks/results/current.txt
```

The existing plotting scripts can consume the same `fw` output format.
