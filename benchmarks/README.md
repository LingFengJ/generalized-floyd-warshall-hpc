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

The PAPI timing path first tries the portable preset events and then falls back
to native event names for machines where the presets are unavailable. The
`L3_TCM` field is the outermost-cache miss counter used by the roofline plot;
on x86 fallback paths this is measured with LLC miss events.

## perf-based roofline input

If PAPI is unavailable or you want to use Linux `perf` directly, use
`fw_profiling` through the perf wrapper. It runs one profiling variant for
several sizes and writes output in the same format consumed by
`plots/make_plot.py`.

Build first:

```bash
cmake -S . -B build
cmake --build build --target fw_profiling
```

Run one variant over several sizes:

```bash
python3 benchmarks/run_perf_profile.py \
  --variant tc_packed \
  --sizes 512,1024,2048 \
  --output benchmarks/results/perf_tc_packed.txt
```

Supported variants are the variants exposed by `src/profiling_main.cpp`:
`sp`, `bp`, `tc_unpacked`, and `tc_packed`.

Generate the normal performance and roofline plots from that file:

```bash
python3 plots/make_plot.py -p benchmarks/results/perf_tc_packed.txt -f tc -s
```

Or ask the wrapper to run the plot command after collecting the perf results:

```bash
python3 benchmarks/run_perf_profile.py \
  --variant tc_packed \
  --sizes 512,1024,2048 \
  --output benchmarks/results/perf_tc_packed.txt \
  --plot
```

The wrapper uses `cycles`, `L1-dcache-load-misses`, and `LLC-load-misses`.
`LLC-load-misses` is written as `L3_TCM` so the existing roofline code can use
it as outermost-cache data movement.

## Output

The benchmark prints one line per registered function and input size. Without
PAPI it reports TSC cycles. With PAPI available at configure time it also prints
IPC and cache-miss counters.

To save results for plotting:

```bash
mkdir -p benchmarks/results
bash benchmarks/run_registered_benchmarks.sh > benchmarks/results/current.txt
```

The existing plotting scripts can consume the same `fw` output format. See
`plots/README.md` for plot-specific workflows, including TC sparse-layout
plots.

## Optional BGL/igraph Comparisons

The standalone comparison benchmark is isolated from the normal CMake build.
It compares our baselines/current SP/BP AVX2 variants against BGL, and includes
igraph SP/BP when `pkg-config` can find `igraph`.

```bash
bash benchmarks/build_alternatives.sh --require-igraph /tmp/fw_benchmark_alternatives
taskset -c 0 /tmp/fw_benchmark_alternatives \
  --sizes 64,128,256,512,1024 --reps 3 --group all --no-verify \
  > benchmarks/results/alternative_benchmark_cycles.txt
python3 benchmarks/plot_alternative_benchmarks.py \
  -p benchmarks/results/alternative_benchmark_cycles.txt
```

The installed igraph C API provides SP Floyd-Warshall and BP widest-path
Floyd-Warshall. It does not provide generic directed transitive closure, so TC
uses BGL's graph `transitive_closure` as the efficient non-Floyd-Warshall
alternative baseline.

For BGL's graph `transitive_closure`, the benchmark prints a `work:` field with
the graph-level model `3 * input_edges + closure_edges + n`. This is not the
same unit as dense Floyd-Warshall integer operations; see `plots/README.md` for
why that line uses graph work/cycle, while direct runtime comparison belongs in
the cycles plot.

## TC Sparse Density Benchmark

The normal `fw` benchmark uses the repository TC input generator, currently
with about 50% ones. To test CSR/BCSR on other input densities without changing
that generator, build the optional density benchmark:

```bash
cmake --build build --target fw_tc_sparse_density
taskset -c 0 ./build/fw_tc_sparse_density \
  --sizes 64,128,192,256,320,384,448,512,640,768,896,1024 \
  --densities 0.10,0.20 \
  --reps 3 \
  > benchmarks/results/tc_sparse_density.txt
```

This benchmark locally generates fresh TC inputs for each density and copies the
same input before every measured repetition. That avoids measuring a function
on an already-closed matrix.

For a density sweep at one fixed input size, keep `--sizes` to one value and
pass a longer density list:

```bash
taskset -c 0 ./build/fw_tc_sparse_density \
  --sizes 512 \
  --densities 0.001,0.002,0.005,0.01,0.02,0.05,0.10,0.20,0.50 \
  --reps 3 \
  > benchmarks/results/tc_sparse_density_n512.txt
```

The matching plot command is documented in `plots/README.md` and uses
`plots/plot_tc_density_sweep.py`.
