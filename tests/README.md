# Registered Correctness Tests

`fw_tests` contains two layers:

- `test_baselines.cpp` checks the baseline implementations.
- `test_optimizations.cpp` checks registered optimized implementations.

Both files use the shared oracle helpers in `fw_test_utils.hpp`, so new tests
should not duplicate Boost or bottleneck-oracle setup.

The helpers pass the matrices returned by `util.cpp` directly to the function
under test as raw pointers. Do not copy those matrices into `std::vector` and
then call `.data()` for optimized kernels: the util generators currently return
64-byte aligned allocations, while `std::vector` does not promise that alignment.

## Adding An Optimized Function

`InputKind` is the local enum in `tests/test_optimizations.cpp` that selects
which matrix generator and oracle helper to use. It is not a macro and should
not be replaced with `double` or `uint64_t`; choose the value matching the
function's input matrix type.

Add the function declaration to the matching source header, then add one line
in `tests/test_optimizations.cpp::register_functions()`.

Examples:

```cpp
add_function(InputKind::ShortestPath, &fw_sp_tiled_fwi, "fw_sp_tiled_fwi");
add_function(InputKind::BottleneckPath, &fw_bp_tiled_fwi, "fw_bp_tiled_fwi");
add_function(InputKind::TransitiveClosurePacked, &fw_tc_new_packed,
             "fw_tc_new_packed");
```

Use the matching input kind for the function signature:

```text
ShortestPath              void(double*, std::size_t)
BottleneckPath            void(double*, std::size_t)
TransitiveClosureUnpacked void(std::uint8_t*, std::size_t)
TransitiveClosurePacked   void(std::uint64_t*, std::size_t)
```

The default oracle size is `n = 64`, which is intentionally divisible by 64 for
the packed TC path.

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
3. Add one test registration line:

```cpp
add_function(InputKind::TransitiveClosurePacked, &fw_tc_scalar_replacement,
             "fw_tc_scalar_replacement");
```

4. Run the tests.

If an implementation needs a stricter input size, pass that size as the fourth
argument. The AVX512 packed TC implementation is tested at `n = 512`:

```cpp
add_function(InputKind::TransitiveClosurePacked, &fw_tc_avx512_packed,
             "fw_tc_avx512_packed", 512);
```

The AVX512 test registration is guarded by a runtime AVX512F CPU check, so
machines without AVX512 can still run the rest of the correctness tests.

## Running

From the repository root:

```bash
cmake --build cmake-build-release --target fw_tests
ctest --test-dir cmake-build-release --output-on-failure
```

`CMakeLists.txt` includes both test source files in the existing `fw_tests`
target. This does not affect the normal `fw` benchmark executable.
