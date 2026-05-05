# Registered Correctness Tests

`fw_tests` contains two layers:

- `test_baselines.cpp` checks the baseline implementations.
- `test_optimizations.cpp` checks registered optimized implementations.

Both files use the shared oracle helpers in `fw_test_utils.hpp`, so new tests
should not duplicate Boost or bottleneck-oracle setup.

## Adding An Optimized Function

Add the function declaration to the matching source header, then add one line in
`tests/test_optimizations.cpp::register_functions()`.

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

## Running

From the repository root:

```bash
cmake --build cmake-build-release --target fw_tests
ctest --test-dir cmake-build-release --output-on-failure
```

`CMakeLists.txt` includes both test source files in the existing `fw_tests`
target. This does not affect the normal `fw` benchmark executable.
