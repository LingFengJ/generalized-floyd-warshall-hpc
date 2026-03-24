# Generalized Floyd-Warshall - Team 36

## Requirements

- [CMake](https://cmake.org/)
- [Make](https://www.gnu.org/software/make/)
- [ClangFormat](https://clang.llvm.org/docs/ClangFormat.html) (to enforce a code style)

Additionally, while ClangFormat can be run manually through the CLI, it is highly encouraged to use it integrated into
an IDE, such as [CLion](https://www.jetbrains.com/clion), [Visual Studio Code](https://code.visualstudio.com/), etc.
Visual Studio Code provides an
extension [clang-format](https://marketplace.visualstudio.com/items?itemName=xaver.clang-format), whereas CLion supports
ClangFormat out of the box and can be enabled as
described [here](https://www.jetbrains.com/help/clion/clangformat-as-alternative-formatter.html).
The project makes use of the Google coding style, which can be customized at `.clang-format`.

## Building

In order to build this application, execute the following commands:

```bash
$: mkdir build
$: cd build
$: cmake ..
$: make
```

This will produce a `FloydWarshall36` binary in the `build` folder.

## Usage

```
FloydWarshall36

FloydWarshall36 is a CLI application that runs three different variants of the
Floyd-Warshall algorithm. These three different variants compute all-pairs
shortest paths (SP), all-pairs bottleneck paths (BP) and transitive closures
(TC). The main goal is to implement optimized, single-core versions of these
three variants.


./FloydWarshall36 [OPTIONS]


OPTIONS:
  -h,     --help              Print this help message and exit
  -v,     --variant TEXT:{SP,TC,BP} 
                              Variant to run (SP, BP, TC)
  -n,     --size UINT:POSITIVE 
                              Size n of the matrix (positive integer)
```

## Python

This project uses the [uv](https://docs.astral.sh/uv/) package and project manager for the Python parts.
To ensure every developer has the same Python environment that will not interfere with their system Python environment,
run the following commands:

```bash
$: uv lock
$: uv sync
```

Dependencies can be added and removed like so:

```bash
$: uv add numpy
$: uv remove numpy
```
