#!/usr/bin/env bash
set -euo pipefail

require_igraph=0
if [[ "${1:-}" == "--require-igraph" ]]; then
  require_igraph=1
  shift
fi

output="${1:-/tmp/fw_benchmark_alternatives}"

boost_include_flags=()
boost_candidates=()
extra_cxxflags=()
extra_ldflags=()

if [[ -n "${BOOST_INCLUDEDIR:-}" ]]; then
  boost_candidates+=("${BOOST_INCLUDEDIR}")
fi
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  boost_candidates+=("${CONDA_PREFIX}/include")
fi
boost_candidates+=(
  "/home/hikari/anaconda3/include"
  "/opt/homebrew/include"
  "/usr/local/include"
  "/usr/include"
)

for candidate in "${boost_candidates[@]}"; do
  if [[ -f "${candidate}/boost/graph/adjacency_list.hpp" ]]; then
    boost_include_flags=("-I${candidate}")
    break
  fi
done

if [[ ${#boost_include_flags[@]} -eq 0 ]]; then
  echo "Could not find Boost headers. Set BOOST_INCLUDEDIR=/path/to/boost/include." >&2
  exit 1
fi

if pkg-config --exists igraph; then
  # shellcheck disable=SC2207
  igraph_cflags=($(pkg-config --cflags igraph))
  # shellcheck disable=SC2207
  igraph_libs=($(pkg-config --libs igraph))
  extra_cxxflags+=("-DFW36_HAVE_IGRAPH" "${igraph_cflags[@]}")
  extra_ldflags+=("${igraph_libs[@]}")
else
  if [[ "${require_igraph}" -eq 1 ]]; then
    echo "error: igraph not found by pkg-config." >&2
    echo "       Install libigraph-dev or set PKG_CONFIG_PATH for igraph." >&2
    exit 1
  fi
  echo "warning: igraph not found by pkg-config; building BGL-only comparison." >&2
  echo "         Install libigraph-dev to include igraph SP/BP series." >&2
fi

g++ -std=c++17 -O3 -flto=auto -ffast-math -fno-tree-vectorize -march=native \
  -Wall -Wextra -Wpedantic -Iinclude -Isrc "${boost_include_flags[@]}" \
  "${extra_cxxflags[@]}" \
  benchmarks/benchmark_alternatives.cpp \
  src/shortest_paths/sp_baseline.cpp \
  src/shortest_paths/sp_tiled.cpp \
  src/transitive_closures/tc_baseline_unpacked.cpp \
  src/transitive_closures/tc_baseline_packed.cpp \
  src/bottleneck_paths/bp_baseline.cpp \
  src/bottleneck_paths/bp_tiled.cpp \
  -o "${output}" \
  "${extra_ldflags[@]}"
