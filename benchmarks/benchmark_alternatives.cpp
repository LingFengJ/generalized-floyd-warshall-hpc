#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/floyd_warshall_shortest.hpp>
#include <boost/graph/transitive_closure.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <timing/tsc_x86.h>

#ifdef FW36_HAVE_IGRAPH
#include <igraph.h>
#endif

#include "bottleneck_paths/bottleneck_paths.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"

namespace {

constexpr double kInf = 1e9;
constexpr double kTolerance = 1e-6;
volatile double sink_double = 0.0;
volatile std::uint64_t sink_uint = 0;

using Graph = boost::adjacency_list<boost::vecS, boost::vecS, boost::directedS>;

struct Config {
  std::vector<std::size_t> sizes{64, 128, 192, 256, 320};
  int reps = 5;
  bool verify = true;
  std::string group = "all";
};

struct Plus {
  double operator()(const double a, const double b) const { return a + b; }
};

struct MinCapacity {
  double operator()(const double a, const double b) const {
    return std::min(a, b);
  }
};

struct BoolAnd {
  std::uint8_t operator()(const std::uint8_t a, const std::uint8_t b) const {
    return static_cast<std::uint8_t>(a & b);
  }
};

std::vector<double> make_sp_matrix(const std::size_t n) {
  std::mt19937 rng(1000 + static_cast<unsigned>(n));
  std::uniform_real_distribution<double> potential_dist(-512.0, 512.0);
  std::uniform_real_distribution<double> offset_dist(0.0, 1024.0);

  std::vector<double> potentials(n);
  for (double& potential : potentials) {
    potential = potential_dist(rng);
  }

  std::vector<double> matrix(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      matrix[i * n + j] =
          (i == j) ? 0.0 : potentials[j] - potentials[i] + offset_dist(rng);
    }
  }
  return matrix;
}

std::vector<double> make_bp_matrix(const std::size_t n) {
  std::mt19937 rng(2000 + static_cast<unsigned>(n));
  std::uniform_real_distribution<double> dist(1.0, 1024.0);

  std::vector<double> matrix(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      matrix[i * n + j] = (i == j) ? kInf : dist(rng);
    }
  }
  return matrix;
}

std::vector<std::uint8_t> make_tc_matrix(const std::size_t n) {
  std::mt19937 rng(3000 + static_cast<unsigned>(n));
  std::bernoulli_distribution dist(0.5);

  std::vector<std::uint8_t> matrix(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      matrix[i * n + j] = static_cast<std::uint8_t>(dist(rng));
    }
    matrix[i * n + i] = 1;
  }
  return matrix;
}

std::vector<std::uint64_t> pack_tc_matrix(
    const std::vector<std::uint8_t>& matrix, const std::size_t n) {
  constexpr std::size_t bits_per_word = 64;
  const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;
  std::vector<std::uint64_t> packed(n * words_per_row, 0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      if (matrix[i * n + j] == 0) {
        continue;
      }
      packed[i * words_per_row + j / bits_per_word] |=
          std::uint64_t{1} << (j % bits_per_word);
    }
  }
  return packed;
}

std::vector<std::uint8_t> unpack_tc_matrix(
    const std::vector<std::uint64_t>& packed, const std::size_t n) {
  constexpr std::size_t bits_per_word = 64;
  const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;
  std::vector<std::uint8_t> matrix(n * n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const std::uint64_t mask = std::uint64_t{1} << (j % bits_per_word);
      matrix[i * n + j] =
          static_cast<std::uint8_t>(
              (packed[i * words_per_row + j / bits_per_word] & mask) != 0);
    }
  }
  return matrix;
}

void fill_tc_graph(const std::vector<std::uint8_t>& matrix, const std::size_t n,
                   Graph& graph) {
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      if (matrix[i * n + j] != 0) {
        boost::add_edge(i, j, graph);
      }
    }
  }
}

std::vector<std::uint8_t> flatten_bgl_tc_graph(const Graph& graph,
                                               const std::size_t n) {
  std::vector<std::uint8_t> flat(n * n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    flat[i * n + i] = 1;
  }

  auto edges = boost::edges(graph);
  for (auto it = edges.first; it != edges.second; ++it) {
    const auto source = static_cast<std::size_t>(boost::source(*it, graph));
    const auto target = static_cast<std::size_t>(boost::target(*it, graph));
    flat[source * n + target] = 1;
  }
  return flat;
}

template <typename T>
std::vector<std::vector<T>> to_nested(const std::vector<T>& matrix,
                                      const std::size_t n) {
  std::vector<std::vector<T>> nested(n, std::vector<T>(n));
  for (std::size_t i = 0; i < n; ++i) {
    std::copy(matrix.begin() + static_cast<std::ptrdiff_t>(i * n),
              matrix.begin() + static_cast<std::ptrdiff_t>((i + 1) * n),
              nested[i].begin());
  }
  return nested;
}

template <typename T>
std::vector<T> flatten(const std::vector<std::vector<T>>& matrix) {
  std::vector<T> flat;
  if (matrix.empty()) {
    return flat;
  }
  flat.reserve(matrix.size() * matrix.front().size());
  for (const auto& row : matrix) {
    flat.insert(flat.end(), row.begin(), row.end());
  }
  return flat;
}

void bgl_sp_reference(const Graph& graph,
                      std::vector<std::vector<double>>& matrix) {
  boost::floyd_warshall_initialized_all_pairs_shortest_paths(
      graph, matrix, std::less<double>(), Plus(), kInf, 0.0);
}

void bgl_tc_reference(const Graph& graph,
                      std::vector<std::vector<std::uint8_t>>& matrix) {
  boost::floyd_warshall_initialized_all_pairs_shortest_paths(
      graph, matrix, std::greater<std::uint8_t>(), BoolAnd(),
      static_cast<std::uint8_t>(0), static_cast<std::uint8_t>(1));
}

void bgl_tc_graph_reference(const Graph& graph, Graph& closure) {
  boost::transitive_closure(graph, closure);
}

void bgl_bp_reference(const Graph& graph,
                      std::vector<std::vector<double>>& matrix) {
  boost::floyd_warshall_initialized_all_pairs_shortest_paths(
      graph, matrix, std::greater<double>(), MinCapacity(), 0.0, kInf);
}

double checksum(const std::vector<double>& values) {
  double sum = 0.0;
  const std::size_t step = std::max<std::size_t>(1, values.size() / 257);
  for (std::size_t i = 0; i < values.size(); i += step) {
    sum += values[i];
  }
  return sum;
}

std::uint64_t checksum(const std::vector<std::uint8_t>& values) {
  std::uint64_t sum = 0;
  const std::size_t step = std::max<std::size_t>(1, values.size() / 257);
  for (std::size_t i = 0; i < values.size(); i += step) {
    sum += values[i];
  }
  return sum;
}

std::uint64_t checksum(const std::vector<std::uint64_t>& values) {
  std::uint64_t sum = 0;
  const std::size_t step = std::max<std::size_t>(1, values.size() / 257);
  for (std::size_t i = 0; i < values.size(); i += step) {
    sum += values[i];
  }
  return sum;
}

template <typename T>
double checksum_nested(const std::vector<std::vector<T>>& values) {
  double sum = 0.0;
  for (const auto& row : values) {
    const std::size_t step = std::max<std::size_t>(1, row.size() / 17);
    for (std::size_t i = 0; i < row.size(); i += step) {
      sum += static_cast<double>(row[i]);
    }
  }
  return sum;
}

template <typename Fn>
double run_cycles(Fn&& fn) {
  const auto start = start_tsc();
  fn();
  return static_cast<double>(stop_tsc(start));
}

template <typename Fn>
double median_cycles(Fn&& timed_run, const int reps) {
  std::vector<double> cycles;
  cycles.reserve(static_cast<std::size_t>(reps));
  for (int rep = 0; rep < reps; ++rep) {
    cycles.push_back(timed_run());
  }
  std::sort(cycles.begin(), cycles.end());
  return cycles[cycles.size() / 2];
}

double graph_tc_work_units(const double input_edges, const double closure_edges,
                           const std::size_t n) {
  // Boost's graph transitive_closure is not Floyd-Warshall.  The official
  // implementation scans the original graph for SCCs, scans it again while
  // building the condensation graph, scans it once more for loopbacks, and
  // emits the closure graph.  This graph-level work model is therefore not
  // comparable to dense integer ALU ops/cycle, but it is a useful throughput
  // model for the dedicated BGL graph algorithm.
  return 3.0 * input_edges + closure_edges + static_cast<double>(n);
}

void print_result(const std::string& name, const std::size_t n,
                  const double cycles, const double work_units = 0.0) {
  std::cout << "[" << name << "] n = " << n << ", x86_64 TSC (median): "
            << cycles << " cycles";
  if (work_units > 0.0) {
    std::cout << " | work: " << work_units;
  }
  std::cout << '\n';
}

void require_close(const std::vector<double>& actual,
                   const std::vector<double>& expected,
                   const std::string& label) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(label + ": size mismatch");
  }

  for (std::size_t idx = 0; idx < actual.size(); ++idx) {
    const double diff = std::abs(actual[idx] - expected[idx]);
    if (diff > kTolerance) {
      std::ostringstream message;
      message << label << ": mismatch at flat index " << idx << ", actual "
              << actual[idx] << ", expected " << expected[idx] << ", diff "
              << diff;
      throw std::runtime_error(message.str());
    }
  }
}

void require_equal(const std::vector<std::uint8_t>& actual,
                   const std::vector<std::uint8_t>& expected,
                   const std::string& label) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(label + ": size mismatch");
  }

  for (std::size_t idx = 0; idx < actual.size(); ++idx) {
    if (actual[idx] != expected[idx]) {
      std::ostringstream message;
      message << label << ": mismatch at flat index " << idx << ", actual "
              << static_cast<unsigned>(actual[idx]) << ", expected "
              << static_cast<unsigned>(expected[idx]);
      throw std::runtime_error(message.str());
    }
  }
}

#ifdef FW36_HAVE_IGRAPH

void check_igraph(const igraph_error_t error, const char* label) {
  if (error != IGRAPH_SUCCESS) {
    std::ostringstream message;
    message << label << " failed with igraph error code " << error;
    throw std::runtime_error(message.str());
  }
}

void setup_igraph_once() {
  static const bool initialized = [] {
    return true;
  }();
  (void)initialized;
}

class IgraphMatrix {
 public:
  explicit IgraphMatrix(const std::size_t n) {
    check_igraph(igraph_matrix_init(&matrix_, static_cast<igraph_integer_t>(n),
                                    static_cast<igraph_integer_t>(n)),
                 "igraph_matrix_init");
  }

  ~IgraphMatrix() { igraph_matrix_destroy(&matrix_); }

  IgraphMatrix(const IgraphMatrix&) = delete;
  IgraphMatrix& operator=(const IgraphMatrix&) = delete;

  igraph_matrix_t* get() { return &matrix_; }
  const igraph_matrix_t* get() const { return &matrix_; }

 private:
  igraph_matrix_t matrix_;
};

class IgraphWeightedGraph {
 public:
  IgraphWeightedGraph(const std::vector<double>& matrix, const std::size_t n) {
    edge_storage_.reserve(2 * n * (n - 1));
    weight_storage_.reserve(n * (n - 1));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        if (i == j) {
          continue;
        }
        edge_storage_.push_back(static_cast<igraph_integer_t>(i));
        edge_storage_.push_back(static_cast<igraph_integer_t>(j));
        weight_storage_.push_back(static_cast<igraph_real_t>(matrix[i * n + j]));
      }
    }

    const igraph_vector_int_t* edge_view =
        igraph_vector_int_view(&edge_view_, edge_storage_.data(),
                               static_cast<igraph_integer_t>(
                                   edge_storage_.size()));
    check_igraph(igraph_create(&graph_, edge_view,
                               static_cast<igraph_integer_t>(n),
                               IGRAPH_DIRECTED),
                 "igraph_create");
    igraph_vector_view(&weight_view_, weight_storage_.data(),
                       static_cast<igraph_integer_t>(weight_storage_.size()));
  }

  ~IgraphWeightedGraph() { igraph_destroy(&graph_); }

  IgraphWeightedGraph(const IgraphWeightedGraph&) = delete;
  IgraphWeightedGraph& operator=(const IgraphWeightedGraph&) = delete;

  const igraph_t* graph() const { return &graph_; }
  const igraph_vector_t* weights() const { return &weight_view_; }

 private:
  std::vector<igraph_integer_t> edge_storage_;
  std::vector<igraph_real_t> weight_storage_;
  igraph_t graph_;
  igraph_vector_int_t edge_view_;
  igraph_vector_t weight_view_;
};

void igraph_sp_reference(const IgraphWeightedGraph& graph, IgraphMatrix& result) {
  check_igraph(igraph_distances_floyd_warshall(
                   graph.graph(), result.get(), igraph_vss_all(),
                   igraph_vss_all(), graph.weights(), IGRAPH_OUT,
                   IGRAPH_FLOYD_WARSHALL_ORIGINAL),
               "igraph_distances_floyd_warshall");
}

void igraph_bp_reference(const IgraphWeightedGraph& graph, IgraphMatrix& result) {
  check_igraph(igraph_widest_path_widths_floyd_warshall(
                   graph.graph(), result.get(), igraph_vss_all(),
                   igraph_vss_all(), graph.weights(), IGRAPH_OUT),
               "igraph_widest_path_widths_floyd_warshall");
}

std::vector<double> flatten_igraph_matrix(const igraph_matrix_t* matrix,
                                          const std::size_t n,
                                          const bool clamp_diagonal_inf) {
  std::vector<double> flat(n * n);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double value = MATRIX(*matrix, i, j);
      if (clamp_diagonal_inf && i == j) {
        value = kInf;
      }
      flat[i * n + j] = value;
    }
  }
  return flat;
}

#endif

void verify_size(const std::size_t n) {
  const Graph graph(n);
  const auto sp_base = make_sp_matrix(n);
  const auto bp_base = make_bp_matrix(n);
  const auto tc_base = make_tc_matrix(n);
  const auto tc_packed_base = pack_tc_matrix(tc_base, n);

  auto sp_expected = to_nested(sp_base, n);
  bgl_sp_reference(graph, sp_expected);

  auto sp_baseline = sp_base;
  fw_sp_baseline(sp_baseline.data(), n);
  require_close(sp_baseline, flatten(sp_expected), "fw_sp_baseline vs BGL");
  auto sp_morton_avx2 = sp_base;
  fw_sp_morton_avx2(sp_morton_avx2.data(), n);
  require_close(sp_morton_avx2, flatten(sp_expected),
                "fw_sp_morton_avx2 vs BGL");
  auto sp_bdl_avx2 = sp_base;
  fw_sp_tiled_bdl_avx2(sp_bdl_avx2.data(), n);
  require_close(sp_bdl_avx2, flatten(sp_expected),
                "fw_sp_tiled_bdl_avx2 vs BGL");

  auto tc_expected = to_nested(tc_base, n);
  bgl_tc_reference(graph, tc_expected);

  auto tc_baseline = tc_base;
  fw_tc_baseline_unpacked(tc_baseline.data(), n);
  auto tc_packed = tc_packed_base;
  fw_tc_baseline_packed(tc_packed.data(), n);
  require_equal(tc_baseline, flatten(tc_expected),
                "fw_tc_baseline_unpacked vs BGL");
  require_equal(unpack_tc_matrix(tc_packed, n), flatten(tc_expected),
                "fw_tc_baseline_packed vs BGL");

  Graph tc_graph(n);
  fill_tc_graph(tc_base, n, tc_graph);
  Graph tc_graph_closure;
  bgl_tc_graph_reference(tc_graph, tc_graph_closure);
  require_equal(flatten_bgl_tc_graph(tc_graph_closure, n), flatten(tc_expected),
                "bgl_transitive_closure vs BGL FW TC");

  auto bp_expected = to_nested(bp_base, n);
  bgl_bp_reference(graph, bp_expected);

  auto bp_baseline = bp_base;
  fw_bp_baseline(bp_baseline.data(), n);
  require_close(bp_baseline, flatten(bp_expected), "fw_bp_baseline vs BGL");
  auto bp_morton_avx2 = bp_base;
  fw_bp_morton_avx2(bp_morton_avx2.data(), n);
  require_close(bp_morton_avx2, flatten(bp_expected),
                "fw_bp_morton_avx2 vs BGL");
  auto bp_bdl_avx2 = bp_base;
  fw_bp_tiled_bdl_avx2(bp_bdl_avx2.data(), n);
  require_close(bp_bdl_avx2, flatten(bp_expected),
                "fw_bp_tiled_bdl_avx2 vs BGL");

#ifdef FW36_HAVE_IGRAPH
  setup_igraph_once();

  const IgraphWeightedGraph igraph_sp_graph(sp_base, n);
  IgraphMatrix igraph_sp_result(n);
  igraph_sp_reference(igraph_sp_graph, igraph_sp_result);
  require_close(flatten_igraph_matrix(igraph_sp_result.get(), n, false),
                flatten(sp_expected), "igraph_sp_floyd_warshall vs BGL");

  const IgraphWeightedGraph igraph_bp_graph(bp_base, n);
  IgraphMatrix igraph_bp_result(n);
  igraph_bp_reference(igraph_bp_graph, igraph_bp_result);
  require_close(flatten_igraph_matrix(igraph_bp_result.get(), n, true),
                flatten(bp_expected),
                "igraph_widest_path_widths_floyd_warshall vs BGL");
#endif

  std::cout << "[verify] n = " << n << ", all comparison outputs match\n";
}

void benchmark_size(const std::size_t n, const Config& config) {
  if (config.verify) {
    verify_size(n);
  }

  const Graph graph(n);
  const auto sp_base = make_sp_matrix(n);
  const auto bp_base = make_bp_matrix(n);
  const auto tc_base = make_tc_matrix(n);
  const auto tc_packed_base = pack_tc_matrix(tc_base, n);

  if (config.group == "all" || config.group == "sp") {
    print_result("fw_sp_baseline", n,
                 median_cycles(
                     [&] {
                       auto work = sp_base;
                       const double cycles =
                           run_cycles([&] { fw_sp_baseline(work.data(), n); });
                       sink_double += checksum(work);
                       return cycles;
                     },
                     config.reps));

    print_result("bgl_sp_initialized", n,
                 median_cycles(
                     [&] {
                       auto work = to_nested(sp_base, n);
                       const double cycles =
                           run_cycles([&] { bgl_sp_reference(graph, work); });
                       sink_double += checksum_nested(work);
                       return cycles;
                     },
                     config.reps));

    print_result("fw_sp_morton_avx2", n,
                 median_cycles(
                     [&] {
                       auto work = sp_base;
                       const double cycles = run_cycles(
                           [&] { fw_sp_morton_avx2(work.data(), n); });
                       sink_double += checksum(work);
                       return cycles;
                     },
                     config.reps));

    print_result("fw_sp_tiled_bdl_avx2", n,
                 median_cycles(
                     [&] {
                       auto work = sp_base;
                       const double cycles = run_cycles(
                           [&] { fw_sp_tiled_bdl_avx2(work.data(), n); });
                       sink_double += checksum(work);
                       return cycles;
                     },
                     config.reps));

#ifdef FW36_HAVE_IGRAPH
    setup_igraph_once();
    const IgraphWeightedGraph igraph_sp_graph(sp_base, n);
    print_result("igraph_sp_floyd_warshall_original", n,
                 median_cycles(
                     [&] {
                       IgraphMatrix result(n);
                       const double cycles = run_cycles([&] {
                         igraph_sp_reference(igraph_sp_graph, result);
                       });
                       sink_double += checksum(
                           flatten_igraph_matrix(result.get(), n, false));
                       return cycles;
                     },
                     config.reps));
#endif
  }

  if (config.group == "all" || config.group == "tc") {
    Graph tc_graph(n);
    fill_tc_graph(tc_base, n, tc_graph);
    Graph tc_graph_closure_for_work;
    bgl_tc_graph_reference(tc_graph, tc_graph_closure_for_work);
    const double bgl_tc_graph_work = graph_tc_work_units(
        static_cast<double>(boost::num_edges(tc_graph)),
        static_cast<double>(boost::num_edges(tc_graph_closure_for_work)), n);

    print_result("fw_tc_baseline_unpacked", n,
                 median_cycles(
                     [&] {
                       auto work = tc_base;
                       const double cycles = run_cycles(
                           [&] { fw_tc_baseline_unpacked(work.data(), n); });
                       sink_uint += checksum(work);
                       return cycles;
                     },
                     config.reps));

    print_result("fw_tc_baseline_packed", n,
                 median_cycles(
                     [&] {
                       auto work = tc_packed_base;
                       const double cycles = run_cycles(
                           [&] { fw_tc_baseline_packed(work.data(), n); });
                       sink_uint += checksum(work);
                       return cycles;
                     },
                     config.reps));

    print_result("fw_tc_baseline_packed_row_block4", n,
                 median_cycles(
                     [&] {
                       auto work = tc_packed_base;
                       const double cycles = run_cycles([&] {
                         fw_tc_baseline_packed_row_block4(work.data(), n);
                       });
                       sink_uint += checksum(work);
                       return cycles;
                     },
                     config.reps));

    print_result("bgl_tc_initialized", n,
                 median_cycles(
                     [&] {
                       auto work = to_nested(tc_base, n);
                       const double cycles =
                           run_cycles([&] { bgl_tc_reference(graph, work); });
                       sink_double += checksum_nested(work);
                       return cycles;
                     },
                     config.reps));

    print_result("bgl_tc_transitive_closure", n,
                 median_cycles(
                     [&] {
                       Graph closure;
                       const double cycles = run_cycles(
                           [&] { bgl_tc_graph_reference(tc_graph, closure); });
                       sink_uint += boost::num_vertices(closure);
                       sink_uint += boost::num_edges(closure);
                       return cycles;
                     },
                     config.reps),
                 bgl_tc_graph_work);

  }

  if (config.group == "all" || config.group == "bp") {
    print_result("fw_bp_baseline", n,
                 median_cycles(
                     [&] {
                       auto work = bp_base;
                       const double cycles =
                           run_cycles([&] { fw_bp_baseline(work.data(), n); });
                       sink_double += checksum(work);
                       return cycles;
                     },
                     config.reps));

    print_result("bgl_bp_initialized", n,
                 median_cycles(
                     [&] {
                       auto work = to_nested(bp_base, n);
                       const double cycles =
                           run_cycles([&] { bgl_bp_reference(graph, work); });
                       sink_double += checksum_nested(work);
                       return cycles;
                     },
                     config.reps));

    print_result("fw_bp_morton_avx2", n,
                 median_cycles(
                     [&] {
                       auto work = bp_base;
                       const double cycles = run_cycles(
                           [&] { fw_bp_morton_avx2(work.data(), n); });
                       sink_double += checksum(work);
                       return cycles;
                     },
                     config.reps));

    print_result("fw_bp_tiled_bdl_avx2", n,
                 median_cycles(
                     [&] {
                       auto work = bp_base;
                       const double cycles = run_cycles(
                           [&] { fw_bp_tiled_bdl_avx2(work.data(), n); });
                       sink_double += checksum(work);
                       return cycles;
                     },
                     config.reps));

#ifdef FW36_HAVE_IGRAPH
    const IgraphWeightedGraph igraph_bp_graph(bp_base, n);
    print_result("igraph_bp_widest_floyd_warshall", n,
                 median_cycles(
                     [&] {
                       IgraphMatrix result(n);
                       const double cycles = run_cycles([&] {
                         igraph_bp_reference(igraph_bp_graph, result);
                       });
                       sink_double +=
                           checksum(flatten_igraph_matrix(result.get(), n, true));
                       return cycles;
                     },
                     config.reps));
#endif
  }
}

std::vector<std::size_t> parse_sizes(const std::string& input) {
  std::vector<std::size_t> sizes;
  std::stringstream stream(input);
  std::string token;
  while (std::getline(stream, token, ',')) {
    if (token.empty()) {
      continue;
    }
    const auto parsed = std::stoull(token);
    if (parsed == 0) {
      throw std::runtime_error("sizes must be positive");
    }
    sizes.push_back(static_cast<std::size_t>(parsed));
  }
  if (sizes.empty()) {
    throw std::runtime_error("at least one size is required");
  }
  return sizes;
}

void print_usage(const char* program) {
  std::cout << "Usage: " << program << " [--sizes 64,128,192] [--reps 5]"
            << " [--group all|sp|tc|bp] [--no-verify]\n";
}

Config parse_args(const int argc, char** argv) {
  Config config;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    }
    if (arg == "--no-verify") {
      config.verify = false;
      continue;
    }
    if (arg == "--sizes") {
      if (i + 1 >= argc) {
        throw std::runtime_error("--sizes requires a comma-separated list");
      }
      config.sizes = parse_sizes(argv[++i]);
      continue;
    }
    if (arg == "--reps") {
      if (i + 1 >= argc) {
        throw std::runtime_error("--reps requires an integer");
      }
      config.reps = std::stoi(argv[++i]);
      if (config.reps <= 0) {
        throw std::runtime_error("--reps must be positive");
      }
      continue;
    }
    if (arg == "--group") {
      if (i + 1 >= argc) {
        throw std::runtime_error("--group requires one of all, sp, tc, bp");
      }
      config.group = argv[++i];
      if (config.group != "all" && config.group != "sp" &&
          config.group != "tc" && config.group != "bp") {
        throw std::runtime_error("--group must be one of all, sp, tc, bp");
      }
      continue;
    }
    throw std::runtime_error("unknown argument: " + arg);
  }
  return config;
}

}  // namespace

int main(int argc, char** argv) {
  try {
#ifndef __x86_64__
    throw std::runtime_error(
        "benchmark_alternatives currently reports x86_64 TSC cycles only");
#endif
#ifndef FW36_HAVE_IGRAPH
    std::cerr << "[info] igraph support not compiled; install libigraph-dev "
                 "and rebuild to include igraph series.\n";
#endif
    const Config config = parse_args(argc, argv);
    for (const std::size_t n : config.sizes) {
      benchmark_size(n, config);
    }
    if (sink_double == -1.0 || sink_uint == 123456789) {
      std::cerr << "unreachable\n";
    }
  } catch (const std::exception& error) {
    std::cerr << "benchmark_alternatives: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
