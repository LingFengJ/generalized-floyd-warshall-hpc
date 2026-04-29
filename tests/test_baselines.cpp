#include <gtest/gtest.h>

#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/floyd_warshall_shortest.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <utility>
#include <vector>

#include <bottleneck_paths/bottleneck_paths.hpp>
#include <shortest_paths/shortest_paths.hpp>
#include <transitive_closures/transitive_closures.hpp>
#include <util.hpp>

constexpr double INF = 1e9;

namespace {

std::vector<std::uint8_t> compute_transitive_closure_oracle(
    const std::vector<std::vector<std::size_t>>& adjacency,
    std::size_t n) {
    using Graph = boost::adjacency_list<
        boost::vecS,
        boost::vecS,
        boost::directedS,
        boost::no_property,
        boost::property<boost::edge_weight_t, double>>;

    Graph g(n);
    for (std::size_t source = 0; source < n; ++source) {
        for (const std::size_t target : adjacency[source]) {
            boost::add_edge(source, target, 1.0, g);
        }
    }

    std::vector<std::vector<double>> distances(n, std::vector<double>(n, INF));
    for (std::size_t i = 0; i < n; ++i) {
        distances[i][i] = 0.0;
    }

    boost::floyd_warshall_all_pairs_shortest_paths(
        g, distances, boost::distance_inf(INF).distance_zero(0.0));

    std::vector<std::uint8_t> closure(n * n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            closure[i * n + j] =
                static_cast<std::uint8_t>(distances[i][j] < INF);
        }
    }

    return closure;
}

std::vector<std::vector<std::size_t>> unpacked_to_adjacency(
    const std::uint8_t* matrix,
    std::size_t n) {
    std::vector<std::vector<std::size_t>> adjacency(n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (matrix[i * n + j] != 0) {
                adjacency[i].push_back(j);
            }
        }
    }

    return adjacency;
}

std::vector<std::vector<std::size_t>> packed_to_adjacency(
    const std::uint8_t* matrix,
    std::size_t n) {
    const std::size_t bytes_per_row = (n + 7) / 8;
    std::vector<std::vector<std::size_t>> adjacency(n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t byte_idx = j / 8;
            const std::uint8_t bit_mask =
                static_cast<std::uint8_t>(1u << (j % 8));
            if ((matrix[i * bytes_per_row + byte_idx] & bit_mask) != 0) {
                adjacency[i].push_back(j);
            }
        }
    }

    return adjacency;
}

std::vector<double> compute_bottleneck_oracle(
    const std::vector<std::vector<std::pair<std::size_t, double>>>& adjacency,
    std::size_t n) {
    std::vector<double> oracle(n * n, 0.0);

    for (std::size_t source = 0; source < n; ++source) {
        std::vector<double> best(n, 0.0);
        std::priority_queue<std::pair<double, std::size_t>> pq;

        best[source] = INF;
        pq.push({INF, source});

        while (!pq.empty()) {
            const auto [capacity, node] = pq.top();
            pq.pop();

            if (capacity < best[node]) {
                continue;
            }

            for (const auto& [neighbor, weight] : adjacency[node]) {
                const double candidate = std::min(capacity, weight);
                if (candidate <= best[neighbor]) {
                    continue;
                }
                best[neighbor] = candidate;
                pq.push({candidate, neighbor});
            }
        }

        best[source] = INF;
        for (std::size_t target = 0; target < n; ++target) {
            oracle[source * n + target] = best[target];
        }
    }

    return oracle;
}

}  // namespace

TEST(FloydWarshallBaselines, ShortestPathsOracle) {
    const std::size_t n = 50;

    using Graph = boost::adjacency_list<
        boost::vecS,
        boost::vecS,
        boost::directedS,
        boost::no_property,
        boost::property<boost::edge_weight_t, double>>;

    Graph g(n);
    std::vector<double> shortest_paths_baseline(n * n, INF);
    for (std::size_t i = 0; i < n; ++i) {
        shortest_paths_baseline[i * n + i] = 0.0;
    }

    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(1.0, 100.0);
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && prob(gen) > 0.3) {
                const double weight = dist(gen);
                boost::add_edge(i, j, weight, g);
                shortest_paths_baseline[i * n + j] = weight;
            }
        }
    }

    std::vector<std::vector<double>> oracle(n, std::vector<double>(n, INF));
    for (std::size_t i = 0; i < n; ++i) {
        oracle[i][i] = 0.0;
    }

    boost::floyd_warshall_all_pairs_shortest_paths(
        g, oracle, boost::distance_inf(INF).distance_zero(0.0));

    fw_sp_baseline(shortest_paths_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double oracle_value = oracle[i][j];
            const double baseline_value = shortest_paths_baseline[i * n + j];

            if (oracle_value >= INF) {
                EXPECT_GE(baseline_value, INF)
                    << "Difference at (" << i << "," << j
                    << "): oracle found no path, baseline found "
                    << baseline_value;
            } else {
                EXPECT_NEAR(oracle_value, baseline_value, 1e-6)
                    << "Difference at (" << i << "," << j << ")";
            }
        }
    }
}

TEST(FloydWarshallBaselines, TransitiveClosureOracle) {
    const std::size_t n = 60;

    std::uint8_t* generated = generate_binary_matrix_unpacked(n);
    std::vector<std::uint8_t> closure_baseline(generated, generated + n * n);
    const std::vector<std::vector<std::size_t>> adjacency =
        unpacked_to_adjacency(generated, n);
    destroy_matrix(generated);

    const std::vector<std::uint8_t> oracle =
        compute_transitive_closure_oracle(adjacency, n);

    fw_tc_baseline_unpacked(closure_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            EXPECT_EQ(closure_baseline[i * n + j], oracle[i * n + j])
                << "Difference at (" << i << "," << j << ")";
        }
    }
}

TEST(FloydWarshallBaselines, TransitiveClosureBitpackedOracle) {
    const std::size_t n = 64;
    const std::size_t bytes_per_row = (n + 7) / 8;
    const std::size_t total_bytes = n * bytes_per_row;

    std::uint8_t* generated = generate_binary_matrix_packed(n);
    std::vector<std::uint8_t> closure_baseline(generated, generated + total_bytes);
    const std::vector<std::vector<std::size_t>> adjacency =
        packed_to_adjacency(generated, n);
    destroy_matrix(generated);

    const std::vector<std::uint8_t> oracle =
        compute_transitive_closure_oracle(adjacency, n);

    fw_tc_baseline_packed(closure_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t byte_idx = j / 8;
            const std::uint8_t bit_mask =
                static_cast<std::uint8_t>(1u << (j % 8));
            const std::uint8_t packed_value = static_cast<std::uint8_t>(
                (closure_baseline[i * bytes_per_row + byte_idx] & bit_mask) != 0);
            EXPECT_EQ(packed_value, oracle[i * n + j])
                << "Difference at (" << i << "," << j << ")";
        }
    }
}

TEST(FloydWarshallBaselines, BottleneckPathsOracle) {
    const std::size_t n = 45;

    std::vector<double> bottleneck_baseline(n * n, 0.0);
    std::vector<std::vector<std::pair<std::size_t, double>>> adjacency(n);

    std::mt19937 gen(99);
    std::uniform_real_distribution<double> dist(1.0, 100.0);
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    for (std::size_t i = 0; i < n; ++i) {
        bottleneck_baseline[i * n + i] = INF;
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && prob(gen) > 0.4) {
                const double weight = dist(gen);
                bottleneck_baseline[i * n + j] = weight;
                adjacency[i].push_back({j, weight});
            }
        }
    }

    const std::vector<double> oracle = compute_bottleneck_oracle(adjacency, n);

    fw_bp_baseline(bottleneck_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            EXPECT_NEAR(bottleneck_baseline[i * n + j], oracle[i * n + j], 1e-6)
                << "Difference at (" << i << "," << j << ")";
        }
    }
}
