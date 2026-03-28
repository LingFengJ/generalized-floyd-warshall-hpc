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

constexpr double INF = 1e9;

namespace {

std::vector<std::uint8_t> compute_transitive_closure_oracle(
    const std::vector<std::vector<std::size_t>>& adjacency,
    std::size_t n) {
    std::vector<std::uint8_t> closure(n * n, 0);

    for (std::size_t source = 0; source < n; ++source) {
        std::queue<std::size_t> to_visit;
        to_visit.push(source);
        closure[source * n + source] = 1;

        while (!to_visit.empty()) {
            const std::size_t node = to_visit.front();
            to_visit.pop();

            for (const std::size_t neighbor : adjacency[node]) {
                if (closure[source * n + neighbor] != 0) {
                    continue;
                }
                closure[source * n + neighbor] = 1;
                to_visit.push(neighbor);
            }
        }
    }

    return closure;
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

    std::vector<std::uint8_t> closure_baseline(n * n, 0);
    std::vector<std::vector<std::size_t>> adjacency(n);

    std::mt19937 gen(7);
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    for (std::size_t i = 0; i < n; ++i) {
        closure_baseline[i * n + i] = 1;
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && prob(gen) > 0.65) {
                closure_baseline[i * n + j] = 1;
                adjacency[i].push_back(j);
            }
        }
    }

    const std::vector<std::uint8_t> oracle =
        compute_transitive_closure_oracle(adjacency, n);

    fw_tc_baseline(closure_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            EXPECT_EQ(closure_baseline[i * n + j], oracle[i * n + j])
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
