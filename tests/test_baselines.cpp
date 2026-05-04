#include <gtest/gtest.h>

#include <algorithm>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/floyd_warshall_shortest.hpp>
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <utility>
#include <vector>

#include "bottleneck_paths/bottleneck_paths.hpp"
#include "shortest_paths/shortest_paths.hpp"
#include "transitive_closures/transitive_closures.hpp"
#include "util.hpp"

constexpr double POS_INF = std::numeric_limits<double>::infinity();
constexpr double NEG_INF = -std::numeric_limits<double>::infinity();

namespace {

std::vector<std::uint8_t> compute_transitive_closure_oracle(
    const std::vector<std::vector<std::size_t>>& adjacency, std::size_t n) {
    using Graph =
        boost::adjacency_list<boost::vecS, boost::vecS, boost::directedS,
                              boost::no_property,
                              boost::property<boost::edge_weight_t, double>>;

    Graph g(n);
    for (std::size_t source = 0; source < n; ++source) {
        for (const std::size_t target : adjacency[source]) {
            boost::add_edge(source, target, 1.0, g);
        }
    }

    std::vector<std::vector<double>> distances(n,
                                               std::vector<double>(n, POS_INF));
    for (std::size_t i = 0; i < n; ++i) {
        distances[i][i] = 0.0;
    }

    boost::floyd_warshall_all_pairs_shortest_paths(
        g, distances, boost::distance_inf(POS_INF).distance_zero(0.0));

    std::vector<std::uint8_t> closure(n * n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            closure[i * n + j] =
                static_cast<std::uint8_t>(distances[i][j] < POS_INF);
        }
    }

    return closure;
}

std::vector<std::vector<std::size_t>> unpacked_to_adjacency(
    const std::uint8_t* matrix, std::size_t n) {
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
    const std::uint64_t* matrix, std::size_t n) {
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;
    std::vector<std::vector<std::size_t>> adjacency(n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t word_idx = j / bits_per_word;
            const std::uint64_t bit_mask = std::uint64_t{1}
                                           << (j % bits_per_word);
            if ((matrix[i * words_per_row + word_idx] & bit_mask) != 0) {
                adjacency[i].push_back(j);
            }
        }
    }

    return adjacency;
}

std::vector<double> compute_bottleneck_oracle(
    const std::vector<std::vector<std::pair<std::size_t, double>>>& adjacency,
    std::size_t n) {
    std::vector<double> oracle(n * n, NEG_INF);

    for (std::size_t source = 0; source < n; ++source) {
        std::vector<double> best(n, NEG_INF);
        std::priority_queue<std::pair<double, std::size_t>> pq;

        best[source] = POS_INF;
        pq.push({POS_INF, source});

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

        best[source] = POS_INF;
        for (std::size_t target = 0; target < n; ++target) {
            oracle[source * n + target] = best[target];
        }
    }

    return oracle;
}

}  // namespace

TEST(FloydWarshallBaselines, ShortestPathsOracle) {
    const std::size_t n = 64;

    double* generated = generate_matrix_sp(n);
    std::vector<double> shortest_paths_baseline(generated, generated + n * n);

    using Graph =
        boost::adjacency_list<boost::vecS, boost::vecS, boost::directedS,
                              boost::no_property,
                              boost::property<boost::edge_weight_t, double>>;

    Graph g(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && generated[i * n + j] != POS_INF) {
                boost::add_edge(i, j, generated[i * n + j], g);
            }
        }
    }
    destroy_matrix(generated);

    std::vector<std::vector<double>> oracle(n, std::vector<double>(n, POS_INF));
    for (std::size_t i = 0; i < n; ++i) {
        oracle[i][i] = 0.0;
    }

    boost::floyd_warshall_all_pairs_shortest_paths(
        g, oracle, boost::distance_inf(POS_INF).distance_zero(0.0));

    fw_sp_baseline(shortest_paths_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double oracle_value = oracle[i][j];
            const double baseline_value = shortest_paths_baseline[i * n + j];

            if (std::isinf(oracle_value)) {
                EXPECT_GE(baseline_value, oracle_value)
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

TEST(FloydWarshallBaselines, TransitiveClosureUnpackedOracle) {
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

TEST(FloydWarshallBaselines, TransitiveClosurePackedOracle) {
    const std::size_t n = 70;
    constexpr std::size_t bits_per_word = 64;
    const std::size_t words_per_row = (n + bits_per_word - 1) / bits_per_word;
    const std::size_t total_words = n * words_per_row;

    std::uint64_t* generated = generate_binary_matrix_packed(n);
    std::vector<std::uint64_t> closure_baseline(generated,
                                                generated + total_words);
    const std::vector<std::vector<std::size_t>> adjacency =
        packed_to_adjacency(generated, n);
    destroy_matrix(generated);

    const std::vector<std::uint8_t> oracle =
        compute_transitive_closure_oracle(adjacency, n);

    fw_tc_baseline_packed(closure_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t word_idx = j / bits_per_word;
            const std::uint64_t bit_mask = std::uint64_t{1}
                                           << (j % bits_per_word);
            const std::uint8_t packed_value = static_cast<std::uint8_t>(
                (closure_baseline[i * words_per_row + word_idx] & bit_mask) !=
                0);
            EXPECT_EQ(packed_value, oracle[i * n + j])
                << "Difference at (" << i << "," << j << ")";
        }
    }
}

TEST(FloydWarshallBaselines, BottleneckPathsOracle) {
    const std::size_t n = 64;

    double* generated = generate_matrix_bp(n);
    std::vector<double> bottleneck_baseline(generated, generated + n * n);
    std::vector<std::vector<std::pair<std::size_t, double>>> adjacency(n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && generated[i * n + j] != NEG_INF) {
                adjacency[i].push_back({j, generated[i * n + j]});
            }
        }
    }
    destroy_matrix(generated);

    const std::vector<double> oracle = compute_bottleneck_oracle(adjacency, n);

    fw_bp_baseline(bottleneck_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double oracle_val = oracle[i * n + j];
            const double baseline_val = bottleneck_baseline[i * n + j];

            if (std::isinf(oracle_val)) {
                EXPECT_EQ(baseline_val, oracle_val)
                    << "Difference at (" << i << "," << j << ")";
            } else {
                EXPECT_NEAR(baseline_val, oracle_val, 1e-6)
                    << "Difference at (" << i << "," << j << ")";
            }
        }
    }
}
