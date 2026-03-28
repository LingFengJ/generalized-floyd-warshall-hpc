#include <gtest/gtest.h>

#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/floyd_warshall_shortest.hpp>

#include <vector>
#include <random>
#include <limits>
#include <cmath>

#include <shortest_paths/shortest_paths.hpp>

constexpr double INF = 1e9;

TEST(FloydWarshallBaselines, ShortestPathsOracle) {
    const std::size_t n = 50;

    using Graph = boost::adjacency_list<boost::vecS, boost::vecS, boost::directedS,
                                        boost::no_property, 
                                        boost::property<boost::edge_weight_t, double>>;
    Graph g(n);
    std::vector<double> C_baseline(n * n, INF);
    for (std::size_t i = 0; i < n; ++i) {
        C_baseline[i * n + i] = 0.0;
    }

    std::mt19937 gen(42); 
    std::uniform_real_distribution<double> dist(1.0, 100.0);
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && prob(gen) > 0.3) { 
                double weight = dist(gen);
                boost::add_edge(i, j, weight, g);
                C_baseline[i * n + j] = weight;
            }
        }
    }

    std::vector<std::vector<double>> D_bgl(n, std::vector<double>(n, INF));
    for (std::size_t i = 0; i < n; ++i) D_bgl[i][i] = 0.0;

    boost::floyd_warshall_all_pairs_shortest_paths(
        g, D_bgl, 
        boost::distance_inf(INF).distance_zero(0.0)
    );

    fw_sp_baseline(C_baseline.data(), n);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double bgl_val = D_bgl[i][j];
            double baseline_val = C_baseline[i * n + j];

            if (bgl_val >= INF)
                EXPECT_GE(baseline_val, INF) 
                    << "Difference at (" << i << "," << j << "): BGL found no path, baseline found " << baseline_val;
            else
                EXPECT_NEAR(bgl_val, baseline_val, 1e-6) 
                    << "Difference at (" << i << "," << j << ")";
        }
    }
}