#pragma once

#include <algorithm>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/floyd_warshall_shortest.hpp>
#include <limits>

void fw_sp_bgl(double* C, std::size_t n) {
    using namespace boost;
    using Graph = adjacency_list<vecS, vecS, directedS, no_property, property<edge_weight_t, double>>;
    
    Graph g(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && std::isfinite(C[i * n + j])) {
                add_edge(i, j, C[i * n + j], g);
            }
        }
    }

    std::vector<std::vector<double>> d(n, std::vector<double>(n));
    floyd_warshall_all_pairs_shortest_paths(g, d);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            C[i * n + j] = d[i][j];
        }
    }
}

void fw_bp_bgl(double* C, std::size_t n) {
    using namespace boost;
    using Graph = adjacency_list<vecS, vecS, directedS, no_property, property<edge_weight_t, double>>;
    
    Graph g(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && std::isfinite(C[i * n + j])) {
                add_edge(i, j, C[i * n + j], g);
            }
        }
    }

    std::vector<std::vector<double>> d(n, std::vector<double>(n));

    auto bp_combine = [](double a, double b) { return std::max(a, b); };
    auto bp_compare = [](double a, double b) { return a < b; };

    floyd_warshall_all_pairs_shortest_paths(g, d, 
        distance_compare(bp_compare)
        .distance_combine(bp_combine)
        .distance_inf(std::numeric_limits<double>::infinity())
        .distance_zero(-std::numeric_limits<double>::infinity())
    );

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            C[i * n + j] = d[i][j];
        }
    }
}

void fw_tc_bgl_unpacked(std::uint8_t* C, std::size_t n) {
    using namespace boost;
    using Graph = adjacency_list<vecS, vecS, directedS, no_property, property<edge_weight_t, std::uint8_t>>;
    
    Graph g(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (C[i * n + j] != 0) {
                add_edge(i, j, 1, g);
            }
        }
    }

    std::vector<std::vector<std::uint8_t>> d(n, std::vector<std::uint8_t>(n));

    auto tc_combine = [](std::uint8_t a, std::uint8_t b) -> std::uint8_t {
        return static_cast<std::uint8_t>(a & b);
    };
    auto tc_compare = [](std::uint8_t a, std::uint8_t b) -> bool {
        return a > b;
    };

    floyd_warshall_all_pairs_shortest_paths(g, d, 
        distance_compare(tc_compare)
        .distance_combine(tc_combine)
        .distance_inf(static_cast<std::uint8_t>(0))
        .distance_zero(static_cast<std::uint8_t>(1))
    );

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            C[i * n + j] = d[i][j];
        }
    }
}