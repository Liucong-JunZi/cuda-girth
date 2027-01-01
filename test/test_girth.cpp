#include <gtest/gtest.h>
#include "cuda_girth/girth_engine.h"
#include <vector>
#include <algorithm>
#include <climits>
#include <queue>
#include <random>

using namespace cuda_girth;

// ---------------------------------------------------------------------------
// Small-graph correctness tests
// ---------------------------------------------------------------------------

TEST(Girth, Triangle) {
    // Girth of triangle = 3
    std::vector<int32_t> src = {0, 1, 2};
    std::vector<int32_t> dst = {1, 2, 0};
    auto g = build_csr_undirected(3, src, dst);

    EXPECT_EQ(girth_single_source(g, 0), 3);
    EXPECT_EQ(girth_all_sources(g), 3);
}

TEST(Girth, Square) {
    // Girth of square = 4
    std::vector<int32_t> src = {0, 1, 2, 3};
    std::vector<int32_t> dst = {1, 2, 3, 0};
    auto g = build_csr_undirected(4, src, dst);

    EXPECT_EQ(girth_all_sources(g), 4);
}

TEST(Girth, Petersen) {
    // Petersen graph: girth = 5
    // 10 vertices, 15 edges, vertex 0 connected to 1,4,5
    std::vector<int32_t> src = {
        0,0,0, 1,1,2, 2,3,3,4, 5,5,6, 6,7,
        1,4,5, 2,6,3, 7,4,8,9, 7,8,9, 8,9
    };
    std::vector<int32_t> dst = {
        1,4,5, 2,6,3, 7,4,8,9, 7,8,9, 8,9,
        0,0,0, 1,1,2, 2,3,3,4, 5,5,6, 6,7
    };
    auto g = build_csr_from_edges(src, dst, 10, /*is_symmetric=*/true);

    int32_t g_val = girth_all_sources(g);
    EXPECT_EQ(g_val, 5);
}

TEST(Girth, PetersenRepeatedAndReversedEdges) {
    std::vector<int32_t> src, dst;
    auto add_edge = [&](int32_t u, int32_t v) {
        src.insert(src.end(), {u, v, u});
        dst.insert(dst.end(), {v, u, v});
    };
    for (int i = 0; i < 5; ++i) {
        add_edge(i, (i + 1) % 5);
        add_edge(i, i + 5);
        add_edge(i + 5, (i + 2) % 5 + 5);
    }
    auto g = build_csr_undirected(10, src, dst);
    EXPECT_EQ(g.num_edges, 30);
    EXPECT_EQ(g.max_degree, 3);
    for (int v = 0; v < 10; ++v) EXPECT_EQ(g.degree(v), 3);
    EXPECT_EQ(girth_all_sources(g), 5);
}

TEST(Girth, Tree) {
    // A tree has no cycle → girth = 0
    std::vector<int32_t> src = {0, 0, 1, 1};
    std::vector<int32_t> dst = {1, 2, 3, 4};
    auto g = build_csr_undirected(5, src, dst);

    EXPECT_EQ(girth_all_sources(g), 0);
}

TEST(Girth, BatchReducesWholeLevel) {
    // Square sources appear before triangle sources. Both detect at level 1;
    // returning on the first source's result would incorrectly return 4.
    std::vector<int32_t> src = {0, 1, 2, 3, 4, 5, 6};
    std::vector<int32_t> dst = {1, 2, 3, 0, 5, 6, 4};
    auto g = build_csr_undirected(7, src, dst);
    EXPECT_EQ(girth_batched(g, 0, 7), 3);
    EXPECT_EQ(girth_batched(g, 0, 4), 4);
    EXPECT_EQ(girth_batched(g, 4, 3), 3);
}

TEST(Girth, BatchCycleAndLongTree) {
    std::vector<int32_t> src = {0, 1, 2, 3};
    std::vector<int32_t> dst = {1, 2, 3, 0};
    for (int32_t v = 4; v < 67; ++v) {
        src.push_back(v);
        dst.push_back(v + 1);
    }
    auto g = build_csr_undirected(68, src, dst);
    EXPECT_EQ(girth_batched(g, 0, 68), 4);
    EXPECT_EQ(girth_batched(g, 4, 64), 0);
    EXPECT_EQ(girth_all_sources(g), 4);
}

// Independent oracle: remove each edge and find the shortest path between
// its endpoints. Restoring that edge closes the shortest cycle containing it.
static int32_t reference_girth(int32_t n, const std::vector<int32_t>& src,
                              const std::vector<int32_t>& dst) {
    int32_t best = INT_MAX;
    for (size_t excluded = 0; excluded < src.size(); ++excluded) {
        std::vector<std::vector<int32_t>> adj(n);
        for (size_t e = 0; e < src.size(); ++e) {
            if (e == excluded) continue;
            adj[src[e]].push_back(dst[e]);
            adj[dst[e]].push_back(src[e]);
        }
        std::vector<int32_t> dist(n, -1);
        std::queue<int32_t> q;
        dist[src[excluded]] = 0;
        q.push(src[excluded]);
        while (!q.empty()) {
            int32_t u = q.front();
            q.pop();
            for (int32_t v : adj[u]) {
                if (dist[v] != -1) continue;
                dist[v] = dist[u] + 1;
                q.push(v);
            }
        }
        if (dist[dst[excluded]] >= 0) {
            best = std::min(best, dist[dst[excluded]] + 1);
        }
    }
    return best == INT_MAX ? 0 : best;
}

TEST(Girth, RandomGraphsAgainstEdgeRemovalOracle) {
    std::mt19937 rng(42);
    for (int trial = 0; trial < 60; ++trial) {
        SCOPED_TRACE(trial);
        int32_t n = 2 + rng() % 19;
        std::vector<int32_t> src, dst;
        for (int32_t u = 0; u < n; ++u) {
            for (int32_t v = u + 1; v < n; ++v) {
                if (rng() % 100 < static_cast<unsigned>(5 + trial % 4 * 15)) {
                    src.push_back(u);
                    dst.push_back(v);
                }
            }
        }
        auto g = build_csr_undirected(n, src, dst);
        int32_t expected = reference_girth(n, src, dst);
        EXPECT_EQ(girth_all_sources(g), expected);
        // Force multiple batches regardless of the GPU's available memory.
        int32_t best = INT_MAX;
        for (int32_t start = 0; start < n; start += 3) {
            int32_t value = girth_batched(g, start, std::min(3, n - start));
            if (value > 0) best = std::min(best, value);
        }
        EXPECT_EQ(best == INT_MAX ? 0 : best, expected);
    }
}

TEST(Girth, PerSource) {
    std::vector<int32_t> src = {0, 1, 2};
    std::vector<int32_t> dst = {1, 2, 0};
    auto g = build_csr_undirected(3, src, dst);

    std::vector<int32_t> out(3);
    girth_per_source(g, out.data());
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(out[i], 3);
    }
}
