// Measure the public C++ API from an in-memory edge list through CSR destruction.
#include "cuda_girth/csr_graph.h"
#include "cuda_girth/girth_engine.h"
#include "cuda_girth/timer.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::ifstream input(argv[1]);
    int n, m;
    if (!(input >> n >> m)) return 2;
    std::vector<int32_t> src(m), dst(m);
    for (int i = 0; i < m; ++i) if (!(input >> src[i] >> dst[i])) return 3;
    using Clock = std::chrono::steady_clock;
    for (int i = -3; i < 21; ++i) {
        auto start = Clock::now();
        int g;
        {
            auto graph = cuda_girth::build_csr_undirected(n, src, dst);
            g = cuda_girth::girth_all_sources(graph);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (i >= 0) std::cout << g << ' ' << ms << '\n';
    }
}
