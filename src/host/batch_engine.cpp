/// Multi-source lockstep BFS with device-side frontier packing.
#include "cuda_girth/girth_engine.h"
#include "cuda_girth/batch_state.h"
#include "cuda_girth/timer.h"
#include <algorithm>
#include <utility>

namespace cuda_girth {

void launch_bfs_level_batched(const CsrGraph& graph, BatchState& batch,
                              cudaStream_t stream);

static int32_t calc_batch_size(int32_t num_vertices) {
    size_t free_bytes, total_bytes;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    // One level and two (source, vertex) queues per source. Leave 20% free.
    size_t per_source = size_t(num_vertices) * (sizeof(int32_t) + 2 * sizeof(int2));
    size_t capacity = free_bytes * 8 / 10 / per_source;
    return std::max<size_t>(1, std::min<size_t>(capacity, num_vertices));
}

BatchState::~BatchState() { free(); }

void BatchState::init(int32_t batch_start_, int32_t batch_size,
                      const CsrGraph& graph) {
    free();
    num_sources = total_frontier_size = batch_size;
    num_vertices = graph.num_vertices;
    current_level = 0;
    batch_start = batch_start_;
    size_t count = size_t(batch_size) * num_vertices;
    CUDA_CHECK(cudaMalloc(&levels, count * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&frontier, count * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&next_frontier, count * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&result, sizeof(BatchResult)));
    CUDA_CHECK(cudaMemset(levels, 0xff, count * sizeof(int32_t)));
}

void BatchState::free() {
    if (levels) cudaFree(std::exchange(levels, nullptr));
    if (frontier) cudaFree(std::exchange(frontier, nullptr));
    if (next_frontier) cudaFree(std::exchange(next_frontier, nullptr));
    if (result) cudaFree(std::exchange(result, nullptr));
}

BatchState::BatchState(BatchState&& o) noexcept { *this = std::move(o); }

BatchState& BatchState::operator=(BatchState&& o) noexcept {
    if (this != &o) {
        free();
        num_sources = o.num_sources;
        num_vertices = o.num_vertices;
        current_level = o.current_level;
        batch_start = o.batch_start;
        total_frontier_size = o.total_frontier_size;
        levels = std::exchange(o.levels, nullptr);
        frontier = std::exchange(o.frontier, nullptr);
        next_frontier = std::exchange(o.next_frontier, nullptr);
        result = std::exchange(o.result, nullptr);
    }
    return *this;
}

int32_t girth_batched(const CsrGraph& graph, int32_t batch_start,
                      int32_t batch_size) {
    if (batch_size == 0) return 0;
    BatchState batch;
    batch.init(batch_start, batch_size, graph);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    BatchResult* result;
    CUDA_CHECK(cudaMallocHost(&result, sizeof(BatchResult)));
    *result = {0, INT32_MAX};
    CUDA_CHECK(cudaMemcpyAsync(batch.result, result, sizeof(BatchResult), cudaMemcpyHostToDevice, stream));
    while (batch.total_frontier_size > 0) {
        launch_bfs_level_batched(graph, batch, stream);
        // Only the counters need to cross the PCIe bus.
        CUDA_CHECK(cudaMemcpyAsync(result, batch.result, sizeof(BatchResult), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // The whole level has reduced both odd and even candidates. No deeper
        // level in this batch can beat either one.
        if (result->min_cycle < INT32_MAX) break;
        batch.total_frontier_size = result->next_size;
        std::swap(batch.frontier, batch.next_frontier);
        ++batch.current_level;
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    int32_t best = result->min_cycle;
    CUDA_CHECK(cudaFreeHost(result));
    return best == INT32_MAX ? 0 : best;
}

int32_t girth_all_sources_batched(const CsrGraph& graph) {
    int32_t V = graph.num_vertices;
    if (V == 0) return 0;
    int32_t batch_sz = calc_batch_size(V);
    int32_t g_min = INT32_MAX;
    for (int32_t start = 0; start < V; start += batch_sz) {
        int32_t n = std::min(batch_sz, V - start);
        int32_t g = girth_batched(graph, start, n);
        if (g > 0 && g < g_min) {
            g_min = g;
            if (g_min == 3) break;
        }
    }
    return (g_min == INT32_MAX) ? 0 : g_min;
}

}  // namespace cuda_girth
