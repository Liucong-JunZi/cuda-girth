#include "cuda_girth/bfs_state.h"
#include "cuda_girth/timer.h"
#include <utility>

namespace cuda_girth {

BfsState::BfsState()
    : levels(nullptr), frontier(nullptr), next_frontier(nullptr),
      frontier_size(0), next_frontier_size(0), result(nullptr), host_result(nullptr),
      source(0), num_vertices(0), current_level(0) {}

BfsState::~BfsState() { free(); }

void BfsState::init(int32_t source_vertex, const CsrGraph& graph) {
    free();
    source = source_vertex;
    num_vertices = graph.num_vertices;
    current_level = 0;
    frontier_size = 1;
    next_frontier_size = 0;
    size_t bytes = size_t(num_vertices) * sizeof(int32_t);
    CUDA_CHECK(cudaMalloc(&levels, bytes));
    CUDA_CHECK(cudaMalloc(&frontier, bytes));
    CUDA_CHECK(cudaMalloc(&next_frontier, bytes));
    CUDA_CHECK(cudaMalloc(&result, sizeof(BatchResult)));
    CUDA_CHECK(cudaMallocHost(&host_result, sizeof(BatchResult)));
    CUDA_CHECK(cudaMemset(levels, 0xff, bytes));
    CUDA_CHECK(cudaMemset(levels + source, 0, sizeof(int32_t)));
    // Stage the first vertex in the counter slot, reset before the first expansion.
    *host_result = {source, INT32_MAX};
    CUDA_CHECK(cudaMemcpyAsync(frontier, &host_result->next_size, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyAsync(result, host_result, sizeof(BatchResult), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

void BfsState::free() {
    if (levels) cudaFree(std::exchange(levels, nullptr));
    if (frontier) cudaFree(std::exchange(frontier, nullptr));
    if (next_frontier) cudaFree(std::exchange(next_frontier, nullptr));
    if (result) cudaFree(std::exchange(result, nullptr));
    if (host_result) cudaFreeHost(std::exchange(host_result, nullptr));
}

BfsState::BfsState(BfsState&& other) noexcept : BfsState() { *this = std::move(other); }

BfsState& BfsState::operator=(BfsState&& other) noexcept {
    if (this != &other) {
        free();
        levels = std::exchange(other.levels, nullptr);
        frontier = std::exchange(other.frontier, nullptr);
        next_frontier = std::exchange(other.next_frontier, nullptr);
        result = std::exchange(other.result, nullptr);
        host_result = std::exchange(other.host_result, nullptr);
        frontier_size = other.frontier_size;
        next_frontier_size = other.next_frontier_size;
        source = other.source;
        num_vertices = other.num_vertices;
        current_level = other.current_level;
    }
    return *this;
}

}  // namespace cuda_girth
