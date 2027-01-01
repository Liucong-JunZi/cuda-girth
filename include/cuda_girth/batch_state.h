#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "cuda_girth/bfs_state.h"

namespace cuda_girth {

/// Each compact queue entry holds (batch-local source, vertex).
struct BatchState {
    int32_t num_sources = 0;
    int32_t num_vertices = 0;
    int32_t current_level = 0;
    int32_t batch_start = 0;
    int32_t total_frontier_size = 0;
    int32_t* levels = nullptr;
    int2* frontier = nullptr;
    int2* next_frontier = nullptr;
    BatchResult* result = nullptr;

    BatchState() = default;
    ~BatchState();
    void init(int32_t batch_start_, int32_t batch_size, const CsrGraph& graph);
    void free();
    BatchState(BatchState&&) noexcept;
    BatchState& operator=(BatchState&&) noexcept;
    BatchState(const BatchState&) = delete;
    BatchState& operator=(const BatchState&) = delete;
};

}  // namespace cuda_girth
