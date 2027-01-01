/// bfs_level.cu
///
/// Two kernel variants:
///   1. bfs_level_kernel        — single-source BFS (for girth_single_source)
///   2. bfs_level_batched_kernel — multi-source lockstep BFS (for girth_all_sources)
///
/// Both detect intra-level (2t+1) and cross-level (2t+2) non-tree edges,
/// matching the lemma's strategy.

#include "cuda_girth/csr_graph.h"
#include "cuda_girth/bfs_state.h"
#include "cuda_girth/batch_state.h"
namespace cuda_girth {

static constexpr int WARP_SIZE  = 32;
static constexpr int INF_CYCLE  = INT32_MAX;

// ===========================================================================
// Single-source kernel (unchanged logic)
// ===========================================================================
__global__ void bfs_level_kernel(
    const CsrGraph graph,
    const int32_t* __restrict__ frontier,
    int32_t         frontier_size,
    int32_t         current_level,
    int32_t* __restrict__ levels,
    int32_t* __restrict__ next_frontier,
    int32_t* __restrict__ next_frontier_size,
    int32_t* __restrict__ global_min_cycle
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int wid = tid / WARP_SIZE;
    int lid = tid % WARP_SIZE;

    if (wid >= frontier_size) return;

    int src = frontier[wid];
    int e_start = graph.begin(src);
    int e_end   = graph.end(src);

    int local_best = INF_CYCLE;

    for (int e = e_start + lid; e < e_end; e += WARP_SIZE) {
        int nbr = graph.col_ind[e];
        if (nbr == src) continue;

        int lev = levels[nbr];

        if (lev == -1) {
            int old = atomicCAS(&levels[nbr], -1, current_level + 1);
            if (old == -1) {
                int pos = atomicAdd(next_frontier_size, 1);
                next_frontier[pos] = nbr;
            } else if (old == current_level) {
                local_best = min(local_best, 2 * current_level + 1);
            } else if (old == current_level + 1) {
                local_best = min(local_best, 2 * current_level + 2);
            }
        }
        else if (lev == current_level) {
            local_best = min(local_best, 2 * current_level + 1);
        }
        else if (lev == current_level + 1) {
            local_best = min(local_best, 2 * current_level + 2);
        }
    }

    // Warp-level reduction via __shfl_down_sync (portable across all CUDA versions)
    int warp_best = local_best;
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        int other = __shfl_down_sync(0xffffffff, warp_best, offset);
        warp_best = min(warp_best, other);
    }

    if (lid == 0 && warp_best < INF_CYCLE) {
        atomicMin(global_min_cycle, warp_best);
    }
}

// ===========================================================================
// Multi-source batched kernel
//
// A group of lanes handles each (source_id, vertex) pair.
// The first frontier is implicit. Each source owns its own row of levels.
// ===========================================================================
template<int lanes>
__global__ void bfs_level_batched_kernel(
    const CsrGraph graph,
    int32_t batch_start,
    const int2* __restrict__ frontier,
    int32_t         total_frontier_size,
    int32_t         current_level,
    int32_t         num_vertices,
    int32_t* __restrict__ levels,                 // [num_sources * num_vertices]
    int2* __restrict__ next_frontier,
    BatchResult* result
) {
    size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int wid = tid / lanes;
    int lid = tid % lanes;
    // Every valid group is complete, including in the final partial warp.
    unsigned mask = __ballot_sync(0xffffffff, wid < total_frontier_size);
    if (wid >= total_frontier_size) return;

    int2 item = current_level == 0 ? make_int2(wid, batch_start + wid) : frontier[wid];
    int src_id = item.x;
    int vertex = item.y;
    int* my_levels = levels + size_t(src_id) * num_vertices;
    if (current_level == 0 && lid == 0) my_levels[vertex] = 0;

    int e_start = graph.begin(vertex);
    int e_end   = graph.end(vertex);

    int local_best = INF_CYCLE;

    for (int e = e_start + lid; e < e_end; e += lanes) {
        int nbr = graph.col_ind[e];
        if (nbr == vertex) continue;

        int lev = my_levels[nbr];

        if (lev == -1) {
            int old = atomicCAS(&my_levels[nbr], -1, current_level + 1);
            if (old == -1) {
                int pos = atomicAdd(&result->next_size, 1);
                next_frontier[pos] = make_int2(src_id, nbr);
            } else if (old == current_level) {
                local_best = min(local_best, 2 * current_level + 1);
            } else if (old == current_level + 1) {
                local_best = min(local_best, 2 * current_level + 2);
            }
        }
        else if (lev == current_level) {
            local_best = min(local_best, 2 * current_level + 1);
        }
        else if (lev == current_level + 1) {
            local_best = min(local_best, 2 * current_level + 2);
        }
    }

    // Warp-level reduction via __shfl_down_sync (portable across all CUDA versions)
    int warp_best = local_best;
    for (int offset = lanes / 2; offset > 0; offset /= 2) {
        int other = __shfl_down_sync(mask, warp_best, offset, lanes);
        warp_best = min(warp_best, other);
    }

    if (lid == 0 && warp_best < INF_CYCLE) {
        atomicMin(&result->min_cycle, warp_best);
    }
}

// ===========================================================================
// Launchers
// ===========================================================================

void launch_bfs_level(const CsrGraph& graph, BfsState& state, cudaStream_t stream) {
    if (state.frontier_size == 0) return;

    static int block_size = 0;
    if (block_size == 0) {
        int min_grid;
        cudaOccupancyMaxPotentialBlockSize(
            &min_grid, &block_size,
            bfs_level_kernel, 0);
    }

    int num_warps  = state.frontier_size;
    int num_blocks = (num_warps * WARP_SIZE + block_size - 1) / block_size;

    cudaMemsetAsync(&state.result->next_size, 0, sizeof(int32_t), stream);

    bfs_level_kernel<<<num_blocks, block_size, 0, stream>>>(
        graph,
        state.frontier,
        state.frontier_size,
        state.current_level,
        state.levels,
        state.next_frontier,
        &state.result->next_size,
        &state.result->min_cycle
    );
}

template<int lanes>
static void launch_groups(const CsrGraph& graph, BatchState& batch, cudaStream_t stream) {
    constexpr int threads = lanes * 32;
    int num_blocks = 1 + (batch.total_frontier_size - 1) / (threads / lanes);
    cudaMemsetAsync(&batch.result->next_size, 0, sizeof(int32_t), stream);

    bfs_level_batched_kernel<lanes><<<num_blocks, threads, 0, stream>>>(
        graph,
        batch.batch_start,
        batch.frontier,
        batch.total_frontier_size,
        batch.current_level,
        batch.num_vertices,
        batch.levels,
        batch.next_frontier,
        batch.result
    );
}

void launch_bfs_level_batched(const CsrGraph& graph, BatchState& batch,
                              cudaStream_t stream) {
    if (batch.total_frontier_size == 0) return;
    if (graph.max_degree <= 4) launch_groups<4>(graph, batch, stream);
    else launch_groups<WARP_SIZE>(graph, batch, stream);
}

}  // namespace cuda_girth
