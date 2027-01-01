#pragma once
#include <cstdint>
#include <vector>
#include "cuda_girth/portability.h"

namespace cuda_girth {

/// Device CSR with a host index for degree/begin/end queries.
struct CsrGraph {
    int32_t  num_vertices;
    int32_t  num_edges;       // directed count (== 2 * |E| for undirected)
    int32_t* row_ptr;         // size num_vertices + 1
    int32_t* col_ind;         // size num_edges
    int32_t* host_rows = nullptr;
    int32_t  max_degree = 0;
    bool     owns_memory;

    CsrGraph() : num_vertices(0), num_edges(0),
                 row_ptr(nullptr), col_ind(nullptr), owns_memory(false) {}

    ~CsrGraph();

    // Move
    CsrGraph(CsrGraph&& other) noexcept;
    CsrGraph& operator=(CsrGraph&& other) noexcept;

    // Shallow copy (CUDA kernel launch needs by-value arguments;
    // copied struct does NOT own memory — safe because it's ephemeral).
    CsrGraph(const CsrGraph& other) noexcept
        : num_vertices(other.num_vertices)
        , num_edges(other.num_edges)
        , row_ptr(other.row_ptr)
        , col_ind(other.col_ind)
        , host_rows(other.host_rows)
        , max_degree(other.max_degree)
        , owns_memory(false) {}

    CsrGraph& operator=(const CsrGraph&) = delete;

    /// Number of neighbours of vertex v.
    __host__ __device__ inline int32_t degree(int32_t v) const {
        return end(v) - begin(v);
    }

    /// First edge index of vertex v.
    __host__ __device__ inline int32_t begin(int32_t v) const {
#ifdef __CUDA_ARCH__
        return row_ptr[v];
#else
        return host_rows[v];
#endif
    }

    /// Past-the-end edge index of vertex v.
    __host__ __device__ inline int32_t end(int32_t v) const {
        return begin(v + 1);
    }
};

/// Build a CSR from an edge list.
/// Undirected: each (u, v) auto-generates (v, u) unless already symmetric.
CsrGraph build_csr_from_edges(const std::vector<int32_t>& row,
                               const std::vector<int32_t>& col,
                               int32_t num_vertices,
                               bool is_symmetric = false);

/// Build CSR directly from symmetric COO (one direction per edge).
CsrGraph build_csr_undirected(int32_t num_vertices,
                               const std::vector<int32_t>& src,
                               const std::vector<int32_t>& dst);

}  // namespace cuda_girth
