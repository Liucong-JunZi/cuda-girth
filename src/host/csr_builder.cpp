#include "cuda_girth/csr_graph.h"
#include "cuda_girth/timer.h"
#include <algorithm>
#include <cstring>
#include <utility>

namespace cuda_girth {

CsrGraph::~CsrGraph() {
    if (owns_memory) {
        CUDA_CHECK(cudaFree(row_ptr));
        CUDA_CHECK(cudaFree(col_ind));
        CUDA_CHECK(cudaFreeHost(host_rows));
    }
}

CsrGraph::CsrGraph(CsrGraph&& other) noexcept : CsrGraph() {
    *this = std::move(other);
}

CsrGraph& CsrGraph::operator=(CsrGraph&& other) noexcept {
    if (this != &other) {
        std::swap(num_vertices, other.num_vertices);
        std::swap(num_edges, other.num_edges);
        std::swap(row_ptr, other.row_ptr);
        std::swap(col_ind, other.col_ind);
        std::swap(host_rows, other.host_rows);
        std::swap(max_degree, other.max_degree);
        std::swap(owns_memory, other.owns_memory);
    }
    return *this;
}

CsrGraph build_csr_from_edges(const std::vector<int32_t>& row,
                               const std::vector<int32_t>& col,
                               int32_t num_vertices,
                               bool is_symmetric)
{
    CsrGraph graph;
    graph.num_vertices = num_vertices;
    const size_t row_bytes = (size_t(num_vertices) + 1) * sizeof(int32_t);
    std::vector<int32_t> offset(num_vertices, 0);
    CUDA_CHECK(cudaMallocHost(&graph.host_rows, row_bytes));
    graph.owns_memory = true;
    auto rows = graph.host_rows;
    std::fill_n(rows, num_vertices + 1, 0);
    for (size_t i = 0; i < row.size(); ++i) {
        rows[row[i] + 1]++;
        if (!is_symmetric && row[i] != col[i]) rows[col[i] + 1]++;
    }
    for (int32_t v = 0; v < num_vertices; ++v) {
        rows[v + 1] += rows[v];
    }

    int32_t* cols = nullptr;
    if (rows[num_vertices]) {
        CUDA_CHECK(cudaMallocHost(&cols, size_t(rows[num_vertices]) * sizeof(int32_t)));
        for (size_t i = 0; i < row.size(); ++i) {
            int32_t u = row[i], v = col[i];
            cols[rows[u] + offset[u]++] = v;
            if (!is_symmetric && u != v) cols[rows[v] + offset[v]++] = u;
        }
        // Compact in place. The destination can overlap the original row.
        for (int32_t v = 0; v < num_vertices; ++v) {
            auto first = cols + rows[v];
            auto last = cols + rows[v + 1];
            std::sort(first, last);
            int32_t degree = std::unique(first, last) - first;
            rows[v] = graph.num_edges;
            if (degree && cols + rows[v] != first) {
                std::memmove(cols + rows[v], first, degree * sizeof(int32_t));
            }
            graph.num_edges += degree;
            graph.max_degree = std::max(graph.max_degree, degree);
        }
        rows[num_vertices] = graph.num_edges;
    }

    CUDA_CHECK(cudaMalloc(&graph.row_ptr, row_bytes));
    CUDA_CHECK(cudaMemcpyAsync(graph.row_ptr, rows, row_bytes, cudaMemcpyHostToDevice));
    if (graph.num_edges) {
        const size_t col_bytes = size_t(graph.num_edges) * sizeof(int32_t);
        CUDA_CHECK(cudaMalloc(&graph.col_ind, col_bytes));
        CUDA_CHECK(cudaMemcpyAsync(graph.col_ind, cols, col_bytes, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    if (cols) CUDA_CHECK(cudaFreeHost(cols));
    return graph;
}

CsrGraph build_csr_undirected(int32_t num_vertices,
                               const std::vector<int32_t>& src,
                               const std::vector<int32_t>& dst)
{
    return build_csr_from_edges(src, dst, num_vertices, /*is_symmetric=*/false);
}

}  // namespace cuda_girth
