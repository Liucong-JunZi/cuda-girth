# cuda-girth

[![PyPI](https://img.shields.io/pypi/v/cuda-girth)](https://pypi.org/project/cuda-girth/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

GPU-accelerated exact girth computation via multi-source lockstep BFS.

Given an undirected simple graph, the **girth** is the length of its shortest cycle. This library computes it exactly, for every vertex as source, using CUDA to saturate the GPU.

## Quick Start

```bash
pip install cuda-girth
```

```python
import networkx as nx
from cuda_girth import girth

G = nx.petersen_graph()
print(girth(G))          # → 5
print(girth(G, source=0))  # → 5 (single-source)

from cuda_girth import girth_per_source
print(girth_per_source(G))  # → {0: 5, 1: 5, ..., 9: 5}
```

## NetworkX backend

Install the package before importing NetworkX 3.2 or newer. Restart an existing Python session after installation so NetworkX discovers the entry points.

```python
import math
import networkx as nx

assert nx.girth(nx.petersen_graph(), backend="cuda_girth") == 5
assert nx.girth(nx.cycle_graph(["a", "b", "c"]), backend="cuda_girth") == 3
assert nx.girth(nx.path_graph(4), backend="cuda_girth") == math.inf
```

The backend implements global `nx.girth` for undirected simple graphs with arbitrary hashable node labels. It ignores edge weights. A self-loop gives `1`, and an empty graph or forest gives `math.inf`. NetworkX raises `NetworkXNotImplemented` for directed graphs and multigraphs. The direct `cuda_girth.girth` API below keeps its integer-label requirement and returns `0` for forests.

Explicit `backend="cuda_girth"` requires that backend to handle the call. For automatic CPU fallback, set `NETWORKX_BACKEND_PRIORITY=cuda_girth` before importing NetworkX (use `NETWORKX_AUTOMATIC_BACKENDS` on 3.2), then call `nx.girth(G)` without `backend=`. The backend declines CUDA work when a compatible device is unavailable or the CSR exceeds its signed 32-bit limits. It handles edgeless graphs and self-loops on the host.

Repeated calls on the same graph reuse unweighted host CSR arrays when `nx.config.cache_converted_graphs` is enabled (available in NetworkX 3.3, on by default since 3.4). Use graph methods such as `G.add_edge()` and `G.remove_edge()` so NetworkX invalidates cached conversions. Live graph views are converted on each call to track changes to the parent graph. CUDA still uploads the CSR and computes the result on every nontrivial call.

## Algorithm

From source `s`, run BFS level by level. At level `t`, every non-tree edge falls into one of two cases:

| Type | Level of endpoints | Cycle length |
|------|-------------------|-------------|
| Intra-level | ℓ(u) = ℓ(v) = t | 2t + 1 |
| Cross-level | ℓ(u) = t, ℓ(v) = t + 1 | 2t + 2 |

**Key lemma:** once level `t` has been fully scanned, no deeper level can produce a cycle shorter than `2t + 2`. The search can stop immediately — the shortest cycle from source `s` has been found.

**Parallelism:** multiple sources advance in lockstep. The batched kernel assigns four lanes per vertex for graphs of maximum degree at most four and a full warp otherwise. It packs the next frontier directly on the GPU and reduces cycle candidates across the entire level. Device memory holds the CSR, level arrays and queues. Each level returns an eight-byte result to pinned host memory.

See the [T4 profiling report](profile_output/REPORT.md) and [NetworkX 3.7 comparison](profile_output/networkx_compare.md) for benchmark inputs, Nsight Compute counters, and Unified Memory migration measurements.

![Tesla T4 optimization and NetworkX 3.7 comparison](profile_output/cuda_girth_t4_tuning.png)

#### Latest Tesla T4 (sm_75) Results — `0ab0b6e`

**vs. UM Baseline** (end-to-end `girth_all_sources` median, 21 runs):

| Graph | V / E | UM Baseline | Tuned (`0ab0b6e`) | Speedup |
|-------|------:|------------:|------------------:|--------:|
| `C512` (sparse cycle) | 512 / 512 | 368.316 ms | 5.405 ms | **68.14×** |
| `64×64` grid (random ID) | 4096 / 8064 | 77.764 ms | 4.237 ms | **18.35×** |
| `64×64` grid (ordered) | 4096 / 8064 | 78.502 ms | 5.229 ms | **15.01×** |
| Star (1024V) | 1024 / 1023 | 15.314 ms | 1.967 ms | **7.79×** |
| `K256,256` (dense) | 512 / 65536 | 6.412 ms | 0.874 ms | **7.34×** |

**vs. NetworkX 3.7** (same graphs, verified girth match; `nx` solve = existing `nx.Graph`, `cuda` solve = CUDA events, e2e = build from in-memory edge list + solve):

| Graph | V / E | Girth (NX / CUDA) | NX Solve | CUDA Solve | Solve Speedup | NX E2E | CUDA E2E | E2E Speedup |
|-------|------:|------------------:|---------:|-----------:|--------------:|-------:|---------:|------------:|
| `K256,256` | 512 / 65536 | 4 / 4 | 14,468.6 ms | 1.133 ms | **12,770×** | 14,568.6 ms | 2.605 ms | **5,593×** |
| Star (1024V) | 1024 / 1023 | ∞ / 0 | 611.2 ms | 1.913 ms | **319.5×** | 627.7 ms | 3.271 ms | **191.9×** |
| `C512` | 512 / 512 | 512 / 512 | 270.7 ms | 5.560 ms | **48.7×** | 299.3 ms | 6.534 ms | **45.8×** |
| `64×64` grid (random ID) | 4096 / 8064 | 4 / 4 | 52.0 ms | 5.267 ms | **9.9×** | 61.5 ms | 8.167 ms | **7.5×** |
| `64×64` grid (ordered) | 4096 / 8064 | 4 / 4 | 48.4 ms | 5.284 ms | **9.2×** | 56.6 ms | 8.134 ms | **7.0×** |
| 8-regular random (2000V) | 2000 / 8000 | 3 / 3 | 17.2 ms | 3.211 ms | **5.3×** | 24.9 ms | 4.405 ms | **5.7×** |

Non-tree edge detection uses a dual-path approach: a fast snapshot read of the neighbor's level, plus an `atomicCAS` whose return value catches cross-block races. This guarantees zero missed detections without global barriers.

## Python API

| Function | Returns |
|----------|---------|
| `girth(G, source=None)` | `int` — global girth, `0` if acyclic |
| `girth_per_source(G)` | `dict[int, int]` — local girth per vertex |
| `validate_graph(G)` | raises on unsupported input |

`G` must be a simple undirected `networkx.Graph` with integer labels `0` through `n-1` in any insertion order. Use `nx.convert_node_labels_to_integers(G)` to relabel other graphs. A supplied `source` must be a Python `int` in that range. Boolean values are rejected.

## Benchmarks

Tested on **RTX 3090 (24 GB)** vs **NetworkX 3.5** across 56 graphs (5 named + ER + BA + regular + WS + grid + bipartite + cycles). All 56 results are verified correct (100% accuracy).

### Key Findings

```
Speedup geomean: 121×    Median: 227×    Max: 4,299×
```

| Graph | n | m | NX time | CUDA time | Speedup |
|-------|---|---|---------|-----------|---------|
| `K_30,30` | 60 | 900 | 35.4 s | 3.3 ms | **10,725×** |
| `K_20,20` | 40 | 400 | 7.3 s | 2.8 ms | **2,629×** |
| `BA n=100 m=4` | 100 | 384 | 15.1 s | 3.9 ms | **3,881×** |
| `WS n=100 k=6` | 100 | 300 | 8.6 s | 2.4 ms | **3,535×** |
| `reg d=6 n=100` | 100 | 300 | 9.3 s | 3.6 ms | **2,565×** |
| `Grid 10×10` | 100 | 180 | 2.5 s | 2.3 ms | **1,114×** |
| `Tutte` | 46 | 69 | 147 ms | 3.0 ms | **49×** |

> For 25+ larger graphs (n ≥ 200, m ≥ 500), NetworkX timed out at 30 s while CUDA finished in **< 50 ms**.

### Speedup vs Graph Size & Density

![Speedup vs |V|](docs/A_speedup_vs_n.png)

![Speedup vs average degree](docs/D_speedup_vs_degree.png)

**Core insight:** speedup is strongly correlated with **graph density** (average degree), not vertex count. Sparse graphs (avg degree ≈ 2 like cycles) see little or no gain — the GPU's warp-level parallelism is under-utilized. Dense graphs (avg degree ≥ 10) enjoy 100–10,000× speedups.

![Wall-clock time](docs/C_wallclock.png)

## C++ Build

```bash
# Full build with tests
cmake -B build -S . -DCUDA_GIRTH_BUILD_TESTS=ON -DCUDA_GIRTH_BUILD_PYTHON=OFF
cmake --build build -j

# Run tests
cd build && ctest --output-on-failure

# CLI
./build/girth_cli test/graphs/petersen.txt
```

### Options

| CMake option | Default | Notes |
|-------------|---------|-------|
| `CUDA_GIRTH_BUILD_TESTS` | ON | Google Test unit tests |
| `CUDA_GIRTH_BUILD_BENCH` | OFF | Benchmarks |
| `CUDA_GIRTH_BUILD_PYTHON` | ON | pybind11 Python bindings |

CUDA architectures: `75;80;86;89;90` (Turing → Ada/Hopper).

## Graph Format (CLI)

Plain edge-list text file. First line: `n m` (vertices, edges). Then `m` lines of `u v` (0-based indices). Example:

```
3 3
0 1
1 2
2 0
```

## Requirements

- Linux x86_64 with NVIDIA GPU (SM 75+)
- CUDA Toolkit ≥ 11.2
- Python ≥ 3.9

For building from source: C++17 compiler (GCC ≥ 9), CMake ≥ 3.21.

## License

MIT © 刘小聪
