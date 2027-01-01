"""NetworkX dispatch interface for global girth."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np


def _load_core():
    from cuda_girth import _core
    return _core


def _cuda_available():
    try:
        return _load_core().cuda_available()
    except ImportError:
        return False


@dataclass(frozen=True, eq=False)
class _GirthGraph:
    # Keep labels and all attributes for convert_to_nx without copying the graph.
    original: nx.Graph
    num_nodes: int
    num_edges: int
    has_selfloop: bool
    indptr: np.ndarray | None = None
    indices: np.ndarray | None = None


def _prepare(G):
    if G.is_directed() or G.is_multigraph():
        raise nx.NetworkXNotImplemented("girth requires an undirected simple graph")
    n, m = len(G), G.number_of_edges()
    has_loop = bool(m and nx.number_of_selfloops(G))
    if not m or has_loop:
        return _GirthGraph(G, n, m, has_loop)
    if n >= 2**31 - 1 or m >= 2**30:
        raise NotImplementedError("graph exceeds signed int32 CSR limits")

    # Row IDs follow node iteration order. Girth ignores all edge attributes.
    csr = nx.to_scipy_sparse_array(G, weight=None, dtype="int32", format="csr")
    rows = np.ascontiguousarray(csr.indptr, dtype=np.int32)
    cols = np.ascontiguousarray(csr.indices, dtype=np.int32)
    rows.flags.writeable = cols.flags.writeable = False
    return _GirthGraph(G, n, m, False, rows, cols)


class BackendInterface:
    @staticmethod
    def convert_from_nx(G, **kwargs):
        # NetworkX invalidates ordinary graph conversions on mutation, but a
        # live view's cache is not invalidated when its parent is changed.
        if hasattr(G, "_graph"):
            return G
        return _prepare(G)

    @staticmethod
    def convert_to_nx(result, **kwargs):
        return result.original if isinstance(result, _GirthGraph) else result

    @staticmethod
    def can_run(name, args, kwargs):
        if name != "girth":
            return False
        G = args[0] if args else kwargs.get("G")
        if isinstance(G, _GirthGraph):
            return not G.num_edges or G.has_selfloop or _cuda_available()
        if not isinstance(G, nx.Graph) or G.is_directed() or G.is_multigraph():
            return False
        edges = G.number_of_edges()
        if not edges:
            return True
        if len(G) < 2**31 - 1 and edges < 2**30 and _cuda_available():
            return True
        return bool(nx.number_of_selfloops(G))

    @staticmethod
    def should_run(name, args, kwargs):
        return name == "girth"

    @staticmethod
    def girth(G):
        if not isinstance(G, _GirthGraph):
            G = _prepare(G)
        if G.has_selfloop:
            return 1
        if not G.num_edges:
            return math.inf

        result = _load_core().compute_girth_all(G.indptr, G.indices)
        return math.inf if result == 0 else result
