"""Run against the installed package so NetworkX discovers its entry points."""

import math
import os
import subprocess
import sys
import unittest
import warnings
from unittest.mock import Mock, patch

import networkx as nx

from cuda_girth_backend.interface import BackendInterface, _cuda_available


def cases():
    yield nx.Graph()
    yield nx.empty_graph(1)
    yield nx.empty_graph(5)
    yield nx.path_graph(7)
    yield nx.disjoint_union(nx.star_graph(5), nx.path_graph(4))
    yield nx.cycle_graph(3)
    yield nx.cycle_graph(6)
    yield nx.petersen_graph()
    yield nx.complete_bipartite_graph(4, 5)
    yield nx.disjoint_union(nx.path_graph(5), nx.cycle_graph(5))
    yield nx.disjoint_union(nx.cycle_graph(6), nx.cycle_graph(3))
    yield nx.cycle_graph(['a', ('b', 2), -8, 100])
    yield nx.cycle_graph([30, -1, 60])
    yield nx.grid_2d_graph(3, 4)
    loop = nx.Graph()
    loop.add_edge('x', 'x')
    yield loop
    yield nx.disjoint_union(nx.cycle_graph(3), loop)
    weighted = nx.cycle_graph(4)
    weighted[0][1]['weight'] = 'unused'
    weighted[1][2]['weight'] = 0
    yield weighted
    for seed in range(10):
        yield nx.gnp_random_graph(12, seed / 20, seed=seed)


def cpu_oracle(rows, cols):
    # Check the actual CSR passed to pybind11 with independent edge-removal BFS.
    graph = nx.Graph()
    for u in range(len(rows) - 1):
        graph.add_edges_from((u, int(v)) for v in cols[rows[u]:rows[u + 1]])
    best = math.inf
    for u, v in list(graph.edges):
        graph.remove_edge(u, v)
        try:
            best = min(best, 1 + nx.shortest_path_length(graph, u, v))
        except nx.NetworkXNoPath:
            pass
        graph.add_edge(u, v)
    return 0 if best == math.inf else best


class NetworkXBackendTests(unittest.TestCase):
    def test_discovery_and_conversion(self):
        self.assertIn('cuda_girth', nx.girth.backends)
        graph = nx.cycle_graph(['a', 'b', 'c'])
        converted = BackendInterface.convert_from_nx(graph, name='girth')
        self.assertIs(BackendInterface.convert_to_nx(converted), graph)
        self.assertEqual(BackendInterface.convert_to_nx(3, name='girth'), 3)
        self.assertFalse(BackendInterface.can_run('triangles', (graph,), {}))
        self.assertFalse(BackendInterface.should_run('triangles', (graph,), {}))
        self.assertTrue(BackendInterface.should_run('girth', (graph,), {}))

    def check_parity(self):
        for i, graph in enumerate(cases()):
            with self.subTest(case=i):
                expected = nx.girth(graph)
                result = nx.girth(graph, backend='cuda_girth')
                self.assertEqual(result, expected)
                self.assertIs(type(result), type(expected))

    def use_cpu_oracle(self):
        core = Mock()
        core.cuda_available.return_value = True
        core.compute_girth_all.side_effect = cpu_oracle
        loader = patch('cuda_girth_backend.interface._load_core', return_value=core)
        loader.start()
        self.addCleanup(loader.stop)
        return core

    def test_real_dispatch_with_cpu_oracle(self):
        core = self.use_cpu_oracle()
        self.check_parity()
        self.assertTrue(core.compute_girth_all.called)
        self.assertEqual(nx.girth(G=nx.path_graph(4), backend='cuda_girth'), math.inf)

    @unittest.skipUnless(hasattr(nx.Graph(), '__networkx_cache__'), 'NetworkX 3.3+ conversion cache')
    def test_cached_csr_and_mutation(self):
        graph = nx.path_graph(['a', 'b', 'c'])
        core = self.use_cpu_oracle()
        self.addCleanup(setattr, nx.config, 'cache_converted_graphs', nx.config.cache_converted_graphs)
        nx.config.cache_converted_graphs = True
        with patch.object(nx, 'to_scipy_sparse_array', wraps=nx.to_scipy_sparse_array) as convert, \
             warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Note: conversions|Using cached graph')
            self.assertEqual(nx.girth(graph, backend='cuda_girth'), math.inf)
            self.assertEqual(nx.girth(G=graph, backend='cuda_girth'), math.inf)
            self.assertEqual(convert.call_count, 1)
            self.assertEqual(core.compute_girth_all.call_count, 2)
            for first, second in zip(*(call.args for call in core.compute_girth_all.call_args_list)):
                self.assertIs(first, second)
                self.assertFalse(first.flags.writeable)

            graph.add_edge('a', 'c')
            self.assertEqual(nx.girth(graph, backend='cuda_girth'), 3)
            self.assertEqual(convert.call_count, 2)
            graph.remove_edge('a', 'c')
            self.assertEqual(nx.girth(graph, backend='cuda_girth'), math.inf)
            self.assertEqual(convert.call_count, 3)
            nx.config.cache_converted_graphs = False
            self.assertEqual(nx.girth(graph, backend='cuda_girth'), math.inf)
            self.assertEqual(convert.call_count, 4)

    def test_converted_graph_and_live_view(self):
        graph = nx.path_graph(['a', 'b', 'c'])
        graph.graph['name'] = 'test'
        graph.nodes['a']['label'] = 1
        graph['a']['b']['weight'] = 'ignored'
        converted = BackendInterface.convert_from_nx(
            graph, preserve_graph_attrs=True, preserve_node_attrs=True, preserve_edge_attrs=True)
        self.assertIs(BackendInterface.convert_to_nx(converted), graph)
        self.use_cpu_oracle()
        for obj in (graph, converted):
            self.assertTrue(BackendInterface.can_run('girth', (obj,), {}))
            self.assertEqual(BackendInterface.girth(obj), math.inf)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Note: conversions|Using cached graph')
            view = graph.subgraph(['a', 'b', 'c'])
            self.assertEqual(nx.girth(view, backend='cuda_girth'), math.inf)
            graph.add_edge('a', 'c')
            self.assertEqual(nx.girth(view, backend='cuda_girth'), 3)

    def test_cuda_parity(self):
        if not _cuda_available():
            self.skipTest('requires the compiled extension and an SM 75+ GPU')
        self.check_parity()

    def test_trivial_graphs_do_not_require_cuda(self):
        with patch('cuda_girth_backend.interface._cuda_available', return_value=False), \
             patch.object(nx, 'to_scipy_sparse_array', side_effect=AssertionError('unexpected CSR')):
            for graph in (nx.Graph(), nx.empty_graph(1), nx.empty_graph(4), nx.Graph([(1, 1)])):
                self.assertEqual(nx.girth(G=graph, backend='cuda_girth'), nx.girth(graph))
                converted = BackendInterface.convert_from_nx(graph)
                self.assertTrue(BackendInterface.can_run('girth', (), {'G': converted}))
                self.assertEqual(BackendInterface.girth(converted), nx.girth(graph))

    def test_explicit_backend_does_not_fall_back(self):
        graph = nx.cycle_graph(4)
        with patch('cuda_girth_backend.interface._cuda_available', return_value=False):
            self.assertFalse(BackendInterface.can_run('girth', (), {'G': graph}))
            # NetworkX 3.2 uses RuntimeError, later releases use NotImplementedError.
            with self.assertRaisesRegex(RuntimeError, 'cuda_girth'):
                nx.girth(graph, backend='cuda_girth')

    def test_unsupported_types(self):
        for graph in (nx.DiGraph(), nx.MultiGraph(), nx.MultiDiGraph(), nx.MultiGraph([(0, 1), (0, 1)])):
            with self.subTest(graph=graph):
                self.assertFalse(BackendInterface.can_run('girth', (graph,), {}))
                with self.assertRaises(nx.NetworkXNotImplemented) as native:
                    nx.girth(graph)
                with self.assertRaises(nx.NetworkXNotImplemented) as dispatched:
                    nx.girth(graph, backend='cuda_girth')
                self.assertEqual(str(native.exception), str(dispatched.exception))

    def test_automatic_fallback(self):
        # Dispatch priorities are read at import time on NetworkX 3.2.
        env = dict(os.environ, NETWORKX_AUTOMATIC_BACKENDS='cuda_girth',
                   NETWORKX_BACKEND_PRIORITY='cuda_girth', NETWORKX_BACKEND_PRIORITY_ALGOS='cuda_girth')
        subprocess.run([sys.executable, '-c', '''
import networkx as nx
from unittest.mock import patch
from cuda_girth_backend.interface import BackendInterface
G = nx.petersen_graph()
with patch('cuda_girth_backend.interface._cuda_available', return_value=False) as available:
    assert nx.girth(G) == 5
    assert available.called
with patch('cuda_girth_backend.interface._cuda_available', return_value=True):
    with patch.object(BackendInterface, 'girth', return_value=5) as run:
        assert nx.girth(G) == 5
        run.assert_called_once()
'''], env=env, check=True)
