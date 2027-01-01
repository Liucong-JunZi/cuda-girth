import unittest
from unittest.mock import patch

import networkx as nx

from cuda_girth import CsrGraph, validate_graph


class ValidationTests(unittest.TestCase):
    def test_invalid_labels(self):
        for labels in ([0, 2], [1, 2], [-1, 0], ['0', '1'], [0.0, 1.0], [False, 1]):
            graph = nx.Graph()
            graph.add_nodes_from(labels)
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, 'consecutive integers'):
                validate_graph(graph)

    @patch('cuda_girth._core')
    def test_invalid_source(self, core):
        csr = CsrGraph(nx.path_graph(3))
        for source in (-1, 3, 99, True, False, 1.0, '1'):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'source'):
                csr.girth(source)
        core.compute_girth_single.assert_not_called()

    @patch('cuda_girth._core')
    def test_vertex_ids_match_csr_rows(self, core):
        graph = nx.Graph()
        graph.add_nodes_from([2, 0, 1])
        graph.add_edge(0, 2)
        csr = CsrGraph(graph)
        for source in (0, 2):
            csr.girth(source)
            rows, cols, vertex = core.compute_girth_single.call_args.args
            self.assertEqual(vertex, source)
            self.assertEqual(list(cols[rows[vertex]:rows[vertex + 1]]), [2 - source])
        csr.girth(None)
        core.compute_girth_all.assert_called_once()
