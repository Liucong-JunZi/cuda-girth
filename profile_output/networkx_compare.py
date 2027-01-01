"""Run from the project root after building b/bench_girth and b/compare_wall."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import networkx as nx

out = Path(__file__).resolve().parent

def timeout(*_):
    raise TimeoutError


def timed(fn):
    start = perf_counter_ns()
    signal.alarm(60)
    try:
        value = fn()
        return value, (perf_counter_ns() - start) / 1e6
    finally:
        signal.alarm(0)


def measure(path, expected):
    lines = path.read_text().splitlines()
    n, m = map(int, lines[0].split())
    edges = [tuple(map(int, line.split())) for line in lines[1:]]
    assert len(edges) == m and all(0 <= u < n and 0 <= v < n and u != v for u, v in edges)

    def build():
        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from(edges)
        return graph

    graph = build()
    assert len(graph) == n and graph.number_of_edges() == m
    assert all(graph.has_edge(u, v) for u, v in edges)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    log = subprocess.check_output(['b/bench_girth', str(path), '3', '21'], text=True)
    runs = re.findall(r'girth=(\d+)\s+([\d.]+) ms', log)
    wall = [s.split() for s in subprocess.check_output(['b/compare_wall', str(path)], text=True).splitlines()]
    assert len(runs) == len(wall) == 21
    answers = {int(g) for g, _ in runs + wall}
    assert len(answers) == 1
    cuda = answers.pop()
    if expected is not None:
        assert cuda == expected
    samples = dict(cuda_solve_ms=[float(t) for _, t in runs], cuda_e2e_ms=[float(t) for _, t in wall])
    status = 'ok'
    nx_answer = None
    for key, fn in [('nx_solve_ms', lambda: nx.girth(graph)), ('nx_e2e_ms', lambda: nx.girth(build()))]:
        samples[key] = []
        try:
            for i in range(6):
                result, ms = timed(fn)
                assert (result == math.inf and cuda == 0) or (result == cuda and cuda > 0)
                nx_answer = str(result)
                if i:
                    samples[key].append(ms)
        except TimeoutError:
            status = key + '_timeout_60s'
            break
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    row = dict(graph=path.stem, vertices=n, edges=m, nx_girth=nx_answer, cuda_girth=cuda, status=status)
    for key, values in samples.items():
        if len(values) == (5 if key.startswith('nx_') else 21):
            row[key] = round(median(values), 6)
    for name, a, b in [('solve_x','nx_solve_ms','cuda_solve_ms'), ('e2e_x','nx_e2e_ms','cuda_e2e_ms'),
                       ('nx_solve_vs_cuda_e2e_x','nx_solve_ms','cuda_e2e_ms')]:
        if a in row:
            row[name] = round(row[a] / row[b], 3)
    print(row, flush=True)
    row['sha256'] = digest
    return row, samples


if __name__ == '__main__':
    signal.signal(signal.SIGALRM, timeout)
    subprocess.run([sys.executable, str(out / 'graphs.py')], check=True)
    reg = nx.random_regular_graph(8, 2000, seed=75)
    with open('regular.txt', 'w') as f:
        print(len(reg), reg.number_of_edges(), file=f)
        for u, v in reg.edges():
            print(u, v, file=f)
    raw = dict(python=sys.version, networkx=nx.__version__, backend=str(nx.config.backend_priority))
    fields = 'graph vertices edges nx_girth cuda_girth status nx_solve_ms cuda_solve_ms solve_x nx_e2e_ms cuda_e2e_ms e2e_x nx_solve_vs_cuda_e2e_x sha256'.split()
    with (out / 'networkx_compare.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for name, expected in dict(cycle=512, grid=4, random=4, star=0, dense=4, regular=None).items():
            row, raw[name] = measure(Path(name + '.txt'), expected)
            writer.writerow(row)
            f.flush()
            (out / 'networkx_samples.json').write_text(json.dumps(raw, indent=2) + '\n')
