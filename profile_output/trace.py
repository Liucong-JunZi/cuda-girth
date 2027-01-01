import subprocess as sp
import sys
from pathlib import Path

for exe in sys.argv[1:]:
    for graph in ('cycle', 'grid', 'random', 'star', 'dense'):
        stem = f'{exe}-{graph}'
        sp.run(['nsys', 'profile', '-o', stem, '-t', 'cuda', '--cuda-um-cpu-page-faults=true',
                '--cuda-um-gpu-page-faults=true', './' + exe, graph + '.txt', '1', '1'],
               check=True, stdout=sp.DEVNULL)
        with Path(stem + '.stats').open('w') as out:
            sp.run(['nsys', 'stats', '--report', 'um_total_sum,cuda_gpu_mem_size_sum,cuda_gpu_kern_sum',
                    stem + '.nsys-rep'], stdout=out, stderr=sp.STDOUT, check=True)
