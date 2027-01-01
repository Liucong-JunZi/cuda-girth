import csv
import re
import statistics as stats
from pathlib import Path

root = Path(__file__).resolve().parent
raw = root / 'raw'
columns = 'graph version median_ms kernel_us DRAM_GBs logical_col_GBs DRAM_pct SM_pct occupancy_pct warp_eff_pct uniform_branch_pct L1_hit_pct L2_hit_pct L2_pct LD_sectors_per_req atomic_sectors shared_conflicts long_pct short_pct barrier_pct lg_throttle_pct wait_pct UM_H2D_MB UM_D2H_MB CPU_faults GPU_faults'.split()
with (root / 'summary.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(columns)
    for graph in ('cycle', 'grid', 'random', 'star', 'dense'):
        times = {}
        for line in (raw / (graph + '.paired')).read_text().splitlines():
            if re.match(r'^\w+ \d+   run', line):
                version = line.split()[0]
            if 'girth=' in line:
                times.setdefault(version, []).append(float(line.split()[-2]))
        for version in ('baseline', 'queue', 'device', 'pinned', 'lanes', 'tuned'):
            file = raw / (version + '-' + graph)
            header, units, row = list(csv.reader(file.with_suffix('.csv').open()))[-3:]
            assert header[0] == 'ID' and row[0] == '0'
            data = dict(zip(header, row))
            def get(key):
                return float(data[key].replace(',', ''))
            def throughput(key):
                return get(key + '__throughput.avg.pct_of_peak_sustained_elapsed')
            def stall(key):
                return get('smsp__warp_issue_stalled_' + key + '_per_warp_active.pct')
            um = [''] * 4
            if file.with_suffix('.stats').exists():
                text = file.with_suffix('.stats').read_text()
                if 'SKIPPED:' in text:
                    assert version in ('pinned', 'tuned') and 'memcpy Unified' not in text
                    um = [0] * 4
                else:
                    um = next(line.replace(',', '').split()[:4] for line in text.splitlines() if '0x' in line)
            if version in times:
                assert len(times[version]) == 21
            # At t=1 every vertex v appears degree(v) times and reads degree(v) indices.
            grid_reads = 62**2 * 16 + 4 * 62 * 9 + 4 * 4
            reads = dict(cycle=512 * 4, grid=grid_reads, random=grid_reads,
                         star=1023**2 + 1023, dense=512 * 256**2)[graph]
            writer.writerow([graph, version, stats.median(times[version]) if version in times else '',
                get('gpu__time_duration.sum') / 1000, round(get('dram__bytes.sum.per_second') / 1e9, 2),
                round(4 * reads / get('gpu__time_duration.sum'), 2), throughput('dram'), throughput('sm'), get('sm__warps_active.avg.pct_of_peak_sustained_active'),
                round(get('smsp__average_thread_inst_executed_per_inst_executed.ratio') * 100 / 32, 2),
                get('smsp__sass_average_branch_targets_threads_uniform.pct'), get('l1tex__t_sector_hit_rate.pct'),
                get('lts__t_sector_hit_rate.pct'), throughput('lts'),
                round(get('l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum') / get('l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum'), 3),
                int(get('l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum')), int(get('l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum')),
                *map(stall, ('long_scoreboard', 'short_scoreboard', 'barrier', 'lg_throttle', 'wait')), *um])
