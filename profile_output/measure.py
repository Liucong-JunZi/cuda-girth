import subprocess as sp
import sys
import re
from pathlib import Path

metrics = '''gpu__time_duration.sum dram__throughput.avg.pct_of_peak_sustained_elapsed dram__bytes.sum.per_second
sm__throughput.avg.pct_of_peak_sustained_elapsed sm__warps_active.avg.pct_of_peak_sustained_active
smsp__average_thread_inst_executed_per_inst_executed.ratio smsp__sass_average_branch_targets_threads_uniform.pct
l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum l1tex__t_sector_hit_rate.pct lts__t_sector_hit_rate.pct
lts__throughput.avg.pct_of_peak_sustained_elapsed l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum
smsp__sass_thread_inst_executed_op_global_atom_pred_on.sum'''.split()
metrics += [f'smsp__warp_issue_stalled_{s}_per_warp_active.pct' for s in
            'long_scoreboard short_scoreboard barrier not_selected wait lg_throttle mio_throttle branch_resolving no_instruction'.split()]
exe = sys.argv[1]
for name, g in dict(cycle=512, grid=4, random=4, star=0, dense=4).items():
    if len(sys.argv) > 2 and name not in sys.argv[2:]:
        continue
    prefix = exe + '-' + name
    cmd = ['./' + exe, name + '.txt']
    log = sp.check_output(cmd + ['2', '9'], text=True)
    assert re.findall(r'girth=(\d+)', log) == [str(g)] * 9
    Path(prefix + '.log').write_text(log)
    print(prefix, log.splitlines()[-1], flush=True)
    sp.run(['ncu', '-k', 'bfs_level_batched_kernel', '-s', '1', '-c', '1', '--metrics', ','.join(metrics),
            '--csv', '--page', 'raw', '--print-units', 'base', '--log-file', prefix + '.csv',
            *cmd, '0', '1'], check=True, stdout=sp.DEVNULL)
