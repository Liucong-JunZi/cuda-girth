import random
import re
import subprocess as sp

rng = random.Random(75)
for name, expected in dict(cycle=512, grid=4, random=4, star=0, dense=4).items():
    versions = ['baseline', 'queue', 'device', 'pinned', 'tuned']
    with open(name + '.paired', 'w') as out:
        for rep in range(3):
            rng.shuffle(versions)
            for version in versions:
                log = sp.check_output(['./' + version, name + '.txt', '2', '7'], text=True)
                assert re.findall(r'girth=(\d+)', log) == [str(expected)] * 7
                print(version, rep, log, file=out)
