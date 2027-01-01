import random


def save(name, n, edges):
    with open(name + '.txt', 'w') as f:
        print(n, len(edges), file=f)
        for u, v in edges:
            print(u, v, file=f)


n = 4096
p = list(range(n))
random.Random(75).shuffle(p)
grid = [(i, i + d) for i in range(n) for d in (1, 64)
        if i + d < n and (d == 64 or i % 64 != 63)]
save('grid', n, grid)
save('random', n, [(p[u], p[v]) for u, v in grid])
save('cycle', 512, [(i, (i + 1) % 512) for i in range(512)])
save('star', 1024, [(0, i) for i in range(1, 1024)])
save('dense', 512, [(i, j) for i in range(256) for j in range(256, 512)])
