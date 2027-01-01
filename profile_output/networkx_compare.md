# cuda-girth 0ab0b6e 与 NetworkX 3.7 同图实测

在新 Colab 会话 `vllm-t4` 上，6 张图的 girth 全部一致，单次 NetworkX 调用均未超过 60 秒。按双方均从内存边表建图并求解的口径，加速比为 5.65× 至 5593.46×。两张网格分别为 6.96× 和 7.53×。最大值来自完全二分图，不宜外推到其他拓扑。

## 结果

单位为 ms，时间取各自样本的中位数，加速比用未展示舍入的 NetworkX 中位数除以 CUDA 中位数。NX 代表 NetworkX。边数均为无向边数。

| 图 | V / E | girth NX / CUDA | NX 求解 | CUDA 求解 | 求解加速 | NX 建图＋求解 | CUDA 建图＋求解 | 端到端加速 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C512 | 512 / 512 | 512 / 512 | 270.651 | 5.560 | 48.68× | 299.291 | 6.534 | 45.80× |
| 64×64 顺序网格 | 4096 / 8064 | 4 / 4 | 48.379 | 5.284 | 9.16× | 56.627 | 8.134 | 6.96× |
| 64×64 随机编号网格 | 4096 / 8064 | 4 / 4 | 51.988 | 5.267 | 9.87× | 61.536 | 8.167 | 7.53× |
| 星形图 | 1024 / 1023 | ∞ / 0 | 611.248 | 1.913 | 319.52× | 627.687 | 3.271 | 191.92× |
| K256,256 | 512 / 65536 | 4 / 4 | 14468.635 | 1.133 | 12770.20× | 14568.563 | 2.605 | 5593.46× |
| 8 正则随机图 | 2000 / 8000 | 3 / 3 | 17.172 | 3.211 | 5.35× | 24.892 | 4.405 | 5.65× |

## 输入与计时边界

- 从 Git 提交 `0ab0b6eb7e437d5251e5894599703141b41a6db0` 导出并重新编译。Tesla T4 7.5、驱动 580.82.07、nvcc 13.0.88、CMake 3.31.10、Release `-O3 -DNDEBUG`、仅 sm_75，CTest 3/3 通过。CPU 为 Intel Xeon @ 2.00 GHz，2 vCPU。Python 3.13.18、NetworkX 3.7，默认后端优先列表为空，调用原生 `nx.girth`。
- [graphs.py](graphs.py) 生成前五张图，随机网格对顺序网格用种子 75 重编号并保留边顺序。第六张为 `nx.random_regular_graph(8, 2000, seed=75)`。三条测量路径读取同一个文本边表，顶点为 `0..n-1`，校验顶点数、边数、边存在性、无自环及运行前后 SHA-256。各图哈希见 [CSV](networkx_compare.csv)。
- NetworkX 求解用 `perf_counter_ns()` 计时已有 `nx.Graph` 上的 `nx.girth(G)`。建图＋求解对内存中的 Python 边元组列表创建新图、添加顶点和边并求解。两个口径各预热 1 次、计时 5 次，单次限时 60 秒。星形图显式断言 `math.inf` 与 CUDA `0` 等价。其他图要求正整数相等。
- CUDA 求解使用原始 `bench_girth` 的 CUDA events，已有设备 CSR，覆盖 `girth_all_sources` 整次调用，包括 BFS 工作区初始化、逐层交互和释放。该时间涵盖多次 kernel 发射。CUDA 建图＋求解用 `std::chrono::steady_clock`，从内存中的两列 C++ `int32_t` 边数组开始，包含 CSR 构建、锁页缓冲、上传、求解、同步和图析构。两者各预热 3 次、计时 21 次，每次核对返回值。
- 双方均排除文件 I/O、边表解析、进程启动和冷启动。C++ 调用未经过 Python 绑定，已有 NetworkX 图转 CSR 的 Python 成本未测。结果比较的是此环境下的两套实现，不隔离 GPU 硬件、算法和语言的各自贡献。CSV 额外给出已有 NX 图的求解时间除以 CUDA 建图＋求解时间，字段为 `nx_solve_vs_cuda_e2e_x`。
- 每个口径独立运行，不能将两个中位数之差当作精确建图成本。C512 的 NX 纯求解样本范围为 155.082–300.584 ms，波动明显。K256,256 的范围为 14368.195–14512.356 ms。全部样本见 [networkx_samples.json](networkx_samples.json)。

## 复现

使用含本报告和脚本的仓库，在同一套 CUDA 环境与 NetworkX 3.7 下从仓库根目录执行。以下命令使用临时目录，结果写入临时目录的 `profile_output/`。

```bash
set -e
work=$(mktemp -d)
git archive 0ab0b6e CMakeLists.txt src include test bench profile_output/graphs.py | tar xf - -C "$work"
cp profile_output/networkx_compare.{py,cpp} "$work/profile_output/"
cd "$work"
cmake -S . -B b -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DCUDA_GIRTH_BUILD_PYTHON=OFF -DCUDA_GIRTH_BUILD_BENCH=ON
cmake --build b -j2
ctest --test-dir b --output-on-failure
g++ -O3 -std=c++17 -Iinclude -I/usr/local/cuda/include profile_output/networkx_compare.cpp b/libcuda_girth_core.a -L/usr/local/cuda/lib64 -lcudart -lcuda -o b/compare_wall
python3 profile_output/networkx_compare.py
```

[Python 脚本](networkx_compare.py) 生成输入、调度基准、计时 NetworkX、校验和输出 CSV 与 JSON。[C++ 脚本](networkx_compare.cpp) 只测从边表开始的 wall time。生产源码与原始 benchmark 均未改动。
