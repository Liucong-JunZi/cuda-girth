# cuda-girth 在 Tesla T4 上的稀疏图分析

## 结论

最大的开销来自每层 CPU 重排队列和统一内存反复迁移。C512 要推进 256 层，GPU 直接生成紧凑队列后整次调用从 368.316 ms 降至 5.550 ms，第二层 kernel 反而从 8.032 µs 增至 9.184 µs。单看 ncu 重放计时会漏掉主要收益。把批处理、单源和 CSR 存储迁到设备显存，并使用锁页缓冲传输后，五组输入均未记录到 UM 迁移或缺页。

## 环境和方法

- Colab `vllm-t4` 的 Tesla T4，15,360 MiB，计算能力 7.5，驱动 580.82.07，CUDA / nvcc 13.0.88，ncu 和 nsys 2025.3.1.0，CMake 3.31.10。SSH 已有连接，使用 `colab exec`、`upload` 和 `download`。构建目录位于 `/content/cg9e5/b`。编译选项见 [env.out](raw/env.out)。
- 基线基于 `9e5e8fe4cd368f8214f72abd8bad5fb34057a311` 加开始时已有的 `batch_engine.cpp` 和 `test_girth.cpp` 改动。已含同层全批早停、缩小预取和随机图测试。为在 CUDA 13 编译和通过空图测试，基线适配预取 API 并跳过零字节预取。所有版本只编译 sm_75，Release、Python 关闭。
- 表中整次调用耗时来自 `bench_girth` CUDA events，覆盖 `girth_all_sources` 的分配、初始化、各层执行和释放，排除读文件和首次 CSR 构建。各图按固定种子打乱版本顺序，3 轮，每轮预热 2 次、计时 7 次，报告 21 次中位数。另有 `measure.py` 独立的 2+9 次日志。每次计时均校验 girth。两组数据独立，不混算。
- ncu 使用相同 `measure.py` 选中每张图第 2 次 `bfs_level_batched_kernel` 发射，即 t=1，单次采样、多轮重放。SM 为计算吞吐占峰值百分比。warp 效率为每条指令活跃线程数除以 32。一致分支为 uniform branch targets 百分比。GB/s 为十进制单位。ncu 与未插桩全调用的时钟、缓存和缺页状态不同，不能相减。小幅差异没有做显著性检验。
- nsys 对每个进程包含建图、1 次预热和 1 次计时，启用两端 UM 缺页跟踪。表中为整个进程的 `um_total_sum`，GPU 缺页按报告总数计，单个事件可包含多次缺页。锁页版与最终版的 SQLite 均无两端缺页事件表，也无 UM memcpy，记为 0。

## 整次调用中位数，ms

| 输入 | V / 无向边 | girth | UM 基线 | GPU 队列 + UM | 仅批缓冲 cudaMalloc | 全设备 + pinned | 最终分组 | 总加速 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C512 | 512 / 512 | 512 | 368.316 | 5.550 | 5.993 | 5.631 | 5.405 | 68.14× |
| 64×64 网格 | 4096 / 8064 | 4 | 78.502 | 13.049 | 6.317 | 5.238 | 5.229 | 15.01× |
| 同网格随机编号 | 4096 / 8064 | 4 | 77.764 | 13.322 | 5.163 | 4.186 | 4.237 | 18.35× |
| 星形 | 1024 / 1023 | 0 | 15.314 | 3.993 | 2.191 | 1.935 | 1.967 | 7.79× |
| K256,256 | 512 / 65536 | 4 | 6.412 | 1.740 | 1.063 | 0.954 | 0.874 | 7.34× |

`queue` 同时改为首层隐式初始化、全批归约、GPU 压紧及每层 8 字节回传。`device` 只进一步将批处理缓冲放进显存，主机结果仍在普通栈内存。`pinned` 进一步迁移 CSR 和单源状态，并采用锁页传输。`tuned` 按最大度分组。`pinned` 对 `device` 的差异包含 CSR 的变化，无法单独归因于锁页。分组主要改善网格 kernel，随机网格全调用比 pinned 高 1.2%，没有证据表明它普遍改善端到端耗时。

## nsys 统一内存迁移和缺页

每格为 H→D / D→H MB，随后为 CPU / GPU 缺页次数。

| 输入 | UM 基线 | GPU 队列 + UM | pinned 和最终版各自 |
|---|---|---|---|
| C512 | 566.956 / 566.886，6215 / 59236 | 0.066 / 0.066，1 / 284 | 0 / 0，0 / 0 |
| 网格 | 269.107 / 268.845，783 / 1943 | 0.082 / 0.066，2 / 2298 | 0 / 0，0 / 0 |
| 随机编号 | 269.107 / 268.845，783 / 1999 | 0.082 / 0.066，2 / 2296 | 0 / 0，0 / 0 |
| 星形 | 34.243 / 25.919，136 / 1314 | 0.016 / 0.066，1 / 872 | 0 / 0，0 / 0 |
| K256,256 | 8.167 / 4.563，58 / 321 | 0.590 / 0.066，6 / 499 | 0 / 0，0 / 0 |

紧凑队列显著减少 CPU 触页，但 UM 设备首次访问仍有缺页，随机网格的 GPU 缺页次数甚至上升。迁移字节与缺页数需分开判断。最终版显式 H→D 上传 CSR、初始化计数，D→H 每层只回传 8 字节。随机网格 `cuda_api_sum` 中 10 次 cudaFree 合计 8.09 ms、10 次 cudaMalloc 合计 1.75 ms，覆盖两次求解及建图释放。长环进程有 513 次流同步，含一次 CSR 上传同步。可继续评估跨调用复用工作区及减少长环同步。

## ncu 第二次发射，基线 → 最终版

| 图 | µs | 实测 DRAM GB/s | DRAM % | 有效列索引 GB/s | SM % | occupancy % | warp 效率 % | 一致分支 % |
|---|---|---|---|---|---|---|---|---|
| C512 | 8.03→7.68 | 20.51→13.60 | 6.42→4.40 | 1.02→1.07 | 16.56→2.21 | 96.47→12.36 | 42.25→63.38 | 80→83.33 |
| 网格 | 79.49→38.94 | 65.61→111.24 | 21.13→37.64 | 3.21→6.55 | 28.08→7.72 | 91.51→78.21 | 42.91→79.66 | 77.84→85.64 |
| 随机编号 | 85.06→53.57 | 92.74→140.57 | 30.13→46.61 | 3.00→4.76 | 26.24→5.80 | 90.86→82.71 | 42.75→79.59 | 77.82→84.92 |
| 星形 | 320.51→123.87 | 56.90→181.96 | 17.81→56.99 | 13.07→33.83 | 16.78→21.34 | 98.75→97.01 | 85.62→87.22 | 98.05→98.10 |
| K256,256 | 1617.66→946.37 | 2.67→4.95 | 0.83→1.54 | 82.97→141.82 | 23.70→39.96 | 97.01→97.57 | 97.06→96.50 | 97.90→97.96 |

T4 标称显存带宽约 320 GB/s。实际 DRAM 流量取 `dram__bytes.sum.per_second`，DRAM % 直接取硬件计数器。有效列索引带宽只计算 t=1 扫描的逻辑 `col_ind` 字节，每个 v 被其每个邻居作为源访问一次，故为 `4 × Σ degree(v)² / kernel_ns` GB/s。缓存复用可使逻辑值超过实际 DRAM 流量。它不包括 levels、队列、原子操作或 PCIe。

| 图 | L1 命中 % | L2 命中 % | L2 吞吐 % | 全局 load 扇区/请求 | long scoreboard % | short scoreboard % | LG throttle % |
|---|---|---|---|---|---|---|---|
| C512 | 58.76→13.02 | 72.40→67.11 | 2.95→2.45 | 1.04→2.90 | 48.61→54.89 | 6.89→3.88 | 1.85→0 |
| 网格 | 46.59→17.30 | 77.66→69.65 | 8.14→13.70 | 1.44→6.10 | 61.85→68.89 | 5.49→8.61 | 1.20→4.05 |
| 随机编号 | 34.07→13.62 | 75.43→68.82 | 8.18→14.78 | 1.54→9.45 | 65.35→78.94 | 5.06→5.78 | 1.28→2.63 |
| 星形 | 9.22→19.09 | 92.14→80.91 | 19.38→24.55 | 3.75→3.82 | 48.66→75.79 | 0.19→4.85 | 44.20→1.55 |
| K256,256 | 43.61→67.29 | 99.28→96.37 | 14.06→11.96 | 3.40→3.53 | 73.50→52.42 | 2.14→4.40 | 1.03→1.02 |

- 4 线程组使低度图每个 warp 同时处理 8 个顶点，减少空闲 lane。跨组访问不同邻接表，单次请求触及更多扇区。相同分组下，随机编号比顺序网格需要更多扇区，long scoreboard 占比也更高。该计数包含所有全局加载，无法单独分离 CSR 与 levels 的贡献。stall 比例为活跃 warp 周期占比，不代表绝对耗时。C512 的小网格仅 32 个 block，缩小 block 后 occupancy 降低。
- 按平均度选择 4 线程的试验 `lanes` 导致星形中心顶点需循环 256 轮，kernel 483.328 µs，occupancy 12.31%。最终仅最大度 ≤4 用 4 线程，否则保留 32 线程。星形仍有度数偏斜，当前没有逐顶点分桶。
- 全局统一队列计数器使 nvcc 13.0.88 在 sm_75 上生成 warp 聚合，可在 [SASS 摘录](raw/atom.out) 查看投票、POPC、谓词原子加和 SHFL.IDX。星形全局原子扇区从 1,208,132 降至 198,428，LG throttle 降至 1.55%。扇区包含 CAS 等原子操作，无法推断单独 atomicAdd 冲突次数。
- 所有版本的 shared bank conflict 和 barrier stall 实测为 0。使用寄存器 shuffle，全组参与，尾 warp 通过 ballot 生成有效掩码。没有跨 warp 共享内存归约，不需要 padding 或 block 屏障。

## 正确性与边界

各阶段 CTest 均为 3/3，最终 [14 个用例](raw/ctest.out) 包括随机图对照、分批和非零批起点。`test_girth` 的 [memcheck](raw/memcheck.out) 与 [synccheck](raw/synccheck.out) 为零错误。Petersen 的全图和单源 7 均返回 5。未构建 Python、未验证其他 GPU 或超大显存压力。新队列每个源顶点对预留 20 字节，原来为 16 字节，已按新大小计算批量并预留 20% 显存。CSR 保留锁页行索引用于 CPU 查询，构建时的列缓冲上传后释放。C++ 直接访问底层设备指针需先显式复制。

## 复现与文件

[summary.csv](summary.csv) 包含六个版本 30 行指标，空值表示该组合没有采集对应实验。`raw/` 存放 ncu CSV、benchmark 日志、交错样本、nsys 摘要和原始报告。`versions.tar.gz` 内为相对上述提交的各阶段独立补丁，包含开始时已有的工作区改动。使用临时目录以免覆盖当前源码。下列命令在装有 CUDA 和 Nsight 的仓库根目录运行。

```bash
set -e
out=$PWD/profile_output
work=$(mktemp -d)
tar xzf "$out/versions.tar.gz" -C "$work"
for v in baseline queue device pinned lanes tuned; do
  mkdir "$work/$v-src"
  git archive 9e5e8fe4cd368f8214f72abd8bad5fb34057a311 CMakeLists.txt src include test bench | tar xf - -C "$work/$v-src"
  (cd "$work/$v-src" && git apply "../$v.patch")
  cmake -S "$work/$v-src" -B "$work/$v-build" -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release -DCUDA_GIRTH_BUILD_PYTHON=OFF -DCUDA_GIRTH_BUILD_BENCH=ON
  cmake --build "$work/$v-build" -j3
  ctest --test-dir "$work/$v-build" --output-on-failure
  cp "$work/$v-build/bench_girth" "$work/$v"
done
cd "$work"
python3 "$out/graphs.py"
for v in baseline queue device pinned lanes tuned; do python3 "$out/measure.py" "$v"; done
python3 "$out/trace.py" baseline queue pinned tuned
python3 "$out/paired.py"
mkdir raw
mv ./*-*.csv ./*-*.stats ./*.paired raw/
cp "$out/summary.py" .
python3 summary.py
```

采集脚本均为新增文件。`graphs.py` 生成固定图，`measure.py` 校验和采集 ncu，`trace.py` 采集 nsys，`paired.py` 交错复测，`summary.py` 汇总。没有给生产 kernel 插入计时器。`CMakeLists.txt` 支持覆盖架构，`include/cuda_girth/{batch_state,bfs_state,csr_graph}.h`、`src/host/{batch_engine,bfs_state,csr_builder,girth_engine,graph_io}.cpp` 和 `src/kernel/bfs_level.cu` 实现内存和计算改动。`test/test_bfs.cpp` 改为复制设备数据后断言。`README.md` 更新算法说明。
