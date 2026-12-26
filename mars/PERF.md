# PERF — cugraph-mars 性能台账（2026-12-26 优化轮 #21）

> 方法：`mars/benchmarks/mars_perf.py`（图算法时延中位 n=3；合成随机图 V=20000 /
> E=200000；cupy int32 设备数组口径）。真机：Mars GPU0 pin，venv-cugraph-pipcheck
> （pylibcugraph + cugraph wheel）。复现：`CUPY_HPCC_INCLUDE_PATH=<cu-bridge/include>
> CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测，V=20k / E=200k）

| 算法 | 时延中位 |
|---|---|
| pagerank（max_iter=50, eps=1e-4） | **1.9 ms** |
| hits（max_iter=50, eps=1e-4） | **2.6 ms** |
| bfs（depth_limit=10） | **4.7 ms** |

## 解读与优化结论

1. 三算法均毫秒级 @ 20k 顶点/200k 边——图算法面在 Mars 栈健康（迭代式 PR/HITS 与
    frontier 式 BFS 全过 cu-bridge 编译链）。
2. API 口径入档：`from_edgelist(srcs, dsts)` 需 **cupy int32 设备数组**；pagerank/
   hits 关键字 = `max_iterations`/`epsilon`（非 max_iter/tol）；bfs = `(G, source,
   depth_limit=)`——26.12 代际 API 面与旧 cugraph 文档差异入档。
3. 运行环境口径入档：cupy hpcc build 需 `CUPY_HPCC_INCLUDE_PATH`（或 CUDA_PATH）
   指向 cu-bridge 头目录（add_runtime_include_dirs 门槛）。
4. 规模扫描面（V/E 扫描 roofline）待后续轮补。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc CUPY_HPCC_INCLUDE_PATH=/opt/hpcc/tools/cu-bridge/include
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
