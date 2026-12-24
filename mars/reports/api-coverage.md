# API 覆盖率清单（函数 API）— cugraph-mars

> 五类覆盖之「函数 API」类。机器可读：`coverage_data.csv` / `coverage_data.json`
> （生成器 `gen_coverage_data.py`，单一数据源）。测试代码：`mars/tests/`。
> 总文档：[COVERAGE.md](../../COVERAGE.md)。

## 覆盖率总结

- **交付面支持率：18/18 = 100%**（pylibcugraph 契约 10 项 + cugraph 高层 shim 8 项；
  全部真 Mars GPU 验证 + networkx 对拍）。
- 上游全表面占比：pylibcugraph 8/66 .pyx 模块 = 12.1%；cugraph 顶层 6/~136 函数
  = 4.4%（其余 = 不支持/死路面，逐项见下）。

## 支持清单（18 项）

### pylibcugraph 契约层（10 项）

| API | 说明 | 验证方式/结果 |
|---|---|---|
| `ResourceHandle` | 设备资源句柄（RAII；CUDA_VISIBLE_DEVICES 选设备） | test_cugraph_mars.py 通道 1 全算法前置 |
| `SGGraph` | 单 GPU 图对象（CSR/CSC offsets+indices 直入；int32/float32 权重可选；store_transposed/is_symmetric） | 六算法建图全绿 |
| `GraphProperties` | 图属性（is_symmetric；is_multigraph 不支持） | 随 SGGraph |
| `exceptions.FailedToConvergeError` | 收敛失败异常（上游同款） | pagerank 路径存在性 |
| `pagerank` | PageRank（alpha/epsilon/max_iterations；CSC；加权实证） | vs nx MAX_ABS=2.980e-08；vs M3 基准 0.000e+00；加权 2.980e-08 |
| `hits` | HITS（tol/max_iter/normalized；CSC） | L2 HUB=1.032e-07 AUTH=1.670e-07 |
| `katz_centrality` | Katz（alpha/beta/epsilon/max_iterations/normalize；CSC） | L2=3.539e-08 |
| `bfs` | 单源 BFS（sources/direction_optimizing/depth_limit；CSR） | DIST 精确 [0,1,1,2,3] + PRED 合法 |
| `topological_sort` | 拓扑层级（CSR；**上游无 pyx，本仓新增**） | LEVEL [0,1,1,2,3] + 边约束全满足 |
| `maximal_independent_set` | 最大独立集（CSR symmetric；seed；**上游无 pyx，本仓新增**） | {2,5} + 独立 + 极大 |

### cugraph 高层 shim（8 项）

| API | 说明 | 验证方式/结果 |
|---|---|---|
| `Graph` | cupy 边elist 图载体（cudf 载体 D5 不支持） | 通道 2 全算法前置 |
| `from_edgelist` | 边elist → Graph（纯 cupy lexsort/searchsorted 转换） | 转换正确性（六算法数值同通道 1） |
| `pagerank` / `hits` / `katz_centrality` / `bfs` / `topological_sort` / `maximal_independent_set` | 高层入口（cupy 通道） | 通道 2 六算法全绿（21/21 断言含通道 2 七项） |

## 不支持清单（代表项；完整 83 条见 coverage_data.csv）

| API/表面 | 不支持原因 | 替代路径 |
|---|---|---|
| `pylibcugraph.MGGraph` / `comms`（NCCL） | D3 多卡死路（设备侧信令约束） | 单 GPU |
| `cugraph.dask.*`（42 文件分布式镜像） | D2 分布式死路 | 单 GPU |
| `cugraph.read_edgelist`（cudf 载体）/ 高层 cudf.DataFrame 入口 | D5 cudf-mars 未启动 | `cugraph.from_edgelist`（cupy 通道）；W2 后复评 |
| 社区发现（louvain/leiden 及 pyx） | tuple 赋值族墙 + compute_modularity/refine_clustering 未定义 + 加权 gate | networkx.greedy_modularity_communities（CPU） |
| 链接预测（jaccard/cosine/overlap/sorensen + all_pairs×4） | similarity/all_pairs_similarity 未定义（symbol lookup error 实证） | networkx 对应函数（CPU，小图） |
| 组件/核/中心性扩展（wcc/scc/sssp/ms_bfs/betweenness/eigenvector/core_number/k_core/ecg/k_truss/triangle_count/induced_subgraph/egonet/simple_cycles） | 代际墙（zip 消费链/赋值族）+ transform_reduce void bug | networkx/scipy 对应函数（CPU） |
| 采样/生成器（random_walks×3/neighbor_sampling×4/temporal/negative/rmat/erdos_renyi） | shuffle/zip 墙；主生成器被墙 | networkx/cupy 原语 |
| MST/negative_sampling/force_atlas2/hungarian/COOtoCSR | 编译通过—运行时未验证—未绑定 | 后续里程碑候选 |
| `input_array_format="COO"`（pylibcugraph 层） | edgelist 转换机 = NO-GO 面 | 高层 from_edgelist / 手动 CSR 转换 |
| renumber/symmetrize/drop_self_loops/drop_multi_edges/edge 属性数组（除 float32 权重） | 机器被墙 / edge_property buffer rabbit hole | 预处理输入 / is_symmetric 标志 |
| personalization/initial_guess/precomputed/betas/initial_hubs_guess 参数 | 未运行时验证（lazy binding 风险面） | 基础面参数 |
| v64（int64）变体绑定 | 编译在库未绑定未验证 | 后续里程碑 |
| `libcugraph_etl` / C ABI 层（cugraph_c 56 文件） | cudf 依赖 / 构建语境依赖 | 剔除 / 本仓 C ABI shim 替代 |
| spectral_clustering / HNSW | cuvs 依赖（D6） | sklearn（CPU）/ cuvs 另行定界 |

## 参数级覆盖

- 核心参数 100%（见支持清单各函数签名）。
- 扩展参数 0%（显式 NotImplementedError——诚实缺口，见上表）。
- 类型面：int32 顶点/边 + float32 权重；方向语义：pagerank/hits/katz=CSC，
  bfs/topo/MIS=CSR（内部转置未编译，方向不匹配显式报错）。